"""``/cinema``: turn a generated image into a short parallax video.

Pipeline (no new *video* model — this is why it's cheap enough for a
CPU-only GitHub Actions runner):

1. The existing text-to-image preset (SSD-1B by default) generates a still.
2. Depth Anything V2 **Small** (24.8M params, ~100 MB) estimates a relative
   depth map. For DA-V2 relative models, *larger values are nearer*.
3. Frames are warped with a depth-weighted shift (near plane moves more
   than far plane) plus a gentle push-in zoom — a "2.5D parallax" move.
4. The motion ping-pongs (out and back), so the clip loops seamlessly.
5. Frames are encoded to MP4 (H.264 via imageio-ffmpeg's bundled binary).

Everything except step 1 takes seconds and ~100 MB RAM on CPU. This module
is imported lazily by the poller so the cheap ``check`` phase (and text-only
runs) never pay for numpy/PIL/transformers imports.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
CINEMA_FPS = 12
# Half of the ping-pong: phases go 0 -> 1 -> 0 over 2*HALF frames
# (30 frames ≈ 2.5 s at 12 fps), with a single peak frame.
CINEMA_HALF_CYCLES = 15
MAX_DIMENSION = 768

_depth_processor = None
_depth_model = None


# --------------------------------------------------------------------- depth
def _load_depth_model():
    global _depth_model, _depth_processor
    if _depth_model is None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        _depth_processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
        _depth_model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID)
        _depth_model.eval()
    return _depth_processor, _depth_model


def estimate_depth(image: Image.Image) -> np.ndarray:
    """Relative inverse depth (larger = nearer) at the image's resolution."""
    import torch

    processor, model = _load_depth_model()
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        predicted = model(**inputs).predicted_depth
    depth = predicted[0].detach().cpu().float().numpy()
    depth_img = Image.fromarray(depth.astype(np.float32), mode="F").resize(
        image.size, resample=Image.BILINEAR
    )
    return np.asarray(depth_img, dtype=np.float32)


def normalize_depth(depth: np.ndarray) -> np.ndarray:
    """Robustly scale a depth map to 0..1 (0 = farthest, 1 = nearest)."""
    lo, hi = np.percentile(depth, [2, 98])
    if hi <= lo:  # flat depth map: no parallax, avoid div-by-zero
        return np.zeros_like(depth, dtype=np.float32)
    return np.clip((depth - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------- warping
def _bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Sample ``img`` (H×W×3 float32) at float coordinates (vectorized)."""
    height, width = img.shape[:2]
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = (xs - x0)[..., None]
    wy = (ys - y0)[..., None]
    x0c = np.clip(x0, 0, width - 1)
    x1c = np.clip(x1, 0, width - 1)
    y0c = np.clip(y0, 0, height - 1)
    y1c = np.clip(y1, 0, height - 1)
    top = img[y0c, x0c] * (1 - wx) + img[y0c, x1c] * wx
    bottom = img[y1c, x0c] * (1 - wx) + img[y1c, x1c] * wx
    return top * (1 - wy) + bottom * wy


def _pingpong_phases(half_cycles: int) -> list[float]:
    # 0, 1/half, ..., 1, ..., 1/half  (endpoints 1 and 0 only once) -> seamless loop.
    up = [i / half_cycles for i in range(half_cycles + 1)]
    down = [1 - i / half_cycles for i in range(1, half_cycles)]
    return up + down


def render_frames(
    image: Image.Image,
    depth: np.ndarray,
    *,
    half_cycles: int = CINEMA_HALF_CYCLES,
    max_shift_frac: float = 0.018,
    base_zoom: float = 1.04,
    zoom_range: float = 0.05,
) -> list[Image.Image]:
    """Warp ``image`` by ``depth`` into a seamless ping-pong parallax loop."""
    image = image.convert("RGB")
    # Cap work/resolution and keep even dimensions for H.264.
    scale = min(1.0, MAX_DIMENSION / max(image.size))
    width = max(2, int(image.size[0] * scale) // 2 * 2)
    height = max(2, int(image.size[1] * scale) // 2 * 2)
    if (width, height) != image.size:
        image = image.resize((width, height), resample=Image.LANCZOS)

    depth_img = Image.fromarray(np.asarray(depth, dtype=np.float32), mode="F").resize(
        (width, height), resample=Image.BILINEAR
    )
    near = normalize_depth(np.asarray(depth_img, dtype=np.float32))

    img = np.asarray(image).astype(np.float32)
    max_shift = max_shift_frac * width
    shift_x = (near - 0.5) * 2.0 * max_shift  # near plane moves most
    shift_y = shift_x * 0.35  # subtle diagonal component
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0

    frames: list[Image.Image] = []
    for phase in _pingpong_phases(half_cycles):
        ease = phase * phase * (3 - 2 * phase)  # smoothstep: soft turn-around
        zoom = base_zoom + zoom_range * ease
        src_x = cx + (xx - cx) / zoom + shift_x * ease
        src_y = cy + (yy - cy) / zoom + shift_y * ease
        warped = _bilinear_sample(img, src_x, src_y)
        frames.append(Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8)))
    return frames


# --------------------------------------------------------------------- encoding
def encode_mp4(frames: list[Image.Image], fps: int = CINEMA_FPS) -> bytes:
    """Encode PIL frames to H.264 MP4 bytes (via imageio-ffmpeg's binary)."""
    import imageio.v2 as imageio

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    path = Path(tmp.name)
    try:
        writer = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8)
        try:
            for frame in frames:
                writer.append_data(np.asarray(frame))
        finally:
            writer.close()
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


def render_cinema_video(
    image: Image.Image,
    depth_fn: Callable[[Image.Image], np.ndarray] | None = None,
    **render_kwargs,
) -> bytes:
    """Full cinema pipeline for one still image: depth -> warp -> MP4 bytes."""
    depth = (depth_fn or estimate_depth)(image)
    frames = render_frames(image, depth, **render_kwargs)
    return encode_mp4(frames)
