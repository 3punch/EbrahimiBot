"""``/cinema``: turn a generated image into a short parallax video.

Pipeline (no new *video* model — this is why it's cheap enough for a
CPU-only GitHub Actions runner):

1. The existing text-to-image preset (SSD-1B by default) generates a still.
2. Depth Anything V2 **Base** (~98M params, ~400 MB) estimates a relative
   depth map. For DA-V2 relative models, *larger values are nearer*.
3. Every pixel is splatted *forward* by an amount driven by its own
   depth — near planes travel far, far planes barely move — under a
   strong camera move (truck + crane + push-in + slight roll). Pixels
   are painted far→near so foreground occludes background, and areas
   disoccluded behind a moving foreground are filled from an *inpainted*
   background plate (foreground removed and diffused in from its
   surroundings), never from a blurred copy of the whole frame, which
   would ghost the foreground back in.
4. The motion ping-pongs (out and back), so the clip loops seamlessly.
5. Frames are encoded to MP4 (H.264 via imageio-ffmpeg's bundled binary).

Everything except step 1 takes seconds and a few hundred MB RAM on CPU.
This module is imported lazily by the poller so the cheap ``check`` phase
(and text-only runs) never pay for numpy/PIL/transformers imports.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Base-hf"
CINEMA_FPS = 16
# Half of the ping-pong: phases go 0 -> 1 -> 0 over 2*HALF frames
# (48 frames ≈ 3 s at 16 fps), with a single peak frame.
CINEMA_HALF_CYCLES = 24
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


# --------------------------------------------------------------------- helpers
def _box_blur(values: np.ndarray, radius: int) -> np.ndarray:
    """Separable edge-padded box blur over the first two (spatial) axes."""
    if radius <= 0:
        return np.asarray(values, dtype=np.float32)
    result = np.asarray(values, dtype=np.float32)
    window = 2 * radius + 1
    for axis in range(min(2, result.ndim)):
        moved = np.moveaxis(result, axis, 0)
        pad = ((radius, radius),) + ((0, 0),) * (moved.ndim - 1)
        padded = np.pad(moved, pad, mode="edge")
        cumulative = np.concatenate(
            [np.zeros_like(padded[:1]), np.cumsum(padded, axis=0)], axis=0
        )
        result = np.moveaxis((cumulative[window:] - cumulative[:-window]) / window, 0, axis)
    return result.astype(np.float32)


def _inpaint_background(image: Image.Image, near: np.ndarray) -> Image.Image:
    """Image with near (foreground) pixels diffused away from the surroundings.

    Only far pixels (``near < 0.45``) are kept; foreground areas are filled
    by iterative neighbour averaging at low resolution. The result is the
    plate shown wherever a moving foreground plane uncovers the scene
    behind it — unlike a blurred copy of the frame, it cannot ghost the
    foreground back into view.
    """
    known = near < 0.45
    if known.all() or not known.any():
        return image
    scale = min(1.0, 192 / max(image.size))
    small_size = (
        max(1, int(round(image.size[0] * scale))),
        max(1, int(round(image.size[1] * scale))),
    )
    small = np.asarray(image.resize(small_size, resample=Image.BILINEAR)).astype(np.float32)
    known_small = (
        np.asarray(
            Image.fromarray((known * 255).astype(np.uint8)).resize(
                small_size, resample=Image.NEAREST
            )
        )
        > 127
    )
    if not known_small.any():
        return image
    filled = small.copy()
    filled[~known_small] = small[known_small].mean(axis=0)
    for _ in range(90):
        padded = np.pad(filled, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = (
            padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
        ) * 0.25
        filled[~known_small] = avg[~known_small]
    plate = Image.fromarray(np.clip(filled, 0, 255).astype(np.uint8)).resize(
        image.size, resample=Image.BICUBIC
    )
    out = np.asarray(plate).astype(np.float32)
    out[known] = np.asarray(image).astype(np.float32)[known]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _warp_rgba(
    layer: Image.Image,
    dx: float,
    dy: float,
    zoom: float,
    roll_degrees: float,
    center: tuple[float, float],
) -> Image.Image:
    """Warp an RGBA layer by translation + zoom + roll around ``center``.

    PIL's AFFINE transform maps output pixels back to source pixels, so we
    supply the inverse of the forward camera move: the layer content moves
    by (+dx, +dy), scales by ``zoom`` and rotates by ``roll_degrees``.
    """
    cx, cy = center
    theta = np.deg2rad(roll_degrees)
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
    a, b = cos_t / zoom, sin_t / zoom
    d, e = -sin_t / zoom, cos_t / zoom
    vx, vy = cx + dx, cy + dy
    rx = (cos_t * vx + sin_t * vy) / zoom
    ry = (-sin_t * vx + cos_t * vy) / zoom
    coeffs = (a, b, cx - rx, d, e, cy - ry)
    return layer.transform(
        layer.size,
        Image.AFFINE,
        coeffs,
        resample=Image.BILINEAR,
        fillcolor=(0, 0, 0, 0),
    )


def _pingpong_phases(half_cycles: int) -> list[float]:
    # 0, 1/half, ..., 1, ..., 1/half  (endpoints 1 and 0 only once) -> seamless loop.
    up = [i / half_cycles for i in range(half_cycles + 1)]
    down = [1 - i / half_cycles for i in range(1, half_cycles)]
    return up + down


# --------------------------------------------------------------------- rendering
def render_frames(
    image: Image.Image,
    depth: np.ndarray,
    *,
    half_cycles: int = CINEMA_HALF_CYCLES,
    max_shift_frac: float = 0.055,
    base_zoom: float = 1.0,
    zoom_range: float = 0.12,
    roll_degrees: float = -1.1,
) -> list[Image.Image]:
    """Render a strong forward-splatted parallax ping-pong loop.

    Each source pixel travels by ``travel(depth)`` — about 10% of the
    camera move for the far plane, the full ``max_shift_frac`` of the
    width for the nearest — under a global push-in zoom and slight roll,
    all driven by one eased ping-pong phase so the loop is seamless.
    Pixels are splatted far→near (near occludes far) with a 2×2 footprint;
    destinations no source pixel lands on (disocclusions, frame borders)
    fall back to the inpainted background plate warped by the far motion.
    """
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
    near = _box_blur(normalize_depth(np.asarray(depth_img, dtype=np.float32)), 2)

    background = _inpaint_background(image, near).filter(ImageFilter.GaussianBlur(2.0))
    background_rgba = background.convert("RGBA")

    img = np.asarray(image).astype(np.float32)
    travel = 0.10 + 0.90 * np.power(np.clip(near, 0.0, 1.0), 1.5)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    nx = (xx - cx) / max(cx, 1.0)
    ny = (yy - cy) / max(cy, 1.0)
    vignette = np.clip(1.0 - 0.20 * (nx * nx + ny * ny), 0.78, 1.0).astype(np.float32)

    # Paint far→near: argsort once, reuse the ordering for every frame.
    order = np.argsort(near, axis=None)
    src_flat = img.reshape(-1, 3)[order]
    src_x = xx.ravel()[order]
    src_y = yy.ravel()[order]
    src_travel = travel.ravel()[order]

    max_shift = max_shift_frac * width
    far_travel = 0.10
    count = width * height
    frames: list[Image.Image] = []
    for phase in _pingpong_phases(half_cycles):
        ease = phase * phase * (3 - 2 * phase)  # smoothstep: soft turn-around
        zoom = base_zoom + zoom_range * ease
        roll = roll_degrees * ease
        theta = np.deg2rad(roll)
        cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))

        vx = (src_x - cx) * zoom
        vy = (src_y - cy) * zoom
        px = cx + cos_t * vx - sin_t * vy - max_shift * src_travel * ease
        py = cy + sin_t * vx + cos_t * vy + max_shift * 0.38 * src_travel * ease

        canvas = np.zeros((count, 3), dtype=np.float32)
        valid = np.zeros(count, dtype=bool)
        base_ix = np.rint(px).astype(np.int32)
        base_iy = np.rint(py).astype(np.int32)
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            ix = base_ix + ox
            iy = base_iy + oy
            inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
            dest = iy[inside] * width + ix[inside]
            canvas[dest] = src_flat[inside]
            valid[dest] = True

        plate = _warp_rgba(
            background_rgba,
            dx=-max_shift * far_travel * ease,
            dy=max_shift * 0.38 * far_travel * ease,
            zoom=zoom,
            roll_degrees=roll,
            center=(cx, cy),
        )
        out = np.asarray(plate.convert("RGB")).astype(np.float32).reshape(-1, 3)
        out[valid] = canvas[valid]
        arr = out.reshape(height, width, 3) * vignette[..., None]
        frames.append(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))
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
