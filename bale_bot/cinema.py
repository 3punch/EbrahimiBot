"""``/cinema``: turn a generated image into a short parallax video.

Pipeline (no new *video* model — this is why it's cheap enough for a
CPU-only GitHub Actions runner):

1. The existing text-to-image preset (SSD-1B by default) generates a still.
2. Depth Anything V2 **Large** (~335M params, ~1.3 GB) estimates a relative
   depth map at a raised input size. For DA-V2 relative models, *larger
   values are nearer*. A guided filter then snaps the depth edges onto the
   image's own edges, so silhouettes separate cleanly instead of haloing.
3. Every pixel is splatted *forward* by an amount driven by its own
   depth — near planes travel far, far planes barely move — under a strong
   arcing camera move (truck + crane + push-in + slight roll). Pixels are
   painted far→near so foreground occludes background, and areas
   disoccluded behind a moving foreground are filled from an *inpainted*
   background plate (foreground removed and diffused in from its
   surroundings), never from a blurred copy of the whole frame, which
   would ghost the foreground back in.
4. Cinematic finish: the focus plane sweeps from far to near across the
   shot (depth-of-field focus pull), dust motes drift through the light
   at their own depths, and a subtle vignette closes the frame.
5. The motion ping-pongs (out and back), so the clip loops seamlessly;
   frames are encoded to MP4 (H.264 via imageio-ffmpeg's bundled binary).

Everything except step 1 takes seconds and ~1–2 GB RAM on CPU. This module
is imported lazily by the poller so the cheap ``check`` phase (and
text-only runs) never pay for numpy/PIL/transformers imports.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Large-hf"
DEPTH_INPUT_SIZE = 672  # raised from the 518 default for finer depth detail
CINEMA_FPS = 16
# Half of the ping-pong: phases go 0 -> 1 -> 0 over 2*HALF frames
# (64 frames ≈ 4 s at 16 fps), with a single peak frame.
CINEMA_HALF_CYCLES = 32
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
    try:
        inputs = processor(
            images=image,
            return_tensors="pt",
            size={"height": DEPTH_INPUT_SIZE, "width": DEPTH_INPUT_SIZE},
        )
    except Exception:  # noqa: BLE001 - processor versions differ in kwargs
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


def _guided_filter(guide: np.ndarray, p: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Edge-preserving smoothing of ``p`` guided by ``guide`` (both 0..1).

    Depth edges that the model placed a few pixels off a silhouette get
    pulled onto the image edge, which is what makes foreground/background
    separation look sharp instead of haloed.
    """
    mean_i = _box_blur(guide, radius)
    mean_p = _box_blur(p, radius)
    cov_ip = _box_blur(guide * p, radius) - mean_i * mean_p
    var_i = _box_blur(guide * guide, radius) - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return _box_blur(a, radius) * guide + _box_blur(b, radius)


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


def _affine_coeffs(
    dx: float, dy: float, zoom: float, roll_degrees: float, center: tuple[float, float]
) -> tuple[float, float, float, float, float, float]:
    """Inverse-affine coefficients for a forward move of (+dx,+dy)×zoom×roll."""
    cx, cy = center
    theta = np.deg2rad(roll_degrees)
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
    a, b = cos_t / zoom, sin_t / zoom
    d, e = -sin_t / zoom, cos_t / zoom
    vx, vy = cx + dx, cy + dy
    rx = (cos_t * vx + sin_t * vy) / zoom
    ry = (-sin_t * vx + cos_t * vy) / zoom
    return (a, b, cx - rx, d, e, cy - ry)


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
    supply the inverse of the forward camera move.
    """
    return layer.transform(
        layer.size,
        Image.AFFINE,
        _affine_coeffs(dx, dy, zoom, roll_degrees, center),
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
    max_shift_frac: float = 0.07,
    base_zoom: float = 1.0,
    zoom_range: float = 0.16,
    roll_degrees: float = -1.6,
) -> list[Image.Image]:
    """Render a strong forward-splatted parallax ping-pong loop with focus pull.

    Each source pixel travels by ``travel(depth)`` — about 10% of the
    camera move for the far plane, the full ``max_shift_frac`` of the
    width for the nearest — under an arcing global move (push-in zoom,
    crane with a mid-move arc, slight roll) driven by one eased ping-pong
    phase, so the loop is seamless. Pixels are splatted far→near with a
    2×2 footprint; destinations no source pixel lands on (disocclusions,
    frame borders) fall back to the inpainted background plate warped by
    the far motion. Dust motes drift at their own depths, and the focus
    plane sweeps far→near across the move.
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
    # Snap depth edges onto image edges (25% raw depth keeps texture from
    # leaking into the depth map through the guide).
    guide = np.asarray(image.convert("L")).astype(np.float32) / 255.0
    refined = _guided_filter(guide, near, radius=max(3, width // 128), eps=0.01)
    near = np.clip(0.25 * near + 0.75 * refined, 0.0, 1.0).astype(np.float32)

    background = _inpaint_background(image, near).filter(ImageFilter.GaussianBlur(2.0))
    background_rgba = background.convert("RGBA")
    near_u8 = (np.clip(near, 0.0, 1.0) * 255).astype(np.uint8)
    depth_rgba = Image.fromarray(
        np.dstack([near_u8, near_u8, near_u8, np.full_like(near_u8, 255)]), "RGBA"
    )

    img = np.asarray(image).astype(np.float32)
    travel = 0.10 + 0.90 * np.power(np.clip(near, 0.0, 1.0), 1.5)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    nx = (xx - cx) / max(cx, 1.0)
    ny = (yy - cy) / max(cy, 1.0)
    vignette = np.clip(1.0 - 0.20 * (nx * nx + ny * ny), 0.78, 1.0).astype(np.float32)

    # Paint far→near: argsort once, reuse the ordering for every frame.
    order = np.argsort(near, axis=None, kind="stable")
    src_flat = img.reshape(-1, 3)[order]
    src_x = xx.ravel()[order]
    src_y = yy.ravel()[order]
    src_travel = travel.ravel()[order]

    # Dust motes: deterministic field of particles at random depths.
    rng = np.random.default_rng(7)
    mote_count = int(np.clip(round(width * height / 5000), 40, 140))
    mote_x = rng.uniform(-0.08, 1.08, mote_count).astype(np.float32) * width
    mote_y = rng.uniform(-0.08, 1.08, mote_count).astype(np.float32) * height
    mote_z = rng.uniform(0.0, 1.0, mote_count).astype(np.float32)
    mote_travel = 0.10 + 0.90 * np.power(mote_z, 1.5)
    mote_scale = max(width / 768.0, 0.35)
    mote_drift_x = rng.uniform(-6.0, 6.0, mote_count).astype(np.float32) * mote_scale
    mote_drift_y = rng.uniform(-10.0, 2.0, mote_count).astype(np.float32) * mote_scale
    mote_radius = (0.8 + 2.2 * mote_z) * mote_scale
    mote_alpha = (26 + 64 * mote_z).astype(int)

    max_shift = max_shift_frac * width
    far_travel = 0.10
    count = width * height
    blur_radius = max(2.0, width / 300.0)
    frames: list[Image.Image] = []
    for phase in _pingpong_phases(half_cycles):
        # Quantize the ease so mirrored ping-pong phases are bit-identical.
        ease = round(float(phase * phase * (3 - 2 * phase)), 6)
        arc = 4.0 * ease * (1.0 - ease)  # peaks mid-move: the path curves
        zoom = base_zoom + zoom_range * ease
        roll = roll_degrees * ease
        theta = np.deg2rad(roll)
        cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
        crane = 0.38 * ease + 0.22 * arc

        vx = (src_x - cx) * zoom
        vy = (src_y - cy) * zoom
        px = cx + cos_t * vx - sin_t * vy - max_shift * src_travel * ease
        py = cy + sin_t * vx + cos_t * vy + max_shift * src_travel * crane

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

        far_dx = -max_shift * far_travel * ease
        far_dy = max_shift * far_travel * crane
        plate = _warp_rgba(
            background_rgba, dx=far_dx, dy=far_dy, zoom=zoom,
            roll_degrees=roll, center=(cx, cy),
        )
        out = np.asarray(plate.convert("RGB")).astype(np.float32).reshape(-1, 3)
        out[valid] = canvas[valid]
        frame = Image.fromarray(np.clip(out.reshape(height, width, 3), 0, 255).astype(np.uint8))

        # Dust motes ride the same camera move at their own depths.
        mvx = (mote_x - cx) * zoom
        mvy = (mote_y - cy) * zoom
        mx = cx + cos_t * mvx - sin_t * mvy - max_shift * mote_travel * ease + mote_drift_x * ease
        my = cy + sin_t * mvx + cos_t * mvy + max_shift * mote_travel * crane + mote_drift_y * ease
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for i in range(mote_count):
            r = float(mote_radius[i])
            draw.ellipse(
                [mx[i] - r, my[i] - r, mx[i] + r, my[i] + r],
                fill=(255, 242, 214, int(mote_alpha[i])),
            )
        frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")

        # Focus pull: sharp near the focus plane, soft away from it. The
        # focus plane sweeps far→near as the shot pushes in (and back out).
        focus = 0.30 + 0.45 * ease
        near_out = (
            np.asarray(
                _warp_rgba(depth_rgba, dx=far_dx, dy=far_dy, zoom=zoom,
                           roll_degrees=roll, center=(cx, cy)).convert("RGB")
            )[..., 0].astype(np.float32)
            / 255.0
        )
        blur_weight = (np.clip(np.abs(near_out - focus) / 0.38, 0.0, 1.0) ** 1.5 * 0.85).astype(
            np.float32
        )
        sharp = np.asarray(frame).astype(np.float32)
        soft = np.asarray(frame.filter(ImageFilter.GaussianBlur(blur_radius))).astype(np.float32)
        arr = (sharp * (1.0 - blur_weight[..., None]) + soft * blur_weight[..., None]) * vignette[
            ..., None
        ]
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
