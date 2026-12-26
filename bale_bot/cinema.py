"""``/cinema``: build a short video out of generated frames.

Design (replaces the old depth-parallax warp, which always looked like a
moving still because the subject itself never moved):

1. **Start frame** — text-to-image from the start prompt.
2. **End frame** — image-to-image from the start frame toward the end
   prompt at ``END_STRENGTH``: same subject/scene, final state.
3. **Intermediate frames** — image-to-image from the *start* frame at
   linearly rising strength (same seed throughout), so the scene morphs
   steadily from the start state toward the end state. Anchoring every
   frame to the start image avoids the drift/flicker of chained
   frame-to-frame generation, and the last intermediate flows straight
   into the end frame by construction.
4. Frames are encoded back-to-back to MP4 (H.264 via imageio-ffmpeg's
   bundled binary) — the motion is real generated change, not a warp.

``/cinema <start prompt> | <end prompt>`` lets the user define both ends;
without the separator the end prompt is derived automatically (closer,
more dramatic framing of the same scene). Frames are generated at
``CINEMA_SIZE`` with a few extra LCM steps to keep morphs clean on CPU;
a clip takes a few minutes on the Actions runner.

This module is imported lazily by the poller so the cheap ``check`` phase
(and text-only runs) never pay for PIL/imageio imports.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

CINEMA_FPS = 16
CINEMA_TOTAL_FRAMES = 24
CINEMA_SIZE = 512
IMG2IMG_STEPS = 8
START_STRENGTH = 0.18
END_STRENGTH = 0.60


def auto_end_prompt(prompt: str) -> str:
    """Default end state when the user gave only one prompt."""
    return f"{prompt}, closer cinematic framing, dramatic perspective, same subject and setting"


def generate_frame_sequence(
    generator,
    start_prompt: str,
    end_prompt: str,
    seed: int,
    *,
    total_frames: int = CINEMA_TOTAL_FRAMES,
    size: int = CINEMA_SIZE,
    img2img_steps: int = IMG2IMG_STEPS,
    start_strength: float = START_STRENGTH,
    end_strength: float = END_STRENGTH,
) -> list[Image.Image]:
    """Generate ``total_frames`` frames morphing start→end (see module doc)."""
    if total_frames < 2:
        raise ValueError("total_frames must be at least 2")
    if not end_prompt:
        end_prompt = auto_end_prompt(start_prompt)
    start = generator.generate(start_prompt, seed, size=size)
    end = generator.generate_img2img(
        start, end_prompt, seed, strength=end_strength, size=size, num_steps=img2img_steps
    )
    frames = [start]
    for index in range(1, total_frames - 1):
        t = index / (total_frames - 1)
        strength = start_strength + (end_strength - start_strength) * t
        frames.append(
            generator.generate_img2img(
                start, end_prompt, seed, strength=strength, size=size, num_steps=img2img_steps
            )
        )
    frames.append(end)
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
    generator,
    start_prompt: str,
    end_prompt: str,
    seed: int,
    *,
    fps: int = CINEMA_FPS,
    **sequence_kwargs,
) -> bytes:
    """Full cinema pipeline: start/end frames + morph intermediates -> MP4."""
    frames = generate_frame_sequence(generator, start_prompt, end_prompt, seed, **sequence_kwargs)
    return encode_mp4(frames, fps=fps)
