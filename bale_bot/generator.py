"""CPU-only text-to-image generation (Stable Diffusion 1.5 + LCM-LoRA).

Model choice for a free GitHub Actions runner (4 vCPU / 16 GB RAM / no GPU,
``ubuntu-latest`` on a *public* repo):

- ``runwayml/stable-diffusion-v1-5`` + the LCM-LoRA adapter
  (``latent-consistency/lcm-lora-sdv1-5``) with ``LCMScheduler``.
- 512x512, 8 steps, guidance_scale=1.0. At guidance 1.0 diffusers skips
  classifier-free guidance, so each step is a single forward pass (half the
  compute) -- but negative prompts then have no effect and are ignored.
- Compute in fp32 on CPU (fp16 ops fall back to slow paths there), but
  *download* the fp16 variant (~2.1 GB instead of ~4.3 GB): diffusers casts
  weights to ``torch_dtype`` on load, so we get fp32 compute with half the
  download/cache-restore time and half the disk. Checkpoints without an
  fp16 variant fall back to the default (fp32) files automatically.

torch/diffusers are imported lazily inside :meth:`CpuImageGenerator._load`
so that the cheap "check for new messages" phase of the workflow (and the
unit tests) never needs the heavy dependencies installed.

Trade-off vs. bigger models (SDXL ~7B total, FLUX.1-schnell 12B, Sana 1.6B
with a 2B Gemma text encoder): those either exceed the runner's RAM/disk in
fp32/bf16, need GGUF/quantized community builds, or take several minutes per
image on 4 CPU cores. SD1.5+LCM is the quality/speed/reliability sweet spot
for a CPU-only, zero-cost runner. To use a different SD1.5-family checkpoint
(e.g. a nicer fine-tune), just set ``MODEL_ID`` -- the LCM-LoRA still applies.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _load_base_pipeline(pipeline_cls, model_id: str, torch_dtype):
    """Load with the fp16 variant if the checkpoint ships one (half the
    download/cache/disk), otherwise fall back to the default variant.
    Either way weights are cast to ``torch_dtype`` (fp32) on load."""
    common = dict(
        torch_dtype=torch_dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    try:
        return pipeline_cls.from_pretrained(model_id, variant="fp16", **common)
    except Exception:
        return pipeline_cls.from_pretrained(model_id, **common)


@dataclass
class GeneratorConfig:
    model_id: str = "runwayml/stable-diffusion-v1-5"
    lora_id: str = "latent-consistency/lcm-lora-sdv1-5"
    image_size: int = 512
    num_steps: int = 8
    guidance_scale: float = 1.0
    # 0 = auto (min(cpu_count, 4) -- runners have 4 vCPU)
    torch_threads: int = 0


class CpuImageGenerator:
    """Loads the pipeline once (lazily) and reuses it for every prompt."""

    def __init__(self, config: GeneratorConfig) -> None:
        self._config = config
        self._pipe = None
        self._torch = None

    def _cast_lora_params(self, pipe, dtype) -> None:
        """LCM-LoRA weights may be stored in fp16; cast any non-fp32
        parameters of the UNet/text encoder before fusing so the CPU fp32
        pipeline doesn't hit dtype-mismatch errors."""
        for module in (pipe.unet, pipe.text_encoder):
            for param in module.parameters():
                if param.dtype != dtype:
                    param.data = param.data.to(dtype)

    def _load(self):
        if self._pipe is not None:
            return self._pipe
        import torch
        from diffusers import AutoPipelineForText2Image, LCMScheduler

        threads = self._config.torch_threads or min(4, os.cpu_count() or 1)
        torch.set_num_threads(threads)

        pipe = _load_base_pipeline(
            AutoPipelineForText2Image, self._config.model_id, torch.float32
        )
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        if self._config.lora_id:
            pipe.load_lora_weights(self._config.lora_id)
            self._cast_lora_params(pipe, torch.float32)
            pipe.fuse_lora(lora_scale=1.0)
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe
        self._torch = torch
        return pipe

    def generate(self, prompt: str, seed: int, negative_prompt: str = ""):
        """Generate one image and return it as a PIL Image."""
        pipe = self._load()
        generator = self._torch.Generator(device="cpu").manual_seed(seed)
        kwargs = dict(
            prompt=prompt,
            height=self._config.image_size,
            width=self._config.image_size,
            num_inference_steps=self._config.num_steps,
            guidance_scale=self._config.guidance_scale,
            generator=generator,
        )
        # Negative prompts only take effect when CFG is on (guidance > 1),
        # which doubles the per-step cost -- off by default for CPU speed.
        if negative_prompt and self._config.guidance_scale > 1.0:
            kwargs["negative_prompt"] = negative_prompt
        return pipe(**kwargs).images[0]
