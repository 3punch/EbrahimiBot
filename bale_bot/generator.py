"""CPU-only text-to-image generation with LCM-LoRA accelerated pipelines.

Two presets (``MODEL_PRESET`` env var / repo Variable):

- ``sd15``: ``runwayml/stable-diffusion-v1-5`` + LCM-LoRA, 512x512, 8 steps.
  The original, lightest option (~0.98B params).
- ``ssd1b`` (stronger, workflow default): ``segmind/SSD-1B`` + LCM-LoRA,
  768x768 by default, 6 steps. SSD-1B is a distilled SDXL (~1.3B params,
  ~50% smaller / ~60% faster than SDXL) with SDXL's dual text encoders and
  much better prompt adherence at higher resolution. Full SDXL would need
  ~14 GB just for fp32 weights (and its base repo is gated), so SSD-1B is
  the strongest model that comfortably fits a free runner's 16 GB RAM /
  14 GB disk. Set ``MODEL_PRESET=sd15`` to roll back instantly.

Common notes:
- At guidance_scale=1.0 diffusers skips classifier-free guidance, so each
  step is a single forward pass -- but negative prompts then have no effect.
- Compute in fp32 on CPU (fp16 ops fall back to slow paths there), but
  *download* the fp16 variant: diffusers casts weights to ``torch_dtype``
  on load, giving fp32 compute with half the download/cache/disk.
  Checkpoints without an fp16 variant fall back to the default files.
- The image-to-image pipeline used by ``/cinema`` shares the text2img
  pipeline's components (VAE/UNet/encoders, LoRA already fused), so the
  second pipeline object costs no extra weight memory. If it cannot be
  derived from the loaded pipeline it falls back to a separate load.

torch/diffusers are imported lazily inside :meth:`CpuImageGenerator._load`
so that the cheap "check for new messages" phase of the workflow (and the
unit tests) never needs the heavy dependencies installed.
"""

from __future__ import annotations

import inspect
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
    # Slice attention to cap peak activation RAM (needed for the bigger
    # SDXL-family UNet at 768px+ on a 16 GB runner; slight speed cost).
    enable_attention_slicing: bool = False


# Model presets selectable via MODEL_PRESET. Individual fields can still be
# overridden with MODEL_ID / LORA_ID / IMAGE_SIZE / IMAGE_STEPS / IMAGE_GUIDANCE.
PRESETS: dict[str, dict] = {
    "sd15": dict(
        model_id="runwayml/stable-diffusion-v1-5",
        lora_id="latent-consistency/lcm-lora-sdv1-5",
        image_size=512,
        num_steps=8,
        guidance_scale=1.0,
        enable_attention_slicing=False,
    ),
    "ssd1b": dict(
        model_id="segmind/SSD-1B",
        lora_id="latent-consistency/lcm-lora-ssd-1b",
        image_size=768,
        num_steps=6,
        guidance_scale=1.0,
        enable_attention_slicing=True,
    ),
}


def preset_config(name: str) -> GeneratorConfig:
    try:
        return GeneratorConfig(**PRESETS[name])
    except KeyError:
        raise ValueError(
            f"unknown MODEL_PRESET {name!r}; available: {', '.join(sorted(PRESETS))}"
        ) from None


class CpuImageGenerator:
    """Loads the pipeline once (lazily) and reuses it for every prompt."""

    def __init__(self, config: GeneratorConfig) -> None:
        self._config = config
        self._pipe = None
        self._img2img_pipe = None
        self._torch = None

    def _cast_lora_params(self, pipe, dtype) -> None:
        """LCM-LoRA weights may be stored in fp16; cast any non-fp32
        parameters of the UNet/text encoders before fusing so the CPU fp32
        pipeline doesn't hit dtype-mismatch errors. SDXL-family pipelines
        have a second text encoder (``text_encoder_2``) that also receives
        LoRA weights, so include it when present."""
        for module in (
            pipe.unet,
            pipe.text_encoder,
            getattr(pipe, "text_encoder_2", None),
        ):
            if module is None:
                continue
            for param in module.parameters():
                if param.dtype != dtype:
                    param.data = param.data.to(dtype)

    def _prepare(self, pipeline_cls):
        """Load a pipeline of ``pipeline_cls`` with LCM scheduler + LoRA."""
        import torch
        from diffusers import LCMScheduler

        threads = self._config.torch_threads or min(4, os.cpu_count() or 1)
        torch.set_num_threads(threads)

        pipe = _load_base_pipeline(pipeline_cls, self._config.model_id, torch.float32)
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        if self._config.lora_id:
            pipe.load_lora_weights(self._config.lora_id)
            self._cast_lora_params(pipe, torch.float32)
            pipe.fuse_lora(lora_scale=1.0)
        if self._config.enable_attention_slicing:
            pipe.enable_attention_slicing()
        pipe.set_progress_bar_config(disable=True)
        self._torch = torch
        return pipe

    def _load(self):
        if self._pipe is not None:
            return self._pipe
        from diffusers import AutoPipelineForText2Image

        self._pipe = self._prepare(AutoPipelineForText2Image)
        return self._pipe

    def _build_img2img_pipe(self, pipe):
        """Derive the matching img2img pipeline sharing ``pipe``'s weights.

        The SDXL family (text_encoder_2 present) maps to the XL img2img
        pipeline, plain SD1.5-family to the SD img2img pipeline. Only
        constructor parameters the loaded pipeline actually carries are
        forwarded; the scheduler gets a fresh LCM instance.
        """
        from diffusers import (
            LCMScheduler,
            StableDiffusionImg2ImgPipeline,
            StableDiffusionXLImg2ImgPipeline,
        )

        if hasattr(pipe, "text_encoder_2"):
            pipeline_cls = StableDiffusionXLImg2ImgPipeline
        else:
            pipeline_cls = StableDiffusionImg2ImgPipeline
        params = inspect.signature(pipeline_cls.__init__).parameters
        kwargs = {name: getattr(pipe, name) for name in params if hasattr(pipe, name)}
        kwargs["scheduler"] = LCMScheduler.from_config(pipe.scheduler.config)
        return pipeline_cls(**kwargs)

    def _load_img2img(self):
        if self._img2img_pipe is not None:
            return self._img2img_pipe
        pipe = self._load()
        try:
            self._img2img_pipe = self._build_img2img_pipe(pipe)
        except Exception as exc:  # noqa: BLE001 - fall back to a separate load
            print(f"[generator] shared img2img derivation failed ({exc}); loading separately", flush=True)
            from diffusers import AutoPipelineForImage2Image

            self._img2img_pipe = self._prepare(AutoPipelineForImage2Image)
        return self._img2img_pipe

    def generate(self, prompt: str, seed: int, negative_prompt: str = "", size: int | None = None):
        """Generate one image and return it as a PIL Image."""
        pipe = self._load()
        dim = size or self._config.image_size
        generator = self._torch.Generator(device="cpu").manual_seed(seed)
        kwargs = dict(
            prompt=prompt,
            height=dim,
            width=dim,
            num_inference_steps=self._config.num_steps,
            guidance_scale=self._config.guidance_scale,
            generator=generator,
        )
        # Negative prompts only take effect when CFG is on (guidance > 1),
        # which doubles the per-step cost -- off by default for CPU speed.
        if negative_prompt and self._config.guidance_scale > 1.0:
            kwargs["negative_prompt"] = negative_prompt
        return pipe(**kwargs).images[0]

    def generate_img2img(
        self,
        image,
        prompt: str,
        seed: int,
        strength: float = 0.35,
        negative_prompt: str = "",
        size: int | None = None,
        num_steps: int | None = None,
    ):
        """Transform ``image`` toward ``prompt``; strength 0..1 trades
        fidelity to the input image against following the prompt."""
        pipe = self._load_img2img()
        dim = size or self._config.image_size
        generator = self._torch.Generator(device="cpu").manual_seed(seed)
        kwargs = dict(
            prompt=prompt,
            image=image,
            height=dim,
            width=dim,
            strength=min(1.0, max(0.0, float(strength))),
            num_inference_steps=num_steps or self._config.num_steps,
            guidance_scale=self._config.guidance_scale,
            generator=generator,
        )
        if negative_prompt and self._config.guidance_scale > 1.0:
            kwargs["negative_prompt"] = negative_prompt
        return pipe(**kwargs).images[0]
