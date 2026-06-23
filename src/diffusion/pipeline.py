"""SDXL-Turbo image-to-image pipeline (lazy-loaded)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from PIL import Image

from src.config import AppConfig

from src.diffusion.clip_prompt import CLIP_MAX_TOKENS, count_clip_tokens, fit_prompt_to_clip


@dataclass
class Img2ImgRequest:
    image: Image.Image
    prompt: str
    negative_prompt: str
    strength: float = 0.45
    num_inference_steps: int = 2
    guidance_scale: float = 0.0
    seed: int | None = None


@dataclass
class Img2ImgResult:
    image: Image.Image
    seed_used: int
    inference_time_ms: float
    steps_used: int
    denoise_steps: int
    prompt_used: str
    prompt_compressed: bool


class DiffusionNotReadyError(RuntimeError):
    """Raised when SDXL-Turbo weights are not yet available on disk."""


class ChronoDiffusionPipeline:
    """Lazy SDXL-Turbo Img2Img wrapper."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._pipe = None
        self._clip_tokenizer = None
        self._clip_tokenizer_2 = None

    def _get_clip_tokenizer(self):
        if self._clip_tokenizer is None:
            from transformers import CLIPTokenizer

            self._clip_tokenizer = CLIPTokenizer.from_pretrained(
                str(self.config.sdxl_model_path),
                subfolder="tokenizer",
            )
        return self._clip_tokenizer

    def _get_clip_tokenizer_2(self):
        if self._clip_tokenizer_2 is None:
            from transformers import CLIPTokenizer

            self._clip_tokenizer_2 = CLIPTokenizer.from_pretrained(
                str(self.config.sdxl_model_path),
                subfolder="tokenizer_2",
            )
        return self._clip_tokenizer_2

    def prepare_prompt(self, text: str) -> tuple[str, bool, int]:
        tokenizer = self._get_clip_tokenizer()
        tokenizer_2 = self._get_clip_tokenizer_2()
        fitted, compressed = fit_prompt_to_clip(tokenizer, text)
        fitted_2, compressed_2 = fit_prompt_to_clip(tokenizer_2, fitted)
        if fitted_2 != fitted:
            fitted = fitted_2
            compressed = True
        elif compressed_2:
            compressed = True
        tokens = max(count_clip_tokens(tokenizer, fitted), count_clip_tokens(tokenizer_2, fitted))
        return fitted, compressed, tokens

    @staticmethod
    def _resolve_inference_steps(num_steps: int, strength: float, min_denoise: int = 3) -> int:
        """Ensure int(steps * strength) >= min_denoise for visible img2img changes."""
        strength = max(float(strength), 0.01)
        min_steps = math.ceil(min_denoise / strength)
        return max(int(num_steps), min_steps)

    @staticmethod
    def _actual_denoise_steps(num_steps: int, strength: float) -> int:
        strength = max(float(strength), 0.01)
        return max(1, min(int(num_steps * strength), num_steps))

    def is_model_ready(self) -> bool:
        path = self.config.sdxl_model_path
        return path.is_dir() and (path / "model_index.json").is_file()

    def is_loaded(self) -> bool:
        return self._pipe is not None

    def load(self) -> None:
        if self._pipe is not None:
            return
        if not self.is_model_ready():
            raise DiffusionNotReadyError(
                f"SDXL-Turbo 尚未就緒，請等待下載完成：{self.config.sdxl_model_path}"
            )

        from diffusers import AutoPipelineForImage2Image

        dtype = torch.float16 if self.config.diffusion_dtype == "float16" else torch.bfloat16
        self._pipe = AutoPipelineForImage2Image.from_pretrained(
            str(self.config.sdxl_model_path),
            torch_dtype=dtype,
            variant="fp16",
        )
        if self.config.diffusion_device == "cuda" and torch.cuda.is_available():
            self._pipe.to("cuda")
            self._pipe.vae.to(torch.float32)
            self._pipe.vae.enable_slicing()
        else:
            try:
                self._pipe.enable_model_cpu_offload()
            except Exception:
                pass  # no GPU/accelerate — keep pipeline on CPU

    def park_to_cpu(self) -> None:
        if self._pipe is None:
            return
        self._pipe.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def wake_to_gpu(self) -> None:
        self.load()
        if self._pipe is not None and self.config.diffusion_device == "cuda" and torch.cuda.is_available():
            self._pipe.to("cuda")
            self._pipe.vae.to(torch.float32)

    def _resize_image(self, image: Image.Image) -> Image.Image:
        max_size = self.config.max_image_size
        image = image.convert("RGB")
        w, h = image.size
        if max(w, h) <= max_size:
            return image
        scale = max_size / max(w, h)
        return image.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    def transform(self, req: Img2ImgRequest) -> Img2ImgResult:
        self.load()
        assert self._pipe is not None

        image = self._resize_image(req.image)
        prompt, compressed, _ = self.prepare_prompt(req.prompt)
        negative_prompt, _, _ = self.prepare_prompt(req.negative_prompt) if req.negative_prompt else ("", False, 0)
        steps = self._resolve_inference_steps(req.num_inference_steps, req.strength)
        denoise_steps = self._actual_denoise_steps(steps, req.strength)
        seed = req.seed if req.seed is not None and req.seed >= 0 else int(torch.randint(0, 2**32 - 1, (1,)).item())
        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=device).manual_seed(seed)

        start = time.perf_counter()
        with torch.inference_mode():
            result = self._pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=image,
                strength=req.strength,
                num_inference_steps=steps,
                guidance_scale=req.guidance_scale,
                generator=generator,
            )
        elapsed = (time.perf_counter() - start) * 1000
        out_image = result.images[0]
        return Img2ImgResult(
            image=out_image,
            seed_used=seed,
            inference_time_ms=elapsed,
            steps_used=steps,
            denoise_steps=denoise_steps,
            prompt_used=prompt,
            prompt_compressed=compressed,
        )

    def unload(self) -> None:
        import gc

        self._pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
