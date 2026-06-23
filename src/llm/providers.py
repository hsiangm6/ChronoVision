"""LLM provider abstractions and factory."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from openai import OpenAI
from PIL import Image

from src.config import AppConfig

ProviderName = Literal["local_hf", "llama_cpp", "openrouter"]


class LLMProviderError(RuntimeError):
    """Raised when no LLM backend is available."""


class LLMResponse:
    def __init__(self, text: str, provider: ProviderName, model_id: str, latency_ms: float):
        self.text = text
        self.provider = provider
        self.model_id = model_id
        self.latency_ms = latency_ms


class BaseLLMProvider(ABC):
    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def complete(
        self,
        system: str,
        user: str,
        image: Image.Image | None = None,
    ) -> LLMResponse: ...


def detect_local_backend(model_path: Path) -> ProviderName | None:
    if not model_path.is_dir():
        return None
    if (model_path / "config.json").is_file():
        return "local_hf"
    if any(model_path.glob("*.gguf")):
        return "llama_cpp"
    return None


class LocalHFProvider(BaseLLMProvider):
    """Load Qwen2.5-VL from local HuggingFace weights (supports image input)."""

    def __init__(self, model_path: Path, config: AppConfig):
        self.model_path = model_path
        self.config = config
        self._model = None
        self._processor = None
        self._load_mode = "unloaded"

    def is_available(self) -> bool:
        return self.model_path.is_dir() and (self.model_path / "config.json").is_file()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        min_pixels = 256 * 28 * 28
        max_pixels = self.config.qwen_max_pixels
        self._processor = AutoProcessor.from_pretrained(
            str(self.model_path),
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

        if self.config.qwen_load_in_4bit and torch.cuda.is_available():
            try:
                quant_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                )
                self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    str(self.model_path),
                    device_map="cuda:0",
                    quantization_config=quant_config,
                )
                self._load_mode = "gpu-4bit"
                return
            except Exception as exc:
                print(f"[Qwen] 4-bit GPU 載入失敗：{exc}，改試 fp16", flush=True)

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if torch.cuda.is_available():
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(self.model_path),
                torch_dtype=dtype,
                device_map="cuda:0",
                low_cpu_mem_usage=True,
            )
            self._load_mode = "gpu-fp16"
        else:
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(self.model_path),
                torch_dtype=dtype,
                device_map="cpu",
            )
            self._load_mode = "cpu"

    def _input_device(self):
        return next(self._model.parameters()).device

    def complete(
        self,
        system: str,
        user: str,
        image: Image.Image | None = None,
    ) -> LLMResponse:
        import torch
        from qwen_vl_utils import process_vision_info

        self._ensure_loaded()
        assert self._model is not None and self._processor is not None

        start = time.perf_counter()
        content: list[dict] = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": user})

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._input_device())

        with torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.config.llm_max_new_tokens,
                temperature=self.config.llm_temperature,
                do_sample=self.config.llm_temperature > 0,
            )

        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        latency = (time.perf_counter() - start) * 1000
        return LLMResponse(
            text=output.strip(),
            provider="local_hf",
            model_id=self.model_path.name,
            latency_ms=latency,
        )

    def is_loaded(self) -> bool:
        return self._model is not None

    def park_to_cpu(self) -> None:
        import torch

        if self._model is None:
            return
        try:
            self._model.to("cpu")
            self._load_mode = "cpu-parked"
        except Exception as exc:
            print(f"[Qwen] park_to_cpu 失敗：{exc}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def wake_to_gpu(self) -> None:
        import torch

        self._ensure_loaded()
        if self._model is None or not torch.cuda.is_available():
            return
        device = self._input_device()
        if device.type == "cuda":
            return
        try:
            self._model.to("cuda:0")
            self._load_mode = "gpu-4bit" if self.config.qwen_load_in_4bit else "gpu-fp16"
        except Exception as exc:
            print(f"[Qwen] wake_to_gpu 失敗，維持 CPU：{exc}", flush=True)
            self._load_mode = "cpu"

    def unload(self) -> None:
        import gc

        import torch

        self._model = None
        self._processor = None
        self._load_mode = "unloaded"
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


class OpenAICompatibleProvider(BaseLLMProvider):
    """Shared OpenAI-compatible HTTP client (llama.cpp / OpenRouter)."""

    def __init__(
        self,
        *,
        provider: ProviderName,
        base_url: str,
        model: str,
        api_key: str,
        config: AppConfig,
    ):
        self.provider_name = provider
        self.model = model
        self.config = config
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def is_available(self) -> bool:
        try:
            self._client.models.list()
            return True
        except Exception:
            return False

    def complete(
        self,
        system: str,
        user: str,
        image: Image.Image | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        user_content: str | list = user
        if image is not None and self.provider_name == "openrouter":
            import base64
            import io

            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            b64 = base64.b64encode(buffer.getvalue()).decode()
            user_content = [
                {"type": "text", "text": user},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            max_tokens=self.config.llm_max_new_tokens,
            temperature=self.config.llm_temperature,
        )
        text = response.choices[0].message.content or ""
        latency = (time.perf_counter() - start) * 1000
        return LLMResponse(
            text=text.strip(),
            provider=self.provider_name,
            model_id=self.model,
            latency_ms=latency,
        )


class LlamaCppProvider(OpenAICompatibleProvider):
    def __init__(self, config: AppConfig):
        super().__init__(
            provider="llama_cpp",
            base_url=config.llama_cpp_base_url,
            model=config.llama_cpp_model,
            api_key="not-needed",
            config=config,
        )


class OpenRouterProvider(OpenAICompatibleProvider):
    def __init__(self, config: AppConfig):
        if not config.openrouter_api_key:
            self._unconfigured = True
            self.provider_name = "openrouter"
            self.model = config.openrouter_model
            self.config = config
            self._client = None
            return
        self._unconfigured = False
        super().__init__(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            model=config.openrouter_model,
            api_key=config.openrouter_api_key,
            config=config,
        )

    def is_available(self) -> bool:
        if getattr(self, "_unconfigured", False):
            return False
        return super().is_available()


def _build_provider(name: ProviderName, config: AppConfig) -> BaseLLMProvider:
    if name == "local_hf":
        return LocalHFProvider(config.qwen_model_path, config)
    if name == "llama_cpp":
        return LlamaCppProvider(config)
    return OpenRouterProvider(config)


def create_llm_provider(config: AppConfig) -> BaseLLMProvider:
    if config.llm_provider != "auto":
        provider = _build_provider(config.llm_provider, config)  # type: ignore[arg-type]
        if provider.is_available():
            return provider
        raise LLMProviderError(f"指定的 LLM 提供者不可用：{config.llm_provider}")

    order: list[ProviderName] = []
    detected = detect_local_backend(config.qwen_model_path)
    if detected == "local_hf":
        order.append("local_hf")
    elif detected == "llama_cpp":
        order.append("llama_cpp")
    else:
        order.append("local_hf")
    order.extend(["llama_cpp", "openrouter"])

    seen: set[ProviderName] = set()
    for name in order:
        if name in seen:
            continue
        seen.add(name)
        provider = _build_provider(name, config)
        if provider.is_available():
            return provider

    raise LLMProviderError(
        "無可用的 LLM 後端。請確認 Qwen2.5-VL 路徑正確，或設定 OpenRouter API Key。"
    )


def describe_provider_status(config: AppConfig) -> str:
    import torch

    lines = [
        f"Qwen 模型路徑：{config.qwen_model_path}",
        f"格式偵測：{detect_local_backend(config.qwen_model_path) or '未知'}",
        f"Qwen 量化：{'4-bit GPU' if config.qwen_load_in_4bit else 'fp16 GPU'}",
        f"模型常駐：{'是（生成後不卸載）' if config.keep_models_loaded else '否（順序載入，省顯存）'}",
    ]
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        lines.append(f"GPU：{name}（{total:.1f} GB）")
    else:
        lines.append("GPU：不可用（將使用 CPU，速度較慢）")
    try:
        provider = create_llm_provider(config)
        mode = getattr(provider, "_load_mode", "未載入")
        lines.append(f"目前 LLM：{provider.__class__.__name__}（可用，載入模式：{mode}）")
    except LLMProviderError as exc:
        lines.append(f"目前 LLM：不可用（{exc}）")
    sdxl_ready = (config.sdxl_model_path / "model_index.json").is_file()
    lines.append(
        f"SDXL-Turbo：{'就緒' if sdxl_ready else '下載中／未就緒'} ({config.sdxl_model_path})"
    )
    return "\n".join(lines)
