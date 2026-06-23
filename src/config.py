"""Application configuration and style presets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = PROJECT_ROOT / "models"

STYLE_PRESETS: dict[str, dict[str, str]] = {
    "classical_europe": {
        "label": "古典歐洲",
        "description": "18 世紀歐洲新古典主義街景，石砌建築、馬車、柔和日光",
    },
    "impressionist": {
        "label": "印象派油畫",
        "description": "莫內風格印象派筆觸，光影斑駁、顏料質感",
    },
    "edwardian": {
        "label": "愛德華時代",
        "description": "1900 年代英國／歐洲，煤煙氛圍、煤氣燈、復古色調",
    },
    "japanese_ukiyo": {
        "label": "浮世繪",
        "description": "葛飾北齋風格木版畫，平面構圖、粗線條、靛藍與朱紅",
    },
    "medieval": {
        "label": "中世紀手稿",
        "description": "手抄本插畫風格，金箔裝飾、平面透視、宗教畫氛圍",
    },
    "cyberpunk_retro": {
        "label": "復古未來",
        "description": "1980 年代科幻插畫，霓虹、合成波色調（對照組）",
    },
    "custom": {
        "label": "自訂風格",
        "description": "使用者自由輸入中文或英文描述",
    },
}

DEFAULT_NEGATIVE_PROMPT = "photograph, blurry, low quality, watermark, text, ugly, deformed"


@dataclass(frozen=True)
class AppConfig:
    models_root: Path
    qwen_model_path: Path
    sdxl_model_path: Path
    assets_dir: Path
    style_reference_path: Path | None

    llm_provider: str
    llama_cpp_base_url: str
    llama_cpp_model: str
    openrouter_api_key: str | None
    openrouter_model: str
    llm_max_new_tokens: int
    llm_temperature: float
    qwen_load_in_4bit: bool
    qwen_max_pixels: int
    keep_models_loaded: bool

    diffusion_device: str
    diffusion_dtype: str
    default_strength: float
    default_steps: int
    default_guidance_scale: float
    default_seed: int | None

    gradio_server_port: int
    max_image_size: int


def _env_path(key: str, default: Path) -> Path:
    raw = os.getenv(key)
    if not raw:
        return default
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_config() -> AppConfig:
    load_dotenv(PROJECT_ROOT / ".env")

    return AppConfig(
        models_root=_env_path("MODELS_ROOT", MODELS_ROOT),
        qwen_model_path=_env_path(
            "QWEN_MODEL_PATH",
            MODELS_ROOT / "Qwen2.5-VL-7B-Instruct",
        ),
        sdxl_model_path=_env_path(
            "SDXL_MODEL_PATH",
            MODELS_ROOT / "sdxl-turbo",
        ),
        assets_dir=PROJECT_ROOT / "assets",
        style_reference_path=PROJECT_ROOT / "docs" / "style_reference.md",
        llm_provider=os.getenv("LLM_PROVIDER", "auto"),
        llama_cpp_base_url=os.getenv("LLAMA_CPP_BASE_URL", "http://127.0.0.1:8080/v1"),
        llama_cpp_model=os.getenv("LLAMA_CPP_MODEL", "qwen2.5-vl-7b"),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_model=os.getenv("OPENROUTER_MODEL", "google/gemma-2-9b-it:free"),
        llm_max_new_tokens=int(os.getenv("LLM_MAX_NEW_TOKENS", "128")),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
        qwen_load_in_4bit=os.getenv("QWEN_LOAD_IN_4BIT", "true").lower() in {"1", "true", "yes"},
        qwen_max_pixels=int(os.getenv("QWEN_MAX_PIXELS", str(768 * 28 * 28))),
        keep_models_loaded=os.getenv("KEEP_MODELS_LOADED", "true").lower() in {"1", "true", "yes"},
        diffusion_device=os.getenv("DIFFUSION_DEVICE", "cuda"),
        diffusion_dtype=os.getenv("DIFFUSION_DTYPE", "float16"),
        default_strength=float(os.getenv("DEFAULT_STRENGTH", "0.65")),
        default_steps=int(os.getenv("DEFAULT_STEPS", "6")),
        default_guidance_scale=float(os.getenv("DEFAULT_GUIDANCE_SCALE", "0.0")),
        default_seed=int(os.getenv("DEFAULT_SEED")) if os.getenv("DEFAULT_SEED") else None,
        gradio_server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        max_image_size=int(os.getenv("MAX_IMAGE_SIZE", "1024")),
    )


def get_style_presets() -> dict[str, dict[str, str]]:
    return STYLE_PRESETS.copy()


def get_style_choices() -> list[str]:
    return [f"{v['label']} ({k})" for k, v in STYLE_PRESETS.items()]


def parse_style_choice(choice: str) -> str:
    """Extract style_id from dropdown label like '古典歐洲 (classical_europe)'."""
    if "(" in choice and choice.endswith(")"):
        return choice.rsplit("(", 1)[1].rstrip(")")
    return choice
