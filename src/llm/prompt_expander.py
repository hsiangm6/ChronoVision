"""Prompt expansion using LLM with optional vision input."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.config import DEFAULT_NEGATIVE_PROMPT, STYLE_PRESETS, AppConfig
from src.llm.providers import BaseLLMProvider

SYSTEM_PROMPT = """You are an expert Stable Diffusion prompt engineer specializing in historical and artistic style transformation.

Given a target style and optional scene context, write a single English prompt for image-to-image generation.
The prompt must preserve the original composition and main subjects while transforming era, medium, lighting, and texture.

Rules:
- Output ONLY the English prompt, no explanations or markdown.
- Use rich comma-separated keywords (style, lighting, texture, atmosphere, medium).
- You may write up to 80 words; downstream will compress to SDXL CLIP limit while keeping key phrases.
- Do not include negative prompts in your response."""


@dataclass
class ExpandPromptRequest:
    style_id: str
    style_description: str
    custom_hint: str | None = None
    image: Image.Image | None = None


@dataclass
class ExpandPromptResult:
    prompt: str
    negative_prompt: str
    provider: str
    model_id: str
    raw_llm_response: str


def _load_style_reference(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def _extract_style_example(style_id: str, reference: str | None) -> str | None:
    if not reference:
        return None
    marker = f"## {style_id}"
    if marker not in reference:
        return None
    section = reference.split(marker, 1)[1]
    if "**範例 Prompt：**" not in section:
        return None
    block = section.split("**範例 Prompt：**", 1)[1]
    if "```" not in block:
        return None
    return block.split("```", 2)[1].strip()


def build_user_message(req: ExpandPromptRequest, style_example: str | None = None) -> str:
    parts = [
        f"Target style: {req.style_description}",
    ]
    if req.custom_hint:
        parts.append(f"Additional user hint: {req.custom_hint}")
    if style_example:
        parts.append(f"Reference prompt style (adapt, do not copy verbatim):\n{style_example}")
    parts.append("Write the Stable Diffusion image-to-image prompt now.")
    return "\n\n".join(parts)


def _clean_prompt(text: str) -> str:
    cleaned = text.strip().strip('"').strip("'")
    cleaned = re.sub(r"^```[a-z]*\n?", "", cleaned)
    cleaned = re.sub(r"\n?```$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    words = cleaned.split()
    if len(words) > 80:
        cleaned = " ".join(words[:80])
    if len(cleaned) > 500:
        cleaned = cleaned[:500].rsplit(" ", 1)[0]
    return cleaned


def get_negative_prompt(style_id: str) -> str:
    reference_path = Path(__file__).resolve().parents[2] / "docs" / "style_reference.md"
    content = _load_style_reference(reference_path)
    if content:
        marker = f"## {style_id}"
        if marker in content:
            section = content.split(marker, 1)[1].split("##", 1)[0]
            if "**Negative：**" in section:
                neg = section.split("**Negative：**", 1)[1].strip().split("\n", 1)[0]
                neg = neg.strip("`").strip()
                if neg:
                    return neg
    return DEFAULT_NEGATIVE_PROMPT


def _template_prompt(req: ExpandPromptRequest) -> str:
    return (
        f"{req.style_description}, highly detailed, atmospheric lighting, "
        "masterful composition, rich textures, cinematic depth"
    )


def expand_prompt(
    req: ExpandPromptRequest,
    provider: BaseLLMProvider,
    style_reference: str | None = None,
) -> ExpandPromptResult:
    example = _extract_style_example(req.style_id, style_reference)
    user_message = build_user_message(req, example)

    try:
        response = provider.complete(SYSTEM_PROMPT, user_message, image=req.image)
        prompt = _clean_prompt(response.text)
        if not prompt:
            raise ValueError("empty prompt")
        return ExpandPromptResult(
            prompt=prompt,
            negative_prompt=get_negative_prompt(req.style_id),
            provider=response.provider,
            model_id=response.model_id,
            raw_llm_response=response.text,
        )
    except Exception:
        fallback = _template_prompt(req)
        return ExpandPromptResult(
            prompt=fallback,
            negative_prompt=get_negative_prompt(req.style_id),
            provider="template",
            model_id="fallback",
            raw_llm_response=fallback,
        )


def make_expand_request(
    style_id: str,
    custom_hint: str | None,
    image: Image.Image | None,
    config: AppConfig | None = None,
) -> ExpandPromptRequest:
    presets = STYLE_PRESETS
    if style_id == "custom" and custom_hint:
        description = custom_hint
    else:
        preset = presets.get(style_id, presets["classical_europe"])
        description = preset["description"]
        if custom_hint:
            description = f"{description}。{custom_hint}"

    return ExpandPromptRequest(
        style_id=style_id,
        style_description=description,
        custom_hint=custom_hint,
        image=image,
    )
