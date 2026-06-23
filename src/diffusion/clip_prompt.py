"""Fit long prompts into SDXL CLIP token budget without mid-sentence truncation."""

from __future__ import annotations

CLIP_MAX_TOKENS = 77


def _token_count(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])


def fit_prompt_to_clip(tokenizer, text: str, max_tokens: int = CLIP_MAX_TOKENS) -> tuple[str, bool]:
    """
    Pack comma-separated phrases greedily into the CLIP limit.
    Drops trailing low-priority segments instead of cutting mid-phrase.
    Returns (fitted_prompt, was_compressed).
    """
    text = " ".join(text.split()).strip()
    if not text:
        return text, False

    budget = max_tokens - 2  # room for special tokens
    if _token_count(tokenizer, text) <= budget:
        return text, False

    segments = [s.strip() for s in text.split(",") if s.strip()]
    if len(segments) <= 1:
        ids = tokenizer(text, max_length=max_tokens, padding=False, truncation=True)["input_ids"]
        fitted = tokenizer.decode(ids, skip_special_tokens=True).strip()
        return fitted, fitted != text

    kept: list[str] = []
    for segment in segments:
        candidate = ", ".join(kept + [segment]) if kept else segment
        if _token_count(tokenizer, candidate) <= budget:
            kept.append(segment)
        elif not kept:
            ids = tokenizer(segment, max_length=max_tokens, padding=False, truncation=True)["input_ids"]
            return tokenizer.decode(ids, skip_special_tokens=True).strip(), True

    if not kept:
        ids = tokenizer(text, max_length=max_tokens, padding=False, truncation=True)["input_ids"]
        return tokenizer.decode(ids, skip_special_tokens=True).strip(), True

    fitted = ", ".join(kept)
    return fitted, fitted != text


def count_clip_tokens(tokenizer, text: str) -> int:
    return _token_count(tokenizer, text)
