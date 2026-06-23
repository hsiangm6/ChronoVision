"""ChronoVision Gradio application entry point."""

from __future__ import annotations

import argparse
import uuid

import gradio as gr
import gradio.brotli_middleware as gradio_brotli_middleware
import gradio.routes as gradio_routes
from PIL import Image


class _NoBrotliMiddleware:
    def __init__(self, app, **kwargs):
        self.app = app

    async def __call__(self, scope, receive, send):
        await self.app(scope, receive, send)


gradio_brotli_middleware.BrotliMiddleware = _NoBrotliMiddleware
gradio_routes.BrotliMiddleware = _NoBrotliMiddleware

from src.config import (
    get_style_choices,
    load_config,
    parse_style_choice,
)
from src.diffusion.pipeline import ChronoDiffusionPipeline, DiffusionNotReadyError, Img2ImgRequest
from src.diffusion.clip_prompt import CLIP_MAX_TOKENS
from src.llm.prompt_expander import ExpandPromptResult, expand_prompt, get_negative_prompt, make_expand_request
from src.llm.providers import create_llm_provider, describe_provider_status

CONFIG = load_config()
ASSETS = CONFIG.assets_dir
OUTPUT_DIR = ASSETS / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_llm_provider = None
_diffusion: ChronoDiffusionPipeline | None = None


def get_llm():
    global _llm_provider
    if _llm_provider is None:
        _llm_provider = create_llm_provider(CONFIG)
    return _llm_provider


def get_diffusion() -> ChronoDiffusionPipeline:
    global _diffusion
    if _diffusion is None:
        _diffusion = ChronoDiffusionPipeline(CONFIG)
    return _diffusion


def _release_llm_vram() -> None:
    """Free LLM VRAM only when sequential mode is enabled (low VRAM GPUs)."""
    global _llm_provider
    if not CONFIG.keep_models_loaded and _llm_provider is not None and hasattr(_llm_provider, "unload"):
        _llm_provider.unload()
        _llm_provider = None


def _prepare_for_llm() -> None:
    diffusion = get_diffusion()
    if diffusion.is_loaded() and hasattr(diffusion, "park_to_cpu"):
        diffusion.park_to_cpu()
    llm = get_llm()
    if hasattr(llm, "wake_to_gpu"):
        llm.wake_to_gpu()


def _prepare_for_diffusion() -> None:
    llm = get_llm()
    if hasattr(llm, "park_to_cpu"):
        llm.park_to_cpu()
    diffusion = get_diffusion()
    if hasattr(diffusion, "wake_to_gpu"):
        diffusion.wake_to_gpu()


def _warn_if_cpu_torch() -> None:
    import torch

    if CONFIG.diffusion_device == "cuda" and not torch.cuda.is_available():
        print(
            "\n⚠ 警告：PyTorch 未偵測到 CUDA（目前為 CPU 版 torch）。"
            "\n  請執行：uv sync  （pyproject.toml 已設定 cu128 來源）"
            "\n  驗證：uv run python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\""
            "\n",
            flush=True,
        )


def preload_models(status: str = "startup") -> None:
    """Load Qwen + SDXL once; log progress to terminal."""
    print(f"\n=== 模型預載入（{status}）===", flush=True)
    try:
        llm = get_llm()
        if hasattr(llm, "_ensure_loaded"):
            llm._ensure_loaded()
            if hasattr(llm, "park_to_cpu"):
                llm.park_to_cpu()
            mode = getattr(llm, "_load_mode", "ready")
            print(f"✓ Qwen2.5-VL [{mode}]（權重已載入 RAM）", flush=True)
        else:
            print(f"✓ LLM [{llm.__class__.__name__}]", flush=True)
    except Exception as exc:
        print(f"✗ Qwen：{exc}", flush=True)

    diffusion = get_diffusion()
    if diffusion.is_model_ready():
        try:
            diffusion.wake_to_gpu() if hasattr(diffusion, "wake_to_gpu") else diffusion.load()
            print("✓ SDXL-Turbo [gpu]" if CONFIG.diffusion_device == "cuda" else "✓ SDXL-Turbo", flush=True)
        except Exception as exc:
            print(f"✗ SDXL：{exc}", flush=True)
    else:
        print("○ SDXL-Turbo 尚未下載完成", flush=True)

    if CONFIG.keep_models_loaded:
        print("模型權重常駐記憶體；LLM/SDXL 交替使用 GPU，無需每次從磁碟重載。", flush=True)
    else:
        print("順序模式：每次生成後會卸載 LLM 以節省顯存。", flush=True)
    print("=" * 28, flush=True)


def _log_terminal(message: str) -> None:
    print(message, flush=True)


def _to_pil(image) -> Image.Image:
    if image is None:
        raise ValueError("no image")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, str):
        return Image.open(image).convert("RGB")
    raise TypeError(f"不支援的圖片類型：{type(image).__name__}")


def _save_image(img: Image.Image, prefix: str) -> str:
    path = OUTPUT_DIR / f"{prefix}_{uuid.uuid4().hex[:8]}.png"
    img.save(path, format="PNG")
    return str(path)


def _load_style_reference() -> str | None:
    path = CONFIG.style_reference_path
    if path and path.is_file():
        return path.read_text(encoding="utf-8")
    return None


def transform_image(
    input_image: Image.Image | None,
    style_choice: str,
    custom_style: str,
    strength: float,
    steps: int,
    seed: int,
    show_prompt: bool,
):
    global _llm_provider

    if input_image is None:
        return None, None, "", "請先上傳一張圖片。"

    style_id = parse_style_choice(style_choice)
    hint = (custom_style or "").strip() or None
    style_ref = _load_style_reference()
    image_rgb = _to_pil(input_image)

    llm_info = "LLM：未初始化"
    try:
        _prepare_for_llm()
        llm = get_llm()
        req = make_expand_request(style_id, hint, image_rgb)
        expanded = expand_prompt(req, llm, style_ref)
        llm_info = f"LLM：{expanded.provider} / {expanded.model_id}"
        if _llm_provider is not None and hasattr(_llm_provider, "_load_mode"):
            llm_info += f" [{_llm_provider._load_mode}]"
    except Exception as exc:
        req = make_expand_request(style_id, hint, image_rgb)
        from src.llm.prompt_expander import _template_prompt

        expanded = ExpandPromptResult(
            prompt=_template_prompt(req),
            negative_prompt=get_negative_prompt(style_id),
            provider="template",
            model_id="fallback",
            raw_llm_response=str(exc),
        )
        llm_info = f"LLM 警告：{exc}（已使用模板 Prompt）"

    _log_terminal(llm_info)
    _release_llm_vram()

    _prepare_for_diffusion()
    diffusion = get_diffusion()

    if not diffusion.is_model_ready():
        status = (
            f"{llm_info}\n"
            "Prompt 已生成。\n"
            "SDXL-Turbo 下載中，影像轉換暫不可用。\n"
            f"路徑：{CONFIG.sdxl_model_path}"
        )
        _log_terminal(status)
        return _save_image(image_rgb, "orig"), None, expanded.prompt if show_prompt else "", "SDXL 下載中，請稍後再試。"

    try:
        result = diffusion.transform(
            Img2ImgRequest(
                image=image_rgb,
                prompt=expanded.prompt,
                negative_prompt=expanded.negative_prompt,
                strength=strength,
                num_inference_steps=int(steps),
                guidance_scale=CONFIG.default_guidance_scale,
                seed=None if seed is None or seed < 0 else int(seed),
            )
        )
        status = (
            f"擴散推論完成：設定步數={result.steps_used}，實際 denoise={result.denoise_steps}，"
            f"強度={strength:.2f}，耗時 {result.inference_time_ms:.0f} ms，seed={result.seed_used}"
        )
        _log_terminal(f"{llm_info} | {status}")
        if show_prompt:
            if result.prompt_compressed and result.prompt_used != expanded.prompt:
                prompt_display = (
                    f"【LLM 完整 Prompt】\n{expanded.prompt}\n\n"
                    f"【SDXL 使用（語意壓縮至 ≤{CLIP_MAX_TOKENS} tokens）】\n{result.prompt_used}"
                )
            else:
                prompt_display = expanded.prompt
        else:
            prompt_display = ""
        return (
            _save_image(image_rgb, "orig"),
            _save_image(result.image, "gen"),
            prompt_display,
            status,
        )
    except DiffusionNotReadyError as exc:
        _log_terminal(str(exc))
        return _save_image(image_rgb, "orig"), None, expanded.prompt if show_prompt else "", str(exc)
    except Exception as exc:
        msg = f"影像生成失敗：{exc}"
        _log_terminal(msg)
        return _save_image(image_rgb, "orig"), None, expanded.prompt if show_prompt else "", msg


def load_example(name: str) -> Image.Image | None:
    examples_dir = ASSETS / "examples"
    mapping = {
        "範例 1（街景佔位）": "example_street.jpg",
        "範例 2（建築佔位）": "example_building.jpg",
    }
    filename = mapping.get(name)
    if not filename:
        return None
    path = examples_dir / filename
    if path.is_file():
        return _save_image(Image.open(path).convert("RGB"), "example")
    return None


def toggle_custom(style_choice: str):
    style_id = parse_style_choice(style_choice)
    return gr.update(visible=(style_id == "custom"))


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="ChronoVision") as demo:
        gr.HTML(
            """
            <div class="cv-header">
              <h1>🕰 ChronoVision</h1>
              <p>歷史行旅視角轉化器 — 將今日街景，化作昨日畫卷</p>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=4, elem_classes=["cv-panel"]):
                input_image = gr.Image(label="上傳圖片", type="filepath", sources=["upload", "clipboard"])
                style_dropdown = gr.Dropdown(
                    label="歷史風格",
                    choices=get_style_choices(),
                    value=get_style_choices()[0],
                )
                custom_style = gr.Textbox(
                    label="自訂風格描述",
                    placeholder="例如：黃昏時分的威尼斯運河",
                    visible=False,
                )
                strength_slider = gr.Slider(0.4, 0.85, value=CONFIG.default_strength, step=0.05, label="轉換強度（愈高變化愈大）")
                steps_slider = gr.Slider(4, 10, value=CONFIG.default_steps, step=1, label="推論步數")
                seed_number = gr.Number(value=-1, label="隨機種子（-1 為隨機）", precision=0)
                show_prompt = gr.Checkbox(value=True, label="顯示 LLM 產出的 Prompt")
                transform_btn = gr.Button("開始轉換", variant="primary")

                example_dropdown = gr.Dropdown(
                    label="載入範例（可選）",
                    choices=["範例 1（街景佔位）", "範例 2（建築佔位）"],
                )
                example_btn = gr.Button("載入範例圖片")

            with gr.Column(scale=6, elem_classes=["cv-gallery"]):
                with gr.Row():
                    original_out = gr.Image(label="原始照片", type="filepath", interactive=False, elem_classes=["cv-frame"])
                    generated_out = gr.Image(label="歷史風格生成", type="filepath", interactive=False, elem_classes=["cv-frame"])
                prompt_out = gr.Textbox(label="LLM 產出 Prompt", lines=4, interactive=False)
                status_out = gr.Textbox(label="狀態", lines=4, interactive=False)

        style_dropdown.change(toggle_custom, inputs=style_dropdown, outputs=custom_style)
        example_btn.click(load_example, inputs=example_dropdown, outputs=input_image)
        transform_btn.click(
            transform_image,
            inputs=[input_image, style_dropdown, custom_style, strength_slider, steps_slider, seed_number, show_prompt],
            outputs=[original_out, generated_out, prompt_out, status_out],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="ChronoVision App")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=CONFIG.gradio_server_port)
    parser.add_argument(
        "--preload",
        action="store_true",
        help="啟動時預載入 Qwen 與 SDXL（首次生成更快）",
    )
    args = parser.parse_args()

    print("=== ChronoVision 系統狀態 ===", flush=True)
    _warn_if_cpu_torch()
    print(describe_provider_status(CONFIG), flush=True)
    print("=" * 28, flush=True)

    if args.preload:
        preload_models("CLI --preload")

    theme_css = (ASSETS / "theme.css").read_text(encoding="utf-8") if (ASSETS / "theme.css").is_file() else ""

    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        css=theme_css,
        theme=gr.themes.Soft(
            primary_hue="green",
            neutral_hue="stone",
        ),
        ssr_mode=False,
        show_error=True,
        allowed_paths=[str(ASSETS), str(OUTPUT_DIR)],
    )


if __name__ == "__main__":
    main()
