# ChronoVision — 階段二：架構設計與任務拆解

> 依據 `agent_suggestion.md` 產出｜產出日期：2026-06-23  
> 狀態：四階段已完成（見 WORKFLOW_LOG.md）

---

## 1. 系統架構總覽

```
┌────────────────────────────────────────────────────────────────────┐
│                         app.py (Gradio Blocks)                       │
│  Events: on_transform │ on_load_example │ on_provider_status        │
└───────────────────────────────┬──────────────────────────────────────┘
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
         ┌──────────────────┐    ┌──────────────────────┐
         │  src/llm/         │    │  src/diffusion/       │
         │  prompt_expander  │    │  pipeline             │
         │  providers        │    │  (lora 選做)          │
         └────────┬─────────┘    └──────────┬───────────┘
                  │                          │
                  ▼                          ▼
    ┌─────────────────────────┐   ┌─────────────────────────────┐
    │ Qwen2.5-VL-7B           │   │ ./models/sdxl-turbo         │
    │ (HF safetensors)        │   │ diffusers + CUDA fp16       │
    │ ① transformers 本機推論  │   └─────────────────────────────┘
    │ ② llama.cpp :8080 API   │
    │ ③ OpenRouter 免費備援    │
    └─────────────────────────┘
                  ▲
         ┌────────┴────────┐
         │  src/config.py   │  ← .env + 風格常數 + 路徑
         └─────────────────┘
```

### 1.1 LLM 後端策略（修訂）

使用者需自行下載 Qwen2.5-VL 至 `./models/`，依目錄內容自動偵測：

| 偵測條件 | 後端 | 說明 |
|----------|------|------|
| 目錄含 `config.json` | `local_hf` | `transformers` 直接載入，同進程推論 |
| 目錄含 `*.gguf` | `llama_cpp` | 呼叫 `llama-server` OpenAI 相容 API（`:8080/v1`） |
| 以上皆失敗 | `openrouter` | 免費雲端模型 fallback |

> **不再要求** `ollama pull qwen2.5:7b`；若使用者另行啟動 Ollama，可透過 `.env` 手動指定為備用。

---

## 2. 模組介面定義

### 2.1 `src/config.py`

```python
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class AppConfig:
  # 路徑
  models_root: Path                    # ./models（MODELS_ROOT）
  qwen_model_path: Path                # .../Qwen2.5-VL-7B-Instruct
  sdxl_model_path: Path                # .../sdxl-turbo
  assets_dir: Path
  style_reference_path: Path | None

  # LLM
  llm_provider: str                    # "auto" | "local_hf" | "llama_cpp" | "openrouter"
  llama_cpp_base_url: str              # http://127.0.0.1:8080/v1
  openrouter_api_key: str | None
  openrouter_model: str                # google/gemma-2-9b-it:free
  llm_max_new_tokens: int              # 默认 128
  llm_temperature: float               # 默认 0.7

  # Diffusion
  diffusion_device: str                # "cuda"
  diffusion_dtype: str                 # "float16"
  default_strength: float              # 0.45
  default_steps: int                   # 2（SDXL-Turbo）
  default_guidance_scale: float        # 0.0（Turbo 建議）
  default_seed: int | None             # None = 隨機

  # UI
  gradio_server_port: int              # 7860
  max_image_size: int                  # 1024

def load_config() -> AppConfig: ...
def get_style_presets() -> dict[str, dict]: ...
  # 回傳 {style_id: {"label": str, "description": str}}
```

---

### 2.2 `src/llm/providers.py`

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

ProviderName = Literal["local_hf", "llama_cpp", "openrouter"]

@dataclass
class LLMResponse:
  text: str
  provider: ProviderName
  model_id: str
  latency_ms: float

class BaseLLMProvider(ABC):
  @abstractmethod
  def is_available(self) -> bool: ...
  @abstractmethod
  def complete(self, system: str, user: str) -> LLMResponse: ...

class LocalHFProvider(BaseLLMProvider):
  """從 qwen2.5-7b 路徑載入 transformers 模型（單例）。"""
  def __init__(self, model_path: str, device: str = "cuda"): ...

class LlamaCppProvider(BaseLLMProvider):
  """OpenAI SDK → llama-server (127.0.0.1:8080/v1)。"""
  def __init__(self, base_url: str, model: str = "qwen2.5-7b"): ...

class OpenRouterProvider(BaseLLMProvider):
  """OpenAI SDK → openrouter.ai/api/v1，免費模型。"""
  def __init__(self, api_key: str, model: str): ...

def detect_local_backend(model_path: str) -> ProviderName | None:
  """依目錄內容回傳 local_hf 或 llama_cpp，無法偵測則 None。"""

def create_llm_provider(config: AppConfig) -> BaseLLMProvider:
  """
  provider=auto 時依序嘗試：local_hf → llama_cpp → openrouter。
  回傳第一個 is_available() 為 True 的 Provider。
  """
```

---

### 2.3 `src/llm/prompt_expander.py`

```python
from dataclasses import dataclass
from PIL import Image
from src.config import AppConfig
from src.llm.providers import BaseLLMProvider, LLMResponse

@dataclass
class ExpandPromptRequest:
  style_id: str                        # e.g. "impressionist"
  style_description: str               # 來自 preset 或使用者自訂
  custom_hint: str | None              # 使用者額外描述
  image: Image.Image | None            # 可選，供未來 VLM 擴充

@dataclass
class ExpandPromptResult:
  prompt: str                            # 英文 SD prompt，50–80 詞
  negative_prompt: str                   # 固定或 LLM 產出
  provider: str
  model_id: str
  raw_llm_response: str

SYSTEM_PROMPT: str                       # 提示詞工程師角色（常數）

def build_user_message(req: ExpandPromptRequest) -> str: ...

def expand_prompt(
  req: ExpandPromptRequest,
  provider: BaseLLMProvider,
  style_reference: str | None = None,   # RAG：docs/style_reference.md 片段
) -> ExpandPromptResult:
  """
  1. 組合 user message（風格 + 自訂 + few-shot）
  2. 呼叫 provider.complete()
  3. 清理輸出（去除 markdown、前後空白、截斷過長）
  4. 回傳 ExpandPromptResult
  """

def get_negative_prompt(style_id: str) -> str:
  """各風格預設 negative prompt。"""
```

---

### 2.4 `src/diffusion/pipeline.py`

```python
from dataclasses import dataclass
from PIL import Image
from src.config import AppConfig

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

class ChronoDiffusionPipeline:
  """SDXL-Turbo Img2Img 單例封裝。"""

  def __init__(self, config: AppConfig): ...

  def load(self) -> None:
    """延遲載入：AutoPipelineForImage2Image.from_pretrained(..., torch_dtype=float16)"""

  def is_loaded(self) -> bool: ...

  def transform(self, req: Img2ImgRequest) -> Img2ImgResult:
    """
    1. 等比縮放至 max 1024px
    2. 設定 generator seed
    3. pipe(prompt, image=..., strength=..., ...)
    4. 回傳 PIL Image
    """

  def unload(self) -> None:
    """釋放 VRAM（選用）。"""
```

---

### 2.5 `src/diffusion/lora.py`（選做 / P1）

```python
def load_lora(pipe, lora_path: str, adapter_name: str = "default") -> None: ...
def unload_lora(pipe, adapter_name: str = "default") -> None: ...
```

---

### 2.6 `app.py` — 主流程函式

```python
def transform_image(
  input_image: Image.Image | None,
  style_id: str,
  custom_style: str,
  strength: float,
  steps: int,
  seed: int,
  show_prompt: bool,
) -> tuple[Image.Image | None, Image.Image | None, str, str]:
  """
  Gradio 主 callback。
  回傳：(原圖, 生成圖, expanded_prompt, status_message)
  """

def load_example(example_name: str) -> Image.Image: ...

def get_provider_status() -> str:
  """啟動時顯示目前 LLM / Diffusion 就緒狀態。"""
```

---

## 3. API 資料格式（JSON Schema）

### 3.1 內部：`ExpandPromptRequest` → `ExpandPromptResult`

```json
// Request（序列化示意）
{
  "style_id": "impressionist",
  "style_description": "莫內風格印象派筆觸，光影斑駁、顏料質感",
  "custom_hint": "黃昏時分的運河",
  "has_image": true
}
```

```json
// Response
{
  "prompt": "impressionist oil painting of a canal at dusk, Monet style, visible brushstrokes, dappled light on water, warm golden hour, soft atmospheric haze, painterly texture",
  "negative_prompt": "photograph, modern, blurry, low quality, watermark, text",
  "provider": "local_hf",
  "model_id": "qwen2.5-7b",
  "raw_llm_response": "..."
}
```

### 3.2 內部：`Img2ImgRequest` → `Img2ImgResult`

```json
// Request
{
  "prompt": "...",
  "negative_prompt": "...",
  "strength": 0.45,
  "num_inference_steps": 2,
  "guidance_scale": 0.0,
  "seed": 42,
  "image_width": 768,
  "image_height": 512
}
```

```json
// Response
{
  "seed_used": 42,
  "inference_time_ms": 850,
  "output_width": 768,
  "output_height": 512
}
```

### 3.3 端到端：`TransformPipeline` 彙總

```json
// 完整一次轉換的日誌結構（供 WORKFLOW_LOG / 除錯）
{
  "timestamp": "2026-06-23T12:00:00+08:00",
  "style_id": "classical_europe",
  "llm": { /* ExpandPromptResult */ },
  "diffusion": { /* Img2ImgResult metadata */ },
  "total_time_ms": 3200,
  "errors": []
}
```

---

## 4. Gradio 事件流

```
[App 啟動]
  ├─ load_config()
  ├─ create_llm_provider()        → 顯示 provider_status Textbox
  ├─ ChronoDiffusionPipeline()    → 背景 thread 預載入（可選）
  └─ 注入 assets/theme.css

[使用者：點擊「載入範例」]
  on_load_example(example_dropdown)
    → 回傳 Image 至 input_image 元件

[使用者：點擊「開始轉換」]
  on_transform(btn.click)
    inputs:  [input_image, style_dropdown, custom_style, strength_slider,
              steps_slider, seed_number, show_prompt_checkbox]
    outputs: [original_out, generated_out, prompt_out, status_out]

    流程：
    1. 驗證 input_image 非空
    2. ExpandPromptRequest(...) → expand_prompt()
    3. Img2ImgRequest(...) → pipeline.transform()
    4. 組合 status_message（含 provider 名稱、耗時）
    5. 若 show_prompt：顯示 expanded prompt

[使用者：調整 style_dropdown = "custom"]
  → 顯示 custom_style Textbox（gr.update visible=True）

[錯誤處理]
  - 無圖片 → status 提示，不呼叫模型
  - LLM 失敗 → 嘗試 fallback provider；全失敗則用 template prompt
  - SDXL 路徑不存在 → status 提示下載指令，不 crash
  - CUDA OOM → 提示降低解析度或啟用 cpu_offload
```

### 4.1 Gradio 元件對照表

| 元件 ID | 類型 | 預設值 | 說明 |
|---------|------|--------|------|
| `input_image` | Image | None | 使用者上傳 |
| `style_dropdown` | Dropdown | `classical_europe` | 風格 presets |
| `custom_style` | Textbox | "" | `custom` 時顯示 |
| `strength_slider` | Slider | 0.45 | 0.3–0.8 |
| `steps_slider` | Slider | 2 | 1–4 |
| `seed_number` | Number | -1 | -1 = 隨機 |
| `show_prompt` | Checkbox | True | 顯示 LLM prompt |
| `transform_btn` | Button | — | 觸發轉換 |
| `original_out` | Image | — | 原圖（畫框） |
| `generated_out` | Image | — | 生成圖 |
| `prompt_out` | Textbox | — | LLM 產出 |
| `status_out` | Textbox | — | 狀態／耗時 |
| `provider_status` | Textbox | — | 啟動時 LLM 後端 |

---

## 5. 實作任務拆解

### Phase 3-A：環境與骨架（優先）

| ID | 任務 | 產出 | 依賴 |
|----|------|------|------|
| T-01 | `uv init` + 依賴安裝 | `pyproject.toml`, `uv.lock` | — |
| T-02 | 建立目錄結構 | `src/`, `assets/`, `docs/` | T-01 |
| T-03 | 實作 `config.py` + `.env.example` | 設定載入 | T-02 |
| T-04 | 撰寫 `docs/style_reference.md` | RAG 素材 | T-02 |

### Phase 3-B：LLM 層

| ID | 任務 | 產出 | 依賴 |
|----|------|------|------|
| T-05 | `providers.py` — `LocalHFProvider` | 本機 Qwen 推論 | T-03 |
| T-06 | `providers.py` — `LlamaCppProvider` | llama-server API | T-03 |
| T-07 | `providers.py` — `OpenRouterProvider` + auto fallback | 免費備援 | T-03 |
| T-08 | `prompt_expander.py` | Prompt 擴寫邏輯 | T-05–T-07 |

### Phase 3-C：Diffusion 層

| ID | 任務 | 產出 | 依賴 |
|----|------|------|------|
| T-09 | 使用者下載 SDXL-Turbo | `models/sdxl-turbo/` | — |
| T-10 | `pipeline.py` | Img2Img 封裝 | T-03, T-09 |
| T-11 | `lora.py`（選做） | LoRA 掛載示範 | T-10 |

### Phase 3-D：UI 整合

| ID | 任務 | 產出 | 依賴 |
|----|------|------|------|
| T-12 | `assets/theme.css` | Museum Archive 主題 | T-02 |
| T-13 | `app.py` Gradio Blocks | 完整 UI | T-08, T-10, T-12 |
| T-14 | 範例圖片 | `assets/examples/` | T-13 |

### Phase 4：文件與展示

| ID | 任務 | 產出 | 依賴 |
|----|------|------|------|
| T-15 | `README.md` | 執行說明 | T-13 |
| T-16 | 更新 `WORKFLOW_LOG.md` | 完整協作紀錄 | 全程 |
| T-17 | 展示截圖／錄影 | `assets/screenshots/` | T-13 |

---

## 6. 依賴安裝順序

```powershell
# Step 1：進入專案
git clone https://github.com/hsiangm6/ChronoVision.git
cd ChronoVision

# Step 2：初始化 uv 專案（若尚未執行）
uv init --python 3.11

# Step 3：PyTorch cu128（RTX 5070 Ti / sm_120，必須先裝）
uv add torch torchvision --index https://download.pytorch.org/whl/cu128

# Step 4：核心依賴
uv add gradio diffusers transformers accelerate safetensors pillow openai python-dotenv huggingface_hub

# Step 5：驗證
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 6.1 模型資源清單

| 模型 | 預設路徑 | 動作 |
|------|----------|------|
| Qwen2.5-VL-7B-Instruct | `./models/Qwen2.5-VL-7B-Instruct` | 需下載 |
| SDXL-Turbo | `./models/sdxl-turbo` | 需下載 |

```powershell
uv run huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct `
  --local-dir ./models/Qwen2.5-VL-7B-Instruct

uv run huggingface-cli download stabilityai/sdxl-turbo `
  --local-dir ./models/sdxl-turbo
```

### 6.2 llama.cpp 啟動（若使用 GGUF 格式）

```powershell
# 範例：依實際 .gguf 檔名調整
cd <llama.cpp 安裝目錄>
.\llama-server.exe `
  -m "./models/<your-model>.gguf" `
  -ngl 99 -c 8192 --host 127.0.0.1 --port 8080
```

---

## 7. 環境變數範本

見專案根目錄 `.env.example`（階段三實作時一併建立）。

---

## 8. 測試檢查清單

| # | 測試項目 | 預期結果 |
|---|----------|----------|
| 1 | `load_config()` | 正確讀取 qwen / sdxl 路徑 |
| 2 | `detect_local_backend(qwen_path)` | 回傳 `local_hf` 或 `llama_cpp` |
| 3 | `expand_prompt()` 單獨呼叫 | 產出 50–80 字英文 prompt |
| 4 | `pipeline.transform()` 單獨呼叫 | 輸出 PIL Image，< 3s（5070 Ti） |
| 5 | Gradio 端到端 | 上傳 → 轉換 → 對比圖顯示 |
| 6 | LLM fallback | 關閉本機後自動切 OpenRouter |
| 7 | 無 SDXL 權重 | 友善錯誤訊息，不 crash |

---

## 9. 階段二完成標準

- [x] 模組介面與函式簽名定義
- [x] Gradio 事件流與元件對照
- [x] 內部 API JSON Schema
- [x] 任務拆解與依賴順序
- [x] LLM 路徑修訂（Qwen2.5-VL-7B-Instruct）
- [x] 階段三程式碼實作
- [x] 階段四 README / WORKFLOW_LOG 更新

---

*本文件為 ChronoVision 階段二交付物；階段三～四已依此介面完成實作。*
