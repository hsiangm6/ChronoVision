# ChronoVision — 歷史行旅視角轉化器

> 深度生成模型課程專題｜結合 **Qwen2.5-VL**（視覺語言模型 Prompt 擴寫）與 **SDXL-Turbo**（Image-to-Image 擴散生成）

**GitHub：** https://github.com/hsiangm6/ChronoVision

## 系統架構

```
上傳圖片 → Qwen2.5-VL 看圖擴寫英文 Prompt → SDXL-Turbo Img2Img → 前後對比
```

| 層級 | 技術 | 說明 |
|------|------|------|
| LLM | Qwen2.5-VL-7B-Instruct（本機 HF） | 可讀取上傳圖片，產出 Stable Diffusion 提示詞 |
| LLM 備援 | llama.cpp / OpenRouter 免費模型 | 本機不可用時 fallback |
| Diffusion | SDXL-Turbo + diffusers | 本地 CUDA fp16 推論 |
| UI | Gradio 6 + Museum Archive 主題 | 左側控制、右側畫框對比 |

## 環境需求

- Windows 10/11 或 Linux
- Python 3.11（建議使用 [uv](https://docs.astral.sh/uv/)）
- NVIDIA GPU + PyTorch **cu128**（建議 12GB+ VRAM）
- 磁碟空間：Qwen2.5-VL ~16GB；SDXL-Turbo ~7GB

## 快速開始

### 1. 取得原始碼

```powershell
git clone https://github.com/hsiangm6/ChronoVision.git
cd ChronoVision
```

### 2. 安裝依賴

```powershell
uv sync
```

`pyproject.toml` 已將 `torch` / `torchvision` 綁定至 **cu128** 索引。請驗證 GPU 可用：

```powershell
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 預期：2.11.0+cu128 True
```

若顯示 CPU 版（`+cpu`），請重新執行 `uv sync`，或手動指定索引：

```powershell
uv add torch torchvision --index https://download.pytorch.org/whl/cu128
```

### 3. 下載模型

建議在專案內建立 `models/` 目錄（已加入 `.gitignore`，不會上傳至 GitHub）：

```powershell
mkdir models
```

**Qwen2.5-VL-7B-Instruct：**

```powershell
uv run huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct `
  --local-dir ./models/Qwen2.5-VL-7B-Instruct
```

**SDXL-Turbo：**

```powershell
uv run huggingface-cli download stabilityai/sdxl-turbo `
  --local-dir ./models/sdxl-turbo
```

> 模型亦可放在任意路徑，於 `.env` 設定 `MODELS_ROOT`、`QWEN_MODEL_PATH`、`SDXL_MODEL_PATH` 即可。

### 4. 環境變數

```powershell
copy .env.example .env
```

依本機模型實際路徑修改 `.env`（預設指向 `./models/...`）。

### 5. 啟動 App

```powershell
uv run python app.py --preload
```

瀏覽器開啟 `http://127.0.0.1:7860`

- `--preload`：啟動時預載入權重至記憶體，首次生成更快
- SDXL 尚未下載完成時，App 仍可啟動並測試 **LLM Prompt 擴寫**

## 專案結構

```
ChronoVision/
├── app.py                          # Gradio 主程式
├── src/
│   ├── config.py                   # 設定與風格 presets
│   ├── llm/
│   │   ├── providers.py            # LLM 後端（本機 VLM / OpenRouter）
│   │   └── prompt_expander.py      # Prompt 擴寫邏輯
│   └── diffusion/
│       ├── pipeline.py             # SDXL-Turbo Img2Img
│       └── clip_prompt.py          # CLIP 77-token 語意壓縮
├── assets/
│   └── theme.css                   # Museum Archive 視覺主題
├── docs/
│   └── style_reference.md          # 風格參考（RAG 素材）
├── models/                         # 本機模型（gitignore，需自行下載）
├── agent_suggestion.md             # 階段一企劃
├── TASKS.md                        # 階段二架構與任務拆解
└── WORKFLOW_LOG.md                 # Agent 協作紀錄
```

## VRAM 與效能

16GB 顯存無法同時完整載入 Qwen2.5-VL-7B 與 SDXL-Turbo。App 預設策略：

1. **Qwen 4-bit 量化**（`QWEN_LOAD_IN_4BIT=true`），約 5–6GB
2. **GPU 交替使用**（`park_to_cpu` / `wake_to_gpu`）：LLM 與 SDXL 權重常駐 RAM，推論時輪流上 GPU，避免每次從磁碟重載
3. **CLIP Prompt 壓縮**：LLM 長 Prompt 自動壓縮至 ≤77 tokens，避免 SDXL 警告

若顯存仍不足，可改用較小的 `Qwen2.5-VL-3B-Instruct`，或設定 `KEEP_MODELS_LOADED=false` 改為順序卸載模式。

## 相關文件

| 文件 | 說明 |
|------|------|
| `agent_suggestion.md` | 專題企劃與技術選型 |
| `TASKS.md` | 模組介面與任務拆解 |
| `WORKFLOW_LOG.md` | Cursor Agent 四階段協作紀錄 |

## 授權與聲明

本專案為課程作業用途。模型權重請遵循各 Hugging Face 模型頁面之授權條款（Qwen、SDXL-Turbo）。
