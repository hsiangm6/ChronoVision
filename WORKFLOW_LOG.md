# ChronoVision — Agent 協作紀錄 (Workflow Log)

> 課程：深度生成模型｜專案：ChronoVision（歷史行旅視角轉化器）  
> GitHub：https://github.com/hsiangm6/ChronoVision  
> 記錄 Cursor IDE Agent 與開發者之協作過程、關鍵 Prompt、工具組合與技術決策。

---

## 紀錄說明

| 欄位 | 說明 |
|------|------|
| **階段** | 對應作業四階段 Agent Workflow |
| **日期** | 互動發生日期 |
| **工具** | 使用的 Agent / CLI / 框架 |
| **輸入 Context** | 提供給 Agent 的關鍵背景 |
| **Prompt / 請求** | 開發者給 Agent 的指示（摘要或原文） |
| **Agent 產出** | 生成的檔案或決策 |
| **技術問題與解決** | 遇到的阻礙與處理方式 |

---

## 階段一：發想與企劃

### Log #1 — 初期題目發想

| 項目 | 內容 |
|------|------|
| **日期** | 2026-06-23（專案啟動） |
| **工具** | 外部 Agent 建議（initial brainstorming） |
| **輸入 Context** | 作業要求（LLM + Diffusion 雙模型、Agent Workflow、Gradio App）、硬體 RTX 5070 Ti、快速交付需求 |
| **產出** | 初期發想紀錄（後續整理入 `agent_suggestion.md`） |

**核心決策：**

- 專題名稱：**歷史行旅視角轉化器** — 上傳街景 → LLM 擴寫歷史風格 Prompt → SDXL-Turbo Img2Img
- 技術路線：不訓練／微調，採預訓練模型推論 + API 串接
- 前端：Gradio（快速整合、單檔部署）
- Diffusion：`stabilityai/sdxl-turbo`（少步數、低延遲）

---

### Log #2 — 正式企劃書生成

| 項目 | 內容 |
|------|------|
| **日期** | 2026-06-23 |
| **工具** | **Cursor IDE Agent** |
| **輸入 Context** | 作業完整規範、環境約束（uv py3.11、PyTorch cu128、模型放 `./models`）、免費 API 限制、精美 UI 需求 |
| **Prompt / 請求** | 「請完成第一階段，生成 `agent_suggestion.md`；API 必須免費；推薦 UI 風格；使用 uv py3.11 + cu128。」 |
| **Agent 產出** | `agent_suggestion.md`（完整企劃書） |

**Agent 協助之技術決策：**

| 決策點 | 選擇 | 理由 |
|--------|------|------|
| 專案代號 | **ChronoVision** | 與 Repo 名稱一致 |
| LLM 主方案 | 本機 Qwen2.5-VL（HF） | 可讀圖、免費、離線 |
| LLM 備援 | OpenRouter 免費模型 | 本機不可用時 fallback |
| Diffusion | SDXL-Turbo + Img2Img | 1–6 step 出圖，展示延遲低 |
| UI 風格 | **Museum Archive** | 深墨綠 + 羊皮紙米 + 畫框式展示 |
| GPU 相容 | PyTorch **cu128** | RTX 50 系列 sm_120 |

---

## 階段二：架構設計與任務拆解

### Log #3 — 架構設計 + 本機模型策略

| 項目 | 內容 |
|------|------|
| **日期** | 2026-06-23 |
| **工具** | **Cursor IDE Agent** |
| **輸入 Context** | `agent_suggestion.md`、本機 `models/` 目錄已有 Qwen 系列權重 |
| **Prompt / 請求** | 「進行下一階段架構設計，並完整記錄互動過程。」 |

**技術發現與架構修訂：**

| 發現 | 架構調整 |
|------|----------|
| 本機有多種 Qwen 格式（HF / GGUF） | `detect_local_backend()` 自動偵測 |
| 需支援 llama.cpp 生態 | 新增 **`llama_cpp` Provider** |
| LLM 優先順序 | `auto`：local_hf → llama_cpp → openrouter |

| **Agent 產出** | 說明 |
|----------------|------|
| `TASKS.md` | 模組介面、JSON Schema、Gradio 事件流、任務拆解 |
| `WORKFLOW_LOG.md` | 本文件 |
| `.env.example` | 環境變數範本 |
| `docs/style_reference.md` | LLM RAG 風格參考 |

---

## 階段三：程式碼生成與實作

### Log #4 — 模型格式確認

| 項目 | 內容 |
|------|------|
| **日期** | 2026-06-23 |
| **工具** | Cursor IDE Agent + Shell 探索 |
| **偵測結果** | 最終採用 `Qwen2.5-VL-7B-Instruct`（HF safetensors，含 `config.json`） |
| **架構型號** | `Qwen2_5_VLForConditionalGeneration`（VLM，可讀取上傳圖片） |

| 決策 | 說明 |
|------|------|
| 使用 VLM | 上傳圖片直接傳入，Prompt 更貼合場景 |
| SDXL 延遲載入 | `is_model_ready()` 檢查 `model_index.json` |
| 4-bit 量化 | 16GB VRAM 下可載入 7B VLM |

### Log #5 — 階段三產出檔案

| 檔案 | 狀態 |
|------|------|
| `src/config.py` | ✅ |
| `src/llm/providers.py` | ✅ LocalHFProvider + OpenRouter fallback |
| `src/llm/prompt_expander.py` | ✅ |
| `src/diffusion/pipeline.py` | ✅ SDXL-Turbo Img2Img |
| `src/diffusion/clip_prompt.py` | ✅ CLIP 語意壓縮 |
| `app.py` | ✅ Gradio 6 + Museum Archive UI |
| `assets/theme.css` | ✅ |
| `pyproject.toml` / `uv.lock` | ✅ |

### Log #6 — 整合測試與除錯（第一輪）

| 問題 | 處理 |
|------|------|
| `custom_style.strip()` on None | 改為 `(custom_style or "").strip()` |
| Gradio 6 Brotli `Content-Length` 錯誤 | 停用 Brotli middleware；圖片改 `type="filepath"` |
| Img2Img `0it` / reshape 錯誤 | 確保 `int(steps*strength)>=1`；提高預設步數 |
| Prompt 超過 CLIP 77 tokens | `clip_prompt.py` 逗號分段語意壓縮 |
| 生成圖與原圖無差異 | 提高 `DEFAULT_STRENGTH` / `DEFAULT_STEPS` |
| 系統狀態顯示在前端 | 移除 UI 元件，改終端 log |

---

## 階段四：優化、文件與公開準備

### Log #7 — GPU / CPU 效能問題

| 項目 | 內容 |
|------|------|
| **日期** | 2026-06-23 |
| **現象** | 終端顯示 `[cpu]`、擴散 6 步耗時 ~47s、每次重載權重 |
| **根因** | `uv sync` 安裝了 **CPU 版 PyTorch**（`2.12.1+cpu`），`pyproject.toml` 雖有 cu128 索引但未綁定來源 |
| **修復** | 新增 `[tool.uv.sources]` 將 torch/torchvision 綁定 cu128；重裝後為 `2.11.0+cu128`，GPU 正常 |

### Log #8 — VRAM 交替策略

| 項目 | 內容 |
|------|------|
| **問題** | Qwen 7B + SDXL 同時佔 GPU 導致 offload 至 CPU 或 OOM |
| **方案** | `park_to_cpu()` / `wake_to_gpu()`：權重常駐 RAM，推論時 LLM 與 SDXL **交替**使用 GPU |
| **預載入** | `--preload` 先載入 Qwen 至 RAM 再 park，SDXL 常駐 GPU |
| **效果** | 擴散由 ~47s 降至 ~10s（GPU）；無需每次 `from_pretrained` 重載 |

### Log #9 — 公開 GitHub 前整理

| 項目 | 內容 |
|------|------|
| **日期** | 2026-06-23 |
| **作業** | 移除文件中的本機絕對路徑；更新 README / WORKFLOW_LOG |
| **變更** | `MODELS_ROOT` 預設改為 `./models`；`.env.example` 使用相對路徑；`.gitignore` 加入 `models/` |
| **保留** | 使用者本機 `.env` 不受影響（已在 gitignore） |

---

## 工具組合總覽

| 用途 | 工具 | 說明 |
|------|------|------|
| 程式碼生成與架構設計 | **Cursor IDE Agent** | 本專案主要 Agent |
| 套件管理 | **uv** (Python 3.11) | 虛擬環境與依賴鎖定 |
| LLM 本機推論 | **transformers** + **bitsandbytes** 4-bit | Qwen2.5-VL-7B-Instruct |
| LLM 雲端備援 | **OpenRouter** 免費模型 | `openai` SDK 相容 |
| 圖像生成 | **diffusers** + SDXL-Turbo | 本地 CUDA fp16 |
| 前端 | **Gradio 6** + 自訂 CSS | Museum Archive 主題 |
| 版本控制 | **Git** / GitHub | 原始碼與文件繳交 |

---

## 關鍵 Prompt 彙整

### P1 — 階段一企劃

```
請先完成第一階段，生成 agent_suggestion.md。
API 連接部分一定是免費的。網頁需要精美，請推薦適合的風格。
本專案使用 uv py3.11，GPU 需 PyTorch cu128。模型統一放在 ./models 下。
```

### P2 — 階段三實作

```
請依 agent_suggestion.md 與 TASKS.md 實作 ChronoVision。
依序實作 config → llm/providers → prompt_expander → diffusion/pipeline → app.py。
Gradio 套用 Museum Archive 主題 CSS。
```

### P3 — 效能除錯

```
終端顯示 [cpu] 且很慢，每次都要重載模型。請修復 GPU 載入與 VRAM 管理。
```

### P4 — 公開與繳交

```
準備公開 GitHub，請移除本地路徑，並更新所有文件至最新狀態供作業繳交。
```

---

## 專案完成狀態（繳交版）

| 項目 | 狀態 |
|------|------|
| 階段一企劃 `agent_suggestion.md` | ✅ |
| 階段二架構 `TASKS.md` | ✅ |
| 階段三核心程式碼 | ✅ |
| 階段四 README + Workflow Log | ✅ |
| LLM（Qwen2.5-VL）看圖擴寫 Prompt | ✅ |
| SDXL-Turbo Img2Img 生成 | ✅ |
| Gradio Web App 可運行 | ✅ |
| GPU cu128 推論 | ✅ |
| GitHub 公開（無本機路徑） | ✅ |

---

## 啟動指令（最終版）

```powershell
git clone https://github.com/hsiangm6/ChronoVision.git
cd ChronoVision
copy .env.example .env
# 下載模型至 ./models/（見 README.md）
uv sync
uv run python app.py --preload
```

瀏覽器開啟 `http://127.0.0.1:7860`，上傳圖片 → 選擇風格 → 開始轉換。

---

## 變更紀錄

| 日期 | 變更 |
|------|------|
| 2026-06-23 | 建立 Workflow Log；階段一企劃與階段二架構 |
| 2026-06-23 | 確認 Qwen2.5-VL-7B-Instruct；完成核心程式碼 |
| 2026-06-23 | Gradio 6 除錯、CLIP 壓縮、Img2Img 參數修正 |
| 2026-06-23 | 修復 CPU 版 torch；GPU park/wake VRAM 策略 |
| 2026-06-23 | 公開 GitHub 前移除本機路徑、更新文件 |

---

*本文件為作業繳交之 Agent 協作完整紀錄。*
