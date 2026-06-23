# ChronoVision — 歷史行旅視角轉化器

> **階段一產出：Agent 輔助專題企劃書**  
> 課程：深度生成模型｜專案代號：`ChronoVision`  
> 產出日期：2026-06-23

---

## 1. 專題摘要

**ChronoVision（歷史行旅視角轉化器）** 是一個結合 **大型語言模型（LLM）** 與 **擴散模型（Diffusion）** 的互動式生成式 AI 應用。使用者上傳一張現代街景或風景照片，系統會透過 LLM 將使用者選擇的歷史／文學風格擴寫為精細的英文繪畫提示詞（Prompt），再交由本地端擴散模型進行 **Image-to-Image** 轉換，輸出具有特定時代氛圍的視覺作品。

本專題的核心價值在於展示 **「語意理解 → 提示詞工程 → 視覺生成」** 的完整 Agentic Pipeline，而非從零訓練模型。所有推論均採用預訓練權重與免費 API，適合在個人 GPU 工作站上穩定運行與展示。

---

## 2. 專題目標

| 目標 | 說明 |
|------|------|
| **技術整合** | 串接 LLM 提示詞擴寫與 SDXL 系列擴散模型推論，形成端到端可運行的生成流程 |
| **互動展示** | 提供精美 Web App，支援圖片上傳、風格選擇、即時預覽與前後對比 |
| **Agent 協作** | 全程以 Cursor Agent / CLI 工具輔助架構設計、程式碼生成與文件撰寫，並留存 Workflow Log |
| **可重現性** | 透過 `uv`、固定依賴版本與明確模型路徑，使他人可在相同環境下復現 |

---

## 3. 核心功能

### 3.1 使用者流程

```
上傳照片 → 選擇歷史風格 → [LLM 擴寫 Prompt] → [Diffusion Img2Img] → 並排對比輸出
```

1. **圖片上傳**：支援 JPG / PNG，建議解析度 512–1024 px（過大圖片自動等比縮放）。
2. **風格選擇**：預設多種歷史／藝術風格（見 §3.3），亦可輸入自訂風格描述。
3. **Prompt 擴寫**：LLM 依風格與場景語意，產出 50–80 字的英文 Stable Diffusion 提示詞。
4. **影像轉換**：本地 SDXL-Turbo 以 Img2Img 方式渲染，保留構圖、改變時代質感。
5. **結果展示**：原圖／生成圖並排對比，可下載生成結果；可選顯示 LLM 產出的 Prompt 供教學展示。

### 3.2 進階功能（依開發進度選做）

- **強度滑桿**：調整 Img2Img `strength`（0.3–0.8），控制改變幅度。
- **種子固定**：可重現相同生成結果，方便展示與除錯。
- **LoRA 掛載**（加分項）：針對「油畫」「水墨」等風格掛載 Hugging Face 社群 LoRA，示範 Pipeline 客製化。
- **批次風格**：一次上傳、多風格並行預覽（展示用）。

### 3.3 預設歷史風格清單

| ID | 顯示名稱 | 風格描述（供 LLM 參考） |
|----|----------|-------------------------|
| `classical_europe` | 古典歐洲 | 18 世紀歐洲新古典主義街景，石砌建築、馬車、柔和日光 |
| `impressionist` | 印象派油畫 | 莫內風格印象派筆觸，光影斑駁、顏料質感 |
| `edwardian` | 愛德華時代 | 1900 年代英國／歐洲，煤煙氛圍、煤氣燈、復古色調 |
| `japanese_ukiyo` | 浮世繪 | 葛飾北齋風格木版畫，平面構圖、粗線條、靛藍與朱紅 |
| `medieval` | 中世紀手稿 | 手抄本插畫風格，金箔裝飾、平面透視、宗教畫氛圍 |
| `cyberpunk_retro` | 復古未來 | 1980 年代科幻插畫，霓虹、合成波色調（對照組） |
| `custom` | 自訂風格 | 使用者自由輸入中文或英文描述 |

---

## 4. 技術堆疊

### 4.1 整體架構

```
┌─────────────────────────────────────────────────────────────┐
│                    Web UI（Gradio Blocks）                   │
│   上傳 │ 風格選單 │ 參數 │ 原圖 vs 生成圖 │ Prompt 預覽    │
└──────────────────────────┬──────────────────────────────────┘
                           │
          ┌────────────────┴────────────────┐
          ▼                                 ▼
┌─────────────────────┐         ┌─────────────────────────────┐
│   LLM 提示詞擴寫層    │         │   Diffusion 影像生成層        │
│                     │         │                             │
│  優先：本機 Qwen2.5-7B │         │  diffusers + SDXL-Turbo     │
│  (已有，無需下載)      │         │  AutoPipelineForImage2Image  │
│  備援：OpenRouter 免費 │         │  fp16 / CUDA 加速            │
└─────────────────────┘         └─────────────────────────────┘
          │                                 │
          ▼                                 ▼
   transformers / llama.cpp          ./models/
   或 OpenRouter 免費 API            qwen2.5-7b / sdxl-turbo
```

### 4.2 LLM 層（Prompt Engineering + API）

**策略：本機優先、雲端免費備援，全程零付費 API。**

| 方案 | 工具 / 端點 | 模型建議 | 用途 |
|------|-------------|----------|------|
| **主要（本機）** | `transformers` 直載 或 `llama-server` `:8080/v1` | `./models/Qwen2.5-VL-7B-Instruct` | 離線、無 API Key |
| **備援（雲端免費）** | OpenRouter `https://openrouter.ai/api/v1` | `google/gemma-2-9b-it:free` 或 `meta-llama/llama-3.2-3b-instruct:free` | 本機 LLM 不可用時自動 fallback |

**Prompt Engineering 設計要點：**

- System Prompt 固定角色：「你是專業的 Stable Diffusion 提示詞工程師，擅長將歷史藝術風格轉為英文關鍵字。」
- 輸出格式約束：僅回傳英文 Prompt，不含解釋；包含風格、光線、質感、構圖保留等關鍵字。
- 可選 RAG（加分）：將 `docs/style_reference.md` 中的風格描述片段作為 few-shot 範例注入 Context。

**實作介面：** 使用 `openai` Python SDK（`base_url` 指向 Ollama 或 OpenRouter），便於兩端點熱切換。

### 4.3 Diffusion 層（本地推論）

| 項目 | 選型 | 理由 |
|------|------|------|
| 框架 | `diffusers` ≥ 0.30 | 官方 Pipeline、社群資源豐富 |
| 模型 | `stabilityai/sdxl-turbo` | 1–4 step 即可出圖，RTX 5070 Ti 上延遲極低 |
| Pipeline | `AutoPipelineForImage2Image` | 原生支援 Img2Img，API 簡潔 |
| 精度 | `torch.float16` | 節省 VRAM，5070 Ti 12GB 足夠 |
| 加速 | `pipe.to("cuda")` | 必要時可加 `enable_model_cpu_offload()` 作為 VRAM 不足備案 |
| 模型路徑 | `./models/sdxl-turbo` | 統一管理，避免重複下載 |

**Pipeline 客製化（作業要求涵蓋）：**

- 可調 `strength`、`guidance_scale`、`num_inference_steps`（Turbo 建議 1–4 steps）。
- 預留 LoRA 掛載介面：`pipe.load_lora_weights(...)` + `fuse_lora()`。
- 可選 ControlNet（進階）：以 Canny 邊緣保留建築結構（需額外下載 `controlnet-canny-sdxl`）。

### 4.4 前端介面

| 項目 | 選型 |
|------|------|
| 框架 | **Gradio 4.x Blocks API** |
| 佈局 | 左側控制面板 + 右側雙欄圖片對比 |
| 主題 | 自訂 CSS（見 §5）覆蓋 Gradio 預設樣式 |

> 選擇 Gradio 的原因：Python 單檔整合、與 `diffusers` 同進程推論無 CORS 問題、Agent 生成效率高，且可透過自訂 CSS 達到精美視覺。

### 4.5 開發與運行環境

| 項目 | 規格 |
|------|------|
| Python | 3.11（`uv` 管理虛擬環境） |
| 套件管理 | `uv init` + `uv add` + `pyproject.toml` |
| PyTorch | **cu128** 建置（支援 RTX 5070 Ti / sm_120） |
| GPU | NVIDIA RTX 5070 Ti |
| 模型根目錄 | `./models`（或 `.env` 的 `MODELS_ROOT`） |
| Agent 工具 | Cursor IDE Agent（開發）、Ollama（執行期 LLM） |

---

## 5. UI／UX 設計建議

### 5.1 推薦視覺風格：**「博物館典藏室 · Museum Archive」**

與專題「歷史視角轉化」語意一致，營造沉穩、典雅、具文化深度的使用體驗。

| 設計元素 | 規格 |
|----------|------|
| **主色調** | 深墨綠 `#1a2e1a`、羊皮紙米 `#f4ede4`、古董金 `#c9a962` |
| **強調色** | 燭光琥珀 `#d4a574`（按鈕 hover、進度指示） |
| **背景** | 米白到淺褐的微妙漸層，可選低透明度古典紋理（大理石或紙張噪點） |
| **字體** | 標題：**Playfair Display**（Google Fonts，襯線、典雅）<br>內文：**Source Sans 3** 或 **Noto Sans TC**（中文介面） |
| **圓角／陰影** | 卡片 `border-radius: 12px`，柔和 `box-shadow` 模擬畫框 |
| **圖片展示** | 原圖與生成圖以「畫框」樣式並排，底部標註風格名稱與年代 |
| **動效** | 生成中顯示優雅的 loading 動畫（例如淡入的沙漏或筆刷圖示） |

### 5.2 版面結構（Wireframe）

```
┌──────────────────────────────────────────────────────────────┐
│  🕰 ChronoVision          歷史行旅視角轉化器                    │
│  「將今日街景，化作昨日畫卷」                                   │
├─────────────────┬────────────────────────────────────────────┤
│  📷 上傳圖片     │                                            │
│  🎨 風格選擇     │     [ 原始照片 ]    [ 歷史風格生成 ]         │
│  ✏️ 自訂描述     │                                            │
│  ⚙️ 強度 / 步數  │                                            │
│  [ 開始轉換 ]    │  ─────────────────────────────────────     │
│                 │  📝 LLM 產出 Prompt（可摺疊）                │
└─────────────────┴────────────────────────────────────────────┘
```

### 5.3 體驗細節

- 首次進入顯示 1–2 張內建範例圖（布魯塞爾／巴黎街景），一鍵載入體驗。
- 錯誤訊息友善化：「Ollama 未連線，已切換至 OpenRouter 免費模型」。
- 行動裝置：Gradio 響應式佈局，控制面板在上、圖片在下。

---

## 6. 專案目錄結構（規劃）

```
ChronoVision/
├── app.py                  # Gradio 主程式與 UI 入口
├── pyproject.toml          # uv 專案設定與依賴
├── uv.lock
├── README.md               # 專題說明與執行指南
├── WORKFLOW_LOG.md         # Agent 協作紀錄
├── agent_suggestion.md     # 本文件（階段一企劃）
├── initial_suggestion.md   # 初期發想紀錄
├── src/
│   ├── __init__.py
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── prompt_expander.py   # LLM 呼叫與 Prompt 擴寫
│   │   └── providers.py         # Ollama / OpenRouter 切換
│   ├── diffusion/
│   │   ├── __init__.py
│   │   ├── pipeline.py          # SDXL-Turbo Img2Img 封裝
│   │   └── lora.py              # LoRA 掛載（選做）
│   └── config.py                # 路徑、模型 ID、環境變數
├── assets/
│   ├── examples/                # 範例測試圖片
│   └── theme.css                # Gradio 自訂樣式
├── docs/
│   └── style_reference.md       # 風格描述 RAG 素材（選做）
└── .env.example                 # API Key 範本（OpenRouter 選填）
```

---

## 7. 環境建置指引

### 7.1 建立 uv 虛擬環境

```powershell
git clone https://github.com/hsiangm6/ChronoVision.git
cd ChronoVision
uv init --python 3.11
uv add gradio diffusers transformers accelerate safetensors pillow openai python-dotenv
# PyTorch cu128 需指定 index（RTX 5070 Ti / sm_120）
uv add torch torchvision --index https://download.pytorch.org/whl/cu128
```

### 7.2 模型下載（請使用者本機執行）

```powershell
# 建立模型目錄
mkdir models\sdxl-turbo

# 使用 huggingface-cli 下載
uv run huggingface-cli download stabilityai/sdxl-turbo --local-dir ./models/sdxl-turbo
```

### 7.3 本機 LLM（Qwen2.5-VL）

下載 `Qwen2.5-VL-7B-Instruct` 至 `./models/`。依目錄格式擇一使用：

**A. HuggingFace 格式**（目錄含 `config.json`）：階段三以 `transformers` 直接載入。

**B. GGUF 格式**（目錄含 `*.gguf`）：請先啟動 llama-server：

```powershell
cd <llama.cpp 安裝目錄>
.\llama-server.exe `
  -m "./models/<your-model>.gguf" `
  -ngl 99 -c 8192 --host 127.0.0.1 --port 8080
```

### 7.4 環境變數（`.env`）

```env
# LLM 提供者：auto | local_hf | llama_cpp | openrouter
LLM_PROVIDER=auto
QWEN_MODEL_PATH=./models/Qwen2.5-VL-7B-Instruct
LLAMA_CPP_BASE_URL=http://127.0.0.1:8080/v1

# OpenRouter 免費備援（僅在 provider=openrouter 或 fallback 時需要）
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxx
OPENROUTER_MODEL=google/gemma-2-9b-it:free

# 模型路徑
SDXL_MODEL_PATH=./models/sdxl-turbo
```

---

## 8. Agent 協作工作流（四階段規劃）

### 階段一：發想與企劃 ✅（本文件）

- **輸入 Context**：`initial_suggestion.md`、課程要求、硬體與路徑限制。
- **產出**：`agent_suggestion.md`（專題目標、技術選型、UI 風格、目錄結構）。

### 階段二：架構設計與任務拆解 ✅

- **產出**：`TASKS.md`、`WORKFLOW_LOG.md`、`.env.example`、`docs/style_reference.md`
- **修訂**：LLM 改為使用既有 `qwen2.5-7b`，支援 `local_hf` / `llama_cpp` / `openrouter` 三層 fallback

### 階段三：程式碼生成與實作 ✅

- **產出**：`app.py`、`src/` 核心模組、`assets/theme.css`、`pyproject.toml`
- **技術**：Qwen2.5-VL-7B 4-bit、SDXL-Turbo Img2Img、Gradio 6、CLIP Prompt 壓縮

### 階段四：介面封裝與總結 ✅

- **產出**：`README.md`、`WORKFLOW_LOG.md`（完整四階段紀錄）
- **公開**：GitHub 已移除本機絕對路徑，模型改為 `./models` 相對路徑

---

## 9. 風險與因應

| 風險 | 因應策略 |
|------|----------|
| RTX 5070 Ti sm_120 與舊版 PyTorch 不相容 | 強制使用 **cu128** 夜間建置；`README` 明確標註版本 |
| SDXL-Turbo 首次下載約 6–7 GB | 模型統一放 `models/` 目錄；提供 `huggingface-cli` 指令由使用者下載 |
| 本機 qwen2.5-7b 格式不符或服務未啟動 | 自動 fallback 至 OpenRouter 免費模型；UI 顯示目前使用的 Provider |
| OpenRouter 免費模型限流 | 本機 Ollama 為主；免費額度耗盡時提示使用者啟動 Ollama |
| Img2Img 構圖偏移過大 | 預設較低 `strength`（0.45）；UI 提供滑桿調整 |
| Gradio 預設樣式平庸 | 自訂 `assets/theme.css` 實現 Museum Archive 視覺 |

---

## 10. 繳交項目對照

| 繳交項目 | 對應產出 | 狀態 |
|----------|----------|------|
| 原始碼（GitHub） | https://github.com/hsiangm6/ChronoVision | ✅ |
| 專題說明（README.md） | 架構、環境、執行步驟 | ✅ |
| Agent 協作紀錄 | `WORKFLOW_LOG.md` | ✅ |
| 展示素材 | `314831005_HW7.mp4` | ✅ |
| 階段一企劃 | `agent_suggestion.md` | ✅ |

---

## 11. 階段一結論與下一步

**ChronoVision** 以「歷史風格視角轉化」為題，完整涵蓋作業要求的 **LLM（Qwen2.5-VL Prompt 擴寫）** 與 **Diffusion（SDXL-Turbo Img2Img）** 雙技術線，並以 **Museum Archive** 視覺風格打造 Gradio Web 介面。專案已完成四階段 Agent Workflow 並公開於 GitHub。

**執行方式**：見 `README.md`；模型需自行下載至 `./models/`。

---

*本文件由 Cursor Agent 根據 `initial_suggestion.md` 與課程規範擴寫產出，作為 ChronoVision 專題之正式企劃基準。*
