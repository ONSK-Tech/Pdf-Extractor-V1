<div align="center">
  <img src="frontend/src/assets/onsk-logo.png" alt="ONSK — Overseas Network System & Knowledge" width="170" />
  <h1>ONSK PDF Extractor</h1>
  <p><strong>Enterprise Offline Document OCR, Table Extraction &amp; Review Workspace</strong></p>
  <p>
    <img alt="Platform" src="https://img.shields.io/badge/Platform-Windows%2010%2F11-025ba8" />
    <img alt="Python" src="https://img.shields.io/badge/Python-3.11-022354" />
    <img alt="Frontend" src="https://img.shields.io/badge/Frontend-React%2019%20%2B%20MUI%207-025ba8" />
    <img alt="Mode" src="https://img.shields.io/badge/Processing-100%25%20Offline-0f766e" />
  </p>
</div>

---

## Overview

**ONSK PDF Extractor** is a fully offline Windows document intelligence platform for extracting structured text, multi-column reading order, and complex tables from **digital PDFs, scanned PDFs, handwritten forms, and document images** — with zero external cloud calls.

It combines a fast **FastAPI** backend with a branded **React + Material UI + Vite** workspace (`/workspace`) designed for accurate extraction, visual verification, manual inline correction, offline translation, and ready-to-share **Word (`.docx`)**, **PDF (`.pdf`)**, and **Excel (`.xlsx`)** deliverables.

---

## Key Capabilities

### Extraction Engines
- **`OCR-P` (Default):** Layout-aware vision-language model optimized for Portuguese, English, multi-column documents, mixed scripts, and complex tables.
- **`OCR-I` (Indic & Handwriting):** Offline vision-language engine tailored for handwritten and printed **Marathi, Hindi, and English** text and structured HTML tables.
- **Digital PDF Fast-Path:** Selectable PDF pages bypass OCR entirely using single-pass **PyMuPDF** geometry extraction and table detection.
- **Strict 1-to-1 Pagination:** Every input page starts on its own page in the exported Word and PDF reports with uniform typography (`12 pt` headings, `10 pt` body and tables).

### Image Preprocessing & Quality
- **Universal Non-Destructive Adaptive Preprocessing:** Automatically handles EXIF orientation, 4-channel alpha images, deskewing, uneven illumination, sticky-tape shadows, dark-mode inversion, faint pencil contrast recovery, and colored stamp/seal suppression without erasing faint handwriting.
- **Deterministic Post-Processing:** Normalizes Unicode NFC, English ligatures, detached Devanagari matras/danda punctuation, broken line-wrap hyphens, stray noise, and standalone LaTeX bullet/arrow markers (e.g., `$\blacktriangleright$` → `▸`, `$\rightarrow$` → `→`) while preserving real math formulas and tables.
- **Table Grid Sanitization & Review Flags:** Unwraps accidental nested HTML, removes meta placeholders/LaTeX hallucinations, collapses repetition loops, and surfaces flagged cells in `grid_review_cells`.
- **Optional Local LLM Correction & Marathi Dictionary:** Toggleable CPU/local-LLM typo correction (auto-skips non-Latin scripts on the Latin model) plus an offline Marathi visual-confusion dictionary corrector.

### ONSK Web Workspace (`/workspace`)
- **Pre-OCR Visual Review:** Preview preprocessed page images before starting extraction (full-screen zoom & download).
- **Split Compare & Double-Click Editing:** Inspect each preprocessed source image side-by-side against extracted text and tables. **Double-click any extracted page text** (or click the edit icon) to correct words manually; saving (`Ctrl+Enter` / **Save**) updates `structured_output.json`, `extracted_text.txt`, **Word (`.docx`)**, and **PDF (`.pdf`)** on disk while preserving all tables.
- **Single-Table Comparison:** Switch cleanly between **`Final`**, **`Original`**, and **`Diff`** (plus unaligned `Candidate` when present) inside each table header with inline cell highlighting.
- **Compact Diagnostic Chips:** Expandable chips for empty pages, low-text pages, and sanitized/flagged table cells.
- **Targeted Exports:** Clean cards for **Word (`.docx`)** and **PDF (`.pdf`)** — plus **Excel (`.xlsx`)** automatically when tables are detected — with a single **Download all** button.
- **Searchable History Drawer:** Filter previous runs by filename, extraction ID, or engine (`OCR-P` / `OCR-I`); reload instantly or **Delete** saved runs with confirmation.
- **Offline Translation:** Translate any extraction during upload or post-OCR (`Original` / `Translated` toggle) using local CPU `CTranslate2` INT8 and Argos language packs.
- **Operational Polish:** Force Stop (including automatic force-stop on page refresh), neutral **`Standby`** status indicator when the engine is intentionally stopped (restarts automatically on next run), live `Connected` refresh, light/dark themes with View Transitions wipe, toast notifications, `tabular-nums` `h:mm:ss` timers, and `Ctrl+Enter` / `Esc` shortcuts.

---

## Architecture

```mermaid
flowchart LR
    UI["ONSK Web Workspace<br/>(/workspace · React + MUI)"] --> API["FastAPI Backend<br/>(backend/api.py :8000)"]
    CLI["CLI / Batch Mode<br/>(cli.py / pipeline.py)"] --> CORE["Extraction Pipeline<br/>(pdf_extractor.py)"]
    API --> CORE
    CORE --> DIG["Digital Fast-Path<br/>(PyMuPDF / digital_pdf_worker.py)"]
    CORE --> PREP["Adaptive Preprocessing<br/>(pdf_to_images.py)"]
    PREP --> ENG{"Engine Selection"}
    ENG -- "OCR-P (vl)" --> VL["PP-DocLayoutV3 + VLM<br/>(vlm_server.py)"]
    ENG -- "OCR-I (indic)" --> IND["Indic VLM<br/>(indic_ocr.py)"]
    DIG --> POST["Layout Sort, Reflow &amp;<br/>Post-Processor"]
    VL --> POST
    IND --> POST
    POST --> OPT["Optional LLM Correction &amp;<br/>Offline Translation"]
    OPT --> EXP["Exporters<br/>(DOCX · PDF · XLSX · TXT · JSON)"]
    EXP --> OUT["backend/outputs/extraction_NNN/"]
```

---

## Supported Inputs & Outputs

| Category | Formats / Details |
| :--- | :--- |
| **Input Files** | `.pdf` (digital, scanned, handwritten, password-protected), `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff` |
| **Primary UI Exports** | Word (`.docx`), Searchable PDF (`.pdf`), and Excel (`.xlsx`, generated & shown when tables are detected) |
| **Additional Job Artifacts** | `extracted_text.txt`, `structured_output.json`, `table_html/` HTML gallery & ZIP, `translations/<lang>/...` |
| **Logs & Telemetry** | `backend/outputs/logs/api_events.jsonl`, `backend/outputs/logs/llama_server.log`, `backend/outputs/ocr_errors.log` |

---

## Repository Structure

```text
Pdf-Extractor-V1/
├── README.md                           # Project overview, setup & operations guide
├── backend/
│   ├── api.py                          # FastAPI server & static /workspace hosting
│   ├── start_server.bat                # Standard local Windows launcher (port 8000)
│   ├── start_server_public.bat         # LAN / tunnel launcher helper
│   ├── pipeline.py                     # Unified orchestration entry point
│   ├── cli.py                          # Command-line & batch runner
│   ├── pdf_extractor.py                # Digital/scanned router & OCR pipeline
│   ├── digital_pdf_worker.py           # Lightweight PyMuPDF digital page worker
│   ├── pdf_to_images.py                # Rasterization & adaptive preprocessing
│   ├── vlm_server.py                   # Managed llama-server lifecycle & Standby state
│   ├── indic_ocr.py                    # Offline OCR-I execution & table-crop support
│   ├── ocr_engines.py                  # Engine registry & display metadata
│   ├── grid_table_ocr.py               # Bordered table OCR & cell sanitizer
│   ├── table_ocr_assist.py             # Handwriting table-assist alignment pass
│   ├── layout_sort.py                  # Column-aware reading order & line reflow
│   ├── post_processor.py               # Deterministic cleanup, LaTeX symbol map & fidelity guards
│   ├── marathi_postprocessor.py        # Offline Marathi visual-confusion corrector
│   ├── llm_corrector.py                # Optional local Ollama/OpenAI-compatible prose corrector
│   ├── translator.py                   # Offline CTranslate2 + Argos translation engine
│   ├── exporters.py                    # DOCX, PDF (Playwright HarfBuzz + fallback), XLSX, HTML
│   ├── diagnostics.py                  # Quality inspection, warnings & telemetry logging
│   ├── requirements.txt                # Pinned Python 3.11 dependencies
│   ├── project_workflow.md             # Detailed technical workflow reference
│   ├── table_export/                   # HTML/Markdown table parsing & merging modules
│   ├── tests/                          # Automated unit & integration suites
│   ├── models/                         # Local GGUF weights (not committed to Git)
│   └── tools/llama_cpp/                # Local llama-server.exe & DLLs (not committed to Git)
└── frontend/
    ├── index.html                      # ONSK title, favicon & initial theme loader
    ├── package.json                    # React 19, MUI 7, Vite 6 scripts
    ├── src/
    │   ├── App.jsx                     # Workspace UI, Split Compare, Editor, History drawer
    │   ├── api.js                      # REST client, force-stop unload beacon, health check
    │   ├── main.jsx                    # ONSK MUI theme & radial dark-mode transition
    │   ├── styles.css                  # Design tokens, header design & responsive layout
    │   ├── selection.js                # Drag/drop & file picker helpers
    │   ├── completionSound.js          # Subtle completion chime
    │   └── assets/                     # Bundled ONSK logo & favicon mark
    └── dist/                           # Production build served by FastAPI at /workspace
```

---

## Windows Setup & Installation

### 1. Prerequisites
- **Windows 10 / 11** (x64)
- **Python 3.11** (with `py` launcher)
- **Node.js 18+** *(only needed if modifying `frontend/src/`; pre-built `frontend/dist/` is included)*

### 2. Python Environment & Dependencies
From PowerShell in the project root:

```powershell
cd backend
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m playwright install chromium
```

### 3. Local Runtime & Model Weights
Model files and runtime binaries are stored locally and excluded from Git:

1. **Inference Engine (`llama-server.exe`):**  
   Download a compatible [Windows `llama.cpp` release](https://github.com/ggml-org/llama.cpp/releases) and extract `llama-server.exe` together with all required DLLs directly into:
   ```text
   backend\tools\llama_cpp\
   ```

2. **`OCR-P` Weights (Required — Default Engine):**  
   Download from [PaddlePaddle/PaddleOCR-VL-1.5-GGUF](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5-GGUF) and place in `backend\models\PaddleOCR-VL-1.5-GGUF\`:
   ```text
   PaddleOCR-VL-1.5.gguf
   PaddleOCR-VL-1.5-mmproj.gguf
   ```

3. **`OCR-I` Weights (Optional — Marathi, Hindi, English & Handwriting):**  
   Place `IndicBlockOCR-Q8_0.gguf` and `mmproj-IndicBlockOCR-Q8_0.gguf` in:
   ```text
   backend\models\indic-ocr-GGUF\
   ```
   When absent, `OCR-I` is automatically disabled in the UI while `OCR-P` continues to work normally.

4. **Offline Translation Packs (Optional):**  
   Install local `CTranslate2` / Argos `.argosmodel` language packs using `backend\setup_translation_models.py` (when present) to enable offline translation.

---

## Running the Application

### Option A — Managed Local Launch (Recommended)
From `backend\`:

```powershell
Remove-Item Env:PADDLEOCR_VL_SERVER_URL -ErrorAction SilentlyContinue
.\start_server.bat
```

Wait until **`Application startup complete`** appears, then open:
- **Web Workspace:** [http://127.0.0.1:8000/workspace](http://127.0.0.1:8000/workspace)
- **Interactive API Docs (Swagger):** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

For CPU-only `llama.cpp` builds, set `$env:PADDLEOCR_LLAMA_NGL = "0"` before launching.

### Option B — External Running `llama-server`
If an OpenAI-compatible `llama-server` is already running externally:

```powershell
curl.exe --noproxy "*" -f http://127.0.0.1:8080/v1/models
$env:PADDLEOCR_VL_SERVER_URL = "http://127.0.0.1:8080/v1"
.\start_server.bat
```

### Option C — CLI / Batch Mode
From `backend\` using the virtual environment:

```powershell
.\venv\Scripts\python.exe cli.py sample_pdfs\sample.pdf --ocr-engine vl
.\venv\Scripts\python.exe cli.py sample_pdfs\sample.pdf --ocr-engine indic
```

---

## Frontend Development

To modify the React UI with live reload (while FastAPI runs on port `8000`):

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Vite serves the dev server at [http://localhost:5173](http://localhost:5173).  
To publish updated frontend assets into FastAPI's `/workspace`:

```powershell
cd frontend
npm.cmd run build
```

> **Windows PowerShell Note:** Use `npm.cmd` instead of `npm` if PowerShell blocks `npm.ps1` via execution policy.

---

## Additional Documentation
- Detailed architecture & internal pipeline stages: [`backend/project_workflow.md`](backend/project_workflow.md)
- Frontend third-party notices: [`frontend/THIRD-PARTY-NOTICES.txt`](frontend/THIRD-PARTY-NOTICES.txt)

---

<div align="center">
  <sub><strong>ONSK — Overseas Network System &amp; Knowledge</strong> · Internal Document Intelligence Platform · Proprietary</sub>
</div>
