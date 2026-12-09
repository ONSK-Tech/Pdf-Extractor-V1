# Pdf-Extractor-V1 — Project Workflow & Tech Stack

## Overview
A **Windows local PDF extraction pipeline** (Intel CPU + Intel UHD Vulkan iGPU) that extracts structured text, layout regions, and tables from digital and scanned/handwritten PDFs using **PyMuPDF** and **PaddleOCR-VL 1.5**, then exports structured JSON, plain text, HTML table galleries, table PNGs, and multi-sheet Excel workbooks.

The backend (`backend/`) provides **two main entry points:**
- **CLI mode** — run `pipeline.py` directly from PowerShell
- **API mode** — start `api.py` via FastAPI + Uvicorn (or `start_server.bat`), upload PDFs via `POST /extract`

---

## Complete Workflow

```mermaid
flowchart TD
    subgraph INPUT["Input Layer"]
        A["PDF File(s)<br/>CLI: pipeline.py"]
        A2["HTTP Upload<br/>API: POST /extract (FastAPI)"]
    end

    subgraph VALIDATE["Step 1: Validation & Page Routing"]
        V["PyMuPDF Load & Auth<br/>Corrupt / 0-page / Password check"]
        V --> R{"Page has >= 50<br/>selectable chars?"}
    end

    subgraph DIGITAL["Digital Fast-Path"]
        D1["_extract_page_via_pymupdf()<br/>Direct text, table &amp; image blocks (0s VLM)"]
    end

    subgraph SCANNED["Scanned / Handwritten Path"]
        B["Rasterize Page (PyMuPDF)<br/>2.0x if embedded images, else 1.5x"]
        B --> PREP["Image Preprocessing (pdf_to_images.py)<br/>Grayscale -> Denoise -> CLAHE -> Deskew"]
        PREP --> C1["Layout Detection (CPU + MKLDNN)<br/>PP-DocLayoutV3 via PaddleX"]
        C1 --> GRP["group_adjacent_text_boxes()<br/>Merge same-column body text"]
        GRP --> VLM["VLM Recognition (PaddleOCR-VL-1.5-0.9B)<br/>Default: llama-cpp-server (Vulkan BF16)<br/>Fallback: Native PaddlePaddle CPU"]
    end

    subgraph PROCESS["Post-Processing"]
        D["Region Extraction<br/>build_regions() -> typed regions"]
        E["Column Detection<br/>detect_columns() (1-3 columns)"]
        F["Reading Order Sort<br/>sort_reading_order() with spanning anchors"]
        G["Table Parsing & Merging<br/>table_export/ (HTML/Markdown -> grid + merges)"]
    end

    subgraph OUTPUT["Output Generation (backend/outputs/)"]
        H1["extracted_text.txt<br/>Plain text + timings"]
        H2["structured_output.json<br/>Full structured JSON"]
        H3["before_after_comparison.txt<br/>Reading order diff (CLI)"]
        H4["table_html/index.html &amp; table_*.html<br/>HTML gallery + Pillow PNGs"]
        H5["table_html/table_render*.png<br/>Playwright Chromium screenshots"]
        H6["excel/<name>_tables.xlsx<br/>Multi-sheet Excel (openpyxl)"]
    end

    A --> V
    A2 --> V
    R -- Yes --> D1
    R -- No --> B
    D1 --> D
    VLM --> D
    D --> E
    E --> F
    F --> G
    G --> H1
    G --> H2
    G --> H3
    G --> H4
    G --> H6
    H4 --> H5
```

---

## Tech Stack at Every Step

| Step | What Happens | Tech / Library |
|------|-------------|---------------|
| **1. PDF Loading & Guard** | Opens PDF, validates magic bytes (API), handles corrupt/0-page PDFs, authenticates passwords (or skips cleanly) | `PyMuPDF` (`fitz`) — `pymupdf==2.1` |
| **1b. Digital vs. Scanned Routing** | Pages with `>= 50` selectable characters bypass VLM via `_extract_page_via_pymupdf()` (extracting text, images, and tables with `find_tables()`); scanned pages enter the VLM path | `PyMuPDF` (`fitz`) |
| **1c. Rasterization** | Scanned pages rendered at `2.0×` zoom (with embedded images) or `1.5×` zoom (text-only scans) | `PyMuPDF` `page.get_pixmap(Matrix(...))` |
| **1d. Image Preprocessing** | Grayscale → `fastNlMeansDenoising` → CLAHE contrast boost → row-projection deskew (`±5°`) | `OpenCV` (`cv2`) + `NumPy` via `pdf_to_images.py` |
| **2a. Layout Detection** | Detects text, titles, tables, figures, headers, footers (`PP-DocLayoutV3`) and merges adjacent same-column text boxes | `PaddleX 3.7.2` + `PaddlePaddle 3.2.1` (CPU + MKLDNN) + `group_adjacent_text_boxes()` |
| **2b. VLM Inference (Default)** | Runs `PaddleOCR-VL-1.5-0.9B` (`BF16` GGUF + `mmproj`) via managed local `llama-server.exe` with Vulkan iGPU offloading (`-ngl 99`, `--temp 0`, `-np 2`) | `llama.cpp` (`b12858` Win Vulkan) + `openai==3.46.0` client |
| **2c. VLM Inference (Fallback)** | Native dynamic-graph CPU inference loaded from `~/.paddlex/official_models/PaddleOCR-VL-1.5/` when `llama-server` is absent or `--vl-backend native` is passed | `paddleocr==3.7.0` + `paddlepaddle==3.2.1` + `safetensors` |
| **3. Region Parsing** | Extracts `type`, `bbox`, `content`, `table_html`, `table_data` into normalized regions | Python (`pipeline.py` — `build_regions()`) |
| **4. Column Detection** | Clusters x-centers of body-text blocks into 1–3 columns (`column 0` for full-width/gutter-crossing blocks) | Python (`pipeline.py` — `detect_columns()`, `assign_columns()`) |
| **5. Reading Order Sort** | Uses spanning blocks as section anchors and sorts columns L→R, top-to-bottom | Python (`pipeline.py` — `sort_reading_order()`) |
| **6. Table Parsing & Merging** | Parses HTML `<table>` / Markdown tables into 2D grids with `rowspan`/`colspan` metadata and merges multi-page continuations | `beautifulsoup4==4.15.0` + `lxml==6.1.3` + `pandas==2.2.3` via `table_export/` |
| **7a. Text & JSON Export** | Writes `extracted_text.txt`, `structured_output.json`, and `before_after_comparison.txt` | Python stdlib (`json`, `pathlib`) |
| **7b. HTML & PNG Export** | Generates styled HTML gallery + Pillow table PNGs (`render_table_to_png`), plus Chromium screenshots via Playwright | `Pillow==12.1.0` + `Playwright==1.65.2` + Chromium |
| **7c. Excel Export** | Writes one worksheet per distinct/merged table with merged cells, numeric coercion, and styled headers | `openpyxl==3.1.5` via `table_export/excel_exporter.py` |
| **API Layer** | Serves `GET /` and `POST /extract`; loads pipeline once in `lifespan`, serializes requests with `Lock`, cleans up `llama-server` on exit | `FastAPI==0.165.0` + `Uvicorn==0.54.0` + `python-multipart==0.0.33` |
| **Progress & Utilities** | CLI progress bar, fuzzy matching for model comparison, legacy `.docx` export | `tqdm`, `rapidfuzz==3.14.6`, `python-docx==1.2.0` |

---

## Full Tech Stack Summary

```
┌──────────────────────────────────────────────────────────────────┐
│                          INPUT LAYER                             │
│  CLI (pipeline.py)  |  HTTP Upload (FastAPI api.py)              │
├──────────────────────────────────────────────────────────────────┤
│                    ROUTING & PREPROCESSING                       │
│  PyMuPDF digital fast-path (>=50 chars)                          │
│  Scanned: PyMuPDF (1.5x/2.0x) → OpenCV (Denoise, CLAHE, Deskew)  │
├──────────────────────────────────────────────────────────────────┤
│                       OCR + VLM LAYER                            │
│  Layout: PP-DocLayoutV3 (PaddleX CPU + MKLDNN) + text grouping   │
│  VLM (Default): llama-server.exe (Vulkan Intel iGPU, BF16 GGUF)  │
│  VLM (Fallback): PaddleOCR-VL 1.5 native (PaddlePaddle CPU)      │
├──────────────────────────────────────────────────────────────────┤
│                       PROCESSING LAYER                           │
│  bbox math, 1–3 column clustering, spanning-anchor reading order │
│  HTML/Markdown table parsing & multi-page continuation merging   │
├──────────────────────────────────────────────────────────────────┤
│                         OUTPUT LAYER                             │
│  JSON | Plain Text | HTML Gallery | Pillow/Playwright PNG | XLSX │
└──────────────────────────────────────────────────────────────────┘
```

---

## Key Design Decisions

| Decision | Why |
|----------|-----|
| **Managed `llama-cpp-server` (Vulkan + BF16 GGUF) as default** | Cuts model init from ~179s to ~39s and OCR inference by ~5.9× on Intel UHD Graphics while keeping unquantized `BF16` precision (no accuracy loss); falls back cleanly to `native` |
| **Hybrid PyMuPDF fast-path** | Digital PDFs with selectable text skip VLM inference completely (`0s` OCR); scanned/handwritten pages still use `PaddleOCR-VL 1.5` |
| **Adjacent text-box grouping** | `group_adjacent_text_boxes()` merges close same-column paragraphs before VLM inference to reduce per-region calls without shrinking resolution |
| **Adaptive render zoom (`2.0×` vs `1.5×`)** | Pages with embedded images render at `2.0×` for detail; text-only scans render at `1.5×` for speed |
| **Binarize OFF in preprocessing** | Adaptive thresholding can erase faint/thin handwriting strokes; grayscale + denoise + CLAHE + deskew preserves strokes |
| **Page batching (`page_batch_size = 2`)** | Keeps peak RAM low on 8 GB laptops |
| **Column-aware sort with spanning anchors** | Full-width titles/headings divide sections; columns inside each section sort L→R, top-to-bottom |
| **Multi-page table continuation merging** | Consecutive pages with matching column counts and header similarity (`>= 0.8`) combine into one Excel sheet without duplicate headers |
| **FastAPI single init + `Lock` + clean teardown** | Pipeline and `llama-server` initialize once at startup, requests serialize safely, and `stop_managed_llama_server()` shuts down `llama-server.exe` on exit / Ctrl+C |

---

## Project File Structure

```
Pdf-Extractor-V1/
├── frontend/                          ← Frontend workspace directory
└── backend/
    ├── pipeline.py                    ← Backwards-compatible facade & CLI wrapper
    ├── vlm_server.py                  ← Managed llama.cpp Vulkan server lifecycle & VL pipeline factory
    ├── layout_sort.py                 ← Geometry normalization, reading-order sort & text box grouping
    ├── exporters.py                   ← Structured JSON, HTML gallery, PNG previews & Excel export
    ├── pdf_extractor.py               ← PDF validation, PyMuPDF digital bypass & OCR orchestration
    ├── diagnostics.py                 ← Request correlation IDs, JSONL telemetry, quality alerts & quarantine
    ├── cli.py                         ← CLI entrypoint (`python cli.py` / `python pipeline.py`)
    ├── api.py                         ← FastAPI server (/, /health, /extract, /diagnostics/logs, /feedback)
    ├── pdf_to_images.py               ← Image preprocessing (grayscale, denoise, CLAHE, deskew)
    ├── start_server.bat               ← One-click Windows API server launcher
    ├── requirements.txt               ← Pinned Python dependencies
    ├── project_workflow.md            ← This file
    ├── .gitignore                     ← Ignores venv, caches, outputs, models, tools
    ├── table_export/                  ← Table parsing, multi-page merging & Excel export
    │   ├── __init__.py
    │   ├── html_parser.py             ← HTML <table> → 2D grid, DataFrame & CellMerge ranges
    │   ├── table_merger.py            ← Multi-page table continuation merger
    │   └── excel_exporter.py          ← openpyxl multi-sheet workbook generator
    ├── tools/
    │   └── llama_cpp/                 ← Local llama.cpp Windows Vulkan binaries (git-ignored)
    │       └── llama-server.exe
    ├── models/
    │   └── PaddleOCR-VL-1.5-GGUF/     ← Official BF16 GGUF + mmproj weights (git-ignored)
    │       ├── PaddleOCR-VL-1.5.gguf
    │       ├── PaddleOCR-VL-1.5-mmproj.gguf
    │       └── chat_template.jinja
    ├── sample_pdfs/                   ← Sample PDFs for testing
    ├── batch_test.py                  ← Batch CLI runner over sample_pdfs/
    ├── compare_models.py              ← PP-OCRv6 Medium vs PaddleOCR-VL 1.5 CER/WER benchmark
    ├── run_ocr.py                     ← Legacy Word (.docx) export script
    ├── test_api.py                    ← HTTP test script for api.py
    ├── test_robustness.py             ← Corrupt, 0-page, encrypted & page-range tests
    ├── test_html_parser.py            ← Unit tests for table_export.html_parser
    ├── test_table_merger.py           ← Unit tests for table_export.table_merger
    ├── test_excel_exporter.py         ← Unit tests for table_export.excel_exporter
    ├── test_e2e_multitable_multipage.py ← E2E multi-table & multi-page Excel test
    └── outputs/                       ← Generated outputs (auto-created)
        ├── extracted_text.txt         ← Latest run's extracted text mirror
        ├── ocr_errors.log
        ├── logs/
        │   ├── api_events.jsonl
        │   ├── llama_server.log
        │   └── feedback.jsonl
        ├── failed_jobs/
        │   └── <request_id>/          ← Quarantined failing PDF + error.json
        └── extraction_001/            ← Sequential per-run directory (001, 002, ...)
            ├── structured_output.json
            ├── extracted_text.txt
            ├── before_after_comparison.txt
            ├── excel/
            │   └── <name>_tables.xlsx
            └── table_html/
                ├── index.html
                ├── table_<name>_p<page>_r<id>.html
                ├── table_render.png
                └── table_render_<name>_p<page>_r<id>.png
```

---

## Entry Points & Configuration

### CLI Mode (from `backend/`)
```powershell
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
.\venv\Scripts\Activate.ps1

# Single PDF (auto-uses llama-cpp-server when available)
python pipeline.py sample_pdfs\sample3.pdf

# Page range + password + Playwright gallery screenshot
python pipeline.py doc.pdf --pages 1-5,8 --password secret --screenshot

# Force native PaddlePaddle CPU engine (or point to an external llama-server)
python pipeline.py sample_pdfs\sample3.pdf --vl-backend native
python pipeline.py sample_pdfs\sample3.pdf --vl-backend llama-cpp-server --vl-server-url http://127.0.0.1:8080/v1

# Custom JSON output path / disable Excel export
python pipeline.py paper.pdf --out outputs\my_output.json --no-excel
```

### Environment Variables
| Variable | Default | Purpose |
|---|---|---|
| `PADDLEOCR_VL_BACKEND` | `llama-cpp-server` | `llama-cpp-server` (default, strict), `auto`, or `native` |
| `PADDLEOCR_VL_SERVER_URL` | unset | External OpenAI-compatible `llama-server` `/v1` URL |
| `PADDLEOCR_VL_CONCURRENCY` | `1` | Concurrent slots (`-np`) & `vl_rec_max_concurrency` (`1` avoids Vulkan iGPU TDR resets) |
| `PADDLEOCR_LLAMA_PORT` | `8080` | Preferred local port for managed `llama-server.exe` |
| `PADDLEOCR_LLAMA_NGL` | `99` | GPU layers offloaded via Vulkan (`0` = CPU-only in `llama.cpp`) |
| `PADDLEOCR_CPU_THREADS` | auto (`4`–`6`) | CPU thread count for PaddlePaddle / `llama-server` |
| `PADDLEOCR_SAVE_FAILED_PDFS` | `1` | Copy failing PDFs into `outputs/failed_jobs/<request_id>/` for replay |
| `PADDLEOCR_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins for deployed frontend |

### API Mode (from `backend/`)
```powershell
# Option 1 — Double-click
start_server.bat

# Option 2 — Terminal
.\venv\Scripts\Activate.ps1
python api.py
```

| Method | URL | Description |
|---|---|---|
| `GET` | `http://127.0.0.1:8000/` | Basic status check |
| `GET` | `http://127.0.0.1:8000/workspace` | Bundled React/Vite UI (when built in `frontend/dist`) |
| `GET` | `http://127.0.0.1:8000/health` | Deep health check (VLM server readiness, model loaded, storage writable; `?recover=true` restarts dead `llama-server`) |
| `POST` | `http://127.0.0.1:8000/inspect` | Fast preflight PDF/image inspection returning `page_count`, `password_protected`, and `file_type` |
| `GET` | `http://127.0.0.1:8000/progress/{token}` | Live per-page extraction progress & fraction for active frontend uploads |
| `POST` | `http://127.0.0.1:8000/progress/{token}/stop` | Request cancellation of an active upload extraction |
| `POST` | `http://127.0.0.1:8000/extract` | Upload PDF or image (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`) + optional `password` / `progress_token` |
| `GET` | `http://127.0.0.1:8000/downloads/{path}` | Download generated Word (`.docx`), PDF (`.pdf`), TXT, JSON, Excel, PNG, or HTML gallery ZIP exports |
| `GET` | `http://127.0.0.1:8000/diagnostics/logs` | View structured API events, `ocr_errors.log`, `llama_server.log` tail, feedback & quarantined jobs |
| `POST` | `http://127.0.0.1:8000/feedback` | Submit frontend user issue reports tied to a `request_id` |
| `GET` | `http://127.0.0.1:8000/docs` | Swagger UI |

### Tests & Utilities (from `backend/`)
```powershell
python test_robustness.py
python test_html_parser.py
python test_table_merger.py
python test_excel_exporter.py
python test_api.py sample_pdfs\sample3.pdf --save
python batch_test.py
```

---

## Output Files (in `backend/outputs/extraction_NNN/`)

Each extraction creates a sequential folder (`extraction_001/`, `extraction_002/`, ...) so previous runs are never overwritten:

| File | Generated by | Description |
|------|-------------|-------------|
| `extraction_NNN/extracted_text.txt` | CLI + API | Human-readable plain text in reading order with timings |
| `outputs/extracted_text.txt` | CLI + API | Convenience mirror of the latest run's extracted text |
| `extraction_NNN/structured_output.json` | CLI + API | Full structured extraction with layout, regions, and timings |
| `extraction_NNN/before_after_comparison.txt` | CLI | Model's raw region order vs column-aware reading order |
| `extraction_NNN/table_html/index.html` | CLI + API | HTML gallery of all extracted tables |
| `extraction_NNN/table_html/table_<name>_p<page>_r<id>.html` | CLI + API | Standalone HTML file per table |
| `extraction_NNN/table_html/table_render_<name>_p<page>_r<id>.png` | CLI (Pillow) + API (Playwright) | Per-table PNG image |
| `extraction_NNN/table_html/table_render.png` | CLI (`--screenshot`) | Playwright screenshot of `table_html/index.html` |
| `extraction_NNN/excel/<name>_tables.xlsx` | CLI + API | Multi-sheet Excel workbook (one sheet per distinct/merged table) |
| `outputs/ocr_errors.log` | CLI + API | Central warning/error log for skipped, password-protected, 0-page, or corrupt PDFs |
| `outputs/logs/api_events.jsonl` | API | Structured per-request telemetry events keyed by `request_id` |
| `outputs/logs/llama_server.log` | VLM Server | Persistent `llama-server.exe` stdout/stderr log |
