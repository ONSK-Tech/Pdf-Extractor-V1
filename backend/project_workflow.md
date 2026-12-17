# Pdf-Extractor-V1 — Project Workflow & Tech Stack

## Overview
A **Windows local PDF & image extraction workspace** (Intel CPU + Vulkan iGPU) that extracts structured text, layout regions, and tables from digital PDFs, scanned/handwritten PDFs, and document images using **PyMuPDF**, **PaddleOCR-VL 1.5**, optional local **Ollama LLM post-correction** (`qwen2.5:1.5b`), **dual offline neural machine translation** (**CTranslate2 INT8 OPUS-MT `roa-en`** + **Argos `.argosmodel` runtime** with `py3langid` detection), and a bundled **React + Material UI + Vite** frontend.

The project provides **three ways to run:**
- **Web Workspace (`/workspace`)** — bundled React/Vite UI served directly by `api.py` (or Vite dev server on `http://localhost:5173`) with live extraction, saved-extraction reload, and post-OCR language conversion
- **API mode (`api.py`)** — FastAPI + Uvicorn server (`start_server.bat`) with `/inspect`, `/extract`, `/translate`, `/extractions`, `/languages`, `/progress/{token}`, `/downloads/{path}`, `/diagnostics/logs`, and `/feedback`
- **CLI mode (`cli.py` / `pipeline.py`)** — batch or single-file extraction (with `--llm-correct`, `--translate`, and `--source-lang`) directly from PowerShell

---

## Complete Workflow

```mermaid
flowchart TD
    subgraph INPUT["Input Layer (PDFs & Images)"]
        A["CLI: cli.py / pipeline.py<br/>.pdf, .png, .jpg, .webp, .bmp, .tif"]
        A2["Web UI (/workspace) &amp; API<br/>POST /inspect + POST /extract"]
    end

    subgraph VALIDATE["Step 1: Validation & Input Routing"]
        V{"Is input an<br/>image file?"}
        V2["PyMuPDF Load & Auth<br/>Corrupt / 0-page / Password check"]
        R{"Page has >= 50<br/>selectable chars?"}
        IMG["_prepare_image_for_ocr()<br/>EXIF + RGB + preprocess"]
    end

    subgraph DIGITAL["Digital Fast-Path"]
        D1["_extract_page_via_pymupdf()<br/>Geometry-aware paragraph reflow,<br/>find_tables() &amp; image blocks (0s VLM)"]
    end

    subgraph SCANNED["Scanned / Handwritten & Image Path"]
        B["Rasterize Page (PyMuPDF)<br/>2.0x if embedded images, else 1.5x"]
        B --> PREP["Image Preprocessing (pdf_to_images.py)<br/>Grayscale -> Denoise -> CLAHE -> Deskew"]
        PREP --> C1["Layout Detection (CPU + MKLDNN)<br/>PP-DocLayoutV3 via PaddleX"]
        C1 --> GRP["group_adjacent_text_boxes()<br/>Merge close same-column prose blocks"]
        GRP --> VLM["VLM Recognition (PaddleOCR-VL-1.5-0.9B)<br/>Default: llama-cpp-server (Vulkan BF16)<br/>Mid-PDF auto-recovery + CPU fallback"]
    end

    subgraph PROCESS["Post-Processing & Reflow"]
        D["build_regions()<br/>normalize labels + table grids"]
        E["detect_columns() + sort_reading_order()<br/>1-3 columns with spanning anchors"]
        F["clean_and_reflow_regions()<br/>Drop PAGE No./DATE// &amp; date-time chrome;<br/>unwrap lines &amp; merge split paragraphs"]
        LLM{"Optional LLM Correction<br/>(--llm-correct / toggle ON)<br/>OCR pages only?"}
        L1["llm_corrector.py (qwen2.5:1.5b)<br/>Prose only, context-word fixes,<br/>heading preservation, 0.75..1.25 guard + stats"]
        G["Table Parsing & Merging<br/>table_export/ (HTML/Markdown -> grid + merges)"]
        TR{"Optional Offline Translation<br/>(--translate / target_language / POST /translate)?"}
        T1["translator.py (CPU CTranslate2 + py3langid)<br/>Romance->en: opus-mt-roa-en (INT8)<br/>Other pairs & 1-hop pivots: .argosmodel"]
    end

    subgraph OUTPUT["Output Generation (backend/outputs/extraction_NNN/)"]
        H1["extracted_text.txt<br/>(&amp; outputs/extracted_text.txt mirror)"]
        H2["structured_output.json<br/>Full structured JSON"]
        H3["doc_extracted.docx &amp; doc_extracted.pdf<br/>Word + Searchable PDF (API, Unicode fonts)"]
        H4["table_html/ &amp; doc_table_html.zip<br/>HTML gallery + PNGs"]
        H5["excel/doc_tables.xlsx<br/>Multi-sheet Excel (openpyxl)"]
        H6["translations/&lt;lang&gt;/<br/>Translated TXT, JSON, DOCX, PDF, Excel &amp; HTML"]
    end

    A --> V
    A2 --> V
    V -- Yes --> IMG
    IMG --> PREP
    V -- No --> V2
    V2 --> R
    R -- Yes --> D1
    R -- No --> B
    D1 --> D
    VLM --> D
    D --> E
    E --> F
    F --> LLM
    LLM -- Yes --> L1
    LLM -- No --> G
    L1 --> G
    G --> TR
    TR -- Yes --> T1
    TR -- No --> H1
    TR -- No --> H2
    TR -- No --> H3
    TR -- No --> H4
    TR -- No --> H5
    T1 --> H1
    T1 --> H2
    T1 --> H3
    T1 --> H4
    T1 --> H5
    T1 --> H6
```

---

## Tech Stack at Every Step

| Step | What Happens | Tech / Library |
|------|-------------|---------------|
| **1. Input & Validation** | Accepts PDFs (magic bytes, corrupt/0-page/password checks) and images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`) via `POST /inspect` and `POST /extract`; writes uploads & intermediate page images strictly under a dedicated git-ignored temp folder using `uuid.uuid4().hex` + validated lowercase extensions (`pathlib.Path.resolve()` containment), deletes them in `try ... finally` unless `DEBUG_KEEP_TEMP=true`, and preserves sanitized display/export filenames | `PyMuPDF` (`pymupdf==2.1`) + `Pillow==12.1.0` |
| **1b. Digital vs. Scanned Routing** | PDF pages with `>= 50` selectable characters bypass VLM via `_extract_page_via_pymupdf()` (extracting geometry-reflowed paragraphs, images, and `find_tables()` tables in 0s VLM); scanned pages and images enter OCR | `PyMuPDF` (`fitz`) |
| **1c. Rasterization** | Scanned PDF pages rendered at `2.0×` zoom (with embedded images) or `1.5×` zoom (text-only scans) with `page_batch_size = 1` for low peak RAM | `PyMuPDF` `page.get_pixmap(Matrix(...))` |
| **1d. Image Preprocessing** | EXIF auto-orient & alpha flattening (images), grayscale → `fastNlMeansDenoising` → CLAHE contrast boost → row-projection deskew (`±5°`, binarize OFF) | `OpenCV` (`cv2==4.10.0.84`) + `NumPy==2.3.5` via `pdf_to_images.py` |
| **2a. Layout Detection** | Detects text, titles, tables, figures, headers, footers (`PP-DocLayoutV3`) and groups adjacent same-column text boxes (`max_group_pixels=450000`) | `PaddleX==3.7.2` + `PaddlePaddle==3.2.1` (CPU + MKLDNN) |
| **2b. VLM Inference & Recovery** | Runs `PaddleOCR-VL-1.5-0.9B` (`BF16` GGUF + `mmproj`) via managed `llama-server.exe` (`-ngl 99`, `--temp 0`, `-np 1`), with mid-PDF Vulkan `ErrorDeviceLost` detection and automatic CPU (`ngl=0`) recovery; falls back to native CPU if `--vl-backend native`/`auto` | `llama.cpp` + `openai==3.46.0` (`vlm_server.py`) |
| **3. Column & Reading Order** | Extracts normalized region metadata (`build_regions()`), clusters x-centers into 1–3 columns (`detect_columns()`), and sorts sections L→R, top-to-bottom (`sort_reading_order()`) | Python (`layout_sort.py`) |
| **4. Chrome Filter & Paragraph Reflow** | Removes standalone `PAGE No.`, `DATE / /`, typed date/time stamps & `[NUMBER]` chrome; unwraps mid-sentence line wraps & merges split same-column prose (`clean_and_reflow_regions()`) | Python (`layout_sort.py` + `pdf_extractor.py`) |
| **5. OCR Post-Processing & Optional LLM** | Always runs `<1ms` deterministic regex cleanup (`preprocess_ocr_text()`: line-wrap hyphens, trailing syllable echoes, stray `|~^` symbols, false punctuation spacing & bullet normalization) on OCR prose; when `enable_llm_correction=True`, adds context-aware, domain-term repair (for example ACF/PACF, AR/MA and lag terms when time-series context is clear) via local Ollama (`qwen2.5:1.5b` default), enforces `validate_fidelity()` (length ratio + numeric/date/currency token preservation) with automatic regex fallback, skips tables/digital pages, and logs stats to `api_events.jsonl` & `diagnostics` | `post_processor.py` + `llm_corrector.py` (`requests==2.34.2`) |
| **5b. Optional Offline Translation** | When `--translate` / `target_language` is set (or post-OCR via `POST /translate`), auto-detects source language via `py3langid`, routes Romance (`pt/es/fr/it/ro/ca/gl`) → `en` to `opus-mt-roa-en-ct2` (CTranslate2 INT8) and other pairs/pivots to local `.argosmodel` archives on CPU; preserves `#` headings, multi-word ALL-CAPS headings, URLs/numbers, HTML figure tags, `<br/>`, and `colspan`/`rowspan` table merges | `ctranslate2==4.9.2`, `sentencepiece==0.2.0`, `py3langid==0.4.0`, `minisbd==0.9.5`, `sacremoses==0.1.1` (`translator.py`) |
| **6. Table Parsing & Merging** | Parses HTML `<table>` / Markdown tables into 2D grids with `rowspan`/`colspan` merges and combines multi-page continuation tables | `beautifulsoup4==4.15.0` + `lxml==6.1.3` + `pandas==2.2.3` via `table_export/` |
| **7. Exports & Telemetry** | Generates TXT, structured JSON, multi-sheet Excel (`openpyxl`), styled HTML gallery + Pillow PNGs / Playwright Chromium screenshots, API Word (`.docx` with `Nirmala UI` Complex Script fonts for Indic/non-Latin scripts) & searchable PDF (`.pdf`) reports (via Playwright Chromium DirectWrite/HarfBuzz shaping for Indic/extended-Unicode scripts, or `PyMuPDF Story`), plus per-request JSONL telemetry & quarantined failed jobs | `openpyxl==3.1.5`, `python-docx==1.2.0`, `PyMuPDF Story`, `Playwright==1.65.2`, `diagnostics.py` |
| **8. API & Frontend Workspace** | FastAPI + Uvicorn server with live per-page `/progress/{token}` polling, stop cancellation, `/languages`, `/extractions`, `/translate`, `/downloads/{path}`, and bundled React 19 + MUI 7 + Vite 6 workspace at `/workspace` (with saved-extraction loader, Convert button, and Original/Translated toggle) | `FastAPI==0.165.0`, `starlette==1.10.0`, `pydantic==2.14.2`, `Uvicorn==0.54.0`, `React 19.1`, `MUI 7.3`, `Vite 6.4` |

---

## Key Design Decisions

| Decision | Why |
|----------|-----|
| **Managed `llama-cpp-server` (`ngl=99`, `-np 1`) + auto recovery** | Accelerates model init and inference on Intel Vulkan iGPU while preventing concurrent slot timeouts; mid-PDF `ErrorDeviceLost` triggers clean restart and `ngl=0` CPU fallback so large 20–40+ page PDFs still finish |
| **Hybrid PyMuPDF fast-path + line geometry reflow** | Digital PDFs skip VLM OCR (`0s` VLM) and use exact bounding boxes to separate wrapped lines from real paragraph gaps |
| **Page-chrome/date-time cleanup & paragraph reflow** | Removes repetitive notebook headers (`PAGE No.`, `DATE / /`) and margin timestamps while joining accidental mid-sentence breaks without touching real dates in body prose or tables |
| **Always-on regex OCR cleanup + optional LLM (`OFF` by default)** | `post_processor.py` runs `<1ms` regex cleanup (`preprocess_ocr_text()`) on all OCR prose; optional `qwen2.5:1.5b` LLM repair (`enable_llm_correction=True`, `temperature=0.1` via post-processor) enforces `validate_fidelity()` (0.70–1.35× ratio + numeric/date/currency token preservation) and skips tables/digital pages, failing over to regex-cleaned OCR within `<=3s` connect timeout |
| **Dual offline translation (`CTranslate2 INT8` + `.argosmodel`, no `torch`/`stanza`)** | Delivers fast CPU translation (`pt/es/fr/it/ro -> en` specialist + `en<->pt`/`en<->hi` Argos packs & 1-hop pivots) without PyTorch DLL bloat, imports `ctranslate2` before `paddle` for Windows OpenMP safety, caches original OCR cleanly in `extraction_NNN/`, and writes converted deliverables under `translations/<lang>/` |
| **Unicode font shaping for non-Latin Word/PDF/PNG exports** | Binds `Nirmala UI` Complex Script fonts (`w:cs`) in `.docx`, routes extended-Unicode PDF reports through Playwright Chromium `page.pdf()` (HarfBuzz/DirectWrite shaping + valid ToUnicode maps, falling back to `PyMuPDF Story` with `Nirmala.ttc`), and uses `Nirmala.ttc` in `Pillow` PNGs so Indic/Hindi exports render and copy cleanly without missing `□` glyphs |
| **Sequential `outputs/extraction_NNN/` folders** | Each API/CLI extraction allocates an isolated numbered folder so prior results are never overwritten |
| **Bundled React UI at `/workspace`** | Building `frontend/dist` (with `sourcemap: false`) lets FastAPI serve both the web workspace and backend API from a single `http://127.0.0.1:8000` server (with no Node process required at runtime) |

---

## Project File Structure

```
Pdf-Extractor-V1/
├── frontend/                          ← React + Material UI + Vite workspace
│   ├── index.html
│   ├── package.json                   ← React 19, MUI 7, Vite 6
│   ├── vite.config.js                 ← Dev proxy & manual chunking (`base: './'`)
│   ├── dist/                          ← Built static assets served at /workspace
│   └── src/
│       ├── main.jsx                   ← Theme & root mount
│       ├── App.jsx                    ← Multi-file upload, LLM/translation selectors, blank-until-selected saved loader, Convert controls & Original/Translated toggle
│       ├── api.js                     ← /health, /languages, /extractions, /inspect, /extract, /translate, /progress/{token} client
│       ├── selection.js               ← Drag/drop & file picker helpers (PDF + images)
│       ├── completionSound.js         ← Web Audio chime on completion
│       └── styles.css                 ← Responsive workspace layout
└── backend/
    ├── pipeline.py                    ← Backwards-compatible facade re-exporting all core modules
    ├── vlm_server.py                  ← Managed llama.cpp Vulkan server lifecycle, health & GPU->CPU recovery
    ├── layout_sort.py                 ← Region normalization, column sort, chrome filter & paragraph reflow
    ├── post_processor.py              ← Deterministic OCR regex cleanup, numeric/ratio fidelity validator & repair coordinator
    ├── llm_corrector.py               ← Optional local OpenAI-compatible LLM OCR post-correction
    ├── translator.py                  ← Offline CTranslate2 (OPUS-MT roa-en INT8 + Argos) translation & py3langid detection
    ├── setup_translation_models.py    ← One-time downloader/converter for OPUS-MT, Argos pairs & MiniSBD models
    ├── exporters.py                   ← TXT, JSON, HTML gallery, PNGs, Playwright, Excel, DOCX & Unicode PDF exporters
    ├── pdf_extractor.py               ← PDF/image validation, PyMuPDF digital bypass & OCR orchestration
    ├── diagnostics.py                 ← Sequential extraction_NNN allocator, JSONL telemetry, quality & quarantine
    ├── cli.py                         ← CLI entrypoint (`python cli.py` / `python pipeline.py`)
    ├── api.py                         ← FastAPI server (/workspace, /health, /languages, /extractions, /inspect, /extract, /translate, /downloads)
    ├── pdf_to_images.py               ← Image preprocessing (grayscale, denoise, CLAHE, deskew)
    ├── start_server.bat               ← One-click Windows API server launcher
    ├── requirements.txt               ← Pinned Python dependencies
    ├── project_workflow.md            ← This file
    ├── README.md                      ← Setup & usage documentation
    ├── .gitignore                     ← Ignores venv, caches, outputs, models, tools
    ├── table_export/                  ← Table parsing, multi-page merging & Excel export
    │   ├── __init__.py
    │   ├── html_parser.py             ← HTML <table> -> 2D grid, DataFrame & CellMerge ranges
    │   ├── table_merger.py            ← Multi-page table continuation merger
    │   └── excel_exporter.py          ← openpyxl multi-sheet workbook generator
    ├── tools/
    │   └── llama_cpp/                 ← Local llama.cpp Windows Vulkan binaries (git-ignored)
    │       └── llama-server.exe
    ├── models/                        ← Git-ignored local AI weights & offline language packs
    │   ├── PaddleOCR-VL-1.5-GGUF/     ← Official BF16 GGUF + mmproj weights
    │   │   ├── PaddleOCR-VL-1.5.gguf
    │   │   ├── PaddleOCR-VL-1.5-mmproj.gguf
    │   │   └── chat_template.jinja
    │   ├── translation/
    │   │   └── opus-mt-roa-en-ct2/    ← CTranslate2 INT8 model (pt/es/fr/it/ro/ca/gl -> en)
    │   ├── argos_packages/            ← Extracted .argosmodel packs (pt<->en, en<->hi, ...)
    │   └── minisbd/                   ← Offline ONNX sentence splitters (en, pt, hi, es, fr, ...)
    ├── sample_pdfs/                   ← Sample PDFs for testing
    ├── batch_test.py                  ← Batch CLI runner over sample_pdfs/
    ├── compare_models.py              ← PP-OCRv6 vs PaddleOCR-VL 1.5 CER/WER benchmark
    ├── run_ocr.py                     ← Standalone Word (.docx) export script
    ├── tests/                         ← Automated test suites
    │   ├── test_api.py                ← Live HTTP test script for api.py
    │   ├── test_post_processor.py     ← Regex cleanup, numeric/ratio fidelity, table safety, offline fallback & Devanagari export tests
    │   ├── test_translation.py        ← Offline dual translation, table & /translate API suite
    │   ├── test_diagnostics.py        ← Observability, recovery, image, LLM & paragraph reflow suite
    │   ├── test_robustness.py         ← Corrupt, 0-page, encrypted & page-range tests
    │   ├── test_html_parser.py        ← Unit tests for table_export.html_parser
    │   ├── test_table_merger.py       ← Unit tests for table_export.table_merger
    │   ├── test_excel_exporter.py     ← Unit tests for table_export.excel_exporter
    │   └── test_e2e_multitable_multipage.py ← E2E multi-table & multi-page Excel test (requires column122 fixture)
    └── outputs/                       ← Generated outputs (auto-created)
        ├── extracted_text.txt         ← Latest run's extracted text mirror
        ├── ocr_errors.log
        ├── logs/
        │   ├── api_events.jsonl
        │   ├── llama_server.log
        │   └── feedback.jsonl
        ├── failed_jobs/
        │   └── <request_id>/          ← Quarantined failing upload + error.json
        └── extraction_001/            ← Sequential per-run directory (001, 002, ...)
            ├── structured_output.json
            ├── extracted_text.txt
            ├── before_after_comparison.txt  (CLI)
            ├── <name>_extracted.docx  (API)
            ├── <name>_extracted.pdf   (API)
            ├── <name>_table_html.zip  (API, when tables exist)
            ├── excel/
            │   └── <name>_tables.xlsx
            ├── table_html/
            │   ├── index.html
            │   ├── table_<name>_p<page>_r<id>.html
            │   ├── table_render.png
            │   └── table_render_<name>_p<page>_r<id>.png
            └── translations/          ← Optional translated bundles per language (`en/`, `pt/`, `hi/`, ...)
                └── <lang>/
                    ├── structured_output.json
                    ├── extracted_text.txt
                    ├── <name>_extracted.docx
                    ├── <name>_extracted.pdf
                    ├── <name>_table_html.zip
                    ├── excel/
                    └── table_html/
```

---

## Entry Points & Configuration

### CLI Mode (from `backend/`)
```powershell
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
.\venv\Scripts\Activate.ps1

# Single PDF or image (auto-uses llama-cpp-server)
python cli.py sample_pdfs\sample3.pdf
python cli.py scan_note.png

# With optional local LLM OCR post-correction (requires Ollama running)
python cli.py scan.pdf --llm-correct

# With optional offline translation (CTranslate2 OPUS-MT / Argos)
python cli.py portuguese_doc.pdf --translate en --source-lang auto

# Download/check offline translation language models
python setup_translation_models.py --status
python setup_translation_models.py --pairs pt-en en-pt en-hi hi-en de-en

# Page range + password + Playwright gallery screenshot
python cli.py doc.pdf --pages 1-5,8 --password secret --screenshot

# Force native PaddlePaddle CPU engine (or point to an external llama-server)
python cli.py sample_pdfs\sample3.pdf --vl-backend native
python cli.py sample_pdfs\sample3.pdf --vl-backend llama-cpp-server --vl-server-url http://127.0.0.1:8080/v1

# Custom JSON output path / disable Excel export
python cli.py paper.pdf --out outputs\my_output.json --no-excel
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
| `PADDLEOCR_SAVE_FAILED_PDFS` | `1` | Copy failing uploads into `outputs/failed_jobs/<request_id>/` for replay |
| `PADDLEOCR_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins for deployed frontend |
| `LLM_CORRECTOR_URL` | `http://localhost:11434/v1/chat/completions` | Local/remote OpenAI-compatible endpoint for optional OCR post-correction |
| `LLM_CORRECTOR_MODEL` | `qwen2.5:1.5b` | Model name sent to the LLM correction endpoint |
| `LLM_CORRECTOR_TIMEOUT` | `120.0` | HTTP request timeout in seconds per correction call |
| `LLM_CORRECTOR_API_KEY` | unset | Optional `Bearer` token header when pointing `LLM_CORRECTOR_URL` to a cloud endpoint |
| `PADDLEOCR_OPUS_ROA_EN_DIR` | `backend/models/translation/opus-mt-roa-en-ct2` | Path to CTranslate2 INT8 OPUS-MT Romance → English directory |
| `ARGOS_PACKAGES_DIR` | `backend/models/argos_packages` | Path to local extracted `.argosmodel` directories |
| `PADDLEOCR_MINISBD_DIR` | `backend/models/minisbd` | Path to cached MiniSBD `.onnx` sentence-splitting models |
| `PADDLEOCR_TRANSLATE_THREADS` | auto (`min(4, cpu)`) | Intra-thread CPU count for CTranslate2 translation |
| `PADDLEOCR_TRANSLATE_INTER_THREADS` | `1` | Inter-thread worker count for CTranslate2 translation |

### API & Frontend Modes (from `backend/` & `frontend/`)
```powershell
# Backend API + bundled React workspace (http://127.0.0.1:8000/workspace)
.\start_server.bat
# Or: .\venv\Scripts\python.exe api.py

# Optional frontend development mode / rebuilding frontend/dist
cd ..\frontend
npm run dev      # http://localhost:5173 (proxies API to 127.0.0.1:8000)
npm run build    # Updates frontend/dist served at /workspace
```

| Method | URL | Description |
|---|---|---|
| `GET` | `http://127.0.0.1:8000/` | Basic status check |
| `GET` | `http://127.0.0.1:8000/workspace` | Bundled React/Vite UI (`frontend/dist`) |
| `GET` | `http://127.0.0.1:8000/health` | Deep health check (VLM server readiness, model loaded, storage writable; `?recover=true` restarts dead `llama-server`) |
| `GET` | `http://127.0.0.1:8000/languages` | List installed offline translation models (`opus_roa_en_ready`), `installed_pairs`, and selectable `source_languages` / `target_languages` |
| `GET` | `http://127.0.0.1:8000/extractions` | List recent saved `extraction_NNN` folders with filenames, page counts, and existing translations |
| `GET` | `http://127.0.0.1:8000/extractions/{id}` | Load a previously extracted document (`structured_output.json`) and its original downloads without re-running OCR |
| `POST` | `http://127.0.0.1:8000/inspect` | Preflight PDF/image check returning `page_count`, `password_protected`, and `file_type` |
| `GET` | `http://127.0.0.1:8000/progress/{token}` | Live per-page extraction/translation progress & fraction for active uploads |
| `POST` | `http://127.0.0.1:8000/progress/{token}/stop` | Request cancellation of an active upload extraction |
| `POST` | `http://127.0.0.1:8000/extract` | Upload PDF or image + optional `password`, `progress_token`, `enable_llm_correction`, `target_language`, and `source_language` |
| `POST` | `http://127.0.0.1:8000/translate` | Translate a saved `extraction_NNN` offline into `target_language` (`{"extraction_id", "target_language", "source_language"}`) and write translated exports |
| `GET` | `http://127.0.0.1:8000/downloads/{path}` | Download Word (`.docx`), PDF (`.pdf`), TXT, JSON, Excel, PNG, or HTML gallery ZIP exports (including `translations/<lang>/...`) |
| `GET` | `http://127.0.0.1:8000/diagnostics/logs` | View structured API events, `ocr_errors.log`, `llama_server.log` tail, feedback & quarantined jobs |
| `POST` | `http://127.0.0.1:8000/feedback` | Submit frontend user issue reports tied to a `request_id` |
| `GET` | `http://127.0.0.1:8000/docs` | Swagger UI |

### Tests & Utilities (from `backend/`)
```powershell
python tests\test_translation.py
python tests\test_diagnostics.py
python tests\test_robustness.py
python tests\test_html_parser.py
python tests\test_table_merger.py
python tests\test_excel_exporter.py
python tests\test_api.py sample_pdfs\sample3.pdf --save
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
| `extraction_NNN/<name>_extracted.docx` | API | Formatted Word report with headings, paragraphs & tables |
| `extraction_NNN/<name>_extracted.pdf` | API | Searchable PDF report rendered via PyMuPDF `Story` |
| `extraction_NNN/<name>_table_html.zip` | API | Zipped HTML gallery + PNG table renders (when tables > 0) |
| `extraction_NNN/before_after_comparison.txt` | CLI | Model's raw region order vs column-aware reading order |
| `extraction_NNN/table_html/index.html` | CLI + API | HTML gallery of all extracted tables |
| `extraction_NNN/table_html/table_<name>_p<page>_r<id>.html` | CLI + API | Standalone HTML file per table |
| `extraction_NNN/table_html/table_render_<name>_p<page>_r<id>.png` | CLI (Pillow) + API (Playwright) | Per-table PNG image |
| `extraction_NNN/table_html/table_render.png` | CLI (`--screenshot`) | Playwright screenshot of `table_html/index.html` |
| `extraction_NNN/excel/<name>_tables.xlsx` | CLI + API | Multi-sheet Excel workbook (one sheet per distinct/merged table) |
| `extraction_NNN/translations/<lang>/...` | CLI + API | Translated TXT, JSON, DOCX, PDF, Excel, HTML & table PNG deliverables (`POST /translate`, `target_language`, or `--translate`) |
| `outputs/ocr_errors.log` | CLI + API | Central warning/error log for skipped, password-protected, 0-page, or corrupt uploads |
| `outputs/logs/api_events.jsonl` | API | Structured per-request telemetry events keyed by `request_id` |
| `outputs/logs/llama_server.log` | VLM Server | Persistent `llama-server.exe` stdout/stderr log |
