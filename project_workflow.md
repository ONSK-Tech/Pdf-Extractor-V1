# PaddleOCR Laptop — Project Workflow & Tech Stack

## Overview
A **CPU-only Windows pipeline** that takes PDF documents as input, extracts text + layout + tables using a Vision-Language OCR model, then exports structured JSON, plain text, and HTML table galleries.

The project has **two entry points:**
- **CLI mode** — run `pipeline.py` directly from PowerShell
- **API mode** — start `api.py` via FastAPI + Uvicorn, upload PDFs via HTTP

---

## Complete Workflow

```mermaid
flowchart TD
    subgraph INPUT["Input Layer"]
        A["📄 PDF File(s)\ne.g. tables.pdf, column12.pdf"]
        A2["🌐 HTTP Upload\nPOST /extract via FastAPI"]
    end

    subgraph PREPROCESS["Step 1–2: Preprocessing"]
        B["PDF → Page Images\nPyMuPDF (fitz) — 2× zoom rasterization"]
        B --> PREP["Image Preprocessing\npdf_to_images.py — preprocess()\nGrayscale → Denoise → CLAHE → Deskew"]
    end

    subgraph OCR["Step 3: OCR + Layout Detection"]
        C["PaddleOCR-VL 1.5 on CPU\nvia PaddleX + PaddlePaddle\nLayout detection enabled"]
    end

    subgraph PROCESS["Step 4–6: Processing"]
        D["Region Extraction\nbuild_regions()\nParse payload → typed regions"]
        E["Column Detection\ndetect_columns()\nBbox clustering, gap thresholding"]
        F["Reading Order Sort\nsort_reading_order()\nSection anchors + column-aware sort"]
        G["Table Parsing\ntable_representation()\nHTML parser + Markdown table parser"]
    end

    subgraph OUTPUT["Step 7: Output Generation"]
        H1["📄 extracted_text.txt\nPlain text export"]
        H2["📊 structured_output.json\nFull structured data"]
        H3["📋 before_after_comparison.txt\nReading order diff"]
        H4["🌐 table_html/index.html\nHTML table gallery"]
        H5["🖼️ table_render_name_p01_r2.png\nOne PNG per table — Playwright + Chromium"]
        H6["📑 excel/<name>_tables.xlsx\nMulti-sheet Excel export — openpyxl"]
    end

    A --> B
    A2 --> B
    PREP --> C
    C --> D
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
| **1. PDF Loading** | Opens PDF, checks password, counts pages | `PyMuPDF` (`fitz`) — `pymupdf==2.1` |
| **1b. Rasterization** | Each page → PNG at 2× zoom (high DPI) | `PyMuPDF` `page.get_pixmap(Matrix(2,2))` |
| **1c. Image Preprocessing** | Grayscale → Denoise → CLAHE contrast boost → Deskew (tilt correction) | `OpenCV` (`cv2`) + `NumPy` via `pdf_to_images.py` — `preprocess()` |
| **2. OCR + Layout** | Runs VL model on cleaned page image — detects text blocks, tables, figures, headers/footers | `PaddleOCR-VL 1.5` via `paddleocr==3.7.0` + `paddlex==3.7.2` + `paddlepaddle==3.2.1` |
| **2b. Model Weights** | Safetensors model loaded from `~/.paddlex/official_models/PaddleOCR-VL-1.5/` | `safetensors==0.8.0` (auto-dep) |
| **3. Region Parsing** | Extracts `block_label`, `block_content`, `bbox` from model JSON payload | Pure Python (`pipeline.py` — `build_regions()`) |
| **4. Column Detection** | Clusters x-centers of text blocks to detect 1–3 columns using gap thresholding | Pure Python math (`pipeline.py` — `detect_columns()`) |
| **5. Reading Order** | Re-sorts regions: spanning titles as anchors, column-by-column top-to-bottom | Pure Python (`pipeline.py` — `sort_reading_order()`) |
| **6. Table Parsing** | Parses HTML `<table>` or Markdown pipe tables from model output → `table_data` rows | Python `html.parser.HTMLParser` + `re` (stdlib) |
| **7a. Text Export** | Writes plain text with `[TYPE] content` labels per region | Python stdlib `pathlib` / `str.write_text()` |
| **7b. JSON Export** | Serializes full document structure with timings, layout, regions | Python `json` stdlib |
| **7c. HTML Gallery** | Generates styled HTML page with all extracted tables | Python `html` stdlib |
| **7d. Per-Table Screenshot** | Launches headless Chromium, screenshots each individual table HTML file | `Playwright==1.65.2` + `Chromium` browser |
| **7e. Excel Export** | Converts extracted HTML tables to pandas DataFrames, detects multi-page continuations, and exports each table to a separate worksheet with merged cell formatting | `openpyxl==3.1.5` + `pandas==2.2.3` + `beautifulsoup4==4.15.0` via `table_export/` |
| **API Layer** | Accepts PDF uploads via HTTP, loads model once, serializes requests | `FastAPI==0.165.0` + `Uvicorn==0.54.0` + `python-multipart==0.0.33` |
| **Progress Display** | Live per-page progress bar in terminal | `tqdm` |

---

## Full Tech Stack Summary

```
┌─────────────────────────────────────────────────────────┐
│                     INPUT LAYER                         │
│  PDF files (CLI)  |  HTTP upload (FastAPI API)          │
├─────────────────────────────────────────────────────────┤
│                  PREPROCESSING LAYER  ← NEW             │
│  PyMuPDF → PNG  →  OpenCV (pdf_to_images.py)           │
│  Grayscale | Denoise | CLAHE | Deskew                   │
├─────────────────────────────────────────────────────────┤
│                      OCR LAYER                          │
│  PaddleOCR-VL 1.5  (Vision-Language Transformer)       │
│  PaddleX 3.7.2  |  PaddlePaddle 3.2.1  (CPU mode)     │
│  safetensors  |  Pillow  |  OpenCV  |  NumPy           │
├─────────────────────────────────────────────────────────┤
│                   PROCESSING LAYER                      │
│  Pure Python:  bbox math, column clustering,           │
│  HTML parsing, Markdown parsing, reading order sort    │
├─────────────────────────────────────────────────────────┤
│                     OUTPUT LAYER                        │
│  JSON  |  Plain Text  |  HTML Gallery                  │
│  Playwright + Chromium  →  PNG per table               │
├─────────────────────────────────────────────────────────┤
│                    API LAYER  ← NEW                     │
│  FastAPI + Uvicorn  →  POST /extract                   │
│  Model loaded ONCE at startup  |  Thread-safe Lock     │
├─────────────────────────────────────────────────────────┤
│                   SUPPORT / UTILITIES                   │
│  tqdm (progress)  |  rapidfuzz (fuzzy match)           │
│  pandas / numpy (data utilities)                       │
│  python-docx (Word export — legacy run_ocr.py)        │
└─────────────────────────────────────────────────────────┘
```

---

## Key Design Decisions

| Decision | Why |
|----------|-----|
| **CPU-only** (`device="cpu"`) | No GPU on this machine; PaddlePaddle runs on CPU |
| **2× zoom rasterization** | Higher DPI → better OCR accuracy on small fonts |
| **Image preprocessing before OCR** | Grayscale + CLAHE + deskew gives model cleaner input → better accuracy on handwriting |
| **Binarize OFF** | Adaptive threshold disabled by default — it erases faint/thin handwriting strokes |
| **Page-by-page processing** | Avoids loading entire PDF into memory at once |
| **Column-aware sort** | Multi-column PDFs need proper L→R column reading order, not top-to-bottom raw bbox order |
| **Spanning regions as anchors** | Full-width titles/headings divide sections — used as sort anchors between column groups |
| **HTML table gallery** | Tables from OCR are complex; rendering as HTML preserves structure visually |
| **One PNG per table** | Each detected table gets its own uniquely named screenshot — old files never overwritten |
| **FastAPI model loaded once** | Avoids repeating the ~170s model init on every PDF upload |
| **Thread Lock in API** | PaddleOCR model is not thread-safe — requests processed one at a time |

---

## Project File Structure

```
paddleocr_laptop/
 ├── pipeline.py          ← Core OCR processing (PDF → JSON + text + HTML + Excel)
 ├── api.py               ← FastAPI server (POST /extract endpoint)
 ├── pdf_to_images.py     ← Image preprocessing (connected to pipeline.py)
 ├── test_api.py          ← API test script
 ├── start_server.bat     ← One-click server starter
 ├── batch_test.py        ← Batch CLI runner
 ├── run_ocr.py           ← Legacy Word export script
 ├── requirements.txt     ← All pinned dependencies
 ├── project_workflow.md  ← This file
 ├── sample_pdfs/         ← Test PDFs
 ├── table_export/        ← Multi-sheet Excel export & multi-page merger
 │   ├── __init__.py
 │   ├── html_parser.py   ← HTML → 2D grid, DataFrame, & merge tracking
 │   ├── table_merger.py  ← Multi-page table continuation merger
 │   └── excel_exporter.py← openpyxl workbook generator
 └── outputs/             ← All generated outputs (auto-created)
     ├── extracted_text.txt
     ├── structured_output.json
     ├── before_after_comparison.txt
     ├── table_html/
     │   ├── index.html
     │   ├── table_<name>_p<page>_r<id>.html
     │   └── table_render_<name>_p<page>_r<id>.png
     └── excel/
         └── <name>_tables.xlsx
```

---

## Entry Points

### CLI Mode
```powershell
# Activate venv
Set-ExecutionPolicy Unrestricted -Scope Process
.\venv\Scripts\Activate.ps1

# Single PDF
python pipeline.py tables.pdf

# Multiple PDFs
python pipeline.py *.pdf

# With per-table screenshots
python pipeline.py tables.pdf --screenshot

# Custom output path
python pipeline.py paper.pdf --out outputs/my_output.json
```

### API Mode
```powershell
# Option 1 — Double-click
start_server.bat

# Option 2 — Terminal
.\venv\Scripts\Activate.ps1
python api.py
# Or via uvicorn directly (without --reload for instant Ctrl+C exit):
# python -m uvicorn api:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 1 --timeout-keep-alive 2
```

### API Endpoints
| Method | URL | Description |
|--------|-----|-------------|
| `GET` | `http://127.0.0.1:8000/` | Health check |
| `POST` | `http://127.0.0.1:8000/extract` | Upload PDF file with optional password (if protected and password not provided, skips cleanly) |
| `GET` | `http://127.0.0.1:8000/docs` | Swagger UI for interactive browser testing |

### Test Script
```powershell
python test_api.py tables.pdf          # test with specific PDF
python test_api.py tables.pdf --save   # also save JSON response to file
```

---

## Output Files (all in `outputs/`)

| File | Generated by | Description |
|------|-------------|-------------|
| `extracted_text.txt` | CLI + API | Human-readable plain text in reading order |
| `structured_output.json` | CLI only | Full structured extraction with timings |
| `before_after_comparison.txt` | CLI only | Model's raw order vs corrected reading order |
| `table_html/index.html` | CLI + API | HTML gallery of all tables |
| `table_html/table_<name>_p<page>_r<id>.html` | CLI + API | Individual table HTML file |
| `table_html/table_render_<name>_p<page>_r<id>.png` | API (auto) / CLI (`--screenshot`) | One PNG screenshot per table |
| `excel/<name>_tables.xlsx` | CLI + pipeline | Multi-sheet Excel workbook (one sheet per distinct table, merged cells, multi-page continuation combined) |
