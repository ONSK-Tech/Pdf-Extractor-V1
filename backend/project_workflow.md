# Pdf-Extractor-V1 — Project Workflow & Tech Stack

## Overview
A **Windows local PDF & image extraction workspace** (Intel CPU + Vulkan iGPU) that extracts structured text, layout regions, and tables from digital PDFs, scanned/handwritten PDFs, and document images using **PyMuPDF**, **PaddleOCR-VL 1.5** (default engine), offline **AI4Bharat / Bodhan AI `IndicOCR Q8_0`** (`IndicBlockOCR-Q8_0.gguf` + `mmproj` via `llama-server.exe` for handwritten/typed Marathi, Hindi & English + HTML tables), a fast offline **Marathi visual-confusion dictionary corrector** (`mr_IN.dic`, ~193k words), optional local **Ollama LLM post-correction** (`qwen2.5:1.5b` for Latin text, `qwen3.5:4b` for Hindi/Marathi), **dual offline neural machine translation** (**CTranslate2 INT8 OPUS-MT `roa-en`** + **Argos `.argosmodel` runtime** with `py3langid` detection), and a bundled **React + Material UI + Vite** frontend.

The project provides **three ways to run:**
- **Web Workspace (`/workspace`)** — bundled React/Vite UI served directly by `api.py` (or Vite dev server on `http://localhost:5173`) with `OCR Engine` selector (`PaddleOCR-VL 1.5`, `IndicOCR Q8_0`), optional handwriting table assist, live extraction, saved-extraction reload, and post-OCR language conversion
- **API mode (`api.py`)** — FastAPI + Uvicorn server (`start_server.bat`) with `/inspect`, `/preprocess-preview`, `/extract` (accepting `ocr_engine`: `vl` / `indic` and optional `enable_handwriting_table_assist`), `/translate`, `/extractions`, `/languages`, `/progress/{token}`, `/downloads/{path}`, `/diagnostics/logs`, and `/feedback`
- **CLI mode (`cli.py` / `pipeline.py`)** — batch or single-file extraction (with `--ocr-engine {vl,indic}`, `--handwriting-table-assist`, `--llm-correct`, `--translate`, and `--source-lang`) directly from PowerShell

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
        B["Rasterize Page (PyMuPDF)<br/>3.0x zoom capped at 1440px / 1.45M pixels"]
        B --> PREP["Adaptive Preprocessing (pdf_to_images.py)<br/>Clean pages: keep color + deskew + margin;<br/>Faint/shadowed: bg norm + soft stretch + mild CLAHE"]
        PREP --> ENG{"Selected OCR Engine<br/>(ocr_engine)"}
        ENG -- "vl (default)" --> C1["Layout Detection (CPU + MKLDNN)<br/>PP-DocLayoutV3 via PaddleX"]
        C1 --> GRP["group_adjacent_text_boxes()<br/>Merge close same-column prose blocks"]
        GRP --> VLM["VLM Recognition (PaddleOCR-VL-1.5-0.9B)<br/>Default: llama-cpp-server (Vulkan BF16)<br/>Mid-PDF auto-recovery + CPU fallback"]
        ENG -- "indic (best MR/HI/EN)" --> IND["Offline IndicOCR Q8_0 (indic_ocr.py)<br/>AI4Bharat IndicBlockOCR-Q8_0.gguf + mmproj<br/>via llama-server.exe (Vulkan + CPU fallback)"]
    end

    subgraph PROCESS["Post-Processing & Reflow"]
        D["build_regions()<br/>normalize labels + table grids"]
        E["detect_columns() + sort_reading_order()<br/>1-3 columns with spanning anchors"]
        F["clean_and_reflow_regions()<br/>Drop PAGE No./DATE// &amp; date-time chrome;<br/>unwrap lines &amp; merge split paragraphs"]
        LLM{"Optional LLM Correction<br/>(--llm-correct / toggle ON)<br/>OCR pages only?"}
        L1["llm_corrector.py (qwen2.5:1.5b Latin / qwen3.5:4b Hindi-Marathi)<br/>Prose only, script-specific prompts,<br/>structure fidelity guards + stats"]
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
    IND --> D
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
| **1b. Digital vs. Scanned Routing** | PDF pages with `>= 50` selectable characters bypass VLM via `_extract_page_via_pymupdf()` in lightweight `digital_pdf_worker.py` (extracting geometry-reflowed paragraphs, images, and `find_tables()` tables in 0s VLM); uses single-pass `get_text("words")` cell assignment instead of repeated per-cell `get_text(clip=...)` (`1.86×` faster on dense `28×10` tables with exact parity). Also provides an opt-in Windows-safe parallel worker pool (`PDF_DIGITAL_WORKERS=2..N` when `>= 10` digital pages via `PDF_DIGITAL_PARALLEL_MIN_PAGES`; defaults to `1` because `i3-1315U` benchmarks showed multi-process `find_tables()` contention with no net speedup over single-pass `words`) with instant Force-Stop termination; scanned pages and images enter OCR | `PyMuPDF` (`fitz`) + stdlib `multiprocessing` (`spawn`) |
| **1c. Rasterization & Pixel Cap** | Scanned PDF pages render at `3.0×` zoom and images upscale up to `2000px` longest edge (within `2.5×` cap), capped at `1440px`/`1.45M px` (overridable via `PADDLEOCR_MAX_PAGE_DIM` / `PADDLEOCR_MAX_PAGE_PIXELS`) | `PyMuPDF` `page.get_pixmap(Matrix(...))` |
| **1d. Adaptive Image Preprocessing & Default Stamp Removal** | `preprocess_adaptive()` handles grayscale/BGR/BGRA inputs, auto-inverts true dark-mode screenshots (bright text on dark canvas), trims dark scanner frames, measures contrast & shadow unevenness, preserves sharp color (deskew `±5°` + white margin, with gentle LAB luminance illumination normalization + subtle white-balance cast correction whenever `bg_tile_range > 18` or `bg_color_cast > 8` or `not is_clean` on well-inked pages so shadowed pages match clean pages without eroding thin Devanagari *matras* or flipping abruptly to grayscale), applies background division + soft `p1..p97` stretch (with sparse faint-pencil `min..p97` fallback when `p97 - min >= 12`) + conditional mild CLAHE (`clipLimit=1.5`, only when post-stretch contrast is still `< 150` so clean paper isn't mottled) on faint/shadowed scans, and routes **only degraded multi-column/taped archival forms** (`detect_degraded_archival_form()`, requiring `>= 2` inner column lines + crisp edge-step brightness contrast for sticky-tape blobs or `>= 3` column lines for non-taped faint forms so smooth shadows on ruled notebooks are never erased white, and guarded against double-enhancing already-normalized flat-white outputs) through non-destructive local Gaussian illumination flattening (zero binary tape-cutout masking so handwriting overlapping tape or sharp shadows is never erased white), bleed-through flattening, and faint-pencil boosting (`archival_form`). Default `remove_colored_stamps(..., scope="seals_only")` strips circular/compact colored rubber seals while protecting blue-pen handwriting and neutral black/gray text (`--no-remove-stamps` / `enable_stamp_removal=false` to opt out; `all` and `full` scopes remain available programmatically for black-ink-only scans) | `OpenCV` (`cv2==4.10.0.84`) + `NumPy==2.3.5` via `pdf_to_images.py` |
| **2a. Default VLM Layout & OCR (`ocr_engine="vl"`)** | Detects text, titles, tables, figures, headers, footers (`PP-DocLayoutV3`) and groups aligned same-label text boxes; runs `PaddleOCR-VL-1.5-0.9B` (`BF16` GGUF + `mmproj`) via managed `llama-server.exe` (`-ngl 99`, `-c 8192` via `PADDLEOCR_LLAMA_CTX_SIZE`, `--temp 0`, explicit `temperature=0.0`, table-safe `--repeat-penalty 1.05` + `--repeat-last-n 128` + `--dry-multiplier 0.35` / `--dry-allowed-length 5`, `-np 1`), keeping `max_new_tokens=1024` on prose-only pages and expanding to `4096` (`PADDLEOCR_VL_TABLE_MAX_NEW_TOKENS`, matching PaddleOCR-VL 1.5's default) whenever a page contains a table box so dense multi-row tables never truncate mid-row; includes mid-PDF Vulkan `ErrorDeviceLost` detection and automatic CPU (`ngl=0`) recovery | `PaddleX==3.7.2`, `llama.cpp` + `openai==3.46.0` (`vlm_server.py`) |
| **2b. Offline IndicOCR Q8_0 (`ocr_engine="indic"`)** | Runs AI4Bharat / Bodhan AI `IndicBlockOCR-Q8_0.gguf` (`831 MB`) + `mmproj-IndicBlockOCR-Q8_0.gguf` (`116 MB`) directly in the managed `llama-server.exe` (`temperature=0`, `repeat_penalty=1.05`, `repeat_last_n=128`, `dry_multiplier=0.35`, `dry_allowed_length=5`, `timeout=300s` via `INDIC_OCR_TIMEOUT`, auto profile switching + Vulkan→CPU recovery, zero PyTorch/network); uses the exact trained `idp_contract.py` `TEXT_PROMPT` (for prose & grid cells, `max_tokens=512` on cells) and `TABLE_PROMPTS[TableFormat.HTML]` (for table assist & whole-table crops, `max_tokens=3072` via `PADDLEOCR_INDIC_TABLE_MAX_TOKENS`) to avoid out-of-distribution prompt loops, with post-OCR cell sanitization for `\underline`, `\frac` loops, `[Blank]` loops, and wrong-script tokens | `llama.cpp` + `requests==2.34.2` (`indic_ocr.py` + `vlm_server.py`) |
| **2c. Handwriting table assist (default on for `vl`)** | Automatically runs by default when `ocr_engine="vl"` and local IndicOCR weights are installed (no separate UI toggle; disable via `--no-handwriting-table-assist` or `enable_handwriting_table_assist=false`). Crops detected scanned-page tables from the preprocessed page, upscales small crops up to `2×` (capped at IndicOCR's native `1440px` / `1.45M px` budget via `PADDLEOCR_TABLE_ASSIST_MAX_DIM` / `PADDLEOCR_TABLE_ASSIST_MAX_PIXELS`), transcribes locally with IndicOCR, and reports live per-page/per-table progress in `/progress/{token}`; candidate cells replace the initial table only when its grid can be aligned, preserving original OCR and changed-cell review metadata (skips tables already built by `grid_table_ocr.py` and pre-skips `rowspan`/`colspan` merged tables before calling IndicOCR) | `Pillow` + `indic_ocr.py` + `table_ocr_assist.py` |
| **2d. OpenCV Grid-Table Fallback (zero-risk)** | When layout detection (`PP-DocLayoutV3` / `IndicOCR` / PyMuPDF `find_tables()`) misses a bordered multi-column table (e.g. archival forms like `PROCEEDINGS SHEET`), `grid_table_ocr.py` detects physical vertical/horizontal dividers + line intersections, rejects framed ruled-notebook pages whose narrow (`<= 16%`) margin column has horizontal rules crossing `>= 50%` of interior boundaries and `<= 25%` filled rows beside full-width (`>= 84%`) prose (trimming 18% side bands + ignoring border-touching components & tiny grain specks + skipping oversized title row 0, while keeping real English/Marathi `Sr. No. | Particulars`, balanced 2-col, and `rowspan` sidebar tables), infers `colspan`/`rowspan` from missing internal segments (using per-cell adaptive kernels so short headers keep dividers), clips digital cells verbatim or crops/upscales (`2×–3×`, capped at `900k px`) non-blank scanned cells (skipping blank cells in 0ms), switches dense grids (`> 16` non-blank cells via `PADDLEOCR_GRID_MAX_CELLS`) to 1-shot whole-table OCR (`1440px` / `1.45M px` cap) to avoid dozens of slow per-cell calls, checks `cancel_check` before/after every cell and whole-table call so Stop releases `ocr_lock` promptly, reports live cell/page progress in `/progress/{token}`, sets `has_physical_grid=True` + proportional `col_widths`, sanitizes cell outputs (`[No text or math detected]`, `[Shorthand text]`, pure `$$ \text{...} $$` hallucinations, nested `<table>` HTML unwrapping, and exact repetition-loop collapsing), and surfaces `grid_review_cells` warnings in `diagnostics.py` (`grid_cells_need_review`). For `ocr_engine="vl"` with IndicOCR assets available, defers grid OCR until after the VL pass (single profile switch). Opt-out via `PADDLEOCR_GRID_TABLE_FALLBACK=0` | `OpenCV` (`cv2`) + `grid_table_ocr.py` |
| **4b. Fast Offline Marathi Dictionary & Ligature Cleanup** | Always expands English ligatures (`ﬁ`/`ﬂ`/`ﬀ`), applies Devanagari NFC + detached-matra & `|`→`।` cleanup (`post_processor.py`), and runs conservative single-swap visual-confusion Marathi correction against local `mr_IN.dic` (~193k inflected words, `<20ms/page`, unique matches only; skips tables/figures/English/numbers; opt-out via `PADDLEOCR_MARATHI_DICT_CORRECT=0`) | `marathi_postprocessor.py` + `post_processor.py` |
| **3. Column & Reading Order** | Extracts normalized region metadata (`build_regions()`), unwraps HTML layout wrappers (`<div style="...">`, `<p>`, `<center>`, `<span>`, `<br/>`) on non-table/non-image regions and maps `figure_title`/`table_title` to `title` (`12 pt` headers in Word/PDF), demotes ruled-notebook fake tables (2-column marker+prose lists like `(1)`, `1.`, `•`, `①` or 1-column stacked text without `has_physical_grid`, headers, or `colspan`/`rowspan`) back to plain `text` points (`table_to_list_text()`), clusters x-centers into 1–3 columns (`detect_columns()`), and keeps columns in separate L→R, top-to-bottom reading order while keeping overlapping row-band blocks aligned beside spanning anchors (`sort_reading_order()`) | Python (`layout_sort.py` + `indic_ocr.py`) |
| **4. Chrome Filter & Paragraph Reflow** | Removes empty notebook chrome (`PAGE No.`, `DATE / /`), explicit date+time/metadata print timestamps (e.g., `10/12/2026 12:23 PM`, `Printed on: ...`), and standalone `[NUMBER]` page digits while **always preserving** standalone document/form/stamp dates (`6/7/2000`, `18/8/2000`, `10/12/26`, `Date: 11/12/2026`) and header inward numbers (`12640`); keeps the first copy of exact repeated header/footer text at page edges; preserves title/list boundaries and joins prose only when column, alignment, and a small vertical gap support continuation | Python (`layout_sort.py` + `pdf_extractor.py`) |
| **5. OCR Post-Processing & Optional LLM** | Always runs deterministic regex cleanup on OCR prose; when `enable_llm_correction=True`, runs at `temperature=0.0` with a strict word-level OCR typo prompt and deterministic Damerau-Levenshtein / visual-confusion guardrail (`_apply_word_only_guardrail`) so only genuine word-level OCR mistakes (or split/merged words) are replaced while sentence structure, valid words, punctuation, line breaks, and numbers remain verbatim (whole-sentence rewrites, insertions, deletions, and punctuation merges are rejected/reverted). Batches and shares context only across adjacent regions of the same semantic type and column. Hindi/Marathi Devanagari uses `qwen3.5:4b` by default with additional structure/language guards; other unsupported non-Latin scripts remain skipped. Tables and digital-PDF pages remain excluded, and correction stats are logged to `api_events.jsonl` & `diagnostics` | `post_processor.py` + `llm_corrector.py` (`requests==2.34.2`) |
| **5b. Optional Offline Translation** | When `--translate` / `target_language` is set (or post-OCR via `POST /translate`), auto-detects source language via `py3langid`, routes Romance (`pt/es/fr/it/ro/ca/gl`) → `en` to `opus-mt-roa-en-ct2` (CTranslate2 INT8) and other pairs/pivots to local `.argosmodel` archives on CPU; preserves `#` headings, multi-word ALL-CAPS headings, URLs/numbers, HTML figure tags, `<br/>`, and `colspan`/`rowspan` table merges | `ctranslate2==4.9.2`, `sentencepiece==0.2.0`, `py3langid==0.4.0`, `minisbd==0.9.5`, `sacremoses==0.1.1` (`translator.py`) |
| **6. Table Parsing & Merging** | Parses HTML `<table>` / Markdown tables into 2D grids with `rowspan`/`colspan` merges and preserved `<br/>` cell newlines; conservatively merges consecutive-page continuations only on matching meaningful headers (never blank/placeholder/numeric rows) | `beautifulsoup4==4.15.0` + `lxml==6.1.3` + `pandas==2.2.3` via `table_export/` |
| **7. Exports & Telemetry** | Generates TXT (explicit empty cells + aligned multi-line table rows), structured JSON (single write with end-to-end timings including DOCX/PDF/ZIP), multi-sheet Excel (`openpyxl` with `@` text-safe formatting for dates, fractions/survey IDs, leading/trailing zeros & >15-digit IDs, plus multi-line row heights), styled HTML gallery (`table-layout:fixed` + `<colgroup>` widths) + Playwright Chromium screenshots (falling back to Pillow PNGs only if Chromium fails, avoiding duplicate rendering, and auto-detecting local `ms-playwright` Chromium revisions offline), API Word (`.docx` built in `O(R×C)` via cached XML cell references instead of quadratic `tbl.cell()` scans, uniform `10 pt` body/tables & `12 pt` headers, locked `w:sz`/`w:szCs`, real `colspan`/`rowspan` merges, fixed proportional `<w:tblGrid>` widths, explicit page break before each input page & `Nirmala UI` Complex Script fonts for Indic/non-Latin scripts) & searchable PDF (`.pdf`) reports (`<colgroup>` proportional widths, uniform `10 pt` body/tables & `12 pt` headers; dense content flows to continuation pages without shrinking; Chromium DirectWrite/HarfBuzz shaping for Unicode documents up to 200 input pages, with a single shared `PyMuPDF Story` writer for larger documents to bound memory and avoid duplicate embedded fonts), plus per-request JSONL telemetry & quarantined failed jobs | `openpyxl==3.1.5`, `python-docx==1.2.0`, `PyMuPDF Story`, `Playwright==1.65.2`, `diagnostics.py` |
| **8. API & Frontend Workspace** | FastAPI + Uvicorn server with live per-page `/progress/{token}` polling, `/progress/active` reconnect, cancellable `ocr_lock` queueing (<0.5s Stop turnaround) + `?force=true` kill, tab-unload `sendBeacon` stop propagation, startup stale-temp workspace cleanup, `no-store` HTML cache headers, end-to-end `total_api_seconds` computed after DOCX/PDF/ZIP/JSON exports (matching `api_events.jsonl` `total_seconds` & UI elapsed timer), `/languages`, `/extractions`, `/translate`, `/downloads/{path}`, and bundled React 19 + MUI 7 + Vite 6 workspace at `/workspace` (with `m:ss` → `h:mm:ss` duration formatting past 60 minutes, saved-extraction loader, Convert button, Original/Translated toggle, explicit LLM ON/OFF pill, and View Transitions radial dark-mode wipe) | `FastAPI==0.165.0`, `starlette==1.10.0`, `pydantic==2.14.2`, `Uvicorn==0.54.0`, `React 19.1`, `MUI 7.3`, `Vite 6.4` |

---

## Key Design Decisions

| Decision | Why |
|----------|-----|
| **Dual OCR Engine selector (`vl` default vs optional `indic`)** | Keeps `PaddleOCR-VL 1.5` as default for complex tables (`HTML`/`rowspan`/`colspan` Excel), multi-column layouts, and multilingual/Portuguese documents, while offering offline AI4Bharat `IndicOCR Q8_0` for Marathi, Hindi, and English recognition |
| **Default handwriting table cross-check (`vl`)** | Enabled automatically by default for `ocr_engine="vl"` when IndicOCR assets exist (no separate UI toggle); uses IndicOCR only on detected scanned table crops, retains the original grid, and highlights cells where the second pass differs (opt out via CLI `--no-handwriting-table-assist` or API `enable_handwriting_table_assist=false`) |
| **Managed `llama-cpp-server` (`ngl=99`, `-np 1`) + auto recovery** | Accelerates model init and inference on Intel Vulkan iGPU while preventing concurrent slot timeouts; mid-PDF `ErrorDeviceLost` triggers clean restart and `ngl=0` CPU fallback so large 20–40+ page PDFs still finish |
| **Hybrid PyMuPDF fast-path + line geometry reflow** | Digital PDFs skip VLM OCR (`0s` VLM) and use exact bounding boxes to separate wrapped lines from real paragraph gaps |
| **Page-chrome/date-time cleanup & paragraph reflow** | Removes repetitive notebook headers (`PAGE No.`, `DATE / /`), exact repeated edge headers/footers after their first occurrence, and explicit date+time/metadata print timestamps while joining accidental mid-sentence breaks and **always preserving** standalone document/form/stamp dates (`6/7/2000`, `10/12/26`) and header inward IDs |
| **Always-on regex OCR cleanup + batched optional LLM (`OFF` by default)** | `post_processor.py` runs regex cleanup on prose; optional LLM correction uses `qwen2.5:1.5b` for Latin and `qwen3.5:4b` for Hindi/Marathi Devanagari, with language-specific prompts and stricter structure-preservation checks for Devanagari. Other unsupported non-Latin scripts remain skipped; tables are never rewritten, and the UI displays an explicit `ON`/`OFF` pill |
| **Dual offline translation (`CTranslate2 INT8` + `.argosmodel`, no `torch`/`stanza`)** | Delivers fast CPU translation (`pt/es/fr/it/ro -> en` specialist + `en<->pt`/`en<->hi` Argos packs & 1-hop pivots) without PyTorch DLL bloat, imports `ctranslate2` before `paddle` for Windows OpenMP safety, caches original OCR cleanly in `extraction_NNN/`, and writes converted deliverables under `translations/<lang>/` |
| **Unicode font shaping for non-Latin Word/PDF/PNG exports** | Binds `Nirmala UI` Complex Script fonts (`w:cs`) in `.docx`, routes extended-Unicode PDF reports through Playwright Chromium `page.pdf()` (HarfBuzz/DirectWrite shaping + valid ToUnicode maps, falling back to `PyMuPDF Story` with `Nirmala.ttc`), and uses `Nirmala.ttc` in `Pillow` PNGs so Indic/Hindi exports render and copy cleanly without missing `□` glyphs |
| **Default colored stamp removal & seal filtering** | Enabled automatically by default in the UI preview/extract, API, and CLI; `remove_colored_stamps(..., scope="seals_only")` strips dense circular/compact rubber seals while protecting blue-pen body handwriting and neutral black/gray text, and filters `PP-DocLayoutV3` `seal`/`stamp`/`signature` boxes before VLM OCR (opt out via CLI `--no-remove-stamps` or API `enable_stamp_removal=false`). `scope="full"` stays opt-in only for black-ink-only scans because aggressive color stripping erases blue-pen handwriting |
| **Uniform `10 pt` / `12 pt` export typography** | Every input page starts on its own page in both `.docx` (explicit page breaks) and `.pdf` (`break-after: page` / per-page Story flow), using fixed **`10 pt` body & tables** and **`12 pt` headers** with zero auto-shrinking (dense wide tables like `36×12` flow cleanly onto a second page instead of shrinking to `7.5 pt`) |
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
│       ├── App.jsx                    ← Multi-file upload, OCR Engine selector, LLM/translation selectors, blank-until-selected saved loader, Convert controls & Original/Translated toggle
│       ├── api.js                     ← /health, /languages, /extractions, /inspect, /preprocess-preview, /extract, /translate, /progress/{token} client
│       ├── selection.js               ← Drag/drop & file picker helpers (PDF + images)
│       ├── completionSound.js         ← Web Audio chime on completion
│       └── styles.css                 ← Responsive workspace layout
└── backend/
    ├── pipeline.py                    ← Backwards-compatible facade re-exporting all core modules
    ├── vlm_server.py                  ← Managed llama.cpp Vulkan server lifecycle (`vl` & `indic` profiles), health & GPU->CPU recovery
    ├── indic_ocr.py                   ← Offline AI4Bharat IndicOCR Q8_0 llama-server client & Markdown/HTML table parser
    ├── ocr_engines.py                 ← Registry and aliases for supported OCR engines (`vl` / `indic`)
    ├── table_ocr_assist.py            ← Shape-safe table candidate alignment and original-cell review metadata
    ├── grid_table_ocr.py              ← Deterministic OpenCV physical grid-table fallback + cell-by-cell OCR (`has_physical_grid`, `col_widths`)
    ├── marathi_postprocessor.py       ← Offline Marathi Hunspell visual-confusion corrector (`mr_IN.dic`, <20ms/page)
    ├── layout_sort.py                 ← Region normalization, fake list-table demotion, optional seal filter, column sort, chrome filter & paragraph reflow
    ├── post_processor.py              ← Deterministic OCR regex cleanup, numeric/ratio fidelity validator & repair coordinator
    ├── llm_corrector.py               ← Optional local OpenAI-compatible word-level LLM OCR typo correction & rewrite guardrails
    ├── translator.py                  ← Offline CTranslate2 (OPUS-MT roa-en INT8 + Argos) translation & py3langid detection
    ├── setup_translation_models.py    ← One-time downloader/converter for OPUS-MT, Argos pairs & MiniSBD models
    ├── exporters.py                   ← TXT, JSON, HTML gallery, PNGs, Playwright, Excel & paginated DOCX / Unicode PDF exporters
    ├── pdf_extractor.py               ← PDF/image validation, PyMuPDF digital bypass & OCR orchestration
    ├── digital_pdf_worker.py          ← Lightweight digital PyMuPDF extractor & Windows-safe parallel worker pool
    ├── diagnostics.py                 ← Sequential extraction_NNN allocator, JSONL telemetry, quality & quarantine
    ├── cli.py                         ← CLI entrypoint (`python cli.py` / `python pipeline.py`)
    ├── api.py                         ← FastAPI server (/workspace, /health, /languages, /extractions, /inspect, /extract, /translate, /downloads)
    ├── pdf_to_images.py               ← Adaptive image preprocessing (frame crop, shadow norm, CLAHE, deskew) & optional colored stamp removal
    ├── start_server.bat               ← One-click Windows API server launcher (local-only)
    ├── start_server_public.bat        ← One-click Windows launcher with temporary Cloudflare Tunnel
    ├── start_public.py                ← Stdlib helper pairing api.py with cloudflared & printing Public URL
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
    │   ├── indic-ocr-GGUF/            ← AI4Bharat / Bodhan AI IndicOCR GGUF weights (offline Marathi, Hindi & English)
    │   │   ├── IndicBlockOCR-Q8_0.gguf
    │   │   ├── mmproj-IndicBlockOCR-Q8_0.gguf
    │   │   ├── idp_contract.py
    │   │   └── chat_template.jinja
    │   ├── marathi_dict/              ← Open-source Marathi Hunspell wordlist (`mr_IN.dic`, ~193k words)
    │   │   ├── mr_IN.dic
    │   │   └── mr_IN.aff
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
    │   ├── test_pdf_report_export.py  ← Large-report font reuse, text retention & bounded-rendering test
    │   ├── test_indic_ocr.py          ← IndicOCR Q8_0, adaptive preprocessing & Marathi dictionary post-proc tests
    │   ├── test_table_ocr_assist.py   ← Table candidate shape alignment and review-metadata tests
    │   ├── test_grid_table_ocr.py     ← OpenCV physical grid detection, span inference, blank skip & cell-by-cell OCR tests
    │   ├── test_image_preprocessing.py ← Preprocessing, Devanagari skew cap, upscale, colored stamp removal & seal filter tests (pytest)
    │   ├── test_llm_corrector.py      ← Devanagari/Latin LLM prompt, Ollama Qwen3.5, structure & word-only guardrail tests
    │   ├── test_post_processor.py     ← Regex cleanup, numeric/ratio fidelity, table safety, offline fallback & Devanagari export tests
    │   ├── test_translation.py        ← Offline dual translation, table & /translate API suite
    │   ├── test_diagnostics.py        ← Observability, recovery, image, LLM, list-table demotion, 1-to-1 pagination & paragraph reflow suite
    │   ├── test_digital_pdf_worker.py ← Parallel PyMuPDF parity, wall-clock timing, threshold, encrypted PDF & cancel tests
    │   ├── test_robustness.py         ← Corrupt, 0-page, encrypted & page-range tests
    │   ├── test_html_parser.py        ← Unit tests for table_export.html_parser
    │   ├── test_table_merger.py       ← Unit tests for table_export.table_merger
    │   ├── test_excel_exporter.py     ← Unit tests for table_export.excel_exporter
    │   └── test_e2e_multitable_multipage.py ← Fixture-independent E2E multi-table & multi-page Excel export test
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

# Best offline accuracy for handwritten/typed Marathi, Hindi & English (+ HTML tables)
python cli.py Marathi.pdf --ocr-engine indic
python cli.py english_scan.pdf --ocr-engine indic

# Handwriting table assist & colored stamp removal are ON by default for --ocr-engine vl (disable explicitly if needed)
python cli.py tables.pdf --ocr-engine vl
python cli.py blue_pen_notes.pdf --no-remove-stamps --no-handwriting-table-assist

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
| `PADDLEOCR_LLAMA_CTX_SIZE` | `8192` | Per-slot context window (`-c`) for `llama-server.exe` (gives dense tables full room alongside vision tokens) |
| `PADDLEOCR_VL_TABLE_MAX_NEW_TOKENS` | `4096` | Max generation tokens on `vl` pages/crops containing tables (prose-only pages stay at `1024`) |
| `PADDLEOCR_INDIC_TABLE_MAX_TOKENS` | `3072` | Max generation tokens for `indic` whole-table OCR crops |
| `INDIC_OCR_TIMEOUT` | `300.0` | HTTP request timeout in seconds for local `IndicOCR` `/completion` calls |
| `PADDLEOCR_LLAMA_REPEAT_PENALTY` | `1.05` | Gentle token repeat penalty passed to `llama-server.exe` (protects HTML table tags & digits while curbing loops) |
| `PADDLEOCR_LLAMA_DRY_MULTIPLIER` | `0.35` | DRY anti-repetition sampler multiplier (`--dry-allowed-length 5`) to break repeated names/phrases/`\frac`/dotted-row loops |
| `PADDLEOCR_CPU_THREADS` | auto (`4`–`6`) | CPU thread count for PaddlePaddle / `llama-server` |
| `PADDLEOCR_MARATHI_DICT_CORRECT` | `1` | Set to `0` to disable offline Marathi dictionary visual-confusion correction |
| `PADDLEOCR_GRID_TABLE_FALLBACK` | `1` | Set to `0` to disable deterministic OpenCV physical grid-table fallback OCR |
| `PADDLEOCR_GRID_MAX_CELLS` | `16` | Non-blank cell threshold above which `grid_table_ocr.py` uses 1-shot whole-table OCR instead of cell-by-cell calls |
| `PADDLEOCR_TABLE_ASSIST_MAX_DIM` | `1440` | Maximum longest edge (px) for handwriting table-assist crops |
| `PADDLEOCR_TABLE_ASSIST_MAX_PIXELS` | `1450000` | Maximum pixel area budget for handwriting table-assist crops |
| `MR_DICT_PATH` | `backend/models/marathi_dict/mr_IN.dic` | Override path to local Marathi `.dic` wordlist |
| `PADDLEOCR_SAVE_FAILED_PDFS` | `1` | Copy failing uploads into `outputs/failed_jobs/<request_id>/` for replay |
| `PADDLEOCR_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins for deployed frontend |
| `LLM_CORRECTOR_URL` | `http://localhost:11434/v1/chat/completions` | Local/remote OpenAI-compatible endpoint; local Qwen3.5 correction uses Ollama `/api/chat` with thinking disabled |
| `LLM_CORRECTOR_MODEL` | unset | Optional global model override; otherwise Latin uses `qwen2.5:1.5b` and Hindi/Marathi uses `LLM_CORRECTOR_INDIC_MODEL` |
| `LLM_CORRECTOR_INDIC_MODEL` | `qwen3.5:4b` | Local Ollama model for same-language Hindi/Marathi Devanagari correction; the model must already be installed |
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
# Or with temporary public Cloudflare Tunnel URL printed alongside Frontend UI:
.\start_server_public.bat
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
| `POST` | `http://127.0.0.1:8000/preprocess-preview` | Preview preprocessed pages before OCR (optional `password` and `enable_stamp_removal`) |
| `GET` | `http://127.0.0.1:8000/progress/active` | Return currently running/queued extraction job (`token`, `filename`, `ocr_engine`, `phase`, `elapsed_seconds`) so refreshing `/workspace` reconnects live progress & Stop controls |
| `GET` | `http://127.0.0.1:8000/progress/{token}` | Live per-page extraction/translation progress & fraction for active uploads |
| `POST` | `http://127.0.0.1:8000/progress/{token}/stop` | Request cooperative cancellation; pass `?force=true` (sent by the UI **Stop extraction** button) to stop all active/queued jobs and immediately terminate `llama-server.exe` (auto-restarted on next upload) |
| `POST` | `http://127.0.0.1:8000/extract` | Upload PDF or image + optional `password`, `progress_token`, `ocr_engine` (`vl` / `indic`), `enable_handwriting_table_assist`, `enable_stamp_removal`, `enable_llm_correction`, `target_language`, and `source_language` |
| `POST` | `http://127.0.0.1:8000/translate` | Translate a saved `extraction_NNN` offline into `target_language` (`{"extraction_id", "target_language", "source_language"}`) and write translated exports |
| `DELETE` | `http://127.0.0.1:8000/extractions/{extraction_id}` | Permanently delete a saved `extraction_NNN` folder under `outputs/` (blocks traversal, symlinks, and non-`extraction_*` paths) |
| `PUT` | `http://127.0.0.1:8000/extractions/{extraction_id}/pages/{page_number}/text` | Save manually edited page text and rebuild `structured_output.json`, `extracted_text.txt`, `.docx`, and `.pdf` while preserving tables |
| `GET` | `http://127.0.0.1:8000/downloads/{path}` | Download Word (`.docx`), PDF (`.pdf`), TXT, JSON, Excel, PNG, or HTML gallery ZIP exports (including `translations/<lang>/...`) |
| `GET` | `http://127.0.0.1:8000/diagnostics/logs` | View structured API events, `ocr_errors.log`, `llama_server.log` tail, feedback & quarantined jobs |
| `POST` | `http://127.0.0.1:8000/feedback` | Submit frontend user issue reports tied to a `request_id` |
| `GET` | `http://127.0.0.1:8000/docs` | Swagger UI |

### Tests & Utilities (from `backend/`)
```powershell

python tests\test_indic_ocr.py
python tests\test_translation.py
python tests\test_diagnostics.py
pytest tests\test_image_preprocessing.py
python tests\test_llm_corrector.py
python tests\test_post_processor.py
python tests\test_robustness.py
python tests\test_html_parser.py
python tests\test_table_merger.py
python tests\test_excel_exporter.py
python tests\test_table_ocr_assist.py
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
| `extraction_NNN/<name>_extracted.docx` | API | Formatted Word report (uniform `10 pt` body/tables & `12 pt` headers, explicit page break per input page) |
| `extraction_NNN/<name>_extracted.pdf` | API | Searchable PDF report (uniform `10 pt` body/tables & `12 pt` headers, new page per input page without shrinking; Playwright Chromium DirectWrite/HarfBuzz for Unicode/Indic scripts, with PyMuPDF `Story` fallback) |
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

---

## Web Workspace UI (`/workspace`)

- **Brand & Palette:** Clean `76 px` sticky top bar featuring the bundled **ONSK** logo (`frontend/src/assets/onsk-logo.png`, `54 px` height; favicon `onsk-mark.png`), **`PDF Extractor`** title (`20 px`), deep navy (`#022354`) and corporate blue (`#025ba8`) accent palette on calm slate light/dark surfaces with View Transitions radial dark-mode toggle.
- **Navigation & Controls:** Server status chip + refresh, searchable **History drawer** (`GET /extractions` with filename/ID/engine filter, timestamps, engine pill, page/table counts, translation tags), and collapsible **Advanced options** (`PDF password`, auto-expanded for protected PDFs; `LLM OCR Correction`; `Auto-convert on extract`). No page-range input is exposed.
- **Progress & CTA:** Progress bar with single right-aligned page counter, `tabular-nums` `h:mm:ss` timer, state-accurate CTA (`Preview preprocessing` → `Run OCR` → `Extract again` / `New upload`), Force Stop (`?force=true`), and `Ctrl+Enter` / `Esc` shortcuts.
- **Results Review:** Sticky `Text | Tables | Exports` toolbar with `Pages` filter, quick primary download, compact expandable diagnostic chips (empty pages, `grid_review_cells` reasons, low-text pages), single-table segmented toggle (`Final` | `Original` | `Diff` + optional `Candidate`), side-by-side **Split Compare** modal (preprocessed image vs extracted text/tables), **Exports** cards restricted to **Word & PDF** (plus **Excel** only when tables are present) with **Download all**, and corner toast notifications.
