"""
api.py — FastAPI wrapper around the PaddleOCR-VL 1.5 pipeline.

Single, simple endpoint:
    GET  /          → health check
    POST /extract   → upload a PDF file with an optional password.
                      - If unprotected: processes immediately.
                      - If protected + valid password: processes immediately.
                      - If protected + no password (or unknown): skips the file cleanly without crashing.

Usage:
    venv\\Scripts\\python api.py
    (or: venv\\Scripts\\python -m uvicorn api:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 1 --timeout-keep-alive 2)
"""

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Optional
import copy
import json
import os
import shutil
import sys
import threading
import time

# FastAPI's responses module only catches ModuleNotFoundError (not ImportError)
# when optional ujson/orjson DLLs are blocked by Windows Application Control.
for _opt_json in ("ujson", "orjson"):
    try:
        __import__(_opt_json)
    except ImportError:
        sys.modules[_opt_json] = None

import fitz
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

# Reuse existing OCR processing functions — no second implementation
from pipeline import (
    create_ocr_pipeline,
    get_active_vl_backend,
    stop_managed_llama_server,
    process_pdf,
    to_builtin,
    format_extracted_text,
    build_structured_result,
    write_html_outputs,
    save_browser_screenshots,
    export_documents_tables_to_excel,
)

# Permanent output directory (same as CLI mode)
OUT_DIR = Path("outputs")
LOG_PATH = OUT_DIR / "ocr_errors.log"


# ---------------------------------------------------------------------------
# Lifespan: load the model ONCE at startup, reuse for every request
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("=" * 55)
    print("Initializing PaddleOCR-VL 1.5 ...")
    print("=" * 55)
    try:
        app.state.ocr_pipeline = create_ocr_pipeline()
        app.state.vl_backend = get_active_vl_backend()
        # Serialise concurrent requests — OCR model is not thread-safe
        app.state.ocr_lock = Lock()
        print("=" * 55)
        print(f"PaddleOCR-VL 1.5 ready (backend: {app.state.vl_backend}). API is live.")
        print("Docs: http://127.0.0.1:8000/docs")
        print("=" * 55)
        yield
    except Exception as exc:
        print(f"OCR initialization failed: {exc}")
        raise
    finally:
        print("Shutting down PaddleOCR API server...")
        if hasattr(app.state, "ocr_pipeline"):
            app.state.ocr_pipeline = None
        stop_managed_llama_server()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="PaddleOCR PDF Extraction API",
    description=(
        "Extract structured text, layout regions, tables (HTML + PNG), and "
        "multi-sheet Excel files (.xlsx) from PDF files using PaddleOCR-VL 1.5."
    ),
    version="1.2.0",
    lifespan=lifespan,
)


def _log_status(filename: str, level: str, message: str):
    """Log skip or error event to outputs/ocr_errors.log."""
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{timestamp}] [{level.upper()}] {filename} - {message}\n"
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(entry)
    except Exception:
        pass


def _process_and_build_response(filename: str, document: dict, request_start: Optional[float] = None) -> dict:
    """Write text, HTML gallery, table PNGs, Excel workbooks, JSON, and format API response."""
    document["filename"] = filename
    pdf_stem = Path(filename).stem
    documents = [document]

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Write HTML gallery (index.html + one HTML file per table)
    html_start = time.perf_counter()
    _, table_dir, table_count = write_html_outputs(documents, OUT_DIR)
    html_seconds = time.perf_counter() - html_start
    print(f"HTML gallery written. Tables found: {table_count}")

    # 2. Write Excel workbook (one sheet per distinct table, multi-page merged)
    excel_start = time.perf_counter()
    excel_files = export_documents_tables_to_excel(documents, OUT_DIR)
    excel_seconds = time.perf_counter() - excel_start
    excel_paths = [str(p) for p in excel_files]

    # 3. Screenshot each individual table in Chromium (single browser launch for all tables)
    screenshot_start = time.perf_counter()
    screenshots = []
    screenshot_errors = []
    screenshot_targets = []
    for page in document.get("pages", []):
        for region in page.get("regions", []):
            if region.get("type") != "table":
                continue

            table_html_filename = f"table_{pdf_stem}_p{page['page_number']:02d}_r{region['region_id']}.html"
            table_html_path = table_dir / table_html_filename
            if not table_html_path.exists():
                continue

            screenshot_name = f"table_render_{pdf_stem}_p{page['page_number']:02d}_r{region['region_id']}.png"
            screenshot_path = table_dir / screenshot_name
            screenshot_targets.append((region, table_html_filename, table_html_path, screenshot_name, screenshot_path))

    if screenshot_targets:
        try:
            save_browser_screenshots([(t[2], t[4]) for t in screenshot_targets])
            for region, _html_name, _html_path, screenshot_name, screenshot_path in screenshot_targets:
                region["table_png"] = str(screenshot_path)
                screenshots.append(str(screenshot_path))
                print(f"Screenshot saved: {screenshot_name}")
        except Exception as exc:
            msg = f"Playwright screenshot failed: {exc}"
            print(msg)
            screenshot_errors.append(msg)
            for region, _html_name, _html_path, _screenshot_name, _screenshot_path in screenshot_targets:
                fallback_png = region.get("table_png")
                if fallback_png and Path(fallback_png).is_file():
                    screenshots.append(fallback_png)
    screenshot_seconds = time.perf_counter() - screenshot_start

    total_api_seconds = (
        time.perf_counter() - request_start
        if request_start is not None
        else document.get("timings", {}).get("processing_seconds", 0.0) + html_seconds + excel_seconds + screenshot_seconds
    )

    extra_timings = {
        "HTML": html_seconds,
        "Excel": excel_seconds,
        "Screenshots": screenshot_seconds,
        "Total Request": total_api_seconds,
    }

    # 4. Write extracted_text.txt with document & per-page OCR timings
    extracted_text_path = OUT_DIR / "extracted_text.txt"
    extracted_text_path.write_text(
        format_extracted_text(documents, extra_timings=extra_timings),
        encoding="utf-8",
    )
    print(f"Saved: {extracted_text_path}")

    # 5. Write structured_output.json matching CLI schema (clean copy without _comparison)
    json_docs = copy.deepcopy(documents)
    for d in json_docs:
        for p in d.get("pages", []):
            p.pop("_comparison", None)

    structured_json_path = OUT_DIR / "structured_output.json"
    json_start = time.perf_counter()
    performance_info = {
        "html_generation_seconds": round(html_seconds, 2),
        "excel_generation_seconds": round(excel_seconds, 2),
        "screenshot_seconds": round(screenshot_seconds, 2),
        "total_pipeline_seconds": round(total_api_seconds, 2),
    }
    structured_result = build_structured_result(
        documents=json_docs,
        errors=[],
        performance=performance_info,
    )
    structured_json_path.write_text(
        json.dumps(to_builtin(structured_result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    json_seconds = time.perf_counter() - json_start
    structured_result["performance"]["json_generation_seconds"] = round(json_seconds, 2)
    structured_json_path.write_text(
        json.dumps(to_builtin(structured_result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    doc_timings = dict(document.get("timings", {}))
    doc_timings.update({
        "html_generation_seconds": round(html_seconds, 2),
        "excel_generation_seconds": round(excel_seconds, 2),
        "screenshot_seconds": round(screenshot_seconds, 2),
        "total_api_seconds": round(total_api_seconds, 2),
    })

    # 6. Print timing breakdown to API terminal
    print("\n" + "=" * 58)
    print("PERFORMANCE TIMINGS (API)")
    print("=" * 58)
    print(f"File           : {filename}")
    print(f"VL Backend     : {get_active_vl_backend()}")
    print(f"Total Request  : {total_api_seconds:.2f}s")
    print(f"PDF Loading    : {doc_timings.get('pdf_loading_seconds', 0):.2f}s")
    print(f"Preprocessing  : {doc_timings.get('total_preprocessing_seconds', 0):.2f}s")
    print(f"OCR Inference  : {doc_timings.get('total_inference_seconds', 0):.2f}s")
    print(f"HTML / Excel   : {html_seconds:.2f}s / {excel_seconds:.2f}s")
    print(f"Screenshots    : {screenshot_seconds:.2f}s")
    print("=" * 58)

    # 7. Build response dict
    response_data = {
        "status": "success",
        "filename": filename,
        "model": "PaddleOCR-VL 1.5",
        "vl_backend": get_active_vl_backend(),
        "summary": {
            "page_count": document.get("page_count", len(document.get("pages", []))),
            "region_count": sum(len(page.get("regions", [])) for page in document.get("pages", [])),
            "table_count": table_count,
            "excel_workbook_count": len(excel_files),
            "timings": doc_timings,
        },
        "outputs": {
            "extracted_text": str(extracted_text_path),
            "structured_json": str(structured_json_path),
            "html_gallery": str(table_dir / "index.html"),
            "table_screenshots": screenshots,
            "screenshot_errors": screenshot_errors,
            "excel_tables": excel_paths,
        },
        "document": document,
    }
    return response_data


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", summary="Health check")
def home():
    return {
        "status": "running",
        "model": "PaddleOCR-VL 1.5",
        "vl_backend": getattr(app.state, "vl_backend", get_active_vl_backend()),
        "usage": "POST /extract with a PDF file and optional password",
        "docs": "http://127.0.0.1:8000/docs",
    }


@app.post("/extract", summary="Extract text, tables & Excel from a PDF")
def extract_pdf(
    file: UploadFile = File(..., description="PDF file to process"),
    password: Optional[str] = Form(default=None, description="Password if PDF is protected (leave blank to skip)"),
):
    """Single, simple endpoint to extract a PDF.
    
    - Normal PDFs: extracted immediately.
    - Protected PDFs with valid password: authenticated and extracted.
    - Protected PDFs without password (or unknown): skipped cleanly without crashing.
    """
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")

    request_start = time.perf_counter()

    # Clean Swagger placeholder "string" or whitespace
    clean_password = None
    if isinstance(password, str):
        val = password.strip()
        if val and val.lower() != "string":
            clean_password = val

    try:
        with TemporaryDirectory(prefix="paddleocr_api_") as temp_dir:
            temp_path = Path(temp_dir)
            pdf_path = temp_path / "uploaded_document.pdf"

            # 1. Save uploaded file to temp folder
            with pdf_path.open("wb") as dest:
                shutil.copyfileobj(file.file, dest)

            if pdf_path.stat().st_size == 0:
                raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")

            with pdf_path.open("rb") as src:
                if not src.read(5).startswith(b"%PDF-"):
                    raise HTTPException(status_code=400, detail="File does not have a valid PDF signature.")

            # 2. Inspect encryption with PyMuPDF
            try:
                doc = fitz.open(str(pdf_path))
                is_encrypted = bool(getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Corrupt or unreadable PDF: {exc}")

            # 3. Handle protected PDF
            if is_encrypted:
                if clean_password:
                    # User provided a password -> verify it
                    authenticated = bool(doc.authenticate(clean_password))
                    doc.close()
                    if not authenticated:
                        # Incorrect password -> skip file cleanly as requested
                        _log_status(file.filename, "WARNING", "Incorrect password provided; file skipped")
                        print(f"[API] Incorrect password for protected PDF '{file.filename}'. Skipping file.")
                        return JSONResponse(
                            status_code=200,
                            content={
                                "status": "skipped",
                                "filename": file.filename,
                                "reason": "incorrect_password",
                                "message": f"Password was incorrect for '{file.filename}'. Skipped from processing."
                            }
                        )
                else:
                    # User doesn't know password / left it blank -> skip file cleanly!
                    doc.close()
                    _log_status(file.filename, "WARNING", "Password-protected PDF skipped (no password provided)")
                    print(f"[API] Protected PDF '{file.filename}' skipped because no password was provided.")
                    return JSONResponse(
                        status_code=200,
                        content={
                            "status": "skipped",
                            "filename": file.filename,
                            "reason": "password_protected",
                            "message": f"PDF '{file.filename}' is password-protected. Skipped from processing because no password was provided."
                        }
                    )
            else:
                doc.close()

            # 4. Run OCR pipeline (unprotected or unlocked)
            print(f"\nProcessing: {file.filename}")
            with app.state.ocr_lock:
                document = process_pdf(
                    pdf_path,
                    app.state.ocr_pipeline,
                    temp_path,
                    password=clean_password,
                    interactive=False,
                )

            # 5. Build and return structured response
            response_data = _process_and_build_response(file.filename, document, request_start=request_start)
            return JSONResponse(content=to_builtin(response_data))

    except HTTPException:
        raise
    except Exception as exc:
        print(f"OCR processing failed: {exc}")
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {str(exc)}")
    finally:
        file.file.close()


def run_server(host: str = "127.0.0.1", port: int = 8000):
    """Run Uvicorn with fast Ctrl+C shutdown (no reloader lag, 1s graceful timeout)."""
    import uvicorn

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        timeout_graceful_shutdown=1,
        timeout_keep_alive=2,
    )
    server = uvicorn.Server(config)
    shutting_down = False

    def _fast_shutdown(signum, frame):
        nonlocal shutting_down
        if shutting_down:
            print("\nForce exiting immediately...")
            stop_managed_llama_server()
            os._exit(0)
        shutting_down = True
        print("\nCtrl+C received — stopping server...")
        server.should_exit = True
        server.force_exit = True

        def _watchdog():
            time.sleep(1.5)
            stop_managed_llama_server()
            os._exit(0)

        threading.Thread(target=_watchdog, daemon=True).start()

    # uvicorn 0.54 uses server.handle_exit inside capture_signals()
    server.handle_exit = _fast_shutdown
    server.run()


if __name__ == "__main__":
    run_server()
