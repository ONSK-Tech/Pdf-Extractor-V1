"""
api.py — FastAPI wrapper around the PaddleOCR-VL 1.5 pipeline.

Endpoints:
    GET  /                       → basic server status
    GET  /workspace              → bundled React/Vite frontend (when built)
    GET  /health                 → deep VLM + storage health check (optional ?recover=true)
    POST /inspect                → fast preflight PDF check (page count + encryption flag)
    GET  /progress/{token}       → live per-page extraction progress for active uploads
    POST /extract                → upload a PDF file with optional password & progress_token
    GET  /downloads/{file_path}  → download generated TXT/JSON/Excel/DOCX/PDF/PNG/ZIP exports
    GET  /diagnostics/logs       → recent events, error logs, llama-server log tail & failed jobs
    POST /feedback               → report wrong extraction linked to a request_id

Usage:
    venv\\Scripts\\python api.py
"""

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Optional
import copy
import inspect
import json
import os
import shutil
import sys
import threading
import time
import traceback
from urllib.parse import quote
import zipfile

# FastAPI's responses module only catches ModuleNotFoundError (not ImportError)
# when optional ujson/orjson DLLs are blocked by Windows Application Control.
for _opt_json in ("ujson", "orjson"):
    try:
        __import__(_opt_json)
    except ImportError:
        sys.modules[_opt_json] = None

import pymupdf as fitz
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

# Reuse existing OCR processing functions — no second implementation
from vlm_server import (
    create_ocr_pipeline,
    ensure_vlm_healthy,
    get_active_vl_backend,
    get_llama_log_tail,
    get_managed_llama_status,
    stop_managed_llama_server,
)
from pdf_extractor import (
    ExtractionStoppedError,
    SUPPORTED_IMAGE_EXTENSIONS,
    is_supported_image_path,
    process_pdf,
    validate_image_file,
)
from layout_sort import to_builtin
from exporters import (
    format_extracted_text,
    build_structured_result,
    write_html_outputs,
    save_browser_screenshots,
    export_documents_tables_to_excel,
    export_document_to_docx,
    export_document_to_pdf_report,
)
from diagnostics import (
    create_extraction_output_dir,
    inspect_extraction_quality,
    new_request_id,
    quarantine_failed_pdf,
    read_diagnostics_summary,
    record_api_event,
    save_user_feedback,
)

# Permanent output directory (same as CLI mode)
OUT_DIR = Path("outputs")
LOG_PATH = OUT_DIR / "ocr_errors.log"
_FRONTEND_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
_BLOCKED_DOWNLOAD_ROOTS = {"logs", "failed_jobs"}
_PROGRESS_LOCK = Lock()
_PROGRESS_STATE: dict[str, dict] = {}


def _compute_progress_fraction(phase: str, completed_pages: int, total_pages: int) -> float:
    if phase == "opening":
        return 0.02
    if phase == "waiting":
        return 0.05
    if phase == "reading":
        return 0.08
    if phase == "extracting":
        ratio = (completed_pages / total_pages) if total_pages > 0 else 0.0
        return round(min(0.86, max(0.08, 0.08 + 0.78 * ratio)), 3)
    if phase == "layout":
        return 0.88
    if phase == "exporting":
        return 0.92
    if phase == "finalizing":
        return 0.97
    return 0.0


def _set_progress(
    token: Optional[str],
    phase: str,
    completed_pages: int = 0,
    total_pages: int = 0,
) -> None:
    if not token:
        return
    clean_token = str(token).strip()
    if not clean_token:
        return
    now = time.time()
    with _PROGRESS_LOCK:
        if len(_PROGRESS_STATE) > 100:
            cutoff = now - 7200
            stale = [k for k, v in _PROGRESS_STATE.items() if v.get("updated_at", 0) < cutoff]
            for k in stale:
                _PROGRESS_STATE.pop(k, None)
        existing = _PROGRESS_STATE.get(clean_token) or {}
        _PROGRESS_STATE[clean_token] = {
            "phase": phase,
            "completed_pages": int(completed_pages),
            "total_pages": int(total_pages),
            "fraction": _compute_progress_fraction(phase, int(completed_pages), int(total_pages)),
            "stop_requested": bool(existing.get("stop_requested", False)),
            "updated_at": now,
        }


def _request_stop(token: Optional[str]) -> bool:
    if not token:
        return False
    clean_token = str(token).strip()
    if not clean_token:
        return False
    with _PROGRESS_LOCK:
        existing = _PROGRESS_STATE.get(clean_token) or {
            "phase": "waiting",
            "completed_pages": 0,
            "total_pages": 0,
            "fraction": 0.05,
        }
        existing["stop_requested"] = True
        existing["updated_at"] = time.time()
        _PROGRESS_STATE[clean_token] = existing
    return True


def _is_stop_requested(token: Optional[str]) -> bool:
    if not token:
        return False
    clean_token = str(token).strip()
    if not clean_token:
        return False
    with _PROGRESS_LOCK:
        entry = _PROGRESS_STATE.get(clean_token)
        return bool(entry and entry.get("stop_requested", False))


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=1, description="Correlation ID from /extract response or X-Request-ID header")
    issue_type: str = Field(..., min_length=1, description="Short category, e.g. wrong_text, missed_table, layout_order, handwriting_error")
    page_number: Optional[int] = Field(default=None, ge=1, description="1-based page number where the issue occurred")
    notes: str = Field(default="", description="Operator or user notes describing the mistake")


def _parse_cors_origins() -> list[str]:
    raw = os.environ.get("PADDLEOCR_CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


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

        record_api_event(OUT_DIR, {
            "request_id": "startup",
            "level": "INFO",
            "stage": "startup",
            "status": "ready",
            "vl_backend": app.state.vl_backend,
            "message": f"PaddleOCR-VL 1.5 ready ({app.state.vl_backend})",
        })
        print("=" * 55)
        print(f"PaddleOCR-VL 1.5 ready (backend: {app.state.vl_backend}). API is live.")
        print("Frontend UI : http://127.0.0.1:8000/workspace")
        print("Swagger Docs: http://127.0.0.1:8000/docs")
        print("=" * 55)
        yield
    except Exception as exc:
        _log_status("STARTUP", "ERROR", f"OCR initialization failed: {exc}")
        record_api_event(OUT_DIR, {
            "request_id": "startup",
            "level": "ERROR",
            "stage": "startup",
            "status": "failed",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "llama_log_tail": get_llama_log_tail(15),
        })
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
    version="1.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    incoming = (request.headers.get("X-Request-ID") or "").strip()
    request_id = incoming[:64] if incoming else new_request_id()
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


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


def _process_and_build_response(
    filename: str,
    document: dict,
    request_start: Optional[float] = None,
    request_id: Optional[str] = None,
) -> dict:
    """Write text, HTML gallery, table PNGs, Excel workbooks, JSON, and format API response."""
    document["filename"] = filename
    pdf_stem = Path(filename).stem
    documents = [document]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    job_dir = create_extraction_output_dir(OUT_DIR)

    # 1. Write HTML gallery (index.html + one HTML file per table)
    html_start = time.perf_counter()
    _, table_dir, table_count = write_html_outputs(documents, job_dir)
    html_seconds = time.perf_counter() - html_start
    print(f"HTML gallery written. Tables found: {table_count}")

    # 2. Write Excel workbook (one sheet per distinct table, multi-page merged)
    excel_start = time.perf_counter()
    excel_files = export_documents_tables_to_excel(documents, job_dir)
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

    # 4. Write extracted_text.txt into this extraction's folder and mirror latest to OUT_DIR
    extracted_text = format_extracted_text(documents, extra_timings=extra_timings)
    extracted_text_path = job_dir / "extracted_text.txt"
    extracted_text_path.write_text(extracted_text, encoding="utf-8")
    if job_dir != OUT_DIR:
        (OUT_DIR / "extracted_text.txt").write_text(extracted_text, encoding="utf-8")
    print(f"Saved: {extracted_text_path}")

    # 5. Write structured_output.json matching CLI schema (clean copy without _comparison)
    json_docs = copy.deepcopy(documents)
    for d in json_docs:
        for p in d.get("pages", []):
            p.pop("_comparison", None)

    structured_json_path = job_dir / "structured_output.json"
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
    serialized_json = json.dumps(to_builtin(structured_result), ensure_ascii=False, indent=2)
    structured_json_path.write_text(serialized_json, encoding="utf-8")

    doc_timings = dict(document.get("timings", {}))
    doc_timings.update({
        "html_generation_seconds": round(html_seconds, 2),
        "excel_generation_seconds": round(excel_seconds, 2),
        "screenshot_seconds": round(screenshot_seconds, 2),
        "total_api_seconds": round(total_api_seconds, 2),
    })

    quality = inspect_extraction_quality(document, screenshot_errors=screenshot_errors)
    if quality["warnings"]:
        summary_msgs = "; ".join(w["message"] for w in quality["warnings"][:5])
        _log_status(filename, "WARNING", f"[{request_id or '-'}] Quality alerts: {summary_msgs}")

    # 6. Build Word (.docx), searchable PDF (.pdf), HTML gallery ZIP + download descriptors
    docx_path: Optional[Path] = None
    try:
        docx_path = export_document_to_docx(document, job_dir / f"{pdf_stem}_extracted.docx")
    except Exception as exc:
        _log_status(filename, "WARNING", f"[{request_id or '-'}] DOCX export skipped: {exc}")

    report_pdf_path: Optional[Path] = None
    try:
        report_pdf_path = export_document_to_pdf_report(document, job_dir / f"{pdf_stem}_extracted.pdf")
    except Exception as exc:
        _log_status(filename, "WARNING", f"[{request_id or '-'}] PDF report export skipped: {exc}")

    gallery_zip_path: Optional[Path] = None
    if table_count > 0 and table_dir.is_dir():
        zip_name = f"{pdf_stem}_table_html.zip"
        candidate_zip = job_dir / zip_name
        with zipfile.ZipFile(candidate_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(table_dir.iterdir()):
                if item.is_file():
                    zf.write(item, arcname=item.name)
        gallery_zip_path = candidate_zip

    job_slug = quote(job_dir.name)
    downloads = []
    if docx_path is not None and docx_path.is_file():
        downloads.append({
            "kind": "Word",
            "filename": docx_path.name,
            "path": f"/downloads/{job_slug}/{quote(docx_path.name)}",
        })
    if report_pdf_path is not None and report_pdf_path.is_file():
        downloads.append({
            "kind": "PDF",
            "filename": report_pdf_path.name,
            "path": f"/downloads/{job_slug}/{quote(report_pdf_path.name)}",
        })
    downloads.extend([
        {
            "kind": "Text",
            "filename": extracted_text_path.name,
            "path": f"/downloads/{job_slug}/{quote(extracted_text_path.name)}",
        },
        {
            "kind": "JSON",
            "filename": structured_json_path.name,
            "path": f"/downloads/{job_slug}/{quote(structured_json_path.name)}",
        },
    ])
    for excel_path in excel_files:
        ep = Path(excel_path)
        downloads.append({
            "kind": "Excel",
            "filename": ep.name,
            "path": f"/downloads/{job_slug}/excel/{quote(ep.name)}",
        })
    if gallery_zip_path is not None and gallery_zip_path.is_file():
        downloads.append({
            "kind": "HTML gallery",
            "filename": gallery_zip_path.name,
            "path": f"/downloads/{job_slug}/{quote(gallery_zip_path.name)}",
        })
    for shot in screenshots:
        sp = Path(shot)
        downloads.append({
            "kind": "Image",
            "filename": sp.name,
            "path": f"/downloads/{job_slug}/table_html/{quote(sp.name)}",
        })

    # 7. Print timing breakdown to API terminal
    print("\n" + "=" * 58)
    print("PERFORMANCE TIMINGS (API)")
    print("=" * 58)
    if request_id:
        print(f"Request ID     : {request_id}")
    print(f"File           : {filename}")
    print(f"VL Backend     : {get_active_vl_backend()}")
    print(f"Total Request  : {total_api_seconds:.2f}s")
    print(f"PDF Loading    : {doc_timings.get('pdf_loading_seconds', 0):.2f}s")
    print(f"Preprocessing  : {doc_timings.get('total_preprocessing_seconds', 0):.2f}s")
    print(f"OCR Inference  : {doc_timings.get('total_inference_seconds', 0):.2f}s")
    print(f"HTML / Excel   : {html_seconds:.2f}s / {excel_seconds:.2f}s")
    print(f"Screenshots    : {screenshot_seconds:.2f}s")
    print("=" * 58)

    # 8. Build response dict
    response_data = {
        "status": "success",
        "request_id": request_id,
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
        "diagnostics": {
            "request_id": request_id,
            "extraction_id": job_dir.name,
            "extraction_dir": str(job_dir),
            **quality,
        },
        "downloads": downloads,
        "outputs": {
            "extracted_text": str(extracted_text_path),
            "structured_json": str(structured_json_path),
            "docx_report": str(docx_path) if docx_path else None,
            "pdf_report": str(report_pdf_path) if report_pdf_path else None,
            "html_gallery": str(table_dir / "index.html"),
            "html_gallery_zip": str(gallery_zip_path) if gallery_zip_path else None,
            "table_screenshots": screenshots,
            "screenshot_errors": screenshot_errors,
            "excel_tables": excel_paths,
        },
        "document": document,
    }
    return response_data


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    base_resolved = base_dir.resolve()
    target = (base_resolved / rel_path).resolve()
    if target == base_resolved or not target.is_relative_to(base_resolved):
        raise HTTPException(status_code=403, detail="Invalid path.")
    return target


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", summary="Basic status check")
def home():
    return {
        "status": "running",
        "model": "PaddleOCR-VL 1.5",
        "vl_backend": getattr(app.state, "vl_backend", get_active_vl_backend()),
        "health_url": "/health",
        "workspace_url": "/workspace",
        "frontend_built": (_FRONTEND_DIST_DIR / "index.html").is_file(),
        "usage": "POST /extract with a PDF file and optional password",
        "docs": "http://127.0.0.1:8000/docs",
    }


@app.get("/downloads/{file_path:path}", summary="Download generated extraction artifacts")
def download_output_file(file_path: str, inline: bool = Query(default=False)):
    base_dir = OUT_DIR.resolve()
    target = _safe_resolve_under(base_dir, file_path)
    rel_parts = target.relative_to(base_dir).parts
    if not rel_parts or rel_parts[0] in _BLOCKED_DOWNLOAD_ROOTS or target.suffix.lower() == ".log":
        raise HTTPException(status_code=403, detail="Access to internal log/quarantine files is restricted.")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Requested export file was not found.")
    disposition = "inline" if inline else "attachment"
    return FileResponse(
        path=str(target),
        filename=target.name,
        content_disposition_type=disposition,
    )


def _serve_workspace_entry(rel_path: str = ""):
    dist_dir = _FRONTEND_DIST_DIR.resolve()
    index_file = dist_dir / "index.html"
    if not index_file.is_file():
        return HTMLResponse(
            status_code=503,
            content=(
                "<html><body style='font-family:system-ui,sans-serif;max-width:640px;margin:48px auto;padding:0 16px'>"
                "<h2>Frontend bundle not built yet</h2>"
                "<p><code>frontend/dist/index.html</code> was not found.</p>"
                "<p>To build the bundled UI once: <code>cd frontend &amp;&amp; npm ci &amp;&amp; npm run build</code></p>"
                "<p>Or run Vite dev mode at <code>http://localhost:5173</code> with <code>npm run dev</code>.</p>"
                "</body></html>"
            ),
        )
    cleaned = rel_path.strip("/")
    if not cleaned:
        return FileResponse(path=str(index_file))
    candidate = _safe_resolve_under(dist_dir, cleaned)
    if candidate.is_file():
        return FileResponse(path=str(candidate))
    # Fallback to SPA index.html for client-side paths without file extensions
    if "." not in Path(cleaned).name:
        return FileResponse(path=str(index_file))
    raise HTTPException(status_code=404, detail="Frontend asset not found.")


@app.get("/workspace", summary="Serve bundled React/Vite frontend", include_in_schema=False)
@app.get("/workspace/{asset_path:path}", summary="Serve bundled React/Vite frontend assets", include_in_schema=False)
def serve_workspace(asset_path: str = ""):
    return _serve_workspace_entry(asset_path)


@app.get("/assets/{asset_path:path}", summary="Serve Vite root-relative assets", include_in_schema=False)
def serve_root_assets(asset_path: str):
    return _serve_workspace_entry(f"assets/{asset_path}")


@app.get("/health", summary="Deep health check for VLM server, model state, and storage")
def health_check(
    recover: bool = Query(default=False, description="Attempt to restart managed llama-server if it crashed"),
):
    model_loaded = getattr(app.state, "ocr_pipeline", None) is not None
    vlm_status = ensure_vlm_healthy(auto_restart=recover) if recover else get_managed_llama_status()
    if vlm_status.get("port_changed") and hasattr(app.state, "ocr_lock"):
        with app.state.ocr_lock:
            app.state.ocr_pipeline = create_ocr_pipeline()
            model_loaded = app.state.ocr_pipeline is not None

    output_writable = True
    storage_error = None
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        probe = OUT_DIR / ".health_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except Exception as exc:
        output_writable = False
        storage_error = str(exc)

    healthy = bool(model_loaded and vlm_status.get("ready", False) and output_writable)
    payload = {
        "status": "healthy" if healthy else "degraded",
        "model": "PaddleOCR-VL 1.5",
        "model_loaded": model_loaded,
        "output_dir_writable": output_writable,
        "storage_error": storage_error,
        "vlm": vlm_status,
    }
    return JSONResponse(status_code=200 if healthy else 503, content=payload)


@app.get("/diagnostics/logs", summary="Inspect recent extraction events, errors, VLM logs & failed jobs")
def get_diagnostics_logs(
    limit: int = Query(default=50, ge=1, le=500, description="Maximum items to return per section"),
    level: Optional[str] = Query(default=None, description="Optional event level filter (INFO, WARNING, ERROR)"),
):
    summary = read_diagnostics_summary(OUT_DIR, limit=limit, level=level)
    summary["vlm_status"] = get_managed_llama_status()
    return summary


@app.post("/feedback", summary="Report an extraction or accuracy issue for a processed request_id")
def submit_feedback(payload: FeedbackRequest, request: Request):
    entry = save_user_feedback(
        OUT_DIR,
        request_id=payload.request_id,
        issue_type=payload.issue_type,
        page_number=payload.page_number,
        notes=payload.notes,
    )
    _log_status(payload.request_id, "WARNING", f"User feedback ({payload.issue_type}, page={payload.page_number}): {payload.notes}")
    return {
        "status": "recorded",
        "feedback": entry,
    }


def _is_supported_upload(filename: Optional[str]) -> tuple[bool, str]:
    suffix = Path(filename or "").suffix.lower()
    if suffix == ".pdf" or suffix in SUPPORTED_IMAGE_EXTENSIONS:
        return True, suffix
    return False, suffix


@app.post("/inspect", summary="Inspect a PDF or image for page count and encryption status")
def inspect_pdf_upload(
    file: UploadFile = File(..., description="PDF or image file to inspect"),
):
    """Fast preflight inspection used by the frontend before queueing extractions."""
    filename = file.filename or "uploaded_file"
    supported, suffix = _is_supported_upload(file.filename)
    if not supported:
        return JSONResponse(
            status_code=400,
            content={"detail": "Please upload a valid PDF or image file (.pdf, .png, .jpg, .jpeg, .webp, .bmp, .tif)."},
        )
    try:
        with TemporaryDirectory(prefix="paddleocr_inspect_") as temp_dir:
            upload_path = Path(temp_dir) / f"inspect_document{suffix}"
            with upload_path.open("wb") as dest:
                shutil.copyfileobj(file.file, dest)
            if upload_path.stat().st_size == 0:
                return JSONResponse(status_code=400, content={"detail": "Uploaded file is empty."})

            if suffix in SUPPORTED_IMAGE_EXTENSIONS:
                try:
                    validate_image_file(upload_path)
                except Exception as exc:
                    return JSONResponse(status_code=400, content={"detail": f"Corrupt or unreadable image: {exc}"})
                return {
                    "filename": filename,
                    "page_count": 1,
                    "password_protected": False,
                    "file_type": "image",
                }

            with upload_path.open("rb") as src:
                if not src.read(5).startswith(b"%PDF-"):
                    return JSONResponse(status_code=400, content={"detail": "File does not have a valid PDF signature."})
            try:
                doc = fitz.open(str(upload_path))
            except Exception as exc:
                return JSONResponse(status_code=400, content={"detail": f"Corrupt or unreadable PDF: {exc}"})
            try:
                is_encrypted = bool(getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False))
                page_count = int(len(doc))
            finally:
                doc.close()
            if page_count <= 0:
                return JSONResponse(status_code=400, content={"detail": "PDF contains zero pages."})
            return {
                "filename": filename,
                "page_count": page_count,
                "password_protected": is_encrypted,
                "file_type": "pdf",
            }
    finally:
        file.file.close()


@app.get("/progress/{token}", summary="Poll live page extraction progress for an active upload")
def get_extract_progress(token: str):
    with _PROGRESS_LOCK:
        entry = _PROGRESS_STATE.get(token)
    if entry is None:
        raise HTTPException(status_code=404, detail="Progress token not found.")
    return {
        "phase": entry["phase"],
        "completed_pages": entry["completed_pages"],
        "total_pages": entry["total_pages"],
        "fraction": entry.get("fraction", 0.0),
        "stop_requested": bool(entry.get("stop_requested", False)),
    }


@app.post("/progress/{token}/stop", summary="Request cancellation of an active upload extraction")
def stop_extract_progress(token: str):
    _request_stop(token)
    return {
        "status": "stopping",
        "token": token,
        "stop_requested": True,
    }


@app.post("/extract", summary="Extract text, tables from a PDF or image")
def extract_pdf(
    request: Request,
    file: UploadFile = File(..., description="PDF or image file to process"),
    password: Optional[str] = Form(default=None, description="Password if PDF is protected (leave blank to skip)"),
    progress_token: Optional[str] = Form(default=None, description="Optional client progress polling token"),
):
    """Single, simple endpoint to extract a PDF or image with request-level tracing and diagnostics."""
    request_id = getattr(request.state, "request_id", None) or new_request_id()
    filename = file.filename or "uploaded.pdf"
    stage = "upload_validation"
    _set_progress(progress_token, "opening", 0, 0)

    supported, suffix = _is_supported_upload(file.filename)
    if not supported:
        _log_status(filename, "WARNING", f"[{request_id}] Rejected unsupported upload ({suffix or 'no extension'})")
        record_api_event(OUT_DIR, {
            "request_id": request_id,
            "filename": filename,
            "level": "WARNING",
            "stage": stage,
            "status": "failed",
            "message": "Unsupported file extension (expected PDF or image)",
        })
        return JSONResponse(
            status_code=400,
            content={
                "detail": "Please upload a valid PDF or image file (.pdf, .png, .jpg, .jpeg, .webp, .bmp, .tif).",
                "request_id": request_id,
                "stage": stage,
            },
        )

    request_start = time.perf_counter()

    # Clean Swagger placeholder "string" or whitespace
    clean_password = None
    if isinstance(password, str):
        val = password.strip()
        if val and val.lower() != "string":
            clean_password = val

    pdf_path: Optional[Path] = None
    try:
        with TemporaryDirectory(prefix="paddleocr_api_") as temp_dir:
            temp_path = Path(temp_dir)
            pdf_path = temp_path / f"uploaded_document{suffix}"

            # 1. Save uploaded file to temp folder
            with pdf_path.open("wb") as dest:
                shutil.copyfileobj(file.file, dest)

            if pdf_path.stat().st_size == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")

            is_image = is_supported_image_path(pdf_path)
            if is_image:
                stage = "image_validation"
                try:
                    validate_image_file(pdf_path)
                except Exception as exc:
                    quarantine = quarantine_failed_pdf(
                        OUT_DIR, request_id, filename, pdf_path, stage, exc,
                    )
                    _log_status(filename, "ERROR", f"[{request_id}] Corrupt image at {stage}: {exc}")
                    record_api_event(OUT_DIR, {
                        "request_id": request_id,
                        "filename": filename,
                        "level": "ERROR",
                        "stage": stage,
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                        "quarantine_dir": quarantine.get("quarantine_dir"),
                    })
                    return JSONResponse(
                        status_code=400,
                        content={
                            "detail": f"Corrupt or unreadable image: {exc}",
                            "request_id": request_id,
                            "stage": stage,
                            "quarantine": quarantine,
                        },
                    )
                is_encrypted = False
                total_doc_pages = 1
            else:
                with pdf_path.open("rb") as src:
                    if not src.read(5).startswith(b"%PDF-"):
                        raise HTTPException(status_code=400, detail="File does not have a valid PDF signature.")

                # 2. Inspect encryption with PyMuPDF
                stage = "encryption_check"
                try:
                    doc = fitz.open(str(pdf_path))
                    is_encrypted = bool(getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False))
                except Exception as exc:
                    quarantine = quarantine_failed_pdf(
                        OUT_DIR, request_id, filename, pdf_path, stage, exc,
                    )
                    _log_status(filename, "ERROR", f"[{request_id}] Corrupt PDF at {stage}: {exc}")
                    record_api_event(OUT_DIR, {
                        "request_id": request_id,
                        "filename": filename,
                        "level": "ERROR",
                        "stage": stage,
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                        "quarantine_dir": quarantine.get("quarantine_dir"),
                    })
                    return JSONResponse(
                        status_code=400,
                        content={
                            "detail": f"Corrupt or unreadable PDF: {exc}",
                            "request_id": request_id,
                            "stage": stage,
                            "quarantine": quarantine,
                        },
                    )

                # 3. Handle protected PDF
                if is_encrypted:
                    if clean_password:
                        authenticated = bool(doc.authenticate(clean_password))
                        doc.close()
                        if not authenticated:
                            _log_status(filename, "WARNING", f"[{request_id}] Incorrect password provided; file skipped")
                            record_api_event(OUT_DIR, {
                                "request_id": request_id,
                                "filename": filename,
                                "level": "WARNING",
                                "stage": stage,
                                "status": "skipped",
                                "reason": "incorrect_password",
                            })
                            print(f"[API] Incorrect password for protected PDF '{filename}'. Skipping file.")
                            return JSONResponse(
                                status_code=200,
                                content={
                                    "status": "skipped",
                                    "request_id": request_id,
                                    "filename": filename,
                                    "reason": "incorrect_password",
                                    "message": f"Password was incorrect for '{filename}'. Skipped from processing.",
                                },
                            )
                    else:
                        doc.close()
                        _log_status(filename, "WARNING", f"[{request_id}] Password-protected PDF skipped (no password provided)")
                        record_api_event(OUT_DIR, {
                            "request_id": request_id,
                            "filename": filename,
                            "level": "WARNING",
                            "stage": stage,
                            "status": "skipped",
                            "reason": "password_protected",
                        })
                        print(f"[API] Protected PDF '{filename}' skipped because no password was provided.")
                        return JSONResponse(
                            status_code=200,
                            content={
                                "status": "skipped",
                                "request_id": request_id,
                                "filename": filename,
                                "reason": "password_protected",
                                "message": f"PDF '{filename}' is password-protected. Skipped from processing because no password was provided.",
                            },
                        )
                else:
                    total_doc_pages = int(len(doc))
                    doc.close()

                if is_encrypted:
                    try:
                        tmp_doc = fitz.open(str(pdf_path))
                        total_doc_pages = int(len(tmp_doc))
                        tmp_doc.close()
                    except Exception:
                        total_doc_pages = 0

            # 4. Verify VLM health + run OCR pipeline
            stage = "ocr_extraction"
            _set_progress(progress_token, "waiting", 0, total_doc_pages)
            if _is_stop_requested(progress_token):
                raise ExtractionStoppedError("Extraction stopped by user.")
            print(f"\n[{request_id}] Processing: {filename}")
            with app.state.ocr_lock:
                if _is_stop_requested(progress_token):
                    raise ExtractionStoppedError("Extraction stopped by user.")
                _set_progress(progress_token, "extracting", 0, total_doc_pages)
                vlm_health = ensure_vlm_healthy(auto_restart=True)
                if vlm_health.get("port_changed") or getattr(app.state, "ocr_pipeline", None) is None:
                    app.state.ocr_pipeline = create_ocr_pipeline()
                pre_url = get_managed_llama_status().get("server_url")
                proc_params = inspect.signature(process_pdf).parameters
                extract_kwargs = {
                    "password": clean_password,
                    "interactive": False,
                }
                if progress_token and "progress_callback" in proc_params:
                    extract_kwargs["progress_callback"] = lambda done, tot: _set_progress(
                        progress_token, "extracting", done, tot
                    )
                if progress_token and "cancel_check" in proc_params:
                    extract_kwargs["cancel_check"] = lambda: _is_stop_requested(progress_token)
                document = process_pdf(
                    pdf_path,
                    app.state.ocr_pipeline,
                    temp_path,
                    **extract_kwargs,
                )
                post_status = get_managed_llama_status()
                post_url = post_status.get("server_url")
                if post_status.get("backend") == "llama-cpp-server" and post_url and post_url != pre_url:
                    app.state.ocr_pipeline = create_ocr_pipeline(
                        vl_backend="llama-cpp-server",
                        vl_server_url=post_url,
                    )

            if _is_stop_requested(progress_token):
                raise ExtractionStoppedError("Extraction stopped by user.")

            # 5. Build and return structured response
            stage = "export_formatting"
            _set_progress(progress_token, "exporting", total_doc_pages, total_doc_pages)
            response_data = _process_and_build_response(
                filename,
                document,
                request_start=request_start,
                request_id=request_id,
            )
            _set_progress(progress_token, "finalizing", total_doc_pages, total_doc_pages)

            quality = response_data.get("diagnostics", {})
            if quality.get("empty_pages") and len(quality["empty_pages"]) == response_data["summary"]["page_count"]:
                quarantine_failed_pdf(
                    OUT_DIR,
                    request_id,
                    filename,
                    pdf_path,
                    "empty_extraction",
                    "All pages returned 0 regions",
                    traceback_lines=[],
                    llama_log_tail=get_llama_log_tail(15),
                )

            record_api_event(OUT_DIR, {
                "request_id": request_id,
                "extraction_id": quality.get("extraction_id"),
                "extraction_dir": quality.get("extraction_dir"),
                "filename": filename,
                "level": "WARNING" if quality.get("warnings") else "INFO",
                "stage": "completed",
                "status": "success",
                "page_count": response_data["summary"]["page_count"],
                "region_count": response_data["summary"]["region_count"],
                "table_count": response_data["summary"]["table_count"],
                "pymupdf_pages": quality.get("pymupdf_pages", 0),
                "vlm_pages": quality.get("vlm_pages", 0),
                "warning_count": len(quality.get("warnings", [])),
                "total_seconds": round(time.perf_counter() - request_start, 2),
            })
            return JSONResponse(content=to_builtin(response_data))

    except ExtractionStoppedError:
        _log_status(filename, "INFO", f"[{request_id}] Stopped by user at {stage}")
        record_api_event(OUT_DIR, {
            "request_id": request_id,
            "filename": filename,
            "level": "INFO",
            "stage": stage,
            "status": "stopped",
            "message": "Extraction stopped by user.",
        })
        return JSONResponse(
            status_code=200,
            content={
                "status": "stopped",
                "request_id": request_id,
                "filename": filename,
                "message": "Extraction stopped by user.",
            },
        )
    except HTTPException as exc:
        _log_status(filename, "WARNING", f"[{request_id}] {stage}: {exc.detail}")
        record_api_event(OUT_DIR, {
            "request_id": request_id,
            "filename": filename,
            "level": "WARNING",
            "stage": stage,
            "status": "failed",
            "message": str(exc.detail),
        })
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.detail,
                "request_id": request_id,
                "stage": stage,
            },
        )
    except Exception as exc:
        tb_lines = traceback.format_exc().splitlines()[-12:]
        llama_tail = get_llama_log_tail(15)
        quarantine = quarantine_failed_pdf(
            OUT_DIR,
            request_id,
            filename,
            pdf_path,
            stage,
            exc,
            traceback_lines=tb_lines,
            llama_log_tail=llama_tail,
        )
        _log_status(filename, "ERROR", f"[{request_id}] Failed at {stage}: {exc}")
        record_api_event(OUT_DIR, {
            "request_id": request_id,
            "filename": filename,
            "level": "ERROR",
            "stage": stage,
            "status": "failed",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "quarantine_dir": quarantine.get("quarantine_dir"),
            "replay_command": quarantine.get("replay_command"),
        })
        print(f"[{request_id}] OCR processing failed at {stage}: {exc}")
        return JSONResponse(
            status_code=500,
            content={
                "detail": f"PDF processing failed at '{stage}': {exc}",
                "request_id": request_id,
                "stage": stage,
                "quarantine": quarantine,
            },
        )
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
