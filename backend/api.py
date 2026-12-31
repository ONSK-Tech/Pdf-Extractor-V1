"""
api.py — FastAPI wrapper around the PaddleOCR-VL 1.5 pipeline.

Endpoints:
    GET  /                       → basic server status
    GET  /workspace              → bundled React/Vite frontend (when built)
    GET  /health                 → deep VLM + storage health check (optional ?recover=true)
    GET  /languages              → available offline translation models & pairs
    GET  /extractions            → list saved extraction folders for quick reload/translation
    GET  /extractions/{id}       → load a cached extraction without re-running OCR
    PUT  /extractions/{id}/pages/{n}/text → manually edit a page's text and refresh exports
    DELETE /extractions/{id}     → permanently delete a saved extraction_NNN folder
    POST /inspect                → fast preflight PDF check (page count + encryption flag)
    POST /preprocess-preview     → preview preprocessed pages before starting OCR
    GET  /progress/{token}       → live per-page extraction progress for active uploads
    POST /extract                → upload a PDF or image with optional password & translation
    POST /translate              → translate a cached extraction_NNN offline without re-running OCR
    GET  /downloads/{file_path}  → download generated TXT/JSON/Excel/DOCX/PDF/PNG/ZIP exports
    GET  /diagnostics/logs       → recent events, error logs, llama-server log tail & failed jobs
    POST /feedback               → report wrong extraction linked to a request_id

Usage:
    venv\\Scripts\\python api.py
"""

from contextlib import asynccontextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Optional
import base64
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

# Pre-load translator (CTranslate2) before VLM/Paddle imports for Windows DLL compatibility
from app_paths import DATA_DIR, FRONTEND_DIR
from translator import (
    TranslationUnavailableError,
    get_translation_capabilities,
    normalize_lang_code,
    translate_document,
)
# Reuse existing OCR processing functions — no second implementation
from ocr_engines import (
    OCR_ENGINE_INDIC,
    OCR_ENGINE_VL,
    get_ocr_engine_display_name,
    get_supported_ocr_engines,
    normalize_ocr_engine,
)
from engine_router import inspect_digital_pdf, recommend_ocr_engine
from vlm_server import (
    create_ocr_pipeline,
    ensure_vlm_healthy,
    get_active_server_profile,
    get_active_vl_backend,
    get_llama_log_tail,
    get_managed_llama_status,
    indic_llama_assets_available,
    stop_managed_llama_server,
)
from pdf_extractor import (
    ExtractionStoppedError,
    SUPPORTED_IMAGE_EXTENSIONS,
    cleanup_stale_temp_workspaces,
    is_supported_image_path,
    managed_temp_workspace,
    process_pdf,
    _prepare_image_for_ocr,
    _prepare_pdf_page_for_ocr,
    resolve_safe_temp_path,
    sanitize_upload_filename,
    should_keep_temp_files,
    validate_image_file,
    validate_upload_extension,
)
from layout_sort import to_builtin
from exporters import (
    format_extracted_text,
    build_structured_result,
    write_html_outputs,
    render_table_to_png,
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
OUT_DIR = DATA_DIR / "outputs"
LOG_PATH = OUT_DIR / "ocr_errors.log"
_FRONTEND_DIST_DIR = FRONTEND_DIR
_BLOCKED_DOWNLOAD_ROOTS = {"logs", "failed_jobs"}
_PROGRESS_LOCK = Lock()
_PROGRESS_STATE: dict[str, dict] = {}


def _compute_progress_fraction(phase: str, completed_pages: int, total_pages: int) -> float:
    if phase in {"opening", "waiting", "starting", "reading"}:
        return 0.0
    if phase == "extracting":
        ratio = (completed_pages / total_pages) if total_pages > 0 else 0.0
        return round(min(0.86, max(0.0, 0.86 * ratio)), 3)
    if phase == "grid_ocr":
        ratio = (completed_pages / total_pages) if total_pages > 0 else 0.0
        return round(min(0.885, max(0.86, 0.86 + 0.025 * ratio)), 3)
    if phase == "table_assist":
        ratio = (completed_pages / total_pages) if total_pages > 0 else 0.0
        return round(min(0.91, max(0.885, 0.885 + 0.025 * ratio)), 3)
    if phase == "layout":
        return 0.915
    if phase == "translating":
        ratio = (completed_pages / total_pages) if total_pages > 0 else 0.0
        return round(min(0.94, max(0.915, 0.915 + 0.025 * ratio)), 3)
    if phase == "exporting":
        return 0.95
    if phase == "finalizing":
        return 0.97
    return 0.0


def _set_progress(
    token: Optional[str],
    phase: str,
    completed_pages: int = 0,
    total_pages: int = 0,
    detail: str = "",
    *,
    filename: Optional[str] = None,
    ocr_engine: Optional[str] = None,
    request_id: Optional[str] = None,
    active: bool = True,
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
            stale = [
                k for k, v in _PROGRESS_STATE.items()
                if not v.get("active") and v.get("updated_at", 0) < cutoff
            ]
            for k in stale:
                _PROGRESS_STATE.pop(k, None)
        existing = _PROGRESS_STATE.get(clean_token) or {}
        started_at = existing.get("started_at") or now
        _PROGRESS_STATE[clean_token] = {
            "phase": phase,
            "completed_pages": int(completed_pages),
            "total_pages": int(total_pages),
            "fraction": _compute_progress_fraction(phase, int(completed_pages), int(total_pages)),
            "detail": str(detail or ""),
            "filename": filename if filename is not None else str(existing.get("filename") or ""),
            "ocr_engine": ocr_engine if ocr_engine is not None else str(existing.get("ocr_engine") or ""),
            "request_id": request_id if request_id is not None else str(existing.get("request_id") or ""),
            "active": bool(active),
            "started_at": started_at,
            "stop_requested": bool(existing.get("stop_requested", False)),
            "updated_at": now,
        }


def _finish_progress(token: Optional[str], final_phase: str, detail: str = "") -> None:
    if not token:
        return
    clean_token = str(token).strip()
    if not clean_token:
        return
    now = time.time()
    with _PROGRESS_LOCK:
        existing = _PROGRESS_STATE.get(clean_token)
        if existing is None:
            return
        existing["phase"] = final_phase
        existing["active"] = False
        if detail:
            existing["detail"] = str(detail)
        if final_phase == "completed":
            existing["fraction"] = 1.0
        existing["updated_at"] = now


def _serialize_progress(token: str, entry: dict) -> dict:
    now = time.time()
    started = float(entry.get("started_at") or now)
    end_ts = now if entry.get("active") else float(entry.get("updated_at") or now)
    return {
        "token": token,
        "active": bool(entry.get("active", False)),
        "filename": str(entry.get("filename") or ""),
        "ocr_engine": str(entry.get("ocr_engine") or ""),
        "request_id": str(entry.get("request_id") or ""),
        "phase": entry["phase"],
        "completed_pages": entry["completed_pages"],
        "total_pages": entry["total_pages"],
        "fraction": entry.get("fraction", 0.0),
        "detail": entry.get("detail", ""),
        "indeterminate": entry.get("phase") in {"waiting", "starting"},
        "stop_requested": bool(entry.get("stop_requested", False)),
        "elapsed_seconds": round(max(0.0, end_ts - started), 1),
    }


def _request_stop(token: Optional[str], *, force: bool = False) -> list[str]:
    stopped_tokens: list[str] = []
    now = time.time()
    with _PROGRESS_LOCK:
        if token:
            clean_token = str(token).strip()
            if clean_token:
                existing = _PROGRESS_STATE.get(clean_token) or {
                    "phase": "waiting",
                    "completed_pages": 0,
                    "total_pages": 0,
                    "fraction": 0.05,
                    "active": False,
                    "started_at": now,
                }
                existing["stop_requested"] = True
                existing["updated_at"] = now
                _PROGRESS_STATE[clean_token] = existing
                stopped_tokens.append(clean_token)
        if force:
            for key, entry in _PROGRESS_STATE.items():
                if entry.get("active"):
                    entry["stop_requested"] = True
                    entry["updated_at"] = now
                    if key not in stopped_tokens:
                        stopped_tokens.append(key)
    if force:
        # Terminate llama-server on a daemon thread so /stop returns immediately
        # and any blocked VLM HTTP request aborts right away instead of hanging.
        def _kill_vlm():
            try:
                stop_managed_llama_server(standby=True)
            except Exception:
                pass

        threading.Thread(target=_kill_vlm, daemon=True).start()
    return stopped_tokens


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


class TranslateRequest(BaseModel):
    extraction_id: str = Field(..., min_length=1, description="Existing extraction folder ID, e.g. extraction_001")
    target_language: str = Field(..., min_length=1, description="Target ISO language code, e.g. 'en', 'pt', 'hi'")
    source_language: str = Field(default="auto", description="Source ISO language code or 'auto'")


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
        cleaned_temp = cleanup_stale_temp_workspaces(max_age_seconds=0.0)
        if cleaned_temp:
            print(f"  [Startup] Cleaned {cleaned_temp} stale temporary workspace folder(s).")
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


def _parse_bool_form(value: object, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off", ""):
            return False
    return default


def _clean_lang_param(value: object, default: str = "") -> str:
    """Safely parse optional Form/Query language string parameters (handles FastAPI Form defaults)."""
    if not isinstance(value, str):
        return default
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in ("string", "none", "null", "original"):
        return default
    return normalize_lang_code(cleaned)


def _clean_ocr_engine_param(value: object) -> str:
    """Safely parse Form ocr_engine parameter (handles FastAPI Form defaults in direct calls)."""
    if not isinstance(value, str):
        return OCR_ENGINE_VL
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in ("string", "none", "null", "default"):
        return OCR_ENGINE_VL
    return normalize_ocr_engine(cleaned)


def _export_document_bundle(
    filename: str,
    document: dict,
    target_dir: Path,
    url_prefix: str,
    request_start: Optional[float] = None,
    request_id: Optional[str] = None,
    mirror_top_txt: bool = False,
) -> dict:
    """Write HTML gallery, table PNGs, Excel, TXT, JSON, DOCX, PDF, and ZIP for one document."""
    document["filename"] = filename
    pdf_stem = Path(filename).stem
    documents = [document]
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write HTML gallery (defer PNG rendering to Playwright below; Pillow is fallback only).
    html_start = time.perf_counter()
    _, table_dir, table_count = write_html_outputs(documents, target_dir, render_pngs=False)
    html_seconds = time.perf_counter() - html_start
    print(f"HTML gallery written. Tables found: {table_count}")

    # 2. Write Excel workbook (one sheet per distinct table, multi-page merged)
    excel_start = time.perf_counter()
    excel_files = export_documents_tables_to_excel(documents, target_dir)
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
            screenshot_targets.append((region, page["page_number"], table_html_filename, table_html_path, screenshot_name, screenshot_path))

    if screenshot_targets:
        try:
            save_browser_screenshots([(t[3], t[5]) for t in screenshot_targets])
            for region, _pg, _html_name, _html_path, screenshot_name, screenshot_path in screenshot_targets:
                region["table_png"] = str(screenshot_path)
                screenshots.append(str(screenshot_path))
                print(f"Screenshot saved: {screenshot_name}")
        except Exception as exc:
            msg = f"Playwright screenshot failed: {exc}"
            print(msg)
            screenshot_errors.append(msg)
            for region, pg_no, _html_name, _html_path, _screenshot_name, screenshot_path in screenshot_targets:
                rows = region.get("table_data") or []
                title = f"{filename} — page {pg_no} — table {region.get('region_id', 0)}"
                rendered = render_table_to_png(rows, screenshot_path, title=title)
                if rendered and screenshot_path.is_file():
                    region["table_png"] = str(screenshot_path)
                    screenshots.append(str(screenshot_path))
    screenshot_seconds = time.perf_counter() - screenshot_start

    # 4. Build Word (.docx), searchable PDF (.pdf), and HTML gallery ZIP before finalizing timings
    # so total_api_seconds / Runtime matches the true end-to-end request duration.
    docx_start = time.perf_counter()
    docx_path: Optional[Path] = None
    try:
        docx_path = export_document_to_docx(document, target_dir / f"{pdf_stem}_extracted.docx")
    except Exception as exc:
        _log_status(filename, "WARNING", f"[{request_id or '-'}] DOCX export skipped: {exc}")
    docx_seconds = time.perf_counter() - docx_start

    pdf_start = time.perf_counter()
    report_pdf_path: Optional[Path] = None
    try:
        report_pdf_path = export_document_to_pdf_report(document, target_dir / f"{pdf_stem}_extracted.pdf")
    except Exception as exc:
        _log_status(filename, "WARNING", f"[{request_id or '-'}] PDF report export skipped: {exc}")
    pdf_seconds = time.perf_counter() - pdf_start

    zip_start = time.perf_counter()
    gallery_zip_path: Optional[Path] = None
    if table_count > 0 and table_dir.is_dir():
        zip_name = f"{pdf_stem}_table_html.zip"
        candidate_zip = target_dir / zip_name
        with zipfile.ZipFile(candidate_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(table_dir.iterdir()):
                if item.is_file():
                    zf.write(item, arcname=item.name)
        gallery_zip_path = candidate_zip
    zip_seconds = time.perf_counter() - zip_start

    # 5. Write extracted_text.txt and structured_output.json with complete end-to-end timings
    json_docs = copy.deepcopy(documents)
    for d in json_docs:
        for p in d.get("pages", []):
            p.pop("_comparison", None)

    structured_json_path = target_dir / "structured_output.json"
    json_start = time.perf_counter()
    total_api_seconds = (
        time.perf_counter() - request_start
        if request_start is not None
        else document.get("timings", {}).get("processing_seconds", 0.0)
        + document.get("timings", {}).get("translation_seconds", 0.0)
        + html_seconds
        + excel_seconds
        + screenshot_seconds
        + docx_seconds
        + pdf_seconds
        + zip_seconds
    )
    performance_info = {
        "html_generation_seconds": round(html_seconds, 2),
        "excel_generation_seconds": round(excel_seconds, 2),
        "screenshot_seconds": round(screenshot_seconds, 2),
        "docx_generation_seconds": round(docx_seconds, 2),
        "pdf_generation_seconds": round(pdf_seconds, 2),
        "zip_generation_seconds": round(zip_seconds, 2),
        "total_pipeline_seconds": round(total_api_seconds, 2),
    }
    structured_result = build_structured_result(
        documents=json_docs,
        errors=[],
        performance=performance_info,
    )
    serialized_json = json.dumps(to_builtin(structured_result), ensure_ascii=False, indent=2)
    structured_json_path.write_text(serialized_json, encoding="utf-8")
    json_seconds = time.perf_counter() - json_start

    total_api_seconds = (
        time.perf_counter() - request_start
        if request_start is not None
        else total_api_seconds + json_seconds
    )

    extra_timings = {
        "HTML": html_seconds,
        "Excel": excel_seconds,
        "Screenshots": screenshot_seconds,
        "Word": docx_seconds,
        "PDF": pdf_seconds,
        "ZIP": zip_seconds,
        "JSON": json_seconds,
        "Total Request": total_api_seconds,
    }
    extracted_text = format_extracted_text(documents, extra_timings=extra_timings)
    extracted_text_path = target_dir / "extracted_text.txt"
    extracted_text_path.write_text(extracted_text, encoding="utf-8")
    if mirror_top_txt and target_dir != OUT_DIR:
        (OUT_DIR / "extracted_text.txt").write_text(extracted_text, encoding="utf-8")
    print(f"Saved: {extracted_text_path}")

    doc_timings = dict(document.get("timings", {}))
    doc_timings.update({
        "html_generation_seconds": round(html_seconds, 2),
        "excel_generation_seconds": round(excel_seconds, 2),
        "screenshot_seconds": round(screenshot_seconds, 2),
        "docx_generation_seconds": round(docx_seconds, 2),
        "pdf_generation_seconds": round(pdf_seconds, 2),
        "zip_generation_seconds": round(zip_seconds, 2),
        "json_generation_seconds": round(json_seconds, 2),
        "total_api_seconds": round(total_api_seconds, 2),
    })

    prefix = url_prefix.strip("/")
    downloads = []
    if docx_path is not None and docx_path.is_file():
        downloads.append({
            "kind": "Word",
            "filename": docx_path.name,
            "path": f"/downloads/{prefix}/{quote(docx_path.name)}",
        })
    if report_pdf_path is not None and report_pdf_path.is_file():
        downloads.append({
            "kind": "PDF",
            "filename": report_pdf_path.name,
            "path": f"/downloads/{prefix}/{quote(report_pdf_path.name)}",
        })
    downloads.extend([
        {
            "kind": "Text",
            "filename": extracted_text_path.name,
            "path": f"/downloads/{prefix}/{quote(extracted_text_path.name)}",
        },
        {
            "kind": "JSON",
            "filename": structured_json_path.name,
            "path": f"/downloads/{prefix}/{quote(structured_json_path.name)}",
        },
    ])
    for excel_path in excel_files:
        ep = Path(excel_path)
        downloads.append({
            "kind": "Excel",
            "filename": ep.name,
            "path": f"/downloads/{prefix}/excel/{quote(ep.name)}",
        })
    if gallery_zip_path is not None and gallery_zip_path.is_file():
        downloads.append({
            "kind": "HTML gallery",
            "filename": gallery_zip_path.name,
            "path": f"/downloads/{prefix}/{quote(gallery_zip_path.name)}",
        })
    for shot in screenshots:
        sp = Path(shot)
        downloads.append({
            "kind": "Image",
            "filename": sp.name,
            "path": f"/downloads/{prefix}/table_html/{quote(sp.name)}",
        })

    return {
        "table_count": table_count,
        "excel_files": excel_files,
        "excel_paths": excel_paths,
        "screenshots": screenshots,
        "screenshot_errors": screenshot_errors,
        "html_seconds": html_seconds,
        "excel_seconds": excel_seconds,
        "screenshot_seconds": screenshot_seconds,
        "total_api_seconds": total_api_seconds,
        "doc_timings": doc_timings,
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
    }


def _process_and_build_response(
    filename: str,
    document: dict,
    request_start: Optional[float] = None,
    request_id: Optional[str] = None,
    llm_correction_enabled: bool = False,
    ocr_engine: str = OCR_ENGINE_VL,
    target_language: str = "",
    source_language: str = "auto",
    progress_callback=None,
    progress_token: Optional[str] = None,
) -> dict:
    """Write artifacts (plus optional translated bundle) and format API response."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    job_dir = create_extraction_output_dir(OUT_DIR)
    job_slug = quote(job_dir.name)
    total_doc_pages = int(document.get("page_count", len(document.get("pages", []))) or 0)

    # Always write base OCR extraction artifacts so future /translate calls have clean source text
    _set_progress(progress_token, "exporting", total_doc_pages, total_doc_pages)
    orig_bundle = _export_document_bundle(
        filename=filename,
        document=document,
        target_dir=job_dir,
        url_prefix=job_slug,
        request_start=request_start,
        request_id=request_id,
        mirror_top_txt=True,
    )
    quality = inspect_extraction_quality(document, screenshot_errors=orig_bundle["screenshot_errors"])
    if quality["warnings"]:
        summary_msgs = "; ".join(w["message"] for w in quality["warnings"][:5])
        _log_status(filename, "WARNING", f"[{request_id or '-'}] Quality alerts: {summary_msgs}")

    active_doc = document
    active_bundle = orig_bundle
    original_downloads = None
    translation_meta = None

    if target_language:
        trans_dir = job_dir / "translations" / target_language
        _set_progress(progress_token, "translating", 0, total_doc_pages)
        active_doc = translate_document(
            document,
            target_language=target_language,
            source_language=source_language or "auto",
            progress_callback=progress_callback,
        )
        if isinstance(active_doc, dict):
            active_doc["justify_text"] = bool(document.get("justify_text", False))
        translation_meta = active_doc.get("translation")
        _set_progress(progress_token, "exporting", total_doc_pages, total_doc_pages)
        trans_slug = f"{job_slug}/translations/{quote(target_language)}"
        active_bundle = _export_document_bundle(
            filename=filename,
            document=active_doc,
            target_dir=trans_dir,
            url_prefix=trans_slug,
            request_start=request_start,
            request_id=request_id,
            mirror_top_txt=False,
        )
        original_downloads = orig_bundle["downloads"]

    doc_timings = active_bundle["doc_timings"]

    clean_engine = normalize_ocr_engine(document.get("ocr_engine") or ocr_engine)
    model_display = get_ocr_engine_display_name(clean_engine)
    if clean_engine == OCR_ENGINE_INDIC:
        active_vl_backend = "indic-ocr-llama-cpp"
    else:
        active_vl_backend = get_active_vl_backend()

    # Print timing breakdown to API terminal
    print("\n" + "=" * 58)
    print("PERFORMANCE TIMINGS (API)")
    print("=" * 58)
    if request_id:
        print(f"Request ID     : {request_id}")
    print(f"File           : {filename}")
    print(f"OCR Engine     : {model_display}")
    print(f"VL Backend     : {active_vl_backend}")
    if translation_meta:
        print(f"Translation    : {translation_meta.get('source_language')} -> {translation_meta.get('target_language')} ({translation_meta.get('translation_seconds', 0):.2f}s)")
    llm_meta = quality.get("llm_correction")
    if isinstance(llm_meta, dict):
        print(
            f"LLM Correction : {llm_meta.get('modified_blocks', 0)}/{llm_meta.get('attempted_blocks', 0)} modified "
            f"(rejected={llm_meta.get('rejected_ratio_blocks', 0)}, errors={llm_meta.get('error_blocks', 0)}, "
            f"model={llm_meta.get('model')}, {llm_meta.get('correction_seconds', 0):.2f}s)"
        )
    print(f"Total Request  : {active_bundle['total_api_seconds']:.2f}s")
    print(f"PDF Loading    : {doc_timings.get('pdf_loading_seconds', 0):.2f}s")
    print(f"Preprocessing  : {doc_timings.get('total_preprocessing_seconds', 0):.2f}s")
    print(f"OCR Inference  : {doc_timings.get('total_inference_seconds', 0):.2f}s")
    print(f"HTML / Excel   : {active_bundle['html_seconds']:.2f}s / {active_bundle['excel_seconds']:.2f}s")
    print(f"Screenshots    : {active_bundle['screenshot_seconds']:.2f}s")
    print("=" * 58)

    response_data = {
        "status": "success",
        "request_id": request_id,
        "filename": filename,
        "model": model_display,
        "ocr_engine": clean_engine,
        "vl_backend": active_vl_backend,
        "llm_correction_enabled": bool(llm_correction_enabled),
        "translation": translation_meta,
        "summary": {
            "page_count": active_doc.get("page_count", len(active_doc.get("pages", []))),
            "region_count": sum(len(page.get("regions", [])) for page in active_doc.get("pages", [])),
            "table_count": active_bundle["table_count"],
            "excel_workbook_count": len(active_bundle["excel_files"]),
            "timings": doc_timings,
        },
        "diagnostics": {
            "request_id": request_id,
            "extraction_id": job_dir.name,
            "extraction_dir": str(job_dir),
            **quality,
        },
        "downloads": active_bundle["downloads"],
        "outputs": active_bundle["outputs"],
        "document": active_doc,
    }
    if original_downloads is not None:
        response_data["original_downloads"] = original_downloads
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
    no_cache_headers = {"Cache-Control": "no-store, must-revalidate"}
    if not cleaned:
        return FileResponse(path=str(index_file), headers=no_cache_headers)
    candidate = _safe_resolve_under(dist_dir, cleaned)
    if candidate.is_file():
        if candidate.name == "index.html":
            return FileResponse(path=str(candidate), headers=no_cache_headers)
        return FileResponse(path=str(candidate))
    # Fallback to SPA index.html for client-side paths without file extensions
    if "." not in Path(cleaned).name:
        return FileResponse(path=str(index_file), headers=no_cache_headers)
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

    standby = bool(model_loaded and output_writable and vlm_status.get("standby", False))
    healthy = bool(model_loaded and vlm_status.get("ready", False) and output_writable)
    status_str = "healthy" if healthy else "standby" if standby else "degraded"
    payload = {
        "status": status_str,
        "model": "PaddleOCR-VL 1.5",
        "model_loaded": model_loaded,
        "active_server_profile": get_active_server_profile(),
        "indic_ocr_ready": indic_llama_assets_available(),
        "ocr_engines": get_supported_ocr_engines(),
        "output_dir_writable": output_writable,
        "storage_error": storage_error,
        "vlm": vlm_status,
    }
    return JSONResponse(status_code=200 if (healthy or standby) else 503, content=payload)


@app.get("/languages", summary="List available offline translation models and supported language pairs")
def list_languages():
    caps = dict(get_translation_capabilities())
    caps["ocr_engines"] = get_supported_ocr_engines()
    return caps


def _collect_existing_downloads(job_dir: Path, url_prefix: str, filename: str) -> list[dict]:
    pdf_stem = Path(filename).stem
    prefix = url_prefix.strip("/")
    downloads: list[dict] = []
    candidates = [
        ("Word", job_dir / f"{pdf_stem}_extracted.docx", f"/downloads/{prefix}/{quote(pdf_stem + '_extracted.docx')}"),
        ("PDF", job_dir / f"{pdf_stem}_extracted.pdf", f"/downloads/{prefix}/{quote(pdf_stem + '_extracted.pdf')}"),
        ("Text", job_dir / "extracted_text.txt", f"/downloads/{prefix}/extracted_text.txt"),
        ("JSON", job_dir / "structured_output.json", f"/downloads/{prefix}/structured_output.json"),
    ]
    for kind, path_obj, url_path in candidates:
        if path_obj.is_file():
            downloads.append({"kind": kind, "filename": path_obj.name, "path": url_path})
    excel_dir = job_dir / "excel"
    if excel_dir.is_dir():
        for xl in sorted(excel_dir.glob("*.xlsx")):
            downloads.append({"kind": "Excel", "filename": xl.name, "path": f"/downloads/{prefix}/excel/{quote(xl.name)}"})
    zip_path = job_dir / f"{pdf_stem}_table_html.zip"
    if zip_path.is_file():
        downloads.append({"kind": "HTML gallery", "filename": zip_path.name, "path": f"/downloads/{prefix}/{quote(zip_path.name)}"})
    return downloads


@app.get("/extractions", summary="List recent saved extraction folders")
def list_extractions(limit: int = Query(default=25, ge=1, le=100)):
    base_dir = OUT_DIR.resolve()
    items: list[dict] = []
    if not base_dir.is_dir():
        return {"extractions": []}

    folders = [
        d for d in base_dir.iterdir()
        if d.is_dir() and d.name.startswith("extraction_") and (d / "structured_output.json").is_file()
    ]
    folders.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for folder in folders[:limit]:
        try:
            data = json.loads((folder / "structured_output.json").read_text(encoding="utf-8"))
            docs = data.get("documents") or []
            if not docs:
                continue
            doc0 = docs[0]
            pages = doc0.get("pages") or []
            trans_dir = folder / "translations"
            trans_langs = sorted(d.name for d in trans_dir.iterdir() if d.is_dir()) if trans_dir.is_dir() else []
            items.append({
                "extraction_id": folder.name,
                "filename": doc0.get("filename") or folder.name,
                "page_count": int(doc0.get("page_count") or len(pages)),
                "table_count": sum(1 for p in pages for r in p.get("regions", []) if r.get("type") == "table"),
                "ocr_engine": (data.get("run") or {}).get("ocr_engine", OCR_ENGINE_VL),
                "model": (data.get("run") or {}).get("model", "PaddleOCR-VL 1.5"),
                "started_at": (data.get("run") or {}).get("started_at"),
                "translations": trans_langs,
            })
        except Exception:
            continue
    return {"extractions": items}


@app.get("/extractions/{extraction_id}", summary="Load an existing cached extraction without re-running OCR")
def load_saved_extraction(extraction_id: str, request: Request):
    request_id = getattr(request.state, "request_id", None) or new_request_id()
    base_dir = OUT_DIR.resolve()
    clean_id = extraction_id.strip().strip("/\\")
    if not clean_id or clean_id in _BLOCKED_DOWNLOAD_ROOTS or "/" in clean_id or "\\" in clean_id:
        raise HTTPException(status_code=400, detail="Invalid extraction_id.")

    job_dir = _safe_resolve_under(base_dir, clean_id)
    json_path = job_dir / "structured_output.json"
    if not job_dir.is_dir() or not json_path.is_file():
        raise HTTPException(status_code=404, detail=f"Cached extraction '{clean_id}' was not found.")

    structured = json.loads(json_path.read_text(encoding="utf-8"))
    docs = structured.get("documents") or []
    if not docs:
        raise HTTPException(status_code=400, detail=f"Extraction '{clean_id}' contains no documents.")
    doc = docs[0]
    filename = str(doc.get("filename") or clean_id)
    pages = doc.get("pages") or []
    quality = inspect_extraction_quality(doc)
    downloads = _collect_existing_downloads(job_dir, quote(job_dir.name), filename)

    return JSONResponse(content=to_builtin({
        "status": "success",
        "request_id": request_id,
        "extraction_id": job_dir.name,
        "filename": filename,
        "model": (structured.get("run") or {}).get("model", "PaddleOCR-VL 1.5"),
        "ocr_engine": (structured.get("run") or {}).get("ocr_engine", OCR_ENGINE_VL),
        "translation": doc.get("translation"),
        "summary": {
            "page_count": int(doc.get("page_count") or len(pages)),
            "region_count": sum(len(p.get("regions", [])) for p in pages),
            "table_count": sum(1 for p in pages for r in p.get("regions", []) if r.get("type") == "table"),
            "timings": doc.get("timings") or {},
        },
        "diagnostics": {
            "request_id": request_id,
            "extraction_id": job_dir.name,
            "extraction_dir": str(job_dir),
            **quality,
        },
        "downloads": downloads,
        "document": doc,
    }))


@app.delete("/extractions/{extraction_id}", summary="Delete a saved extraction folder")
def delete_saved_extraction(extraction_id: str, request: Request):
    request_id = getattr(request.state, "request_id", None) or new_request_id()
    base_dir = OUT_DIR.resolve()
    clean_id = extraction_id.strip().strip("/\\")
    if (
        not clean_id
        or not clean_id.startswith("extraction_")
        or clean_id in _BLOCKED_DOWNLOAD_ROOTS
        or "/" in clean_id
        or "\\" in clean_id
        or ".." in clean_id
    ):
        raise HTTPException(status_code=400, detail="Invalid extraction_id.")

    raw_target = base_dir / clean_id
    if raw_target.is_symlink():
        raise HTTPException(status_code=400, detail="Refusing to delete a symlinked extraction path.")

    job_dir = _safe_resolve_under(base_dir, clean_id)
    if job_dir.parent != base_dir or not job_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Saved extraction '{clean_id}' was not found.")

    try:
        shutil.rmtree(job_dir)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete '{clean_id}': {exc}") from exc

    _log_status(clean_id, "INFO", f"[{request_id}] Deleted saved extraction '{clean_id}'")
    return JSONResponse(content={
        "status": "deleted",
        "request_id": request_id,
        "extraction_id": clean_id,
    })


class PageTextUpdateRequest(BaseModel):
    text: str = Field(default="", description="Updated plain text for the page")
    view_mode: str = Field(default="original", description="'original' or 'translated'")


class FormatUpdateRequest(BaseModel):
    justify_text: bool = Field(default=False, description="Whether exported body text should be justified")
    target_language: Optional[str] = Field(default=None, description="Optional translation folder language code")


def _apply_page_text_edit(page_obj: dict, new_text: str, *, view_mode: str = "original") -> None:
    """Replace editable prose regions on a page while keeping tables and figures intact."""
    regions = list(page_obj.get("regions") or [])
    is_translated_view = view_mode == "translated"
    text_indices: list[int] = []
    for idx, reg in enumerate(regions):
        if not isinstance(reg, dict):
            continue
        rtype = str(reg.get("type") or "").strip().lower()
        if rtype == "table":
            continue
        if rtype == "figure":
            raw_val = str(
                (reg.get("original_content") if (not is_translated_view and "original_content" in reg) else reg.get("content"))
                or ""
            ).strip()
            if not raw_val or raw_val == "[IMAGE]":
                continue
        text_indices.append(idx)

    cleaned_text = new_text.replace("\r\n", "\n").strip()
    if text_indices:
        first_idx = text_indices[0]
        template = dict(regions[first_idx])
        if is_translated_view:
            template["content"] = cleaned_text
        else:
            template["content"] = cleaned_text
            if "original_content" in template:
                template["original_content"] = cleaned_text
        template["manually_edited"] = True
        template["type"] = template.get("type") if str(template.get("type") or "").lower() != "figure" else "text"

        drop_set = set(text_indices)
        rebuilt: list[dict] = []
        for idx, reg in enumerate(regions):
            if idx == first_idx:
                if cleaned_text:
                    rebuilt.append(template)
            elif idx not in drop_set:
                rebuilt.append(reg)
        page_obj["regions"] = rebuilt
    elif cleaned_text:
        next_id = max((int(r.get("region_id", 0)) for r in regions if isinstance(r, dict)), default=-1) + 1
        page_obj["regions"] = [
            {
                "region_id": next_id,
                "type": "text",
                "content": cleaned_text,
                "manually_edited": True,
            },
            *regions,
        ]
    page_obj["status"] = "ok" if page_obj.get("regions") else "empty"


@app.put(
    "/extractions/{extraction_id}/pages/{page_number}/text",
    summary="Save manually edited text for one page and rebuild TXT/JSON/DOCX/PDF exports",
)
def update_saved_page_text(
    extraction_id: str,
    page_number: int,
    payload: PageTextUpdateRequest,
    request: Request,
):
    request_id = getattr(request.state, "request_id", None) or new_request_id()
    base_dir = OUT_DIR.resolve()
    clean_id = extraction_id.strip().strip("/\\")
    if (
        not clean_id
        or not clean_id.startswith("extraction_")
        or clean_id in _BLOCKED_DOWNLOAD_ROOTS
        or "/" in clean_id
        or "\\" in clean_id
        or ".." in clean_id
    ):
        raise HTTPException(status_code=400, detail="Invalid extraction_id.")

    if page_number < 1:
        raise HTTPException(status_code=400, detail="page_number must be >= 1.")

    job_dir = _safe_resolve_under(base_dir, clean_id)
    json_path = job_dir / "structured_output.json"
    if job_dir.parent != base_dir or not job_dir.is_dir() or not json_path.is_file():
        raise HTTPException(status_code=404, detail=f"Saved extraction '{clean_id}' was not found.")

    structured = json.loads(json_path.read_text(encoding="utf-8"))
    docs = structured.get("documents") or []
    if not docs:
        raise HTTPException(status_code=400, detail=f"Extraction '{clean_id}' contains no documents.")

    doc = docs[0]
    pages = doc.get("pages") or []
    target_page = next((p for p in pages if int(p.get("page_number") or 0) == page_number), None)
    if target_page is None:
        raise HTTPException(status_code=404, detail=f"Page {page_number} not found in '{clean_id}'.")

    view_mode = "translated" if str(payload.view_mode or "").lower() == "translated" else "original"
    _apply_page_text_edit(target_page, payload.text, view_mode=view_mode)

    filename = str(doc.get("filename") or clean_id)
    pdf_stem = Path(filename).stem

    # Persist structured_output.json and extracted_text.txt
    rebuilt_structured = build_structured_result(
        documents=docs,
        errors=structured.get("errors") or [],
        performance=structured.get("performance") or {},
    )
    if "run" in structured:
        rebuilt_structured["run"] = structured["run"]
    json_path.write_text(json.dumps(to_builtin(rebuilt_structured), ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        (job_dir / "extracted_text.txt").write_text(format_extracted_text(docs), encoding="utf-8")
    except Exception as exc:
        _log_status(filename, "WARNING", f"[{request_id}] TXT update skipped: {exc}")

    # Rebuild Word & PDF exports so downloaded files match the edited text
    try:
        export_document_to_docx(doc, job_dir / f"{pdf_stem}_extracted.docx")
    except Exception as exc:
        _log_status(filename, "WARNING", f"[{request_id}] DOCX rebuild skipped after edit: {exc}")
    try:
        export_document_to_pdf_report(doc, job_dir / f"{pdf_stem}_extracted.pdf")
    except Exception as exc:
        _log_status(filename, "WARNING", f"[{request_id}] PDF rebuild skipped after edit: {exc}")

    downloads = _collect_existing_downloads(job_dir, quote(job_dir.name), filename)
    _log_status(filename, "INFO", f"[{request_id}] Saved manual text edit on {clean_id} page {page_number}")
    return JSONResponse(content=to_builtin({
        "status": "saved",
        "request_id": request_id,
        "extraction_id": clean_id,
        "page_number": page_number,
        "summary": {
            "page_count": int(doc.get("page_count") or len(pages)),
            "region_count": sum(len(p.get("regions", [])) for p in pages),
            "table_count": sum(1 for p in pages for r in p.get("regions", []) if r.get("type") == "table"),
            "timings": doc.get("timings") or {},
        },
        "downloads": downloads,
        "document": doc,
    }))


@app.put(
    "/extractions/{extraction_id}/format",
    summary="Update text justification preference and rebuild DOCX/PDF exports",
)
def update_saved_format(
    extraction_id: str,
    payload: FormatUpdateRequest,
    request: Request,
):
    request_id = getattr(request.state, "request_id", None) or new_request_id()
    base_dir = OUT_DIR.resolve()
    clean_id = extraction_id.strip().strip("/\\")
    if (
        not clean_id
        or not clean_id.startswith("extraction_")
        or clean_id in _BLOCKED_DOWNLOAD_ROOTS
        or "/" in clean_id
        or "\\" in clean_id
        or ".." in clean_id
    ):
        raise HTTPException(status_code=400, detail="Invalid extraction_id.")

    job_dir = _safe_resolve_under(base_dir, clean_id)
    json_path = job_dir / "structured_output.json"
    if job_dir.parent != base_dir or not job_dir.is_dir() or not json_path.is_file():
        raise HTTPException(status_code=404, detail=f"Saved extraction '{clean_id}' was not found.")

    structured = json.loads(json_path.read_text(encoding="utf-8"))
    docs = structured.get("documents") or []
    if not docs:
        raise HTTPException(status_code=400, detail=f"Extraction '{clean_id}' contains no documents.")

    doc = docs[0]
    justify_enabled = bool(payload.justify_text)
    doc["justify_text"] = justify_enabled
    filename = str(doc.get("filename") or clean_id)
    pdf_stem = Path(filename).stem

    rebuilt_structured = build_structured_result(
        documents=docs,
        errors=structured.get("errors") or [],
        performance=structured.get("performance") or {},
    )
    if "run" in structured:
        rebuilt_structured["run"] = structured["run"]
    json_path.write_text(json.dumps(to_builtin(rebuilt_structured), ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        export_document_to_docx(doc, job_dir / f"{pdf_stem}_extracted.docx", justify_text=justify_enabled)
    except Exception as exc:
        _log_status(filename, "WARNING", f"[{request_id}] DOCX rebuild skipped after format change: {exc}")
    try:
        export_document_to_pdf_report(doc, job_dir / f"{pdf_stem}_extracted.pdf", justify_text=justify_enabled)
    except Exception as exc:
        _log_status(filename, "WARNING", f"[{request_id}] PDF rebuild skipped after format change: {exc}")

    # Also rebuild the active translated folder (if present) so translated exports match too.
    clean_tgt = _clean_lang_param(payload.target_language) if payload.target_language else None
    translated_downloads = None
    if clean_tgt:
        trans_dir = _safe_resolve_under(job_dir, f"translations/{clean_tgt}")
        trans_json = trans_dir / "structured_output.json"
        if trans_dir.is_dir() and trans_json.is_file():
            try:
                t_struct = json.loads(trans_json.read_text(encoding="utf-8"))
                t_docs = t_struct.get("documents") or []
                if t_docs:
                    t_doc = t_docs[0]
                    t_doc["justify_text"] = justify_enabled
                    t_rebuilt = build_structured_result(
                        documents=t_docs,
                        errors=t_struct.get("errors") or [],
                        performance=t_struct.get("performance") or {},
                    )
                    if "run" in t_struct:
                        t_rebuilt["run"] = t_struct["run"]
                    trans_json.write_text(
                        json.dumps(to_builtin(t_rebuilt), ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    export_document_to_docx(t_doc, trans_dir / f"{pdf_stem}_extracted.docx", justify_text=justify_enabled)
                    export_document_to_pdf_report(t_doc, trans_dir / f"{pdf_stem}_extracted.pdf", justify_text=justify_enabled)
                    translated_downloads = _collect_existing_downloads(
                        trans_dir, f"{quote(job_dir.name)}/translations/{quote(clean_tgt)}", filename
                    )
            except Exception as exc:
                _log_status(filename, "WARNING", f"[{request_id}] Translated export rebuild skipped: {exc}")

    downloads = _collect_existing_downloads(job_dir, quote(job_dir.name), filename)
    _log_status(filename, "INFO", f"[{request_id}] Updated justify_text={justify_enabled} on {clean_id}")
    return JSONResponse(content=to_builtin({
        "status": "saved",
        "request_id": request_id,
        "extraction_id": clean_id,
        "justify_text": justify_enabled,
        "downloads": translated_downloads if translated_downloads is not None else downloads,
        "original_downloads": downloads if translated_downloads is not None else None,
    }))


@app.post("/translate", summary="Translate an existing extraction folder offline without re-running OCR")
def translate_existing_extraction(payload: TranslateRequest, request: Request):
    request_id = getattr(request.state, "request_id", None) or new_request_id()
    t_start = time.perf_counter()
    base_dir = OUT_DIR.resolve()
    clean_id = payload.extraction_id.strip().strip("/\\")
    if not clean_id or clean_id in _BLOCKED_DOWNLOAD_ROOTS or "/" in clean_id or "\\" in clean_id:
        raise HTTPException(status_code=400, detail="Invalid extraction_id.")

    job_dir = _safe_resolve_under(base_dir, clean_id)
    json_path = job_dir / "structured_output.json"
    if not job_dir.is_dir() or not json_path.is_file():
        raise HTTPException(status_code=404, detail=f"Cached extraction '{clean_id}' was not found.")

    tgt_lang = _clean_lang_param(payload.target_language)
    src_lang = _clean_lang_param(payload.source_language, default="auto") or "auto"
    if not tgt_lang:
        raise HTTPException(status_code=400, detail="A valid target_language is required.")

    try:
        structured = json.loads(json_path.read_text(encoding="utf-8"))
        docs = structured.get("documents") or []
        if not docs:
            raise HTTPException(status_code=400, detail=f"Extraction '{clean_id}' contains no documents to translate.")
        base_doc = docs[0]
        filename = str(base_doc.get("filename") or clean_id)

        translated_doc = translate_document(
            base_doc,
            target_language=tgt_lang,
            source_language=src_lang,
        )
        translation_meta = translated_doc.get("translation") or {}
        trans_dir = job_dir / "translations" / tgt_lang
        trans_slug = f"{quote(job_dir.name)}/translations/{quote(tgt_lang)}"
        bundle = _export_document_bundle(
            filename=filename,
            document=translated_doc,
            target_dir=trans_dir,
            url_prefix=trans_slug,
            request_start=t_start,
            request_id=request_id,
            mirror_top_txt=False,
        )
        quality = inspect_extraction_quality(translated_doc, screenshot_errors=bundle["screenshot_errors"])
        record_api_event(OUT_DIR, {
            "request_id": request_id,
            "extraction_id": job_dir.name,
            "filename": filename,
            "level": "INFO",
            "stage": "translation",
            "status": "success",
            "source_language": translation_meta.get("source_language"),
            "target_language": translation_meta.get("target_language"),
            "engine": translation_meta.get("engine"),
            "total_seconds": round(time.perf_counter() - t_start, 2),
        })
        return JSONResponse(content=to_builtin({
            "status": "success",
            "request_id": request_id,
            "extraction_id": job_dir.name,
            "filename": filename,
            "translation": translation_meta,
            "summary": {
                "page_count": translated_doc.get("page_count", len(translated_doc.get("pages", []))),
                "region_count": sum(len(page.get("regions", [])) for page in translated_doc.get("pages", [])),
                "table_count": bundle["table_count"],
                "excel_workbook_count": len(bundle["excel_files"]),
                "timings": bundle["doc_timings"],
            },
            "diagnostics": {
                "request_id": request_id,
                "extraction_id": job_dir.name,
                "extraction_dir": str(job_dir),
                **quality,
            },
            "downloads": bundle["downloads"],
            "outputs": bundle["outputs"],
            "document": translated_doc,
        }))
    except TranslationUnavailableError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        _log_status(clean_id, "ERROR", f"[{request_id}] Translation failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Translation failed: {exc}")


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


def _acquire_ocr_lock_cancellable(
    lock: Lock,
    progress_token: Optional[str],
    poll_interval: float = 0.4,
) -> bool:
    """Acquire `lock` in short slices so queued jobs exit immediately when Stop is requested."""
    while True:
        if _is_stop_requested(progress_token):
            return False
        try:
            acquired = lock.acquire(timeout=poll_interval)
        except TypeError:
            acquired = lock.acquire()
        if acquired:
            return True


def _handle_extract_exception(
    request_id: str,
    filename: str,
    pdf_path: Optional[Path],
    stage: str,
    exc: Exception,
) -> JSONResponse:
    """Quarantine failed input while still on disk, log event, and return structured 500."""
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


@app.post("/inspect", summary="Inspect a PDF or image for page count and encryption status")
def inspect_pdf_upload(
    file: UploadFile = File(..., description="PDF or image file to inspect"),
):
    """Fast preflight inspection used by the frontend before queueing extractions."""
    filename = sanitize_upload_filename(file.filename, default="uploaded_file")
    supported, suffix = validate_upload_extension(file.filename)
    if not supported:
        try:
            file.file.close()
        except Exception:
            pass
        return JSONResponse(
            status_code=400,
            content={"detail": "Please upload a valid PDF or image file (.pdf, .png, .jpg, .jpeg, .webp, .bmp, .tif)."},
        )
    upload_path: Optional[Path] = None
    try:
        with managed_temp_workspace(prefix="inspect_") as temp_dir:
            upload_path = resolve_safe_temp_path(temp_dir, suffix, prefix="inspect_")
            try:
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
                if upload_path is not None and not should_keep_temp_files():
                    try:
                        upload_path.unlink(missing_ok=True)
                    except Exception:
                        pass
    finally:
        try:
            file.file.close()
        except Exception:
            pass


@app.post("/preprocess-preview", summary="Preview preprocessed pages before OCR")
def preview_preprocessing(
    file: UploadFile = File(..., description="PDF or image file to preview"),
    password: Optional[str] = Form(default=None, description="Password for a protected PDF"),
    enable_stamp_removal: bool = Form(
        default=True,
        description="Remove colored ink stamps/seals during preprocessing while protecting dark black text (default: true)",
    ),
):
    """Return visual previews produced by the same preprocessing functions used for OCR."""
    filename = sanitize_upload_filename(file.filename, default="uploaded_file")
    supported, suffix = validate_upload_extension(file.filename)
    if not supported:
        raise HTTPException(status_code=400, detail="Please upload a valid PDF or image file.")

    clean_password = password if isinstance(password, str) and password.strip() else None
    stamp_removal_enabled = _parse_bool_form(enable_stamp_removal, default=True)
    try:
        with managed_temp_workspace(prefix="preview_") as temp_dir:
            source_path = resolve_safe_temp_path(temp_dir, suffix, prefix="source_")
            with source_path.open("wb") as dest:
                shutil.copyfileobj(file.file, dest)
            if source_path.stat().st_size == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")

            preview_pages = []
            digital_info = None
            if is_supported_image_path(source_path):
                try:
                    validate_image_file(source_path)
                    image_path = resolve_safe_temp_path(temp_dir, ".png", prefix="processed_")
                    width, height = _prepare_image_for_ocr(
                        source_path, image_path, enable_stamp_removal=stamp_removal_enabled
                    )
                    preview_pages.append((1, image_path, width, height))
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Could not preprocess image: {exc}") from exc
            else:
                with source_path.open("rb") as src:
                    if not src.read(5).startswith(b"%PDF-"):
                        raise HTTPException(status_code=400, detail="File does not have a valid PDF signature.")
                try:
                    doc = fitz.open(str(source_path))
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Corrupt or unreadable PDF: {exc}") from exc
                try:
                    if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
                        if not clean_password or not doc.authenticate(clean_password):
                            raise HTTPException(status_code=400, detail="PDF password is missing or incorrect.")
                    if len(doc) <= 0:
                        raise HTTPException(status_code=400, detail="PDF contains zero pages.")
                    digital_info = inspect_digital_pdf(doc, max_pages=3)
                    for index, page in enumerate(doc):
                        image_path = resolve_safe_temp_path(
                            temp_dir, ".png", prefix=f"processed_{index + 1}_"
                        )
                        width, height = _prepare_pdf_page_for_ocr(
                            page, image_path, enable_stamp_removal=stamp_removal_enabled
                        )
                        preview_pages.append((index + 1, image_path, width, height))
                except HTTPException:
                    raise
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Could not preprocess PDF: {exc}") from exc
                finally:
                    doc.close()

            pages = []
            for page_number, image_path, width, height in preview_pages:
                from PIL import Image

                with Image.open(str(image_path)) as image:
                    preview = image.convert("RGB")
                    resampling = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
                    preview.thumbnail((1600, 1600), resampling)
                    buffer = BytesIO()
                    preview.save(buffer, format="JPEG", quality=90, optimize=True)
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                pages.append({
                    "page_number": page_number,
                    "width": width,
                    "height": height,
                    "image": f"data:image/jpeg;base64,{encoded}",
                })
            paddlex_pipe = getattr(getattr(app.state, "ocr_pipeline", None), "paddlex_pipeline", None)
            layout_model = getattr(paddlex_pipe, "layout_det_model", None) if paddlex_pipe is not None else None
            recommended_engine = recommend_ocr_engine(
                [item[1] for item in preview_pages[:2]],
                digital_info=digital_info,
                layout_model=layout_model,
                ocr_lock=getattr(app.state, "ocr_lock", None),
                indic_available=indic_llama_assets_available(),
            )

            return {
                "filename": filename,
                "page_count": len(pages),
                "pages": pages,
                "recommended_engine": recommended_engine,
            }
    finally:
        try:
            file.file.close()
        except Exception:
            pass


@app.get("/progress/active", summary="Return the currently running extraction job for UI reconnect")
def get_active_extract_progress():
    with _PROGRESS_LOCK:
        active_items = [
            (tok, entry) for tok, entry in _PROGRESS_STATE.items() if entry.get("active")
        ]
        if not active_items:
            return {"active": False}
        # Prefer the actively executing job over queued jobs waiting on ocr_lock.
        running = [(tok, entry) for tok, entry in active_items if entry.get("phase") != "waiting"]
        pool = running if running else active_items
        tok, entry = max(pool, key=lambda item: float(item[1].get("updated_at") or 0.0))
        return _serialize_progress(tok, entry)


@app.get("/progress/{token}", summary="Poll live page extraction progress for an active upload")
def get_extract_progress(token: str):
    with _PROGRESS_LOCK:
        entry = _PROGRESS_STATE.get(token)
        if entry is None:
            raise HTTPException(status_code=404, detail="Progress token not found.")
        return _serialize_progress(token, entry)


@app.post("/progress/{token}/stop", summary="Request cancellation or force-stop of active backend extraction")
def stop_extract_progress(
    token: str,
    force: bool = Query(
        default=False,
        description="When true, stop all active/queued jobs and immediately terminate managed llama-server",
    ),
):
    force_flag = _parse_bool_form(force, default=False)
    stopped_tokens = _request_stop(token, force=force_flag)
    return {
        "status": "stopping",
        "token": token,
        "force": force_flag,
        "stopped_tokens": stopped_tokens,
        "stop_requested": True,
    }


@app.post("/extract", summary="Extract text, tables from a PDF or image")
def extract_pdf(
    request: Request,
    file: UploadFile = File(..., description="PDF or image file to process"),
    password: Optional[str] = Form(default=None, description="Password if PDF is protected (leave blank to skip)"),
    progress_token: Optional[str] = Form(default=None, description="Optional client progress polling token"),
    enable_llm_correction: bool = Form(
        default=False,
        description="Run optional local LLM post-correction on OCR prose text (slower on CPU)",
    ),
    enable_handwriting_table_assist: Optional[bool] = Form(
        default=None,
        description="Use local IndicOCR on detected table crops and preserve the original table grid (default: auto-on for ocr_engine='vl' when IndicOCR is installed)",
    ),
    enable_stamp_removal: bool = Form(
        default=True,
        description="Remove colored ink stamps/seals during preprocessing and skip detected seal boxes (default: true)",
    ),
    ocr_engine: str = Form(
        default=OCR_ENGINE_VL,
        description="OCR engine mode: 'vl' (default PaddleOCR-VL 1.5) or 'indic' (offline AI4Bharat IndicOCR Q8_0)",
    ),
    target_language: Optional[str] = Form(
        default=None,
        description="Optional target language code (e.g. 'en', 'pt', 'hi') for offline translation after OCR",
    ),
    source_language: str = Form(
        default="auto",
        description="Source language code or 'auto' for automatic detection",
    ),
    justify_text: bool = Form(
        default=False,
        description="Justify body text in exported Word (.docx) and PDF (.pdf) files (default: false)",
    ),
):
    """Single, simple endpoint to extract a PDF or image with request-level tracing and diagnostics."""
    request_id = getattr(request.state, "request_id", None) or new_request_id()
    effective_progress_token = (
        progress_token.strip()
        if isinstance(progress_token, str) and progress_token.strip()
        else f"auto-{request_id}"
    )
    progress_token = effective_progress_token
    llm_correction_enabled = _parse_bool_form(enable_llm_correction, default=False)
    explicit_table_assist = (
        None
        if (enable_handwriting_table_assist is None or not isinstance(enable_handwriting_table_assist, (bool, str, int, float)))
        else _parse_bool_form(enable_handwriting_table_assist, default=False)
    )
    stamp_removal_enabled = _parse_bool_form(
        enable_stamp_removal,
        default=True,
    )
    try:
        clean_ocr_engine = _clean_ocr_engine_param(ocr_engine)
    except ValueError as exc:
        try:
            file.file.close()
        except Exception:
            pass
        return JSONResponse(
            status_code=400,
            content={
                "detail": str(exc),
                "request_id": request_id,
                "stage": "ocr_engine_validation",
            },
        )
    if explicit_table_assist is None:
        handwriting_table_assist_enabled = (
            clean_ocr_engine == OCR_ENGINE_VL and indic_llama_assets_available()
        )
    else:
        handwriting_table_assist_enabled = explicit_table_assist
    if handwriting_table_assist_enabled and clean_ocr_engine != OCR_ENGINE_VL:
        try:
            file.file.close()
        except Exception:
            pass
        return JSONResponse(
            status_code=400,
            content={
                "detail": "Handwriting table assist requires ocr_engine='vl'.",
                "request_id": request_id,
                "stage": "ocr_engine_validation",
            },
        )
    if handwriting_table_assist_enabled and not indic_llama_assets_available():
        try:
            file.file.close()
        except Exception:
            pass
        return JSONResponse(
            status_code=400,
            content={
                "detail": (
                    "Handwriting table assist requires IndicOCR Q8_0 GGUF weights under "
                    "backend/models/indic-ocr-GGUF/."
                ),
                "request_id": request_id,
                "stage": "ocr_engine_validation",
            },
        )
    if clean_ocr_engine == OCR_ENGINE_INDIC and not indic_llama_assets_available():
        try:
            file.file.close()
        except Exception:
            pass
        return JSONResponse(
            status_code=400,
            content={
                "detail": (
                    "IndicOCR Q8_0 GGUF weights are not installed under backend/models/indic-ocr-GGUF/ "
                    "(IndicBlockOCR-Q8_0.gguf + mmproj-IndicBlockOCR-Q8_0.gguf)."
                ),
                "request_id": request_id,
                "stage": "ocr_engine_validation",
            },
        )
    clean_target_lang = _clean_lang_param(target_language)
    clean_source_lang = _clean_lang_param(source_language, default="auto") or "auto"
    filename = sanitize_upload_filename(file.filename, default="uploaded.pdf")
    stage = "upload_validation"
    _set_progress(progress_token, "opening", 0, 0)

    if clean_target_lang:
        caps = get_translation_capabilities()
        supported_targets = {item["code"] for item in caps.get("target_languages", [])}
        if clean_target_lang not in supported_targets:
            try:
                file.file.close()
            except Exception:
                pass
            return JSONResponse(
                status_code=400,
                content={
                    "detail": (
                        f"Offline translation to '{clean_target_lang}' is not installed. "
                        "Run `python setup_translation_models.py` in backend/ first."
                    ),
                    "request_id": request_id,
                    "stage": "translation_validation",
                },
            )

    supported, suffix = validate_upload_extension(file.filename)
    if not supported:
        try:
            file.file.close()
        except Exception:
            pass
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
        if password and password.lower() != "string":
            clean_password = password

    pdf_path: Optional[Path] = None
    try:
        with managed_temp_workspace(prefix="upload_") as temp_path:
            pdf_path = resolve_safe_temp_path(temp_path, suffix)
            try:
                # 1. Save uploaded file to dedicated temp folder under UUID filename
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
                _set_progress(
                    progress_token,
                    "waiting",
                    0,
                    total_doc_pages,
                    filename=filename,
                    ocr_engine=clean_ocr_engine,
                    request_id=request_id,
                    active=True,
                )
                if _is_stop_requested(progress_token):
                    raise ExtractionStoppedError("Extraction stopped by user.")
                print(f"\n[{request_id}] Processing: {filename}")
                if not _acquire_ocr_lock_cancellable(app.state.ocr_lock, progress_token):
                    raise ExtractionStoppedError("Extraction stopped by user.")
                try:
                    if _is_stop_requested(progress_token):
                        raise ExtractionStoppedError("Extraction stopped by user.")
                    _set_progress(progress_token, "starting", 0, total_doc_pages)
                    if clean_ocr_engine == OCR_ENGINE_INDIC:
                        ensure_vlm_healthy(auto_restart=True, profile="indic")
                        active_ocr_pipeline = None
                        pre_url = get_managed_llama_status().get("server_url")
                    else:
                        vlm_health = ensure_vlm_healthy(auto_restart=True, profile="vl")
                        if (
                            vlm_health.get("port_changed")
                            or vlm_health.get("profile_switched")
                            or getattr(app.state, "ocr_pipeline", None) is None
                        ):
                            app.state.ocr_pipeline = create_ocr_pipeline()
                        active_ocr_pipeline = app.state.ocr_pipeline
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
                    if progress_token and "detail_callback" in proc_params:
                        extract_kwargs["detail_callback"] = lambda ph, done, tot, msg="": _set_progress(
                            progress_token, ph, done, tot, detail=msg
                        )
                    if "enable_llm_correction" in proc_params:
                        extract_kwargs["enable_llm_correction"] = llm_correction_enabled
                    if "enable_handwriting_table_assist" in proc_params:
                        extract_kwargs["enable_handwriting_table_assist"] = handwriting_table_assist_enabled
                    if "enable_stamp_removal" in proc_params:
                        extract_kwargs["enable_stamp_removal"] = stamp_removal_enabled
                    if "ocr_engine" in proc_params:
                        extract_kwargs["ocr_engine"] = clean_ocr_engine
                    _set_progress(progress_token, "extracting", 0, total_doc_pages)
                    document = process_pdf(
                        pdf_path,
                        active_ocr_pipeline,
                        temp_path,
                        **extract_kwargs,
                    )
                    if clean_ocr_engine == OCR_ENGINE_VL:
                        post_status = get_managed_llama_status()
                        post_url = post_status.get("server_url")
                        if post_status.get("backend") == "llama-cpp-server" and post_url and post_url != pre_url:
                            app.state.ocr_pipeline = create_ocr_pipeline(vl_backend="llama-cpp-server")
                finally:
                    app.state.ocr_lock.release()

                if _is_stop_requested(progress_token):
                    raise ExtractionStoppedError("Extraction stopped by user.")

                # 5. Build and return structured response (with optional offline translation)
                stage = "export_formatting"
                _set_progress(progress_token, "exporting", total_doc_pages, total_doc_pages)
                document["justify_text"] = _parse_bool_form(justify_text, default=False)

                try:
                    response_data = _process_and_build_response(
                        filename,
                        document,
                        request_start=request_start,
                        request_id=request_id,
                        llm_correction_enabled=llm_correction_enabled,
                        ocr_engine=clean_ocr_engine,
                        target_language=clean_target_lang,
                        source_language=clean_source_lang,
                        progress_callback=(
                            (lambda done, tot: _set_progress(progress_token, "translating", done, tot))
                            if clean_target_lang
                            else None
                        ),
                        progress_token=progress_token,
                    )
                except TranslationUnavailableError as exc:
                    raise HTTPException(status_code=400, detail=str(exc))

                stage = "export_formatting"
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
                    "llm_correction_enabled": llm_correction_enabled,
                    "llm_correction": quality.get("llm_correction"),
                    "stamp_removal_enabled": stamp_removal_enabled,
                    "ocr_engine": clean_ocr_engine,
                    "target_language": clean_target_lang or None,
                    "warning_count": len(quality.get("warnings", [])),
                    "total_seconds": round(time.perf_counter() - request_start, 2),
                })
                _finish_progress(progress_token, "completed")
                return JSONResponse(content=to_builtin(response_data))
            except (ExtractionStoppedError, HTTPException):
                raise
            except Exception as exc:
                _finish_progress(progress_token, "failed", str(exc))
                return _handle_extract_exception(request_id, filename, pdf_path, stage, exc)
            finally:
                if pdf_path is not None and not should_keep_temp_files():
                    try:
                        pdf_path.unlink(missing_ok=True)
                    except Exception:
                        pass

    except ExtractionStoppedError:
        _finish_progress(progress_token, "stopped", "Extraction stopped by user.")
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
        _finish_progress(progress_token, "failed", str(exc.detail))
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
        _finish_progress(progress_token, "failed", str(exc))
        return _handle_extract_exception(request_id, filename, pdf_path, stage, exc)
    finally:
        try:
            file.file.close()
        except Exception:
            pass


def run_server(host: str = "127.0.0.1", port: int = 8000, on_server_created=None):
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
    if on_server_created is not None:
        on_server_created(server)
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
