"""Production observability helpers: request tracking, quality alerts, quarantine & log queries."""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOG_LOCK = threading.Lock()
_EXTRACTION_DIR_LOCK = threading.Lock()
_MAX_EVENT_LOG_BYTES = 10 * 1024 * 1024


def create_extraction_output_dir(base_out_dir: Path, prefix: str = "extraction_") -> Path:
    """Atomically allocate the next sequential output folder, e.g. outputs/extraction_001/."""
    base_out_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")

    with _EXTRACTION_DIR_LOCK:
        max_num = 0
        for entry in base_out_dir.iterdir():
            if not entry.is_dir():
                continue
            match = pattern.match(entry.name)
            if match:
                max_num = max(max_num, int(match.group(1)))

        next_num = max_num + 1
        while True:
            candidate = base_out_dir / f"{prefix}{next_num:03d}"
            try:
                candidate.mkdir(parents=False, exist_ok=False)
                return candidate
            except FileExistsError:
                next_num += 1


def new_request_id() -> str:
    """Return a compact, unique correlation ID for a single extraction request."""
    return uuid.uuid4().hex[:12]


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _rotate_if_large(path: Path, max_bytes: int = _MAX_EVENT_LOG_BYTES) -> None:
    try:
        if path.exists() and path.stat().st_size > max_bytes:
            backup = path.with_suffix(path.suffix + ".1")
            if backup.exists():
                backup.unlink(missing_ok=True)
            path.replace(backup)
    except Exception:
        pass


def append_jsonl(log_path: Path, payload: dict[str, Any]) -> None:
    """Thread-safely append one JSON object line to `log_path`."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with _LOG_LOCK:
            _rotate_if_large(log_path)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line)
    except Exception:
        pass


def record_api_event(out_dir: Path, event: dict[str, Any]) -> None:
    """Append a structured extraction/API telemetry event to outputs/logs/api_events.jsonl."""
    enriched = {"timestamp": _utc_iso(), **event}
    append_jsonl(out_dir / "logs" / "api_events.jsonl", enriched)


def inspect_extraction_quality(
    document: dict[str, Any],
    screenshot_errors: list[str] | None = None,
    slow_page_threshold: float = 30.0,
) -> dict[str, Any]:
    """Detect silent OCR quality or latency issues without crashing the response."""
    warnings: list[dict[str, Any]] = []
    empty_pages: list[int] = []
    low_text_pages: list[int] = []
    slow_pages: list[dict[str, Any]] = []
    pymupdf_pages = 0
    vlm_pages = 0

    for page in document.get("pages", []):
        page_no = int(page.get("page_number", 0))
        method = str(page.get("extraction_method") or "vlm")
        if method == "pymupdf":
            pymupdf_pages += 1
        else:
            vlm_pages += 1

        regions = page.get("regions", [])
        if page.get("status") == "empty" or not regions:
            empty_pages.append(page_no)
            warnings.append({
                "code": "empty_page",
                "page_number": page_no,
                "message": f"Page {page_no} returned zero extracted regions ({method}).",
            })
        elif method != "pymupdf":
            if method == "indic_ocr":
                engine_label = "IndicOCR"
            else:
                engine_label = "VLM"
            has_table = any(r.get("type") == "table" for r in regions)
            text_chars = sum(len(str(r.get("content") or "").strip()) for r in regions)
            if not has_table and text_chars < 15:
                low_text_pages.append(page_no)
                warnings.append({
                    "code": "low_text_vlm_page",
                    "page_number": page_no,
                    "message": (
                        f"Page {page_no} extracted only {text_chars} characters via {engine_label}; "
                        "scan may be blurry, rotated, or low-contrast."
                    ),
                })

        inf_s = float((page.get("timings") or {}).get("inference_seconds", 0.0) or 0.0)
        if inf_s > slow_page_threshold:
            if method == "indic_ocr":
                engine_label = "IndicOCR"
            else:
                engine_label = "VLM"
            slow_pages.append({"page_number": page_no, "inference_seconds": round(inf_s, 2)})
            warnings.append({
                "code": "slow_vlm_page",
                "page_number": page_no,
                "message": f"Page {page_no} {engine_label} inference took {inf_s:.1f}s (> {slow_page_threshold:.0f}s).",
            })

        flagged_grid_cells = [
            cell
            for reg in page.get("regions", [])
            for cell in (reg.get("grid_review_cells") or [])
            if isinstance(cell, dict)
        ]
        if flagged_grid_cells:
            reasons = sorted({str(c.get("reason") or "review") for c in flagged_grid_cells})
            warnings.append({
                "code": "grid_cells_need_review",
                "page_number": page_no,
                "message": (
                    f"Page {page_no} has {len(flagged_grid_cells)} grid-table cell(s) flagged for review "
                    f"({', '.join(reasons)})."
                ),
            })

    for err in screenshot_errors or []:
        warnings.append({
            "code": "screenshot_error",
            "page_number": None,
            "message": str(err),
        })

    llm_stats = document.get("llm_correction")
    if isinstance(llm_stats, dict):
        rejected = int(llm_stats.get("rejected_ratio_blocks", 0) or 0)
        err_cnt = int(llm_stats.get("error_blocks", 0) or 0)
        if rejected > 0:
            warnings.append({
                "code": "llm_rejected_blocks",
                "page_number": None,
                "message": (
                    f"LLM OCR correction rejected {rejected} prose block(s) due to length-ratio guard; "
                    "raw OCR kept."
                ),
            })
        if err_cnt > 0:
            warnings.append({
                "code": "llm_server_error",
                "page_number": None,
                "message": (
                    f"LLM OCR correction server unreachable or errored on {err_cnt} prose block(s); "
                    "raw OCR kept."
                ),
            })

    summary = {
        "warnings": warnings,
        "empty_pages": empty_pages,
        "low_text_pages": low_text_pages,
        "slow_pages": slow_pages,
        "pymupdf_pages": pymupdf_pages,
        "vlm_pages": vlm_pages,
    }
    if isinstance(llm_stats, dict):
        summary["llm_correction"] = llm_stats
    return summary


def quarantine_failed_pdf(
    out_dir: Path,
    request_id: str,
    filename: str,
    pdf_path: Path | None,
    stage: str,
    error: Exception | str,
    traceback_lines: list[str] | None = None,
    llama_log_tail: list[str] | None = None,
) -> dict[str, Any]:
    """Save failure context (and optionally the failing PDF) under outputs/failed_jobs/<request_id>/."""
    job_dir = out_dir / "failed_jobs" / request_id
    save_pdf_flag = os.environ.get("PADDLEOCR_SAVE_FAILED_PDFS", "1").strip().lower() not in ("0", "false", "no")
    saved_pdf: str | None = None

    try:
        job_dir.mkdir(parents=True, exist_ok=True)
        fallback_name = pdf_path.name if pdf_path is not None else "input.pdf"
        try:
            from pdf_extractor import sanitize_upload_filename
            safe_name = sanitize_upload_filename(filename or fallback_name, default="input.pdf")
        except Exception:
            safe_name = Path(str(filename or fallback_name).replace("\\", "/")).name or "input.pdf"
        if not Path(safe_name).suffix and pdf_path is not None and pdf_path.suffix:
            safe_name = f"{safe_name}{pdf_path.suffix}"

        if save_pdf_flag and pdf_path is not None and pdf_path.is_file():
            job_resolved = job_dir.resolve()
            dest_pdf = (job_resolved / safe_name).resolve()
            dest_pdf.relative_to(job_resolved)
            shutil.copy2(pdf_path, dest_pdf)
            saved_pdf = str(dest_pdf)

        err_meta = {
            "timestamp": _utc_iso(),
            "request_id": request_id,
            "filename": filename,
            "failed_stage": stage,
            "error_type": type(error).__name__ if isinstance(error, Exception) else "Error",
            "message": str(error),
            "traceback": traceback_lines if traceback_lines is not None else traceback.format_exc().splitlines()[-12:],
            "llama_log_tail": llama_log_tail or [],
            "saved_pdf": saved_pdf,
            "replay_command": f'python cli.py "{saved_pdf}"' if saved_pdf else None,
        }
        (job_dir / "error.json").write_text(
            json.dumps(err_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "quarantine_dir": str(job_dir),
            "saved_pdf": saved_pdf,
            "replay_command": err_meta["replay_command"],
        }
    except Exception:
        return {"quarantine_dir": None, "saved_pdf": None, "replay_command": None}


def _find_extraction_dir_for_request(out_dir: Path, request_id: str) -> Path | None:
    """Resolve the extraction_NNN folder recorded for `request_id` in api_events.jsonl."""
    events_path = out_dir / "logs" / "api_events.jsonl"
    if events_path.is_file():
        for raw_line in reversed(events_path.read_text(encoding="utf-8", errors="replace").splitlines()):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                ev = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if ev.get("request_id") == request_id and ev.get("extraction_dir"):
                candidate = Path(ev["extraction_dir"])
                if candidate.is_dir():
                    return candidate
    legacy_dir = out_dir / "jobs" / request_id
    return legacy_dir if legacy_dir.is_dir() else None


def save_user_feedback(
    out_dir: Path,
    request_id: str,
    issue_type: str,
    page_number: int | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Persist user/operator feedback linked to a `request_id` for later inspection."""
    entry = {
        "timestamp": _utc_iso(),
        "request_id": request_id,
        "issue_type": issue_type,
        "page_number": page_number,
        "notes": notes,
    }
    append_jsonl(out_dir / "logs" / "feedback.jsonl", entry)

    target_dir = _find_extraction_dir_for_request(out_dir, request_id)
    if target_dir is not None and target_dir.is_dir():
        try:
            fb_path = target_dir / "feedback.json"
            existing = json.loads(fb_path.read_text(encoding="utf-8")) if fb_path.is_file() else []
            if not isinstance(existing, list):
                existing = [existing]
            existing.append(entry)
            fb_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    record_api_event(out_dir, {
        "request_id": request_id,
        "level": "WARNING",
        "stage": "user_feedback",
        "status": "reported",
        "issue_type": issue_type,
        "page_number": page_number,
        "message": notes or f"Issue reported: {issue_type}",
    })
    return entry


def read_diagnostics_summary(
    out_dir: Path,
    limit: int = 50,
    level: str | None = None,
) -> dict[str, Any]:
    """Read recent structured events, summary counters, quarantined jobs, and feedback."""
    events_path = out_dir / "logs" / "api_events.jsonl"
    errors_log_path = out_dir / "ocr_errors.log"
    failed_jobs_dir = out_dir / "failed_jobs"
    feedback_path = out_dir / "logs" / "feedback.jsonl"

    all_events: list[dict[str, Any]] = []
    if events_path.is_file():
        for raw_line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                all_events.append(json.loads(raw_line))
            except json.JSONDecodeError:
                continue

    stats = {
        "total_events": len(all_events),
        "success": sum(1 for e in all_events if e.get("status") == "success"),
        "skipped": sum(1 for e in all_events if e.get("status") == "skipped"),
        "failed": sum(1 for e in all_events if e.get("status") == "failed"),
        "warnings": sum(1 for e in all_events if e.get("level") == "WARNING"),
    }

    filtered = all_events
    if level:
        target = level.strip().upper()
        filtered = [e for e in all_events if str(e.get("level", "")).upper() == target]

    limit = max(1, min(int(limit), 500))
    recent_events = filtered[-limit:]

    error_log_tail: list[str] = []
    if errors_log_path.is_file():
        error_log_tail = errors_log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]

    quarantined_jobs: list[dict[str, Any]] = []
    if failed_jobs_dir.is_dir():
        for job_dir in sorted(failed_jobs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
            if not job_dir.is_dir():
                continue
            err_file = job_dir / "error.json"
            if err_file.is_file():
                try:
                    quarantined_jobs.append(json.loads(err_file.read_text(encoding="utf-8")))
                    continue
                except Exception:
                    pass
            quarantined_jobs.append({"request_id": job_dir.name, "quarantine_dir": str(job_dir)})

    recent_feedback: list[dict[str, Any]] = []
    if feedback_path.is_file():
        for raw_line in feedback_path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]:
            try:
                recent_feedback.append(json.loads(raw_line))
            except json.JSONDecodeError:
                continue

    return {
        "stats": stats,
        "recent_events": recent_events,
        "error_log_tail": error_log_tail,
        "quarantined_jobs": quarantined_jobs,
        "recent_feedback": recent_feedback,
    }
