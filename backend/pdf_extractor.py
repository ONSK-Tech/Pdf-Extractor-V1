"""PDF validation, digital fast-path (with table detection), and scanned VLM extraction."""
from __future__ import annotations

import html
import math
import os
import re
import shutil
import sys
import time
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from layout_sort import (
    bbox_to_xyxy,
    build_regions,
    clean_and_reflow_regions,
    deduplicate_repeated_page_chrome,
    get_result_payload,
    group_adjacent_text_boxes,
    regions_to_text,
    sort_reading_order,
    table_representation,
)
from indic_ocr import predict_indic_batch
from llm_corrector import new_llm_stats
from ocr_engines import (
    OCR_ENGINE_INDIC,
    OCR_ENGINE_VL,
    get_ocr_engine_display_name,
    normalize_ocr_engine,
)
from marathi_postprocessor import correct_marathi_blocks
from post_processor import repair_and_translate_blocks
from table_ocr_assist import apply_table_ocr_candidate
from vlm_server import (
    create_ocr_pipeline,
    get_active_vl_backend,
    get_managed_llama_status,
    recover_managed_llama_server,
)

try:
    from tqdm import tqdm
except ImportError:
    print("Please install tqdm: pip install tqdm", file=sys.stderr)
    sys.exit(1)

try:
    import cv2
    import numpy as np
    from pdf_to_images import (
        OUTPUT_WHITE_MARGIN as _OCR_WHITE_MARGIN,
        preprocess as _preprocess_image,
        preprocess_adaptive as _preprocess_adaptive,
        save_png as _save_png,
    )
    _PREPROCESSING_AVAILABLE = True
except ImportError:
    _OCR_WHITE_MARGIN = 30
    _PREPROCESSING_AVAILABLE = False


class PDFError(Exception):
    """Base exception for PDF processing."""


class PDFCorruptError(PDFError):
    """Raised when a PDF file is corrupt, unreadable, or not a valid document."""


class PDFPasswordProtectedError(PDFError):
    """Raised when an encrypted PDF requires password authentication."""


class PDFZeroPagesError(PDFError):
    """Raised when a PDF contains zero pages."""


class ExtractionStoppedError(PDFError):
    """Raised when extraction is cancelled mid-document by the caller."""


SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
ALLOWED_UPLOAD_EXTENSIONS = frozenset({".pdf"}) | SUPPORTED_IMAGE_EXTENSIONS
OCR_RENDER_ZOOM = 3.0
OCR_MIN_LONGEST_IMAGE_PX = 2000
OCR_MAX_UPSCALE_FACTOR = 3.0

_WINDOWS_RESERVED_STEMS = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_SAFE_TEMP_PREFIX_RE = re.compile(r"[^A-Za-z0-9_-]+")


def should_keep_temp_files() -> bool:
    """Return True when DEBUG_KEEP_TEMP explicitly disables temporary file cleanup."""
    return os.environ.get("DEBUG_KEEP_TEMP", "false").strip().lower() in ("1", "true", "yes", "on")


def validate_upload_extension(filename: str | None) -> tuple[bool, str]:
    """Validate an uploaded filename's lowercase extension against the strict allowlist."""
    normalized = str(filename or "").replace("\\", "/").strip()
    suffix = Path(normalized).suffix.lower()
    if suffix in ALLOWED_UPLOAD_EXTENSIONS and bool(re.fullmatch(r"\.[a-z0-9]{1,8}", suffix)):
        return True, suffix
    return False, suffix


def sanitize_upload_filename(filename: str | None, default: str = "uploaded.pdf") -> str:
    """Return a safe display/export leaf filename without path traversal or OS-illegal chars."""
    raw = str(filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", raw).strip().rstrip(".")
    while cleaned.startswith("."):
        cleaned = cleaned[1:].strip()
    if not cleaned or cleaned in {".", ".."}:
        return default
    parsed = Path(cleaned)
    stem = parsed.stem.strip() or "document"
    suffix = parsed.suffix
    if stem.upper() in _WINDOWS_RESERVED_STEMS:
        stem = f"_{stem}"
    return f"{stem}{suffix}"


def get_dedicated_temp_dir(subdir: str | None = None) -> Path:
    """Resolve and create a dedicated temporary working directory safely via pathlib.Path."""
    override = os.environ.get("PADDLEOCR_TEMP_DIR", "").strip()
    base = Path(override) if override else (Path(__file__).resolve().parent / "temp_uploads")
    base_resolved = base.resolve()
    if subdir:
        safe_sub = _SAFE_TEMP_PREFIX_RE.sub("_", str(subdir)).strip("_") or "session"
        target = (base_resolved / f"{safe_sub[:24]}_{uuid.uuid4().hex[:12]}").resolve()
        target.relative_to(base_resolved)
    else:
        target = base_resolved
    target.mkdir(parents=True, exist_ok=True)
    return target


def resolve_safe_temp_path(temp_dir: Path, extension: str, prefix: str = "") -> Path:
    """Allocate a UUID temp filepath with validated lowercase extension strictly inside `temp_dir`."""
    ext = str(extension or "").strip().lower()
    if not ext.startswith(".") or not re.fullmatch(r"\.[a-z0-9]{1,8}", ext) or ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(f"Unsupported or invalid temporary file extension: {extension!r}")
    clean_prefix = _SAFE_TEMP_PREFIX_RE.sub("_", str(prefix or ""))[:32]
    base = Path(temp_dir).resolve()
    candidate = (base / f"{clean_prefix}{uuid.uuid4().hex}{ext}").resolve()
    candidate.relative_to(base)
    return candidate


_MANAGED_TEMP_PREFIXES = ("upload_", "inspect_", "pdf_pages_", "img_pages_", "job_")


def cleanup_stale_temp_workspaces(max_age_seconds: float = 0.0) -> int:
    """Remove leftover managed session folders in dedicated temp dir unless DEBUG_KEEP_TEMP=true."""
    if should_keep_temp_files():
        return 0
    temp_root = get_dedicated_temp_dir()
    root_resolved = temp_root.resolve()
    now = time.time()
    removed = 0
    for entry in temp_root.iterdir():
        if not entry.is_dir() or not entry.name.startswith(_MANAGED_TEMP_PREFIXES):
            continue
        try:
            entry_resolved = entry.resolve()
            entry_resolved.relative_to(root_resolved)
            if entry_resolved == root_resolved:
                continue
            if max_age_seconds > 0.0:
                age = max(0.0, now - entry.stat().st_mtime)
                if age < max_age_seconds:
                    continue
            shutil.rmtree(entry_resolved, ignore_errors=False)
            removed += 1
        except Exception:
            shutil.rmtree(entry, ignore_errors=True)
    return removed


@contextmanager
def managed_temp_workspace(prefix: str = "job_") -> Iterator[Path]:
    """Yield an isolated temporary directory and guarantee cleanup unless DEBUG_KEEP_TEMP=true."""
    session_dir = get_dedicated_temp_dir(prefix)
    try:
        yield session_dir
    finally:
        if not should_keep_temp_files():
            shutil.rmtree(session_dir, ignore_errors=True)


def is_supported_image_path(path: str | Path) -> bool:
    """Return True if `path` has a supported raster image extension."""
    return Path(path).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def validate_image_file(image_path: Path) -> tuple[int, int]:
    """Verify `image_path` is a readable, non-empty image and return (width, height)."""
    from PIL import Image, ImageOps

    try:
        with Image.open(str(image_path)) as raw_im:
            raw_im.load()
            oriented = ImageOps.exif_transpose(raw_im)
            width, height = oriented.size
            if width <= 0 or height <= 0:
                raise ValueError("Image has zero width or height.")
            return int(width), int(height)
    except Exception as exc:
        raise PDFCorruptError(f"Failed to open image (corrupt or unsupported format): {exc}") from exc


def parse_page_range(pages_str: str | None, total_pages: int) -> list[int]:
    """Parse and validate 1-based page numbers from a string like '1-10', '5', or '1,3,5-8'."""
    if total_pages <= 0:
        return []
    if not pages_str or not str(pages_str).strip():
        return list(range(1, total_pages + 1))

    selected = set()
    parts = [p.strip() for p in str(pages_str).split(",") if p.strip()]
    if not parts:
        return list(range(1, total_pages + 1))

    for part in parts:
        if "-" in part:
            sub = [s.strip() for s in part.split("-")]
            if len(sub) != 2 or not sub[0].isdigit() or not sub[1].isdigit():
                raise ValueError(f"Invalid page range format: '{part}'. Expected format like '1-10'.")
            start, end = int(sub[0]), int(sub[1])
            if start < 1:
                raise ValueError(f"Page numbers must start from 1, got start={start} in '{part}'.")
            if start > end:
                raise ValueError(f"Start page cannot be greater than end page: '{part}'.")
            if end > total_pages:
                raise ValueError(f"Page range '{part}' exceeds total pages ({total_pages}).")
            selected.update(range(start, end + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid page number: '{part}'. Must be an integer.")
            page_no = int(part)
            if page_no < 1:
                raise ValueError(f"Page numbers must start from 1, got '{page_no}'.")
            if page_no > total_pages:
                raise ValueError(f"Requested page {page_no} exceeds total pages ({total_pages}).")
            selected.add(page_no)

    return sorted(selected)


def masked_password_input(prompt="Password: "):
    """Read a password from the terminal, echoing '*' for each character typed."""
    if os.name != "nt" or not (sys.stdin and hasattr(sys.stdin, "isatty") and sys.stdin.isatty()):
        import getpass as _gp
        return _gp.getpass(prompt)

    try:
        import msvcrt
    except ImportError:
        import getpass as _gp
        return _gp.getpass(prompt)

    sys.stdout.write(prompt)
    sys.stdout.flush()

    chars = []
    while True:
        ch = msvcrt.getwch()

        if ch in ("\r", "\n"):
            sys.stdout.write("\n")
            sys.stdout.flush()
            break

        if ch in ("\x03", "\x1a", "\x1b"):
            sys.stdout.write("\n")
            sys.stdout.flush()
            return ""

        if ch in ("\x08", "\x7f"):
            if chars:
                chars.pop()
                sys.stdout.write("\b \b")
                sys.stdout.flush()
            continue

        if ch in ("\x00", "\xe0"):
            msvcrt.getwch()
            continue

        chars.append(ch)
        sys.stdout.write("*")
        sys.stdout.flush()

    return "".join(chars)


_SEAL_LIKE_LABELS = frozenset({"seal", "stamp", "signature"})


def _filter_seal_boxes(boxes: list[dict]) -> list[dict]:
    """Drop PP-DocLayoutV3 seal/stamp/signature boxes before VLM inference."""
    kept: list[dict] = []
    for box in boxes:
        if not isinstance(box, dict):
            kept.append(box)
            continue
        raw_label = str(box.get("label") or "").strip().lower().replace("-", "_").replace(" ", "_")
        if raw_label in _SEAL_LIKE_LABELS:
            continue
        kept.append(box)
    return kept


def _predict_with_grouped_text(
    pipeline,
    batch_paths: list[str],
    vlm_extra_args: dict,
    max_new_tokens: int = 1024,
    max_group_pixels: int = 450000,
    exclude_seals: bool = False,
):
    """Run PaddleOCR-VL with safe adjacent text-region grouping to reduce VLM calls."""
    paddlex_pipe = getattr(pipeline, "paddlex_pipeline", None)
    required_attrs = ("img_reader", "layout_det_model", "get_layout_parsing_results", "get_model_settings")
    if paddlex_pipe is None or not all(hasattr(paddlex_pipe, attr) for attr in required_attrs):
        predict_input = batch_paths[0] if len(batch_paths) == 1 else batch_paths
        return list(pipeline.predict(
            input=predict_input,
            use_layout_detection=True,
            format_block_content=True,
            use_queues=len(batch_paths) > 1,
            max_new_tokens=max_new_tokens,
            vlm_extra_args=vlm_extra_args,
        ))

    from paddlex.inference.pipelines.layout_parsing.utils import gather_imgs
    from paddlex.inference.pipelines.paddleocr_vl.result import PaddleOCRVLResult
    from paddlex.inference.pipelines.paddleocr_vl.uilts import filter_overlap_boxes

    image_arrays = paddlex_pipe.img_reader(batch_paths)
    layout_det_results = list(
        paddlex_pipe.layout_det_model(image_arrays, filter_overlap_boxes=False)
    )

    grouped_layout_results = []
    imgs_in_doc = []
    for img_arr, det_res in zip(image_arrays, layout_det_results):
        filtered = filter_overlap_boxes(det_res, "auto")
        orig_boxes = filtered.get("boxes") or []
        if exclude_seals:
            cleaned_boxes = _filter_seal_boxes(orig_boxes)
            if len(cleaned_boxes) < len(orig_boxes):
                print(
                    f"  [Stamps] Excluded {len(orig_boxes) - len(cleaned_boxes)} seal/stamp layout box(es)"
                )
            orig_boxes = cleaned_boxes
        h, w = img_arr.shape[:2]
        grouped_boxes = group_adjacent_text_boxes(
            orig_boxes,
            page_width=float(w),
            page_height=float(h),
            max_group_pixels=max_group_pixels,
        )
        if len(grouped_boxes) < len(orig_boxes):
            print(f"  [Speed] Grouped text regions: {len(orig_boxes)} -> {len(grouped_boxes)} layout blocks")
        filtered["boxes"] = grouped_boxes
        grouped_layout_results.append(filtered)
        imgs_in_doc.append(gather_imgs(img_arr, grouped_boxes))

    model_settings = paddlex_pipe.get_model_settings(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_layout_detection=True,
        use_chart_recognition=None,
        use_seal_recognition=None,
        use_ocr_for_image_block=None,
        format_block_content=True,
        merge_layout_blocks=False,
        markdown_ignore_labels=None,
    )
    model_settings["return_layout_polygon_points"] = True

    parsing_res_lists, table_res_lists, spotting_res_list, imgs_in_doc = paddlex_pipe.get_layout_parsing_results(
        images=image_arrays,
        layout_det_results=grouped_layout_results,
        imgs_in_doc=imgs_in_doc,
        use_chart_recognition=model_settings["use_chart_recognition"],
        use_seal_recognition=model_settings["use_seal_recognition"],
        use_ocr_for_image_block=model_settings["use_ocr_for_image_block"],
        vlm_kwargs={"max_new_tokens": max_new_tokens, **vlm_extra_args},
        merge_layout_blocks=model_settings["merge_layout_blocks"],
        layout_shape_mode="auto",
    )

    results = []
    for idx, (path, img_arr, det_res, table_res, parsing_res, spotting_res, doc_imgs) in enumerate(
        zip(batch_paths, image_arrays, grouped_layout_results, table_res_lists, parsing_res_lists, spotting_res_list, imgs_in_doc)
    ):
        results.append(PaddleOCRVLResult({
            "input_path": path,
            "page_index": idx if len(batch_paths) > 1 else None,
            "page_count": len(batch_paths) if len(batch_paths) > 1 else None,
            "width": img_arr.shape[1],
            "height": img_arr.shape[0],
            "doc_preprocessor_res": {"output_img": img_arr},
            "layout_det_res": det_res,
            "table_res_list": table_res,
            "parsing_res_list": parsing_res,
            "spotting_res": spotting_res,
            "imgs_in_doc": doc_imgs,
            "model_settings": model_settings,
        }))
    return results


def _is_recoverable_vlm_error(exc: Exception) -> bool:
    """Return True if `exc` looks like a VLM server disconnect or Vulkan ErrorDeviceLost."""
    recoverable_names = {
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "ConnectionError",
        "TimeoutError",
    }
    recoverable_markers = (
        "connection error",
        "errordevicelost",
        "device lost",
        "failed to process mtmd",
        "decode() failed",
        "server disconnected",
        "remote protocol error",
        "timed out",
    )
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ in recoverable_names or isinstance(cur, (ConnectionError, TimeoutError)):
            return True
        msg = str(cur).lower()
        if any(marker in msg for marker in recoverable_markers):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _predict_batch_with_recovery(
    pipeline,
    batch_paths: list[str],
    vlm_extra_args: dict,
    max_new_tokens: int = 1024,
    max_group_pixels: int = 450000,
    exclude_seals: bool = False,
):
    """Run VLM batch prediction with automatic llama-server restart and CPU fallback on crash."""
    extra_kwargs = {"exclude_seals": True} if exclude_seals else {}
    try:
        preds = _predict_with_grouped_text(
            pipeline,
            batch_paths,
            vlm_extra_args=vlm_extra_args,
            max_new_tokens=max_new_tokens,
            max_group_pixels=max_group_pixels,
            **extra_kwargs,
        )
        return preds, pipeline
    except Exception as first_exc:
        if get_active_vl_backend() != "llama-cpp-server" or not _is_recoverable_vlm_error(first_exc):
            raise

        status = get_managed_llama_status()
        if not status.get("managed"):
            raise

        retry_pixels = min(max_group_pixels, 300000)
        if status.get("vulkan_device_lost"):
            print(
                f"\n  [Recovery] Vulkan device lost ({first_exc}); "
                "restarting llama-server with all model and projector offloading disabled..."
            )
            rec = recover_managed_llama_server(force_cpu=True)
            if not rec.get("restarted"):
                raise
            if rec.get("port_changed"):
                pipeline = create_ocr_pipeline(vl_backend="llama-cpp-server")
            preds = _predict_with_grouped_text(
                pipeline,
                batch_paths,
                vlm_extra_args=vlm_extra_args,
                max_new_tokens=max_new_tokens,
                max_group_pixels=retry_pixels,
                **extra_kwargs,
            )
            return preds, pipeline

        print(f"\n  [Recovery] VLM error ({first_exc}); restarting llama-server and retrying batch...")
        rec1 = recover_managed_llama_server(force_cpu=False)
        if not rec1.get("restarted"):
            raise
        if rec1.get("port_changed"):
            pipeline = create_ocr_pipeline(vl_backend="llama-cpp-server")

        try:
            preds = _predict_with_grouped_text(
                pipeline,
                batch_paths,
                vlm_extra_args=vlm_extra_args,
                max_new_tokens=max_new_tokens,
                max_group_pixels=retry_pixels,
                **extra_kwargs,
            )
            return preds, pipeline
        except Exception as second_exc:
            if not _is_recoverable_vlm_error(second_exc):
                raise
            print(
                f"\n  [Recovery] Vulkan GPU error persisted ({second_exc}); "
                "restarting llama-server with all model and projector offloading disabled..."
            )
            rec2 = recover_managed_llama_server(force_cpu=True)
            if not rec2.get("restarted"):
                raise
            if rec2.get("port_changed"):
                pipeline = create_ocr_pipeline(vl_backend="llama-cpp-server")
            preds = _predict_with_grouped_text(
                pipeline,
                batch_paths,
                vlm_extra_args=vlm_extra_args,
                max_new_tokens=max_new_tokens,
                max_group_pixels=retry_pixels,
                **extra_kwargs,
            )
            return preds, pipeline


def _predict_scanned_batch(
    pipeline,
    batch_paths: list[str],
    ocr_engine: str,
    vlm_extra_args: dict,
    max_new_tokens: int = 1024,
    max_group_pixels: int = 450000,
    page_dims: list[tuple[float, float]] | None = None,
    exclude_seals: bool = False,
):
    """Run PaddleOCR-VL 1.5 or IndicOCR Q8_0 across `batch_paths`."""
    if ocr_engine == OCR_ENGINE_INDIC:
        per_page_regions = predict_indic_batch(batch_paths, page_dims=page_dims)
        return per_page_regions, pipeline, "indic_ocr"

    predictions, pipeline = _predict_batch_with_recovery(
        pipeline,
        batch_paths,
        vlm_extra_args=vlm_extra_args,
        max_new_tokens=max_new_tokens,
        max_group_pixels=max_group_pixels,
        exclude_seals=exclude_seals,
    )
    per_page_regions = [
        (
            build_regions(get_result_payload(pred), exclude_seal_regions=True)
            if exclude_seals
            else build_regions(get_result_payload(pred))
        )
        if pred is not None
        else []
        for pred in predictions
    ]
    return per_page_regions, pipeline, "paddleocr_vl"


def _assist_handwritten_tables(
    regions: list[dict],
    image_path: Path,
    temp_dir: Path,
    page_number: int,
) -> dict:
    """Re-OCR table crops locally while retaining the detected table geometry."""
    from PIL import Image

    table_regions = [region for region in regions if region.get("type") == "table"]
    stats = {
        "enabled": True,
        "engine": "IndicOCR Q8_0",
        "tables_found": len(table_regions),
        "tables_attempted": 0,
        "tables_updated": 0,
        "review_cells": 0,
        "tables_skipped": 0,
    }
    if not table_regions:
        return stats

    with Image.open(str(image_path)) as source_image:
        page_image = source_image.convert("RGB")
    image_width, image_height = page_image.size
    for region_index, region in enumerate(table_regions):
        bounds = bbox_to_xyxy(region.get("bbox"))
        if bounds is None:
            region["ocr_assist_status"] = "missing_table_bounds"
            stats["tables_skipped"] += 1
            continue

        x1, y1, x2, y2 = bounds
        left = max(0, int(math.floor(x1)))
        top = max(0, int(math.floor(y1)))
        right = min(image_width, int(math.ceil(x2)))
        bottom = min(image_height, int(math.ceil(y2)))
        width = right - left
        height = bottom - top
        if width < 2 or height < 2:
            region["ocr_assist_status"] = "invalid_table_bounds"
            stats["tables_skipped"] += 1
            continue

        padding = max(8, min(24, int(round(min(width, height) * 0.03))))
        crop = page_image.crop((
            max(0, left - padding),
            max(0, top - padding),
            min(image_width, right + padding),
            min(image_height, bottom + padding),
        ))
        scale = min(
            2.0,
            2800.0 / max(crop.size),
            math.sqrt(5_000_000.0 / float(crop.width * crop.height)),
        )
        if abs(scale - 1.0) > 0.001:
            crop = crop.resize(
                (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                Image.Resampling.LANCZOS,
            )

        crop_path = resolve_safe_temp_path(
            temp_dir,
            ".png",
            prefix=f"table_assist_p{page_number}_r{region_index}_",
        )
        crop.save(str(crop_path), "PNG")
        try:
            stats["tables_attempted"] += 1
            candidate_pages = predict_indic_batch(
                [str(crop_path)],
                page_dims=[(crop.width, crop.height)],
                max_tokens=2600,
            )
        finally:
            if not should_keep_temp_files():
                crop_path.unlink(missing_ok=True)

        candidate_tables = [
            item
            for item in (candidate_pages[0] if candidate_pages else [])
            if item.get("type") == "table"
        ]
        applied = False
        for candidate in candidate_tables:
            status = apply_table_ocr_candidate(
                region,
                candidate.get("table_data"),
                scale=scale,
            )
            if status == "applied":
                stats["tables_updated"] += 1
                stats["review_cells"] += len(region.get("ocr_review_cells") or [])
                applied = True
                break

        if not applied:
            if candidate_tables:
                status = str(region.get("ocr_assist_status") or "structure_mismatch")
            else:
                status = "no_table_in_candidate"
                region["ocr_assist_status"] = status
            stats["tables_skipped"] += 1
            if candidate_tables and not region.get("ocr_assist_candidate_table_data"):
                region["ocr_assist_candidate_table_data"] = candidate_tables[0].get("table_data") or []
                region["ocr_assist_status"] = status

    return stats


def _page_has_extractable_text(fitz_page, min_chars: int = 50) -> bool:
    """Return True if the page contains enough selectable text to skip VLM OCR."""
    try:
        text = fitz_page.get_text("text").strip()
        return len(text) >= min_chars
    except Exception:
        return False


def _rect_overlap_ratio(inner_xyxy, outer_xyxy) -> float:
    """Return fraction of `inner_xyxy` area covered by `outer_xyxy`."""
    ix1, iy1, ix2, iy2 = inner_xyxy
    ox1, oy1, ox2, oy2 = outer_xyxy
    area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if area <= 0.0:
        return 0.0
    inter_w = max(0.0, min(ix2, ox2) - max(ix1, ox1))
    inter_h = max(0.0, min(iy2, oy2) - max(iy1, oy1))
    return (inter_w * inter_h) / area


def _pymupdf_table_to_html(fitz_page, table_obj) -> tuple[str, list[list[str]]]:
    """Build HTML <table> (preserving spans) and 2D rows from a PyMuPDF Table."""
    rows_obj = getattr(table_obj, "rows", None) or []
    if not rows_obj:
        return "", []

    grid_rects = [list(r.cells) for r in rows_obj]
    n_rows = len(grid_rects)
    n_cols = max((len(r) for r in grid_rects), default=0)
    if n_rows < 2 or n_cols < 2:
        return "", []

    for r in grid_rects:
        while len(r) < n_cols:
            r.append(None)

    seen_rects: dict[tuple[float, float, float, float], tuple[int, int]] = {}
    span_bounds: dict[tuple[int, int], list[int]] = {}
    cell_texts: dict[tuple[int, int], str] = {}

    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            rect = grid_rects[r_idx][c_idx]
            if rect is None:
                continue
            key = tuple(round(float(v), 2) for v in rect)
            if key in seen_rects:
                orig_pos = seen_rects[key]
                bounds = span_bounds[orig_pos]
                bounds[0] = max(bounds[0], r_idx)
                bounds[1] = max(bounds[1], c_idx)
            else:
                seen_rects[key] = (r_idx, c_idx)
                span_bounds[(r_idx, c_idx)] = [r_idx, c_idx]
                try:
                    import pymupdf as fitz
                    raw_text = fitz_page.get_text("text", clip=fitz.Rect(rect))
                except Exception:
                    raw_text = ""
                cell_texts[(r_idx, c_idx)] = " ".join(str(raw_text or "").split())

    non_empty_cells = sum(1 for v in cell_texts.values() if v)
    if non_empty_cells < 2:
        return "", []

    keep_cols: list[int] = []
    for c_idx in range(n_cols):
        col_widths = [
            float(grid_rects[r_idx][c_idx][2]) - float(grid_rects[r_idx][c_idx][0])
            for r_idx in range(n_rows)
            if grid_rects[r_idx][c_idx] is not None
        ]
        max_w = max(col_widths, default=0.0)
        has_content_or_span = any(
            cell_texts.get((r_idx, c_idx), "")
            or any(
                orig_r <= r_idx <= bounds[0] and orig_c <= c_idx <= bounds[1]
                for (orig_r, orig_c), bounds in span_bounds.items()
                if (orig_r, orig_c) != (r_idx, c_idx) and bounds[1] > orig_c
            )
            for r_idx in range(n_rows)
        )
        if has_content_or_span or max_w > 12.0:
            keep_cols.append(c_idx)

    if len(keep_cols) < 2:
        return "", []

    col_remap = {old_c: new_c for new_c, old_c in enumerate(keep_cols)}
    remap_span_bounds = {
        (r, col_remap[c]): [max_r, col_remap[max_c]]
        for (r, c), (max_r, max_c) in span_bounds.items()
        if c in col_remap and max_c in col_remap
    }
    remap_texts = {
        (r, col_remap[c]): txt
        for (r, c), txt in cell_texts.items()
        if c in col_remap
    }
    n_cols = len(keep_cols)

    covered: set[tuple[int, int]] = set()
    html_parts = ['<table class="ocr-table"><tbody>']
    for r_idx in range(n_rows):
        html_parts.append("<tr>")
        tag = "th" if r_idx == 0 else "td"
        for c_idx in range(n_cols):
            if (r_idx, c_idx) in covered:
                continue
            if (r_idx, c_idx) in remap_span_bounds:
                max_r, max_c = remap_span_bounds[(r_idx, c_idx)]
                rowspan = max_r - r_idx + 1
                colspan = max_c - c_idx + 1
                for dr in range(rowspan):
                    for dc in range(colspan):
                        if dr != 0 or dc != 0:
                            covered.add((r_idx + dr, c_idx + dc))
                attrs = []
                if colspan > 1:
                    attrs.append(f'colspan="{colspan}"')
                if rowspan > 1:
                    attrs.append(f'rowspan="{rowspan}"')
                attr_str = (" " + " ".join(attrs)) if attrs else ""
                text = remap_texts.get((r_idx, c_idx), "")
                html_parts.append(f"<{tag}{attr_str}>{html.escape(text)}</{tag}>")
            else:
                html_parts.append(f"<{tag}></{tag}>")
        html_parts.append("</tr>")
    html_parts.append("</tbody></table>")
    table_html = "\n".join(html_parts)
    _, table_data = table_representation(table_html)
    return table_html, table_data


def _extract_page_via_pymupdf(fitz_page, page_no: int, prep_start: float) -> dict:
    """Fast digital-PDF extraction using PyMuPDF — no VLM needed."""
    table_regions = []
    table_bboxes: list[tuple[float, float, float, float]] = []
    if hasattr(fitz_page, "find_tables"):
        try:
            found = fitz_page.find_tables()
            for tab in getattr(found, "tables", None) or []:
                tab_bbox = getattr(tab, "bbox", None)
                if not tab_bbox or len(tab_bbox) < 4:
                    continue
                table_html, table_data = _pymupdf_table_to_html(fitz_page, tab)
                if not table_html or not table_data:
                    continue
                bbox_list = [round(float(v), 2) for v in tab_bbox[:4]]
                table_bboxes.append((bbox_list[0], bbox_list[1], bbox_list[2], bbox_list[3]))
                table_regions.append({
                    "type": "table",
                    "bbox": bbox_list,
                    "content": table_html,
                    "table_html": table_html,
                    "table_data": table_data,
                })
        except Exception:
            pass

    page_dict = fitz_page.get_text("dict", flags=11)
    pw = page_dict.get("width", fitz_page.rect.width)
    ph = page_dict.get("height", fitz_page.rect.height)

    regions = []
    next_id = 0
    for block in page_dict.get("blocks", []):
        btype = block.get("type", 0)
        bbox_raw = block.get("bbox")
        if bbox_raw and len(bbox_raw) == 4:
            bbox = [round(float(v), 2) for v in bbox_raw]
        else:
            bbox = None

        if btype == 0:
            lines_info = []
            kept_boxes = []
            for line in block.get("lines", []):
                line_bbox = line.get("bbox")
                if table_bboxes and line_bbox and len(line_bbox) == 4:
                    if any(_rect_overlap_ratio(line_bbox, tb) >= 0.5 for tb in table_bboxes):
                        continue
                span_texts = [s.get("text", "") for s in line.get("spans", [])]
                line_str = "".join(span_texts).strip()
                if line_str:
                    lines_info.append((line_str, line_bbox))
                    if line_bbox and len(line_bbox) == 4:
                        kept_boxes.append(line_bbox)

            if not lines_info:
                continue

            # Geometry-aware paragraph and wrapped-line reconstruction for digital PDFs
            block_x0 = min(float(b[0]) for b in kept_boxes) if kept_boxes else 0.0
            block_x1 = max(float(b[2]) for b in kept_boxes) if kept_boxes else 0.0
            block_w = max(1.0, block_x1 - block_x0)
            heights = [float(b[3]) - float(b[1]) for _, b in lines_info if b and len(b) == 4]
            med_h = sorted(heights)[len(heights) // 2] if heights else 12.0

            parts = [lines_info[0][0]]
            for (prev_str, prev_box), (curr_str, curr_box) in zip(lines_info, lines_info[1:]):
                is_para_break = False
                is_hard_line = bool(
                    re.match(r"^(?:[•\-\*\u2460-\u2473]|\(?[a-zA-Z0-9]{1,3}[.)]\s+|#{1,6}\s+)", curr_str)
                )
                if prev_box and curr_box and len(prev_box) == 4 and len(curr_box) == 4:
                    dy = float(curr_box[1]) - float(prev_box[3])
                    line_h = max(med_h, float(prev_box[3]) - float(prev_box[1]), 6.0)
                    indented = (float(curr_box[0]) - block_x0) > (line_h * 0.9)
                    prev_short = (block_x1 - float(prev_box[2])) > (block_w * 0.20)
                    if dy > (line_h * 0.55) or (indented and prev_short):
                        is_para_break = True
                elif prev_str.endswith((".", "?", "!")) and curr_str[:1].isupper():
                    is_para_break = False

                if is_para_break:
                    parts.append("\n\n" + curr_str)
                elif is_hard_line or prev_str.endswith(":"):
                    parts.append("\n" + curr_str)
                elif prev_str.endswith("-") and len(prev_str) > 2 and curr_str[:1].islower():
                    parts[-1] = parts[-1][:-1] + curr_str
                elif not prev_str.endswith((".", "?", "!")) or not curr_str[:1].isupper():
                    parts.append(" " + curr_str)
                else:
                    parts.append(" " + curr_str)

            content = "".join(parts).strip()
            if kept_boxes and len(lines_info) < len(block.get("lines", [])):
                bbox = [
                    round(min(b[0] for b in kept_boxes), 2),
                    round(min(b[1] for b in kept_boxes), 2),
                    round(max(b[2] for b in kept_boxes), 2),
                    round(max(b[3] for b in kept_boxes), 2),
                ]
            regions.append({
                "region_id": next_id,
                "order": next_id,
                "type": "text",
                "bbox": bbox,
                "content": content,
            })
            next_id += 1
        elif btype == 1:
            if table_bboxes and bbox and any(_rect_overlap_ratio(bbox, tb) >= 0.8 for tb in table_bboxes):
                continue
            regions.append({
                "region_id": next_id,
                "order": next_id,
                "type": "figure",
                "bbox": bbox,
                "content": "[IMAGE]",
            })
            next_id += 1

    for treg in table_regions:
        regions.append({
            "region_id": next_id,
            "order": next_id,
            **treg,
        })
        next_id += 1

    prep_time = time.perf_counter() - prep_start
    return {
        "regions": regions,
        "width": pw,
        "height": ph,
        "prep_time": prep_time,
        "extraction_method": "pymupdf",
    }


DEFAULT_MAX_PAGE_DIM = 1440
DEFAULT_MAX_PAGE_PIXELS = 1_450_000
DEFAULT_INDIC_MAX_PAGE_DIM = 1440
DEFAULT_INDIC_MAX_PAGE_PIXELS = 1_450_000


def _get_page_pixel_limits(ocr_engine: str = OCR_ENGINE_VL) -> tuple[int, int]:
    """Read optional max edge / pixel budget for scanned OCR inputs."""
    raw_dim = os.environ.get("PADDLEOCR_MAX_PAGE_DIM", "").strip()
    raw_px = os.environ.get("PADDLEOCR_MAX_PAGE_PIXELS", "").strip()
    if ocr_engine == OCR_ENGINE_INDIC:
        base_dim, base_px = DEFAULT_INDIC_MAX_PAGE_DIM, DEFAULT_INDIC_MAX_PAGE_PIXELS
    else:
        base_dim, base_px = DEFAULT_MAX_PAGE_DIM, DEFAULT_MAX_PAGE_PIXELS
    try:
        max_dim = max(512, int(raw_dim)) if raw_dim else base_dim
    except ValueError:
        max_dim = base_dim
    try:
        max_px = max(250_000, int(raw_px)) if raw_px else base_px
    except ValueError:
        max_px = base_px
    return max_dim, max_px


def _compute_downscale_factor(width: float, height: float, ocr_engine: str = OCR_ENGINE_VL) -> float:
    """Return a <= 1.0 scale that reserves room for preprocessing's white margin."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    return min(1.0, _compute_page_scale(w, h, 1.0, ocr_engine=ocr_engine))


def _compute_page_scale(
    width: float,
    height: float,
    requested_scale: float,
    ocr_engine: str = OCR_ENGINE_VL,
) -> float:
    """Fit a requested scale to final OCR dimension/pixel limits, including white padding."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    requested = max(0.0, float(requested_scale))
    max_dim, max_px = _get_page_pixel_limits(ocr_engine)
    padding = 2 * _OCR_WHITE_MARGIN if _PREPROCESSING_AVAILABLE else 0

    def fits(scale: float) -> bool:
        final_w = math.ceil(w * scale) + padding
        final_h = math.ceil(h * scale) + padding
        return max(final_w, final_h) <= max_dim and final_w * final_h <= max_px

    if fits(requested):
        return requested
    low, high = 0.0, requested
    for _ in range(32):
        middle = (low + high) / 2.0
        if fits(middle):
            low = middle
        else:
            high = middle
    return low


def _prepare_image_for_ocr(
    image_path: Path,
    target_png: Path,
    ocr_engine: str = OCR_ENGINE_VL,
    enable_stamp_removal: bool = False,
) -> tuple[int, int]:
    """Decode, fix EXIF orientation, cap oversized dimensions, flatten alpha, and preprocess adaptively."""
    from PIL import Image, ImageOps

    with Image.open(str(image_path)) as raw_im:
        raw_im.load()
        im = ImageOps.exif_transpose(raw_im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, rgba).convert("RGB")
        elif im.mode != "RGB":
            im = im.convert("RGB")

        width, height = im.size
        scale = _compute_downscale_factor(width, height, ocr_engine=ocr_engine)
        if scale < 0.999999:
            new_w = max(1, int(round(width * scale)))
            new_h = max(1, int(round(height * scale)))
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
            im = im.resize((new_w, new_h), resample=resample)
            width, height = im.size
        else:
            longest = max(width, height)
            if longest < OCR_MIN_LONGEST_IMAGE_PX:
                upscale = OCR_MIN_LONGEST_IMAGE_PX / float(longest)
                # Avoid excessive enlargement that can create synthetic OCR artifacts.
                upscale = min(upscale, OCR_MAX_UPSCALE_FACTOR)
                upscale = _compute_page_scale(width, height, upscale, ocr_engine=ocr_engine)
                if upscale > 1.001:
                    new_w = max(1, int(round(width * upscale)))
                    new_h = max(1, int(round(height * upscale)))
                    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
                    im = im.resize((new_w, new_h), resample=resample)
                    width, height = im.size

        if _PREPROCESSING_AVAILABLE:
            rgb = np.array(im)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if enable_stamp_removal:
                processed, _ = _preprocess_adaptive(bgr, preserve_color=True, remove_stamps=True)
            else:
                processed, _ = _preprocess_adaptive(bgr, preserve_color=True)
            _save_png(target_png, processed)
            height, width = processed.shape[:2]
        else:
            im.save(str(target_png), "PNG")
        return int(width), int(height)


def _prepare_pdf_page_for_ocr(
    page,
    target_png: Path,
    ocr_engine: str = OCR_ENGINE_VL,
    enable_stamp_removal: bool = False,
) -> tuple[int, int]:
    """Render and adaptively preprocess one PDF page using the exact path used for OCR."""
    import pymupdf as fitz

    rect = page.rect
    scale = _compute_downscale_factor(
        rect.width * OCR_RENDER_ZOOM,
        rect.height * OCR_RENDER_ZOOM,
        ocr_engine=ocr_engine,
    )
    zoom = max(0.25, OCR_RENDER_ZOOM * scale)
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    if _PREPROCESSING_AVAILABLE:
        raw = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 3:
            raw = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
        elif pix.n == 4:
            raw = cv2.cvtColor(raw, cv2.COLOR_RGBA2BGR)
        if enable_stamp_removal:
            processed, _ = _preprocess_adaptive(raw, preserve_color=True, remove_stamps=True)
        else:
            processed, _ = _preprocess_adaptive(raw, preserve_color=True)
        _save_png(target_png, processed)
        height, width = processed.shape[:2]
    else:
        pix.save(str(target_png))
        width, height = pix.width, pix.height
    return int(width), int(height)


def _process_image_file(
    image_path: Path,
    pipeline,
    pages=None,
    progress_callback=None,
    cancel_check=None,
    enable_llm_correction: bool = False,
    enable_handwriting_table_assist: bool = False,
    enable_stamp_removal: bool = False,
    ocr_engine: str = OCR_ENGINE_VL,
) -> dict:
    """Process a single image (.png/.jpg/.webp/.bmp/.tif) through the selected OCR pipeline."""
    engine = normalize_ocr_engine(ocr_engine)
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    load_start = time.perf_counter()
    validate_image_file(image_path)
    load_time = time.perf_counter() - load_start

    target_pages = parse_page_range(pages, 1)
    doc_start = time.perf_counter()

    if engine == OCR_ENGINE_VL and get_active_vl_backend() != "llama-cpp-server":
        vlm_extra_args = {
            "ocr_min_pixels": 25088,
            "ocr_max_pixels": 600000,
            "table_min_pixels": 112896,
            "table_max_pixels": 1003520,
        }
    else:
        vlm_extra_args = {}

    pages_data = []
    total_prep_time = 0.0
    total_inf_time = 0.0
    llm_stats = new_llm_stats() if enable_llm_correction else None
    table_assist_stats = None

    with managed_temp_workspace(prefix="img_pages_") as temp_dir:
        with tqdm(total=len(target_pages), desc="Extracting image", unit="image", leave=True) as pbar:
            if cancel_check is not None and cancel_check():
                raise ExtractionStoppedError("Extraction stopped by user.")

            prep_start = time.perf_counter()
            prepared_png = resolve_safe_temp_path(temp_dir, ".png", prefix="input_page_1_")
            prep_img_kwargs = {"enable_stamp_removal": True} if enable_stamp_removal else {}
            if engine == OCR_ENGINE_VL:
                width, height = _prepare_image_for_ocr(image_path, prepared_png, **prep_img_kwargs)
            else:
                width, height = _prepare_image_for_ocr(
                    image_path, prepared_png, ocr_engine=engine, **prep_img_kwargs
                )
            prep_time = time.perf_counter() - prep_start
            total_prep_time += prep_time

            inf_start = time.perf_counter()
            try:
                scan_kwargs = {"exclude_seals": True} if enable_stamp_removal else {}
                per_page_regions, pipeline, method_name = _predict_scanned_batch(
                    pipeline,
                    [str(prepared_png)],
                    ocr_engine=engine,
                    vlm_extra_args=vlm_extra_args,
                    max_new_tokens=1024,
                    max_group_pixels=450000,
                    page_dims=[(width, height)],
                    **scan_kwargs,
                )
                original_regions = per_page_regions[0] if per_page_regions else []
                if enable_handwriting_table_assist:
                    assist_start = time.perf_counter()
                    table_assist_stats = _assist_handwritten_tables(
                        original_regions,
                        prepared_png,
                        temp_dir,
                        page_number=1,
                    )
                    table_assist_stats["elapsed_seconds"] = round(
                        time.perf_counter() - assist_start,
                        2,
                    )
            finally:
                if not should_keep_temp_files():
                    try:
                        prepared_png.unlink(missing_ok=True)
                    except Exception:
                        pass
            inf_time = time.perf_counter() - inf_start
            total_inf_time += inf_time

            before_text = regions_to_text(original_regions)
            regions, page_layout = sort_reading_order(
                original_regions, page_width=width, page_height=height
            )
            regions = clean_and_reflow_regions(regions, page_width=width, page_height=height)
            if regions:
                regions, _ = correct_marathi_blocks(regions)
            after_text = regions_to_text(regions)
            if regions:
                if cancel_check is not None and cancel_check():
                    raise ExtractionStoppedError("Extraction stopped by user.")
                regions = repair_and_translate_blocks(
                    regions,
                    target_lang=None,
                    use_llm=enable_llm_correction,
                    stats=llm_stats if enable_llm_correction else None,
                )

            page_data = {
                "page_number": 1,
                "extraction_method": method_name,
                "status": "ok" if regions else "empty",
                "layout": {
                    "column_count": page_layout["column_count"],
                    "column_boundaries": [round(v, 2) for v in page_layout.get("column_boundaries", [])],
                    "coordinate_space": "rendered_page_pixels",
                },
                "timings": {
                    "preprocessing_seconds": round(prep_time, 2),
                    "inference_seconds": round(inf_time, 2),
                },
                "regions": regions,
                "_comparison": {
                    "before": before_text,
                    "after": after_text,
                },
            }
            if table_assist_stats is not None:
                page_data["handwriting_table_assist"] = table_assist_stats
                page_data["_comparison"]["after"] = regions_to_text(regions)
            pages_data.append(page_data)
            pbar.set_postfix({"inf_time": f"{inf_time:.1f}s", "regions": len(regions)})
            pbar.update(1)
            if progress_callback is not None:
                try:
                    progress_callback(1, 1)
                except Exception:
                    pass

    elapsed = time.perf_counter() - doc_start
    doc_payload = {
        "filename": image_path.name,
        "source_path": str(image_path.resolve()),
        "input_type": "image",
        "ocr_engine": engine,
        "ocr_model": get_ocr_engine_display_name(engine),
        "page_count": len(pages_data),
        "total_document_pages": 1,
        "selected_pages": target_pages,
        "timings": {
            "pdf_loading_seconds": round(load_time, 2),
            "total_preprocessing_seconds": round(total_prep_time, 2),
            "total_inference_seconds": round(total_inf_time, 2),
            "processing_seconds": round(elapsed, 2),
        },
        "pages": pages_data,
    }
    if llm_stats is not None:
        doc_payload["llm_correction"] = llm_stats
    if table_assist_stats is not None:
        doc_payload["handwriting_table_assist"] = table_assist_stats
    return doc_payload


def process_pdf(
    pdf_path,
    pipeline,
    output_dir,
    pages=None,
    password=None,
    interactive=True,
    progress_callback=None,
    cancel_check=None,
    enable_llm_correction: bool = False,
    enable_handwriting_table_assist: bool = False,
    enable_stamp_removal: bool = False,
    ocr_engine: str = OCR_ENGINE_VL,
):
    engine = normalize_ocr_engine(ocr_engine)
    if enable_handwriting_table_assist and engine != OCR_ENGINE_VL:
        raise ValueError("Handwriting table assist requires the 'vl' OCR engine.")
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Input file not found: {pdf_path}")

    if is_supported_image_path(pdf_path):
        return _process_image_file(
            pdf_path,
            pipeline,
            pages=pages,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
            enable_llm_correction=enable_llm_correction,
            enable_handwriting_table_assist=enable_handwriting_table_assist,
            enable_stamp_removal=enable_stamp_removal,
            ocr_engine=engine,
        )

    try:
        import pymupdf as fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required. Install with: python -m pip install pymupdf") from exc

    pdf_load_start = time.perf_counter()
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        raise PDFCorruptError(f"Failed to open PDF (corrupt or invalid format): {exc}") from exc

    if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
        authenticated = False
        if password is not None:
            authenticated = bool(doc.authenticate(password))
        elif interactive and sys.stdin and hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
            try:
                entered_pwd = masked_password_input(
                    f"\n[PASSWORD REQUIRED] Enter password for '{pdf_path.name}' (or press Enter to skip): "
                )
                if entered_pwd != "":
                    authenticated = bool(doc.authenticate(entered_pwd))
            except (EOFError, KeyboardInterrupt):
                authenticated = False

        if not authenticated:
            doc.close()
            raise PDFPasswordProtectedError(f"Password required for encrypted PDF: {pdf_path.name}")

    page_count = len(doc)
    if page_count == 0:
        doc.close()
        raise PDFZeroPagesError(f"PDF contains zero pages: {pdf_path.name}")

    pdf_load_time = time.perf_counter() - pdf_load_start

    try:
        target_pages = parse_page_range(pages, page_count)

        doc_start = time.perf_counter()

        pages_data = []
        pending_table_assist = []
        page_dimensions = {}
        total_prep_time = 0.0
        total_inf_time = 0.0
        table_assist_summary = {
            "enabled": True,
            "engine": "IndicOCR Q8_0",
            "tables_found": 0,
            "tables_attempted": 0,
            "tables_updated": 0,
            "review_cells": 0,
            "tables_skipped": 0,
            "elapsed_seconds": 0.0,
        } if enable_handwriting_table_assist else None

        if engine == OCR_ENGINE_VL and get_active_vl_backend() != "llama-cpp-server":
            vlm_extra_args = {
                "ocr_min_pixels": 25088,
                "ocr_max_pixels": 600000,
                "table_min_pixels": 112896,
                "table_max_pixels": 1003520,
            }
        else:
            vlm_extra_args = {}
        page_batch_size = 1

        digital_pages = set()
        for page_no in target_pages:
            if _page_has_extractable_text(doc[page_no - 1]):
                digital_pages.add(page_no)

        scanned_pages = [p for p in target_pages if p not in digital_pages]
        if digital_pages:
            ocr_label = "VLM (PaddleOCR-VL)" if engine == OCR_ENGINE_VL else get_ocr_engine_display_name(engine)
            method_summary = (
                f"Fast-path (PyMuPDF): {len(digital_pages)} page(s), "
                f"{ocr_label}: {len(scanned_pages)} page(s)"
            )
            print(f"  [Speed] {method_summary}")

        with managed_temp_workspace(prefix="pdf_pages_") as temp_dir:
            with tqdm(total=len(target_pages), desc="Extracting pages", unit="page", leave=True) as pbar:
                completed_count = 0
                total_target_pages = len(target_pages)

                digital_results: dict[int, dict] = {}
                for page_no in target_pages:
                    if page_no not in digital_pages:
                        continue
                    if cancel_check is not None and cancel_check():
                        raise ExtractionStoppedError("Extraction stopped by user.")
                    prep_start = time.perf_counter()
                    page_obj = doc[page_no - 1]
                    result = _extract_page_via_pymupdf(page_obj, page_no, prep_start)
                    digital_results[page_no] = result
                    page_dimensions[page_no] = (result["width"], result["height"])
                    total_prep_time += result["prep_time"]
                    completed_count += 1
                    pbar.set_postfix({"method": "pymupdf", "regions": len(result["regions"])})
                    pbar.update(1)
                    if progress_callback is not None:
                        try:
                            progress_callback(completed_count, total_target_pages)
                        except Exception:
                            pass

                prev_ocr_tail = None
                llm_stats = new_llm_stats() if enable_llm_correction else None
                for start_idx in range(0, len(scanned_pages), page_batch_size):
                    if cancel_check is not None and cancel_check():
                        raise ExtractionStoppedError("Extraction stopped by user.")
                    batch_page_nos = scanned_pages[start_idx : start_idx + page_batch_size]
                    batch_meta = []
                    batch_paths = []

                    for page_no in batch_page_nos:
                        prep_start = time.perf_counter()
                        page = doc[page_no - 1]

                        img_path = resolve_safe_temp_path(temp_dir, ".png", prefix=f"page_{page_no}_")
                        prep_page_kwargs = {"enable_stamp_removal": True} if enable_stamp_removal else {}
                        if engine == OCR_ENGINE_VL:
                            width, height = _prepare_pdf_page_for_ocr(page, img_path, **prep_page_kwargs)
                        else:
                            width, height = _prepare_pdf_page_for_ocr(
                                page, img_path, ocr_engine=engine, **prep_page_kwargs
                            )
                        prep_time = time.perf_counter() - prep_start
                        total_prep_time += prep_time
                        batch_meta.append({
                            "page_no": page_no,
                            "width": width,
                            "height": height,
                            "prep_time": prep_time,
                            "img_path": img_path,
                        })
                        page_dimensions[page_no] = (width, height)
                        batch_paths.append(str(img_path))

                    inf_start = time.perf_counter()
                    scan_kwargs = {"exclude_seals": True} if enable_stamp_removal else {}
                    per_page_regions, pipeline, method_name = _predict_scanned_batch(
                        pipeline,
                        batch_paths,
                        ocr_engine=engine,
                        vlm_extra_args=vlm_extra_args,
                        max_new_tokens=1024,
                        max_group_pixels=450000,
                        page_dims=[(m["width"], m["height"]) for m in batch_meta],
                        **scan_kwargs,
                    )
                    inf_time = time.perf_counter() - inf_start
                    total_inf_time += inf_time
                    per_page_inf = inf_time / len(batch_meta)

                    for idx, meta in enumerate(batch_meta):
                        original_regions = per_page_regions[idx] if idx < len(per_page_regions) else []

                        before_text = regions_to_text(original_regions)
                        regions, page_layout = sort_reading_order(
                            original_regions, page_width=meta["width"], page_height=meta["height"]
                        )
                        regions = clean_and_reflow_regions(
                            regions, page_width=meta["width"], page_height=meta["height"]
                        )
                        if regions:
                            regions, _ = correct_marathi_blocks(regions)
                        after_text = regions_to_text(regions)
                        if regions:
                            if cancel_check is not None and cancel_check():
                                raise ExtractionStoppedError("Extraction stopped by user.")
                            prev_ctx = None
                            if enable_llm_correction and page_layout["column_count"] == 1:
                                prev_ctx = prev_ocr_tail
                                prev_dig = digital_results.get(meta["page_no"] - 1)
                                if prev_ctx is None and prev_dig:
                                    previous_regions, previous_layout = sort_reading_order(
                                        [dict(region) for region in prev_dig.get("regions", [])],
                                        page_width=prev_dig["width"],
                                        page_height=prev_dig["height"],
                                    )
                                    if previous_layout["column_count"] == 1:
                                        previous_prose = [
                                            str(region.get("content") or "")
                                            for region in previous_regions
                                            if region.get("type") == "text"
                                            and region.get("column") == 1
                                            and region.get("content")
                                        ]
                                        prev_ctx = previous_prose[-1] if previous_prose else None
                            regions = repair_and_translate_blocks(
                                regions,
                                target_lang=None,
                                use_llm=enable_llm_correction,
                                prev_page_tail=prev_ctx,
                                stats=llm_stats if enable_llm_correction else None,
                            )
                        prose_tail = [
                            str(region.get("content") or "")
                            for region in regions
                            if region.get("type") == "text"
                            and region.get("column") == 1
                            and region.get("content")
                        ]
                        prev_ocr_tail = (
                            prose_tail[-1]
                            if page_layout["column_count"] == 1 and prose_tail
                            else None
                        )

                        page_data = {
                            "page_number": meta["page_no"],
                            "extraction_method": method_name,
                            "status": "ok" if regions else "empty",
                            "layout": {
                                "column_count": page_layout["column_count"],
                                "column_boundaries": [round(v, 2) for v in page_layout.get("column_boundaries", [])],
                                "coordinate_space": "rendered_page_pixels",
                            },
                            "timings": {
                                "preprocessing_seconds": round(meta["prep_time"], 2),
                                "inference_seconds": round(per_page_inf, 2),
                            },
                            "regions": regions,
                            "_comparison": {
                                "before": before_text,
                                "after": after_text,
                            },
                        }
                        pages_data.append(page_data)
                        has_table_regions = any(region.get("type") == "table" for region in regions)
                        if enable_handwriting_table_assist and engine == OCR_ENGINE_VL and has_table_regions:
                            pending_table_assist.append((page_data, meta["img_path"], meta["page_no"]))

                        pbar.set_postfix({"inf_time": f"{per_page_inf:.1f}s", "regions": len(regions)})
                        pbar.update(1)
                        completed_count += 1
                        if progress_callback is not None:
                            try:
                                progress_callback(completed_count, total_target_pages)
                            except Exception:
                                pass

                        if not should_keep_temp_files() and not (
                            enable_handwriting_table_assist
                            and engine == OCR_ENGINE_VL
                            and has_table_regions
                        ):
                            try:
                                meta["img_path"].unlink(missing_ok=True)
                            except Exception:
                                pass

                for page_data, image_path, page_no in pending_table_assist:
                    if cancel_check is not None and cancel_check():
                        raise ExtractionStoppedError("Extraction stopped by user.")
                    assist_start = time.perf_counter()
                    page_stats = _assist_handwritten_tables(
                        page_data["regions"],
                        image_path,
                        temp_dir,
                        page_number=page_no,
                    )
                    page_elapsed = time.perf_counter() - assist_start
                    page_stats["elapsed_seconds"] = round(page_elapsed, 2)
                    page_data["handwriting_table_assist"] = page_stats
                    page_data["timings"]["handwriting_table_assist_seconds"] = round(page_elapsed, 2)
                    page_data["timings"]["inference_seconds"] = round(
                        page_data["timings"]["inference_seconds"] + page_elapsed,
                        2,
                    )
                    page_data["_comparison"]["after"] = regions_to_text(page_data["regions"])
                    total_inf_time += page_elapsed
                    if table_assist_summary is not None:
                        for key in ("tables_found", "tables_attempted", "tables_updated", "review_cells", "tables_skipped"):
                            table_assist_summary[key] += page_stats[key]
                        table_assist_summary["elapsed_seconds"] = round(
                            table_assist_summary["elapsed_seconds"] + page_elapsed,
                            2,
                        )
                    if not should_keep_temp_files():
                        image_path.unlink(missing_ok=True)

                for page_no, result in digital_results.items():
                    original_regions = result["regions"]
                    before_text = regions_to_text(original_regions)
                    regions, page_layout = sort_reading_order(
                        original_regions,
                        page_width=result["width"],
                        page_height=result["height"],
                    )
                    regions = clean_and_reflow_regions(
                        regions,
                        page_width=result["width"],
                        page_height=result["height"],
                    )
                    after_text = regions_to_text(regions)
                    pages_data.append({
                        "page_number": page_no,
                        "extraction_method": result["extraction_method"],
                        "status": "ok" if regions else "empty",
                        "layout": {
                            "column_count": page_layout["column_count"],
                            "column_boundaries": [round(v, 2) for v in page_layout.get("column_boundaries", [])],
                            "coordinate_space": "document_points",
                        },
                        "timings": {
                            "preprocessing_seconds": round(result["prep_time"], 2),
                            "inference_seconds": 0.0,
                        },
                        "regions": regions,
                        "_comparison": {
                            "before": before_text,
                            "after": after_text,
                        },
                    })

        pages_data.sort(key=lambda p: p["page_number"])
        deduplicate_repeated_page_chrome(pages_data, page_dimensions)

        elapsed = time.perf_counter() - doc_start

        doc_payload = {
            "filename": pdf_path.name,
            "source_path": str(pdf_path.resolve()),
            "ocr_engine": engine,
            "ocr_model": get_ocr_engine_display_name(engine),
            "page_count": len(pages_data),
            "total_document_pages": page_count,
            "selected_pages": target_pages,
            "timings": {
                "pdf_loading_seconds": round(pdf_load_time, 2),
                "total_preprocessing_seconds": round(total_prep_time, 2),
                "total_inference_seconds": round(total_inf_time, 2),
                "processing_seconds": round(elapsed, 2),
            },
            "pages": pages_data,
        }
        if llm_stats is not None:
            doc_payload["llm_correction"] = llm_stats
        if table_assist_summary is not None:
            doc_payload["handwriting_table_assist"] = table_assist_summary
        return doc_payload
    finally:
        try:
            doc.close()
        except Exception:
            pass


def process_pdf_safe(
    pdf,
    pipeline,
    out_dir,
    pages=None,
    password=None,
    enable_llm_correction: bool = False,
    enable_handwriting_table_assist: bool = False,
    enable_stamp_removal: bool = False,
    ocr_engine: str = OCR_ENGINE_VL,
    interactive: bool = True,
):
    try:
        return process_pdf(
            pdf,
            pipeline,
            out_dir,
            pages=pages,
            password=password,
            interactive=interactive,
            enable_llm_correction=enable_llm_correction,
            enable_handwriting_table_assist=enable_handwriting_table_assist,
            enable_stamp_removal=enable_stamp_removal,
            ocr_engine=ocr_engine,
        ), None
    except PDFPasswordProtectedError as exc:
        return None, {
            "file": str(pdf),
            "status": "skipped",
            "reason": "password_protected",
            "type": type(exc).__name__,
            "message": str(exc),
        }
    except PDFZeroPagesError as exc:
        return None, {
            "file": str(pdf),
            "status": "skipped",
            "reason": "zero_pages",
            "type": type(exc).__name__,
            "message": str(exc),
        }
    except PDFCorruptError as exc:
        return None, {
            "file": str(pdf),
            "status": "failed",
            "reason": "corrupt_pdf",
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc().splitlines()[-6:],
        }
    except Exception as exc:
        err = {
            "file": str(pdf),
            "status": "failed",
            "reason": "unhandled_exception",
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc().splitlines()[-8:],
        }
        return None, err


def log_ocr_event(log_path: Path, level: str, filename: str, message: str):
    """Append a structured log entry to the OCR errors/events log file."""
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{timestamp}] [{level.upper()}] {filename} - {message}\n"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(entry)
    except Exception:
        pass
