"""PDF validation, digital fast-path (with table detection), and scanned VLM extraction."""
from __future__ import annotations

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

from app_paths import DATA_DIR

from layout_sort import (
    bbox_to_xyxy,
    build_regions,
    clean_and_reflow_regions,
    deduplicate_repeated_page_chrome,
    get_result_payload,
    group_adjacent_text_boxes,
    regions_to_text,
    sort_reading_order,
)
from digital_pdf_worker import (
    DigitalExtractionCancelled,
    _extract_page_via_pymupdf as _extract_digital_page_impl,
    _pymupdf_table_to_html,
    _rect_overlap_ratio,
    extract_digital_pages_parallel,
    get_digital_parallel_min_pages,
    get_digital_worker_count,
)
from indic_ocr import (
    INDIC_PLAIN_TEXT_PROMPT,
    INDIC_TABLE_HTML_PROMPT,
    _transcribe_with_recovery as _indic_transcribe_crop,
    predict_indic_batch,
)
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
    indic_llama_assets_available,
    recover_managed_llama_server,
)

try:
    from grid_table_ocr import (
        GridOCRCancelledError,
        detect_physical_table_grid,
        is_grid_table_fallback_enabled,
        merge_grid_table_into_regions,
        ocr_physical_grid_table,
    )
    _GRID_TABLE_AVAILABLE = True
except ImportError:
    GridOCRCancelledError = RuntimeError
    _GRID_TABLE_AVAILABLE = False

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
    base = Path(override) if override else (DATA_DIR / "temp_uploads")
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


def _get_table_max_new_tokens(env_var: str = "PADDLEOCR_VL_TABLE_MAX_NEW_TOKENS", default: int = 4096) -> int:
    """Return max generation tokens for pages/crops containing dense tables."""
    raw = os.environ.get(env_var, "").strip()
    if raw:
        try:
            return max(1024, int(raw))
        except ValueError:
            pass
    return default


_TABLE_BLOCK_LABELS = frozenset({"table", "table_body", "table_caption"})


def _layout_has_table_box(layout_results: list[dict]) -> bool:
    for det in layout_results or []:
        for box in (det.get("boxes") or []) if isinstance(det, dict) else []:
            if not isinstance(box, dict):
                continue
            label = str(box.get("label") or "").strip().lower().replace("-", "_").replace(" ", "_")
            if label in _TABLE_BLOCK_LABELS:
                return True
    return False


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

    effective_max_new_tokens = (
        max(max_new_tokens, _get_table_max_new_tokens("PADDLEOCR_VL_TABLE_MAX_NEW_TOKENS", 4096))
        if _layout_has_table_box(grouped_layout_results)
        else max_new_tokens
    )
    parsing_res_lists, table_res_lists, spotting_res_list, imgs_in_doc = paddlex_pipe.get_layout_parsing_results(
        images=image_arrays,
        layout_det_results=grouped_layout_results,
        imgs_in_doc=imgs_in_doc,
        use_chart_recognition=model_settings["use_chart_recognition"],
        use_seal_recognition=model_settings["use_seal_recognition"],
        use_ocr_for_image_block=model_settings["use_ocr_for_image_block"],
        vlm_kwargs={"max_new_tokens": effective_max_new_tokens, **vlm_extra_args},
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
    cancel_check=None,
):
    """Run VLM batch prediction with automatic llama-server restart and CPU fallback on crash."""
    extra_kwargs = {"exclude_seals": True} if exclude_seals else {}
    if cancel_check is not None and cancel_check():
        raise ExtractionStoppedError("Extraction stopped by user.")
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
        if cancel_check is not None and cancel_check():
            raise ExtractionStoppedError("Extraction stopped by user.") from first_exc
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
            if cancel_check is not None and cancel_check():
                raise ExtractionStoppedError("Extraction stopped by user.") from second_exc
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
    cancel_check=None,
):
    """Run PaddleOCR-VL 1.5 or IndicOCR Q8_0 across `batch_paths`."""
    if ocr_engine == OCR_ENGINE_INDIC:
        try:
            per_page_regions = predict_indic_batch(
                batch_paths, page_dims=page_dims, cancel_check=cancel_check
            )
        except InterruptedError as exc:
            raise ExtractionStoppedError("Extraction stopped by user.") from exc
        return per_page_regions, pipeline, "indic_ocr"

    predictions, pipeline = _predict_batch_with_recovery(
        pipeline,
        batch_paths,
        vlm_extra_args=vlm_extra_args,
        max_new_tokens=max_new_tokens,
        max_group_pixels=max_group_pixels,
        exclude_seals=exclude_seals,
        cancel_check=cancel_check,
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


def _page_has_table_covering_grid(regions: list[dict], grid_bbox, min_coverage: float = 0.50) -> bool:
    """Return True if an existing detected table region already covers `grid_bbox`."""
    for reg in regions:
        if reg.get("type") != "table":
            continue
        rbox = bbox_to_xyxy(reg.get("bbox"))
        if rbox is not None and _rect_overlap_ratio(grid_bbox, rbox) >= min_coverage:
            return True
    return False


def _get_table_assist_pixel_limits() -> tuple[float, float]:
    """Return `(max_dim, max_pixels)` cap for handwriting table-assist crops (matches IndicOCR native budget)."""
    raw_dim = os.environ.get("PADDLEOCR_TABLE_ASSIST_MAX_DIM", "").strip()
    raw_px = os.environ.get("PADDLEOCR_TABLE_ASSIST_MAX_PIXELS", "").strip()
    try:
        max_dim = max(640.0, float(raw_dim)) if raw_dim else 1440.0
    except ValueError:
        max_dim = 1440.0
    try:
        max_px = max(300_000.0, float(raw_px)) if raw_px else 1_450_000.0
    except ValueError:
        max_px = 1_450_000.0
    return max_dim, max_px


def _compute_table_assist_scale(crop_width: int, crop_height: int) -> float:
    """Upscale small tables up to 2x while keeping large tables inside IndicOCR's 1440px / 1.45M px budget."""
    w = max(1, int(crop_width))
    h = max(1, int(crop_height))
    max_dim, max_px = _get_table_assist_pixel_limits()
    return min(
        2.0,
        max_dim / float(max(w, h)),
        math.sqrt(max_px / float(w * h)),
    )


def _make_grid_whole_table_fn(engine: str, pipeline, vlm_extra_args: dict | None = None):
    """Build a 1-shot table OCR callable used when a physical grid exceeds the cell-by-cell cap."""
    if engine == OCR_ENGINE_INDIC:
        def _indic_whole(crop_path: Path, grid) -> dict | None:
            pages = predict_indic_batch(
                [str(crop_path)],
                page_dims=[(grid.bbox[2] - grid.bbox[0], grid.bbox[3] - grid.bbox[1])],
                max_tokens=_get_table_max_new_tokens("PADDLEOCR_INDIC_TABLE_MAX_TOKENS", 3072),
                prompt_text=INDIC_TABLE_HTML_PROMPT,
            )
            regs = pages[0] if pages else []
            tables = [r for r in regs if r.get("type") == "table"]
            return tables[0] if tables else None
        return _indic_whole

    extra = vlm_extra_args or {}

    def _vl_whole(crop_path: Path, _grid) -> dict | None:
        preds, _ = _predict_batch_with_recovery(
            pipeline,
            [str(crop_path)],
            vlm_extra_args=extra,
            max_new_tokens=_get_table_max_new_tokens("PADDLEOCR_VL_TABLE_MAX_NEW_TOKENS", 4096),
            max_group_pixels=450000,
        )
        if not preds or preds[0] is None:
            return None
        regs = build_regions(get_result_payload(preds[0]))
        tables = [r for r in regs if r.get("type") == "table"]
        return tables[0] if tables else None

    return _vl_whole


def _make_grid_cell_ocr_fn(engine: str, pipeline, vlm_extra_args: dict | None = None):
    """Build a cell-level OCR callable using either offline IndicOCR or the active VL pipeline."""
    if engine == OCR_ENGINE_INDIC:
        def _indic_cell(crop_path: Path, _spec) -> str:
            return _indic_transcribe_crop(
                crop_path,
                prompt_text=INDIC_PLAIN_TEXT_PROMPT,
                max_tokens=512,
            )
        return _indic_cell, "IndicOCR Q8_0 (grid)"

    extra = vlm_extra_args or {}

    def _vl_cell(crop_path: Path, _spec) -> str:
        preds, _ = _predict_batch_with_recovery(
            pipeline,
            [str(crop_path)],
            vlm_extra_args=extra,
            max_new_tokens=512,
            max_group_pixels=450000,
        )
        if not preds or preds[0] is None:
            return ""
        regs = build_regions(get_result_payload(preds[0]))
        return "\n".join(
            str(r.get("content") or "").strip()
            for r in regs
            if str(r.get("content") or "").strip()
        ).strip()

    return _vl_cell, "PaddleOCR-VL 1.5 (grid)"


_CJK_HALLUCINATION_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_ALPHABET_LOOP_RE = re.compile(r'(?:"[a-z]",\s*){5,}|(?:\b[a-z],\s*){6,}', re.IGNORECASE)
_TOKEN_LOOP_RE = re.compile(r"(\b\S{2,}\b)(?:\s+\1){7,}", re.IGNORECASE)
_PHRASE_LOOP_RE = re.compile(r"(.{10,60}?)\1{4,}", re.DOTALL)


def _detect_table_hallucination(region: dict) -> Optional[str]:
    """Detect CJK hallucinations or runaway repetition loops in an OCR-P table."""
    parts: list[str] = []
    t_data = region.get("table_data")
    if isinstance(t_data, list):
        for row in t_data:
            if isinstance(row, list):
                parts.extend(str(cell or "") for cell in row)
            elif row is not None:
                parts.append(str(row))
    if not parts:
        raw = str(region.get("table_html") or region.get("content") or "")
        if raw:
            parts.append(re.sub(r"<[^>]+>", " ", raw))
    text = " ".join(parts).strip()
    if not text:
        return None
    if len(_CJK_HALLUCINATION_RE.findall(text)) >= 2:
        return "cjk_hallucination"
    if _ALPHABET_LOOP_RE.search(text):
        return "alphabet_loop"
    if _TOKEN_LOOP_RE.search(text) or _PHRASE_LOOP_RE.search(text):
        return "repetition_loop"
    return None


def _replace_hallucinated_table(region: dict, candidate: dict, reason: str, scale: float) -> bool:
    """Replace a hallucinated OCR-P table directly with a clean IndicOCR table."""
    cand_rows = candidate.get("table_data")
    cand_html = str(candidate.get("table_html") or candidate.get("content") or "").strip()
    if not isinstance(cand_rows, list) or not cand_rows or not cand_html:
        return False
    if _detect_table_hallucination(candidate) is not None:
        return False
    region["ocr_original_table_data"] = region.get("table_data")
    region["ocr_original_table_html"] = str(region.get("table_html") or "")
    region["table_data"] = cand_rows
    region["table_html"] = cand_html
    region["content"] = cand_html
    region.pop("ocr_assist_candidate_table_data", None)
    region["ocr_review_cells"] = []
    region["ocr_assist_engine"] = "IndicOCR Q8_0"
    region["ocr_assist_scale"] = scale
    region["ocr_assist_status"] = "replaced_hallucinated_table"
    region["ocr_assist_reason"] = reason
    return True


def _assist_handwritten_tables(
    regions: list[dict],
    image_path: Path,
    temp_dir: Path,
    page_number: int,
    cancel_check=None,
    table_progress_callback=None,
) -> dict:
    """Re-OCR table crops locally while retaining the detected table geometry."""
    from PIL import Image

    # Skip tables already built via cell-by-cell physical grid OCR to avoid double OCR.
    table_regions = [
        region
        for region in regions
        if region.get("type") == "table" and not region.get("has_physical_grid")
    ]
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
        if cancel_check is not None and cancel_check():
            raise ExtractionStoppedError("Extraction stopped by user.")
        if table_progress_callback is not None:
            try:
                table_progress_callback(region_index, len(table_regions))
            except Exception:
                pass
        bounds = bbox_to_xyxy(region.get("bbox"))
        if bounds is None:
            region["ocr_assist_status"] = "missing_table_bounds"
            stats["tables_skipped"] += 1
            continue

        hallucination_reason = _detect_table_hallucination(region)

        # Skip rowspan/colspan tables before invoking IndicOCR: apply_table_ocr_candidate()
        # never alters merged-cell grids, so running IndicOCR on them wastes minutes —
        # UNLESS the OCR-P table clearly hallucinated (CJK garbage / repetition loop).
        if not hallucination_reason and re.search(
            r"\b(?:rowspan|colspan)\s*=", str(region.get("table_html") or ""), re.IGNORECASE
        ):
            region["ocr_assist_status"] = "merged_cells_not_assisted"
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
        scale = _compute_table_assist_scale(crop.width, crop.height)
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
                prompt_text=INDIC_TABLE_HTML_PROMPT,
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
            if hallucination_reason:
                if _replace_hallucinated_table(region, candidate, hallucination_reason, scale):
                    print(
                        f"  [TableGuard] Replaced hallucinated OCR-P table "
                        f"({hallucination_reason}) with IndicOCR on page {page_number}"
                    )
                    stats["tables_updated"] += 1
                    applied = True
                    break
                continue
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
        if table_progress_callback is not None:
            try:
                table_progress_callback(region_index + 1, len(table_regions))
            except Exception:
                pass

    return stats


def _page_has_extractable_text(fitz_page, min_chars: int = 50) -> bool:
    """Return True if the page contains enough selectable text to skip VLM OCR."""
    try:
        text = fitz_page.get_text("text").strip()
        return len(text) >= min_chars
    except Exception:
        return False


def _extract_page_via_pymupdf(fitz_page, page_no: int, prep_start: float, cancel_check=None) -> dict:
    """Fast digital-PDF extraction using PyMuPDF — no VLM needed."""
    return _extract_digital_page_impl(
        fitz_page,
        page_no,
        prep_start,
        cancel_check=cancel_check,
        cancelled_exc_type=ExtractionStoppedError,
    )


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
    detail_callback=None,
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
    elif engine == OCR_ENGINE_VL:
        vlm_extra_args = {"temperature": 0.0}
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
                    cancel_check=cancel_check,
                    **scan_kwargs,
                )
                original_regions = per_page_regions[0] if per_page_regions else []
                if _GRID_TABLE_AVAILABLE and is_grid_table_fallback_enabled():
                    grid = detect_physical_table_grid(prepared_png)
                    if grid is not None and not _page_has_table_covering_grid(original_regions, grid.bbox):
                        use_indic_grid = engine == OCR_ENGINE_INDIC or (
                            enable_handwriting_table_assist and indic_llama_assets_available()
                        )
                        grid_ocr_engine = OCR_ENGINE_INDIC if use_indic_grid else OCR_ENGINE_VL
                        cell_fn, eng_label = _make_grid_cell_ocr_fn(grid_ocr_engine, pipeline, vlm_extra_args)
                        whole_fn = _make_grid_whole_table_fn(grid_ocr_engine, pipeline, vlm_extra_args)

                        def _img_cell_prog(c_done: int, c_tot: int) -> None:
                            if detail_callback is not None:
                                msg = (
                                    "Grid OCR · whole table"
                                    if c_tot == 1
                                    else f"Grid OCR · cell {c_done}/{c_tot}"
                                )
                                detail_callback("grid_ocr", c_done, c_tot, msg)

                        try:
                            grid_reg = ocr_physical_grid_table(
                                prepared_png,
                                grid,
                                ocr_cell_fn=cell_fn,
                                ocr_whole_table_fn=whole_fn,
                                temp_dir=temp_dir,
                                page_number=1,
                                engine_label=eng_label,
                                keep_temp=should_keep_temp_files(),
                                cancel_check=cancel_check,
                                cell_progress_callback=_img_cell_prog if detail_callback is not None else None,
                            )
                        except GridOCRCancelledError as exc:
                            raise ExtractionStoppedError("Extraction stopped by user.") from exc
                        if grid_reg is not None:
                            original_regions = merge_grid_table_into_regions(original_regions, grid_reg)
                if enable_handwriting_table_assist:
                    assist_start = time.perf_counter()

                    def _img_tbl_prog(t_done: int, t_tot: int) -> None:
                        if detail_callback is not None:
                            detail_callback("table_assist", t_done, t_tot, f"Table assist · table {t_done}/{t_tot}")

                    table_assist_stats = _assist_handwritten_tables(
                        original_regions,
                        prepared_png,
                        temp_dir,
                        page_number=1,
                        cancel_check=cancel_check,
                        table_progress_callback=_img_tbl_prog if detail_callback is not None else None,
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
    detail_callback=None,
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
            detail_callback=detail_callback,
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

    effective_password = password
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
                    if authenticated:
                        effective_password = entered_pwd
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
        pending_grid_ocr = []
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
        elif engine == OCR_ENGINE_VL:
            vlm_extra_args = {"temperature": 0.0}
        else:
            vlm_extra_args = {}
        page_batch_size = 1

        digital_pages = set()
        for page_no in target_pages:
            if cancel_check is not None and cancel_check():
                raise ExtractionStoppedError("Extraction stopped by user.")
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
                digital_page_list = [p for p in target_pages if p in digital_pages]
                worker_count = get_digital_worker_count()
                min_parallel_pages = get_digital_parallel_min_pages()

                def _record_digital_result(page_no: int, result: dict, *, track_prep_time: bool = True) -> None:
                    nonlocal completed_count, total_prep_time
                    digital_results[page_no] = result
                    page_dimensions[page_no] = (result["width"], result["height"])
                    if track_prep_time:
                        total_prep_time += result["prep_time"]
                    completed_count += 1
                    pbar.set_postfix({"method": "pymupdf", "regions": len(result["regions"])})
                    pbar.update(1)
                    if progress_callback is not None:
                        try:
                            progress_callback(completed_count, total_target_pages)
                        except Exception:
                            pass

                if digital_page_list and worker_count > 1 and len(digital_page_list) >= min_parallel_pages:
                    print(
                        f"  [Speed] Parallel PyMuPDF: {min(worker_count, len(digital_page_list))} workers "
                        f"for {len(digital_page_list)} digital page(s)"
                    )
                    digital_wall_start = time.perf_counter()
                    try:
                        extract_digital_pages_parallel(
                            pdf_path,
                            digital_page_list,
                            password=effective_password,
                            workers=worker_count,
                            cancel_check=cancel_check,
                            on_page_done=lambda pno, res: _record_digital_result(
                                pno, res, track_prep_time=False
                            ),
                        )
                    except DigitalExtractionCancelled as exc:
                        raise ExtractionStoppedError(str(exc)) from exc
                    total_prep_time += time.perf_counter() - digital_wall_start
                else:
                    for page_no in digital_page_list:
                        if cancel_check is not None and cancel_check():
                            raise ExtractionStoppedError("Extraction stopped by user.")
                        prep_start = time.perf_counter()
                        page_obj = doc[page_no - 1]
                        result = _extract_page_via_pymupdf(page_obj, page_no, prep_start, cancel_check=cancel_check)
                        _record_digital_result(page_no, result)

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
                        cancel_check=cancel_check,
                        **scan_kwargs,
                    )
                    inf_time = time.perf_counter() - inf_start
                    total_inf_time += inf_time
                    per_page_inf = inf_time / len(batch_meta)

                    for idx, meta in enumerate(batch_meta):
                        original_regions = per_page_regions[idx] if idx < len(per_page_regions) else []
                        detected_grid = None
                        defer_grid_to_indic = False
                        if _GRID_TABLE_AVAILABLE and is_grid_table_fallback_enabled():
                            detected_grid = detect_physical_table_grid(meta["img_path"])
                            if detected_grid is not None and not _page_has_table_covering_grid(original_regions, detected_grid.bbox):
                                if engine == OCR_ENGINE_VL and enable_handwriting_table_assist and indic_llama_assets_available():
                                    defer_grid_to_indic = True
                                else:
                                    cell_fn, eng_label = _make_grid_cell_ocr_fn(engine, pipeline, vlm_extra_args)
                                    whole_fn = _make_grid_whole_table_fn(engine, pipeline, vlm_extra_args)
                                    try:
                                        grid_reg = ocr_physical_grid_table(
                                            meta["img_path"],
                                            detected_grid,
                                            ocr_cell_fn=cell_fn,
                                            ocr_whole_table_fn=whole_fn,
                                            temp_dir=temp_dir,
                                            page_number=meta["page_no"],
                                            engine_label=eng_label,
                                            keep_temp=should_keep_temp_files(),
                                            cancel_check=cancel_check,
                                        )
                                    except GridOCRCancelledError as exc:
                                        raise ExtractionStoppedError("Extraction stopped by user.") from exc
                                    if grid_reg is not None:
                                        original_regions = merge_grid_table_into_regions(original_regions, grid_reg)
                            else:
                                detected_grid = None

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
                        if defer_grid_to_indic and detected_grid is not None:
                            pending_grid_ocr.append((page_data, meta["img_path"], meta["page_no"], meta["width"], meta["height"], detected_grid))
                        has_table_regions = any(
                            region.get("type") == "table" and not region.get("has_physical_grid")
                            for region in regions
                        )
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

                        keep_for_assist = (
                            (enable_handwriting_table_assist and engine == OCR_ENGINE_VL and has_table_regions)
                            or defer_grid_to_indic
                        )
                        if not should_keep_temp_files() and not keep_for_assist:
                            try:
                                meta["img_path"].unlink(missing_ok=True)
                            except Exception:
                                pass

                try:
                    total_grids = len(pending_grid_ocr)
                    for g_idx, (page_data, image_path, page_no, pw, ph, grid) in enumerate(pending_grid_ocr):
                        if cancel_check is not None and cancel_check():
                            raise ExtractionStoppedError("Extraction stopped by user.")
                        if detail_callback is not None:
                            try:
                                detail_callback(
                                    "grid_ocr",
                                    g_idx,
                                    total_grids,
                                    f"Grid OCR page {page_no} ({g_idx + 1}/{total_grids})",
                                )
                            except Exception:
                                pass
                        grid_start = time.perf_counter()
                        cell_fn, eng_label = _make_grid_cell_ocr_fn(OCR_ENGINE_INDIC, pipeline, vlm_extra_args)
                        whole_fn = _make_grid_whole_table_fn(OCR_ENGINE_INDIC, pipeline, vlm_extra_args)

                        def _make_grid_prog(cur_idx: int, cur_pg: int):
                            def _cb(c_done: int, c_tot: int) -> None:
                                if detail_callback is not None:
                                    label = (
                                        f"Grid OCR page {cur_pg} ({cur_idx + 1}/{total_grids}) · whole table"
                                        if c_tot == 1
                                        else f"Grid OCR page {cur_pg} ({cur_idx + 1}/{total_grids}) · cell {c_done}/{c_tot}"
                                    )
                                    detail_callback("grid_ocr", cur_idx, total_grids, label)
                            return _cb

                        try:
                            grid_reg = ocr_physical_grid_table(
                                image_path,
                                grid,
                                ocr_cell_fn=cell_fn,
                                ocr_whole_table_fn=whole_fn,
                                temp_dir=temp_dir,
                                page_number=page_no,
                                engine_label=eng_label,
                                keep_temp=should_keep_temp_files(),
                                cancel_check=cancel_check,
                                cell_progress_callback=_make_grid_prog(g_idx, page_no) if detail_callback is not None else None,
                            )
                        except GridOCRCancelledError as exc:
                            raise ExtractionStoppedError("Extraction stopped by user.") from exc
                        grid_elapsed = time.perf_counter() - grid_start
                        if grid_reg is not None:
                            merged_regs = merge_grid_table_into_regions(page_data["regions"], grid_reg)
                            ordered_regs, new_layout = sort_reading_order(merged_regs, page_width=pw, page_height=ph)
                            page_data["regions"] = ordered_regs
                            page_data["layout"]["column_count"] = new_layout["column_count"]
                            page_data["layout"]["column_boundaries"] = [round(v, 2) for v in new_layout.get("column_boundaries", [])]
                            page_data["grid_table_ocr"] = dict(grid_reg.get("grid_table_ocr") or {})
                            page_data["grid_table_ocr"]["elapsed_seconds"] = round(grid_elapsed, 2)
                            page_data["_comparison"]["after"] = regions_to_text(ordered_regs)
                        page_data["timings"]["grid_table_ocr_seconds"] = round(grid_elapsed, 2)
                        page_data["timings"]["inference_seconds"] = round(
                            page_data["timings"]["inference_seconds"] + grid_elapsed,
                            2,
                        )
                        total_inf_time += grid_elapsed
                        if detail_callback is not None:
                            try:
                                detail_callback(
                                    "grid_ocr",
                                    g_idx + 1,
                                    total_grids,
                                    f"Grid OCR page {page_no} done ({g_idx + 1}/{total_grids})",
                                )
                            except Exception:
                                pass

                    total_assists = len(pending_table_assist)
                    for a_idx, (page_data, image_path, page_no) in enumerate(pending_table_assist):
                        if cancel_check is not None and cancel_check():
                            raise ExtractionStoppedError("Extraction stopped by user.")
                        if detail_callback is not None:
                            try:
                                detail_callback(
                                    "table_assist",
                                    a_idx,
                                    total_assists,
                                    f"Table assist page {page_no} ({a_idx + 1}/{total_assists})",
                                )
                            except Exception:
                                pass
                        assist_start = time.perf_counter()

                        def _make_assist_prog(cur_idx: int, cur_pg: int):
                            def _cb(t_done: int, t_tot: int) -> None:
                                if detail_callback is not None:
                                    detail_callback(
                                        "table_assist",
                                        cur_idx,
                                        total_assists,
                                        f"Table assist page {cur_pg} ({cur_idx + 1}/{total_assists}) · table {t_done}/{t_tot}",
                                    )
                            return _cb

                        page_stats = _assist_handwritten_tables(
                            page_data["regions"],
                            image_path,
                            temp_dir,
                            page_number=page_no,
                            cancel_check=cancel_check,
                            table_progress_callback=_make_assist_prog(a_idx, page_no) if detail_callback is not None else None,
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
                        if detail_callback is not None:
                            try:
                                detail_callback(
                                    "table_assist",
                                    a_idx + 1,
                                    total_assists,
                                    f"Table assist page {page_no} done ({a_idx + 1}/{total_assists})",
                                )
                            except Exception:
                                pass
                finally:
                    if not should_keep_temp_files():
                        for _, img_p, *_ in pending_grid_ocr:
                            img_p.unlink(missing_ok=True)
                        for _, img_p, _ in pending_table_assist:
                            img_p.unlink(missing_ok=True)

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
