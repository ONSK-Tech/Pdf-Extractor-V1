"""Offline OCR engine auto-router (OCR-P vs OCR-I).

Routing policy:
  1. If Marathi/Hindi (Devanagari script, including Marathi/Hindi + English
     mixed or Devanagari tables) is detected AND IndicOCR (OCR-I) is available
     -> "indic" (OCR-I).
  2. Else if a table is detected (digital PDF table, PP-DocLayoutV3 table box,
     or confident bordered physical grid) -> "vl" (OCR-P).
  3. Otherwise (English, Portuguese, other scripts, unclear/blank) -> "vl" (OCR-P).

Reuses already-loaded PP-DocLayoutV3 (`layout_det_model`), `grid_table_ocr`,
and already-cached PaddleX `PP-OCRv5_server_det` + `devanagari_PP-OCRv5_mobile_rec`.
Never alters OCR extraction behavior or outputs.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from grid_table_ocr import detect_physical_table_grid

_TABLE_LABELS = frozenset({"table", "table_body", "table_caption"})
_SEAL_LABELS = frozenset({"seal", "stamp", "signature", "sign", "logo"})
_TABLE_MIN_SCORE = 0.50
_PROBE_MAX_DIM = 1280.0
_PROBE_MAX_PAGES = 2
_PROBE_MAX_CROPS_PER_PAGE = 10

_PROBE_LOCK = threading.Lock()
_DET_MODEL: Any = None
_REC_DEV_MODEL: Any = None
_PROBE_INIT_FAILED = False


def _is_devanagari(ch: str) -> bool:
    return "\u0900" <= ch <= "\u097f"


def _count_scripts(text: str) -> tuple[int, int]:
    dev = 0
    latin = 0
    for ch in text:
        if _is_devanagari(ch):
            dev += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin += 1
    return dev, latin


def _normalize_label(raw: Any) -> str:
    return str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")


def _get_probe_models() -> tuple[Any, Any]:
    """Lazily load cached PP-OCRv5 detector and Devanagari mobile recognizer."""
    global _DET_MODEL, _REC_DEV_MODEL, _PROBE_INIT_FAILED
    if _PROBE_INIT_FAILED:
        return None, None
    if _DET_MODEL is not None and _REC_DEV_MODEL is not None:
        return _DET_MODEL, _REC_DEV_MODEL

    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    try:
        from paddlex import create_model

        if _DET_MODEL is None:
            _DET_MODEL = create_model("PP-OCRv5_server_det")
        if _REC_DEV_MODEL is None:
            _REC_DEV_MODEL = create_model("devanagari_PP-OCRv5_mobile_rec")
        return _DET_MODEL, _REC_DEV_MODEL
    except Exception as exc:
        _PROBE_INIT_FAILED = True
        print(f"  [AutoRouter] Devanagari probe unavailable; defaulting to OCR-P: {exc}")
        return None, None


def _build_decision(
    engine: str,
    reason: str,
    *,
    has_table: bool = False,
    has_devanagari: bool = False,
    has_latin: bool = False,
    source: str = "fallback",
) -> dict[str, Any]:
    if reason == "devanagari_table":
        label = "Marathi/Hindi table detected — using OCR-I"
    elif reason == "table":
        label = "Table detected — using OCR-P"
    elif reason == "mixed_devanagari":
        label = "Marathi/Hindi + English detected — using OCR-I"
    elif reason == "devanagari":
        label = "Marathi/Hindi text detected — using OCR-I"
    elif reason == "indic_unavailable":
        label = "Marathi/Hindi detected, but OCR-I is unavailable — using OCR-P"
    else:
        label = "Default engine — OCR-P"
    return {
        "engine": engine,
        "reason": reason,
        "label": label,
        "has_table": bool(has_table),
        "has_devanagari": bool(has_devanagari),
        "has_latin": bool(has_latin),
        "source": source,
    }


def _downscale_for_probe(img: np.ndarray, max_dim: float = _PROBE_MAX_DIM) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    longest = float(max(h, w))
    if longest <= max_dim or longest <= 0:
        return img, 1.0
    scale = max_dim / longest
    resized = cv2.resize(
        img,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _page_has_digital_table(fitz_page: Any) -> bool:
    """Detect structured tables on a digital PDF page via PyMuPDF."""
    find_tables = getattr(fitz_page, "find_tables", None)
    if not callable(find_tables):
        return False
    try:
        finder = find_tables()
        tables = getattr(finder, "tables", None) or []
        for tbl in tables:
            row_count = int(getattr(tbl, "row_count", 0) or 0)
            col_count = int(getattr(tbl, "col_count", 0) or 0)
            if row_count >= 2 and col_count >= 2:
                return True
    except Exception:
        return False
    return False


def inspect_digital_pdf(doc: Any, max_pages: int = 3) -> dict[str, Any]:
    """Inspect up to `max_pages` of a PyMuPDF document for embedded tables and scripts."""
    dev_total = 0
    latin_total = 0
    has_table = False
    sample_count = min(max_pages, len(doc))
    for idx in range(sample_count):
        page = doc[idx]
        try:
            txt = page.get_text("text") or ""
        except Exception:
            txt = ""
        dev_c, lat_c = _count_scripts(txt)
        dev_total += dev_c
        latin_total += lat_c
        if not has_table and _page_has_digital_table(page):
            has_table = True

    return {
        "has_digital_text": (dev_total + latin_total) >= 40,
        "has_table": has_table,
        "devanagari_chars": dev_total,
        "latin_chars": latin_total,
    }


def _extract_layout_boxes(layout_model: Any, img_bgr: np.ndarray, ocr_lock: Any = None) -> tuple[bool, list[list[float]]]:
    """Run already-loaded PP-DocLayoutV3 on one page image; return (has_table, seal_boxes)."""
    if layout_model is None:
        return False, []

    acquired = False
    if ocr_lock is not None:
        acquired = ocr_lock.acquire(blocking=False)
        if not acquired:
            return False, []
    try:
        results = list(layout_model([img_bgr], filter_overlap_boxes=False))
    except TypeError:
        try:
            results = list(layout_model.predict(img_bgr))
        except Exception:
            return False, []
    except Exception:
        return False, []
    finally:
        if acquired:
            ocr_lock.release()

    if not results:
        return False, []
    det_res = results[0]
    raw_boxes = det_res.get("boxes") if isinstance(det_res, dict) else None
    boxes = list(raw_boxes) if raw_boxes is not None else []

    has_table = False
    seal_boxes: list[list[float]] = []
    for box in boxes:
        if not isinstance(box, dict):
            continue
        label = _normalize_label(box.get("label"))
        score = float(box.get("score") or 0.0)
        if label in _TABLE_LABELS and score >= _TABLE_MIN_SCORE:
            has_table = True
        elif label in _SEAL_LABELS and score >= 0.35:
            coord = box.get("coordinate")
            if coord is not None and len(coord) >= 4:
                seal_boxes.append([float(coord[0]), float(coord[1]), float(coord[2]), float(coord[3])])
    return has_table, seal_boxes


def _mask_seal_boxes(img_bgr: np.ndarray, seal_boxes: list[list[float]]) -> np.ndarray:
    """Paint over stamp/seal/signature regions so stamps never influence script routing."""
    if not seal_boxes:
        return img_bgr
    masked = img_bgr.copy()
    h, w = masked.shape[:2]
    for x0, y0, x1, y1 in seal_boxes:
        ix0, iy0 = max(0, int(x0)), max(0, int(y0))
        ix1, iy1 = min(w, int(x1)), min(h, int(y1))
        if ix1 > ix0 and iy1 > iy0:
            masked[iy0:iy1, ix0:ix1] = 255
    return masked


def _probe_page_scripts(img_bgr: np.ndarray) -> tuple[bool, bool, int, int]:
    """Return (has_devanagari, has_latin, confident_dev_lines, dev_char_total)."""
    with _PROBE_LOCK:
        det_model, rec_dev_model = _get_probe_models()
        if det_model is None or rec_dev_model is None:
            return False, False, 0, 0
        try:
            det_res_list = list(det_model.predict(img_bgr))
        except Exception:
            return False, False, 0, 0
        if not det_res_list:
            return False, False, 0, 0
        polys = det_res_list[0].get("dt_polys")
        poly_list = list(polys) if polys is not None else []
        if not poly_list:
            return False, False, 0, 0

        h, w = img_bgr.shape[:2]
        candidates: list[tuple[int, np.ndarray]] = []
        for poly in poly_list:
            pts = np.array(poly, dtype=np.int32)
            if pts.ndim != 2 or pts.shape[0] < 3:
                continue
            x0 = max(0, int(pts[:, 0].min()))
            y0 = max(0, int(pts[:, 1].min()))
            x1 = min(w, int(pts[:, 0].max()))
            y1 = min(h, int(pts[:, 1].max()))
            bw, bh = x1 - x0, y1 - y0
            if bw >= 40 and bh >= 12 and bw >= bh * 1.15:
                candidates.append((bw, img_bgr[y0:y1, x0:x1]))
        if not candidates:
            return False, False, 0, 0
        # Prefer widest lines first — they carry the clearest script signal.
        candidates.sort(key=lambda item: -item[0])
        crops = [item[1] for item in candidates[:_PROBE_MAX_CROPS_PER_PAGE]]

        try:
            rec_results = list(rec_dev_model.predict(crops))
        except Exception:
            return False, False, 0, 0

    confident_dev_lines = 0
    low_dev_lines = 0
    confident_latin_lines = 0
    dev_char_total = 0

    for res in rec_results:
        text = str(res.get("rec_text") or "")
        score = float(res.get("rec_score") or 0.0)
        dev_c, lat_c = _count_scripts(text)
        if dev_c >= 3 and score >= 0.55:
            confident_dev_lines += 1
            dev_char_total += dev_c
        elif dev_c >= 2 and score >= 0.50:
            low_dev_lines += 1
            dev_char_total += dev_c
        if lat_c >= 4 and dev_c == 0 and score >= 0.65:
            confident_latin_lines += 1

    has_dev = (confident_dev_lines >= 1 and dev_char_total >= 4) or (
        (confident_dev_lines + low_dev_lines) >= 2 and dev_char_total >= 4
    )
    has_latin = confident_latin_lines >= 1
    return has_dev, has_latin, confident_dev_lines + low_dev_lines, dev_char_total


def _is_confident_table_grid(grid: Any) -> bool:
    """Reject sparse UI/page borders when using detect_physical_table_grid for routing."""
    if grid is None:
        return False
    v_segs = getattr(grid, "vertical_segments", None) or {}
    h_segs = getattr(grid, "horizontal_segments", None) or {}
    if not v_segs or not h_segs:
        return False
    v_ratio = sum(1 for val in v_segs.values() if val) / len(v_segs)
    h_ratio = sum(1 for val in h_segs.values() if val) / len(h_segs)
    return v_ratio >= 0.60 and h_ratio >= 0.60


def recommend_ocr_engine(
    image_paths: list[Path],
    *,
    digital_info: Optional[dict[str, Any]] = None,
    layout_model: Any = None,
    ocr_lock: Any = None,
    indic_available: bool = True,
) -> dict[str, Any]:
    """Choose the recommended OCR engine (`vl` or `indic`) for an uploaded document."""
    try:
        has_table = bool(digital_info and digital_info.get("has_table"))
        has_dev = bool(digital_info and digital_info.get("devanagari_chars", 0) >= 3)
        has_latin = bool(digital_info and digital_info.get("latin_chars", 0) >= 4)
        source = "digital_pdf" if digital_info else "image_probe"

        # 1. Digital PDF fast path when substantial selectable text exists.
        if digital_info and digital_info.get("has_digital_text"):
            if has_dev:
                if not indic_available:
                    return _build_decision(
                        "vl",
                        "indic_unavailable",
                        has_table=has_table,
                        has_devanagari=True,
                        has_latin=has_latin,
                        source="digital_pdf",
                    )
                reason = "devanagari_table" if has_table else ("mixed_devanagari" if has_latin else "devanagari")
                return _build_decision(
                    "indic",
                    reason,
                    has_table=has_table,
                    has_devanagari=True,
                    has_latin=has_latin,
                    source="digital_pdf",
                )
            if has_table:
                return _build_decision(
                    "vl",
                    "table",
                    has_table=True,
                    has_devanagari=False,
                    has_latin=has_latin,
                    source="digital_pdf",
                )

        # 2. Check preprocessed page images for tables (layout model + confident grid).
        sampled_paths = list(image_paths or [])[:_PROBE_MAX_PAGES]
        sampled_images: list[tuple[np.ndarray, list[list[float]]]] = []
        for path in sampled_paths:
            img = cv2.imread(str(path))
            if img is None or img.size == 0:
                continue
            small, _ = _downscale_for_probe(img)
            has_layout_table, seal_boxes = _extract_layout_boxes(layout_model, small, ocr_lock=ocr_lock)
            if has_layout_table and not has_table:
                has_table = True
                source = "table_layout"
            if not has_table:
                try:
                    if _is_confident_table_grid(detect_physical_table_grid(small)):
                        has_table = True
                        source = "table_grid"
                except Exception:
                    pass
            sampled_images.append((small, seal_boxes))

        # 3. Digital PDF with no Devanagari text and no scanned table image -> OCR-P.
        if digital_info and digital_info.get("has_digital_text") and not has_dev:
            reason = "table" if has_table else "default"
            return _build_decision(
                "vl", reason, has_table=has_table, has_devanagari=False, has_latin=has_latin, source=source
            )

        # 4. Scanned PDF / image Devanagari probe (runs on table pages too so Devanagari tables use OCR-I).
        if not indic_available:
            reason = "table" if has_table else "default"
            return _build_decision("vl", reason, has_table=has_table, source=source)

        any_dev = has_dev
        any_latin = has_latin
        for small, seal_boxes in sampled_images:
            masked = _mask_seal_boxes(small, seal_boxes)
            p_dev, p_latin, _, _ = _probe_page_scripts(masked)
            if p_dev:
                any_dev = True
            if p_latin:
                any_latin = True
            if any_dev and any_latin:
                break

        if any_dev:
            reason = "devanagari_table" if has_table else ("mixed_devanagari" if any_latin else "devanagari")
            return _build_decision(
                "indic",
                reason,
                has_table=has_table,
                has_devanagari=True,
                has_latin=any_latin,
                source="image_probe",
            )
        reason = "table" if has_table else "default"
        return _build_decision(
            "vl", reason, has_table=has_table, has_devanagari=False, has_latin=any_latin, source=source
        )
    except Exception as exc:
        print(f"  [AutoRouter] Falling back to OCR-P due to error: {exc}")
        return _build_decision("vl", "default", source="fallback")
