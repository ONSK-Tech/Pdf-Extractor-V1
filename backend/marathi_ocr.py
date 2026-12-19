"""Optional Marathi / Devanagari fast OCR engine (`PaddleOCR(lang="mr")`).

Keeps `PaddleOCR-VL 1.5` as the default primary engine while allowing callers
to select `ocr_engine="marathi"` for faster, higher-accuracy scanned and
handwritten Devanagari (Marathi/Hindi) prose extraction.
"""
from __future__ import annotations

import os
from pathlib import Path
from threading import Lock
from typing import Any

from layout_sort import to_builtin
from vlm_server import _optimal_cpu_threads

OCR_ENGINE_VL = "vl"
OCR_ENGINE_MARATHI = "marathi"

_ENGINE_ALIASES = {
    "": OCR_ENGINE_VL,
    "vl": OCR_ENGINE_VL,
    "default": OCR_ENGINE_VL,
    "paddleocr-vl": OCR_ENGINE_VL,
    "paddleocr_vl": OCR_ENGINE_VL,
    "paddleocr-vl-1.5": OCR_ENGINE_VL,
    "vlm": OCR_ENGINE_VL,
    "marathi": OCR_ENGINE_MARATHI,
    "mr": OCR_ENGINE_MARATHI,
    "devanagari": OCR_ENGINE_MARATHI,
    "paddleocr-mr": OCR_ENGINE_MARATHI,
    "paddleocr_mr": OCR_ENGINE_MARATHI,
}

_ENGINE_DISPLAY_NAMES = {
    OCR_ENGINE_VL: "PaddleOCR-VL 1.5",
    OCR_ENGINE_MARATHI: "PaddleOCR Marathi (devanagari_PP-OCRv5)",
}

_MARATHI_LOCK = Lock()
_MARATHI_PIPELINE: Any = None


def normalize_ocr_engine(value: str | None) -> str:
    """Normalize user/API OCR engine selector to `'vl'` or `'marathi'`."""
    raw = str(value or "").strip().lower()
    if raw in _ENGINE_ALIASES:
        return _ENGINE_ALIASES[raw]
    raise ValueError(
        f"Unsupported ocr_engine '{value}'. Expected 'vl' (default PaddleOCR-VL 1.5) or 'marathi'."
    )


def get_ocr_engine_display_name(ocr_engine: str | None = None) -> str:
    """Return a clean human-readable model label for the selected engine."""
    normalized = normalize_ocr_engine(ocr_engine)
    return _ENGINE_DISPLAY_NAMES[normalized]


def get_supported_ocr_engines() -> list[dict[str, Any]]:
    """Describe selectable OCR engines for UI/health metadata."""
    return [
        {
            "id": OCR_ENGINE_VL,
            "name": "PaddleOCR-VL 1.5",
            "description": "Default: best for tables, multi-column layouts, English & Portuguese.",
            "default": True,
        },
        {
            "id": OCR_ENGINE_MARATHI,
            "name": "Marathi / Devanagari OCR",
            "description": "Fast CPU Devanagari OCR (lang='mr') — better accuracy & speed for Marathi/Hindi text.",
            "default": False,
        },
    ]


def is_marathi_pipeline_loaded() -> bool:
    """Return True if the lazy `PaddleOCR(lang='mr')` singleton is currently in RAM."""
    return _MARATHI_PIPELINE is not None


def clear_marathi_ocr_cache() -> None:
    """Release the cached Marathi OCR pipeline instance (mainly for tests/shutdown)."""
    global _MARATHI_PIPELINE
    with _MARATHI_LOCK:
        _MARATHI_PIPELINE = None


def _cached_marathi_models_present() -> bool:
    official_dir = Path.home() / ".paddlex" / "official_models"
    return (
        (official_dir / "PP-OCRv5_server_det").is_dir()
        and (official_dir / "devanagari_PP-OCRv5_mobile_rec").is_dir()
    )


def create_marathi_ocr_pipeline():
    """Instantiate a CPU-tuned `PaddleOCR(lang='mr')` pipeline."""
    cpu_threads = _optimal_cpu_threads()
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
    if _cached_marathi_models_present():
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    try:
        import paddle
        if hasattr(paddle, "set_num_threads"):
            paddle.set_num_threads(cpu_threads)
    except Exception:
        pass

    from paddleocr import PaddleOCR

    return PaddleOCR(
        lang="mr",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=True,
        cpu_threads=cpu_threads,
    )


def get_marathi_ocr_pipeline():
    """Return a lazily initialized, cached `PaddleOCR(lang='mr')` instance."""
    global _MARATHI_PIPELINE
    if _MARATHI_PIPELINE is not None:
        return _MARATHI_PIPELINE
    with _MARATHI_LOCK:
        if _MARATHI_PIPELINE is None:
            _MARATHI_PIPELINE = create_marathi_ocr_pipeline()
        return _MARATHI_PIPELINE


def _unwrap_prediction_dict(prediction: Any) -> dict[str, Any]:
    data: Any = None
    try:
        raw_json = prediction.json
        data = raw_json() if callable(raw_json) else raw_json
    except Exception:
        pass
    if not isinstance(data, dict):
        if isinstance(prediction, dict):
            data = prediction
        else:
            try:
                data = dict(prediction)
            except Exception:
                data = {}
    if isinstance(data, dict) and isinstance(data.get("res"), dict):
        data = data["res"]
    return data if isinstance(data, dict) else {}


def _poly_or_box_to_xyxy(box: Any, poly: Any) -> list[float] | None:
    if box is not None:
        raw_box = to_builtin(box)
        if isinstance(raw_box, (list, tuple)) and len(raw_box) >= 4:
            try:
                vals = [float(raw_box[i]) for i in range(4)]
                x1, x2 = min(vals[0], vals[2]), max(vals[0], vals[2])
                y1, y2 = min(vals[1], vals[3]), max(vals[1], vals[3])
                if x2 > x1 and y2 > y1:
                    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            except (TypeError, ValueError):
                pass
    if poly is not None:
        raw_poly = to_builtin(poly)
        if isinstance(raw_poly, (list, tuple)) and raw_poly:
            try:
                xs = [float(pt[0]) for pt in raw_poly]
                ys = [float(pt[1]) for pt in raw_poly]
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
                if x2 > x1 and y2 > y1:
                    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            except (TypeError, ValueError, IndexError):
                pass
    return None


def extract_marathi_regions(prediction: Any, score_threshold: float = 0.0) -> list[dict[str, Any]]:
    """Convert one `PaddleOCR(lang='mr')` page prediction into layout_sort region dicts."""
    payload = _unwrap_prediction_dict(prediction)
    texts = payload.get("rec_texts") or []
    scores = payload.get("rec_scores") or []
    boxes = payload.get("rec_boxes") or []
    polys = payload.get("rec_polys") or payload.get("dt_polys") or []

    regions: list[dict[str, Any]] = []
    for idx, raw_text in enumerate(texts):
        text = str(raw_text or "").strip()
        if not text:
            continue

        score_val: float | None = None
        if idx < len(scores) and scores[idx] is not None:
            try:
                score_val = float(scores[idx])
            except (TypeError, ValueError):
                score_val = None
        if score_val is not None and score_threshold > 0.0 and score_val < score_threshold:
            continue

        box_val = boxes[idx] if idx < len(boxes) else None
        poly_val = polys[idx] if idx < len(polys) else None
        bbox = _poly_or_box_to_xyxy(box_val, poly_val)

        region: dict[str, Any] = {
            "region_id": len(regions),
            "order": len(regions),
            "type": "text",
            "bbox": bbox,
            "content": text,
        }
        if score_val is not None:
            region["confidence"] = round(score_val, 4)
        regions.append(region)

    return regions


def predict_marathi_batch(pipeline: Any, image_paths: list[str]) -> list[list[dict[str, Any]]]:
    """Run `PaddleOCR(lang='mr')` on `image_paths` and return per-page region lists."""
    results: list[list[dict[str, Any]]] = []
    for img_path in image_paths:
        preds = list(pipeline.predict(str(img_path)))
        page_regions: list[dict[str, Any]] = []
        for pred in preds:
            page_regions.extend(extract_marathi_regions(pred))
        results.append(page_regions)
    return results
