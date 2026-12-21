"""Registry and aliases for supported OCR engines."""
from __future__ import annotations

from vlm_server import indic_llama_assets_available

OCR_ENGINE_VL = "vl"
OCR_ENGINE_INDIC = "indic"

_ENGINE_ALIASES = {
    "": OCR_ENGINE_VL,
    "vl": OCR_ENGINE_VL,
    "default": OCR_ENGINE_VL,
    "paddleocr-vl": OCR_ENGINE_VL,
    "paddleocr_vl": OCR_ENGINE_VL,
    "paddleocr-vl-1.5": OCR_ENGINE_VL,
    "vlm": OCR_ENGINE_VL,
    "indic": OCR_ENGINE_INDIC,
    "indic-ocr": OCR_ENGINE_INDIC,
    "indic_ocr": OCR_ENGINE_INDIC,
    "indicocr": OCR_ENGINE_INDIC,
    "ai4bharat": OCR_ENGINE_INDIC,
    "marathi-hq": OCR_ENGINE_INDIC,
}

_ENGINE_DISPLAY_NAMES = {
    OCR_ENGINE_VL: "PaddleOCR-VL 1.5",
    OCR_ENGINE_INDIC: "IndicOCR Q8_0 (AI4Bharat / Bodhan AI)",
}


def normalize_ocr_engine(value: str | None) -> str:
    """Normalize an OCR engine selector to `'vl'` or `'indic'`."""
    raw = str(value or "").strip().lower()
    if raw in _ENGINE_ALIASES:
        return _ENGINE_ALIASES[raw]
    raise ValueError(f"Unsupported ocr_engine '{value}'. Expected 'vl' or 'indic'.")


def get_ocr_engine_display_name(ocr_engine: str | None = None) -> str:
    """Return a human-readable name for a supported OCR engine."""
    normalized = normalize_ocr_engine(ocr_engine)
    return _ENGINE_DISPLAY_NAMES[normalized]


def get_supported_ocr_engines() -> list[dict[str, object]]:
    """Describe the OCR engines exposed by the API and workspace."""
    return [
        {
            "id": OCR_ENGINE_VL,
            "name": _ENGINE_DISPLAY_NAMES[OCR_ENGINE_VL],
            "description": "Default: best for complex layouts, tables, and mixed-script documents.",
            "default": True,
            "available": True,
        },
        {
            "id": OCR_ENGINE_INDIC,
            "name": _ENGINE_DISPLAY_NAMES[OCR_ENGINE_INDIC],
            "description": "Offline AI4Bharat VLM for Marathi, Hindi, and English documents.",
            "default": False,
            "available": indic_llama_assets_available(),
        },
    ]
