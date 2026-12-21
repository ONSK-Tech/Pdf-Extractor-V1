"""Helpers for applying handwriting OCR candidates without changing table geometry."""
from __future__ import annotations

import html
import re
from copy import deepcopy
from typing import Any

_ROMAN_ROW_MARKERS = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
    "ix": 9,
    "x": 10,
}
_CIRCLED_ROW_MARKERS = {chr(0x2460 + index): index + 1 for index in range(10)}
_ROW_MARKER_RE = re.compile(
    r"^\s*(?:\((viii|vii|vi|v|iv|iii|ii|i|ix|x)\)|([①②③④⑤⑥⑦⑧⑨⑩]))\s*(.*)$",
    re.IGNORECASE,
)
_MERGED_CELL_RE = re.compile(r"\b(?:rowspan|colspan)\s*=", re.IGNORECASE)


def _rectangular_rows(rows: object) -> list[list[str]] | None:
    if not isinstance(rows, (list, tuple)) or not rows:
        return None

    normalized: list[list[str]] = []
    width = None
    for row in rows:
        if not isinstance(row, (list, tuple)):
            return None
        cells = [str(cell or "").strip() for cell in row]
        if width is None:
            width = len(cells)
        if not cells or len(cells) != width:
            return None
        normalized.append(cells)
    return normalized


def _row_marker(value: str) -> tuple[int, str] | None:
    match = _ROW_MARKER_RE.match(value)
    if not match:
        return None
    roman, circled, text = match.groups()
    marker = _ROMAN_ROW_MARKERS.get(roman.lower()) if roman else _CIRCLED_ROW_MARKERS.get(circled)
    return (marker, text.strip()) if marker is not None else None


def align_table_candidate(
    original_rows: object,
    candidate_rows: object,
) -> list[list[str]] | None:
    """Align a candidate table to the existing grid, preserving any row-label column."""
    original = _rectangular_rows(original_rows)
    candidate = _rectangular_rows(candidate_rows)
    if original is None or candidate is None or len(original) != len(candidate):
        return None

    original_width = len(original[0])
    candidate_width = len(candidate[0])
    if original_width == candidate_width:
        aligned = deepcopy(candidate)
        for row_index, (original_row, candidate_row) in enumerate(
            zip(original[1:], candidate[1:]),
            start=1,
        ):
            original_marker = _row_marker(original_row[0])
            candidate_marker = _row_marker(candidate_row[0])
            if original_marker:
                if candidate_marker and original_marker[0] != candidate_marker[0]:
                    return None
                if candidate_row[0] and candidate_marker is None:
                    return None
                aligned[row_index][0] = original_row[0]
            elif candidate_marker:
                return None
        return aligned

    if original_width != candidate_width + 1 or original[0][0]:
        return None

    aligned = [[original[0][0], *candidate[0]]]
    for row_number, (original_row, candidate_row) in enumerate(
        zip(original[1:], candidate[1:]),
        start=1,
    ):
        marker = _row_marker(candidate_row[0])
        original_marker = _row_marker(original_row[0])
        if (
            marker is None
            or marker[0] != row_number
            or original_marker is None
            or original_marker[0] != row_number
        ):
            return None
        aligned.append([original_row[0], marker[1], *candidate_row[1:]])
    return aligned


def _table_rows_to_html(rows: list[list[str]]) -> str:
    html_rows = []
    for row_index, row in enumerate(rows):
        tag = "th" if row_index == 0 else "td"
        cells = "".join(f"<{tag}>{html.escape(cell, quote=False)}</{tag}>" for cell in row)
        html_rows.append(f"<tr>{cells}</tr>")
    return f"<table>{''.join(html_rows)}</table>"


def apply_table_ocr_candidate(
    region: dict[str, Any],
    candidate_rows: object,
    *,
    engine: str = "IndicOCR Q8_0",
    scale: float = 2.0,
) -> str:
    """Apply a compatible candidate while retaining the original OCR for review."""
    original_rows = _rectangular_rows(region.get("table_data"))
    candidate = _rectangular_rows(candidate_rows)
    original_html = str(region.get("table_html") or "")

    if original_rows is None or candidate is None:
        region["ocr_assist_status"] = "invalid_table_data"
        return "invalid_table_data"
    if _MERGED_CELL_RE.search(original_html):
        region["ocr_assist_status"] = "merged_cells_not_assisted"
        return "merged_cells_not_assisted"

    aligned = align_table_candidate(original_rows, candidate)
    if aligned is None:
        region["ocr_assist_status"] = "structure_mismatch"
        region["ocr_assist_candidate_table_data"] = candidate
        return "structure_mismatch"

    region["ocr_original_table_data"] = deepcopy(original_rows)
    region["ocr_original_table_html"] = original_html
    region["ocr_review_cells"] = [
        {
            "row": row_index,
            "column": column_index,
            "original": original_cell,
            "candidate": candidate_cell,
        }
        for row_index, (original_row, candidate_row) in enumerate(zip(original_rows, aligned))
        for column_index, (original_cell, candidate_cell) in enumerate(zip(original_row, candidate_row))
        if original_cell != candidate_cell
    ]
    region["table_data"] = aligned
    region["table_html"] = _table_rows_to_html(aligned)
    region["content"] = region["table_html"]
    region.pop("ocr_assist_candidate_table_data", None)
    region["ocr_assist_engine"] = engine
    region["ocr_assist_scale"] = scale
    region["ocr_assist_status"] = "applied"
    return "applied"
