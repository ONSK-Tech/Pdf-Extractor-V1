"""Deterministic OpenCV physical grid-table detection and cell-by-cell OCR.

Designed as a zero-risk fallback ONLY when layout detection (PP-DocLayoutV3 / IndicOCR)
misses a bordered multi-column table (e.g. archival ruled forms such as PROCEEDINGS SHEET).

Guarantees:
- Never triggers on clean prose, handwritten English/Marathi pages, or ruled notebooks
  that lack physical multi-column vertical grid dividers and line intersections.
- Skips blank cells in 0ms without calling OCR.
- Upscales small non-blank cells (2x-3x) with white safety padding and trims border lines.
- Detects physical colspan/rowspan merges directly from missing internal grid segments.
- Sets `has_physical_grid=True` and proportional `col_widths` so layout_sort never demotes
  bordered 2-column tables and DOCX/PDF/HTML exporters match original column proportions.
- Never runs LLM rewriting or date filtering on extracted table cells.
"""
from __future__ import annotations

import html
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np


@dataclass
class GridCellSpec:
    """One logical (possibly merged) cell in a detected physical table grid."""

    row_start: int
    col_start: int
    row_end: int  # inclusive
    col_end: int  # inclusive
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def rowspan(self) -> int:
        return self.row_end - self.row_start + 1

    @property
    def colspan(self) -> int:
        return self.col_end - self.col_start + 1


@dataclass
class PhysicalTableGrid:
    """Detected physical table geometry in image pixel coordinates."""

    col_xs: list[int]
    row_ys: list[int]
    cells: list[GridCellSpec]
    bbox: tuple[int, int, int, int]
    col_widths: list[float]
    image_size: tuple[int, int]
    intersections: int = 0
    vertical_segments: dict[tuple[int, int], bool] = field(default_factory=dict)
    horizontal_segments: dict[tuple[int, int], bool] = field(default_factory=dict)

    @property
    def num_rows(self) -> int:
        return max(0, len(self.row_ys) - 1)

    @property
    def num_cols(self) -> int:
        return max(0, len(self.col_xs) - 1)


DEFAULT_MAX_CELL_BY_CELL = 16
DEFAULT_MAX_CELL_PIXELS = 900_000
DEFAULT_WHOLE_TABLE_MAX_DIM = 1440
DEFAULT_WHOLE_TABLE_MAX_PIXELS = 1_450_000


def get_max_cell_by_cell_count() -> int:
    """Max non-blank cells allowed for per-cell OCR before switching to 1-shot whole-table OCR."""
    raw = os.environ.get("PADDLEOCR_GRID_MAX_CELLS", "").strip()
    if not raw:
        return DEFAULT_MAX_CELL_BY_CELL
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_MAX_CELL_BY_CELL


class GridOCRCancelledError(RuntimeError):
    """Raised when `cancel_check()` signals stop during cell-by-cell grid OCR."""


_LATEX_UNDERLINE_RE = re.compile(
    r"\$?\s*\\underline\{\s*\\hspace\{[^}]*\}\s*\}\s*\$?",
    re.IGNORECASE,
)
_LATEX_FRAC_RE = re.compile(r"\\frac\b", re.IGNORECASE)
_LATEX_ARRAY_RE = re.compile(r"\\begin\{array\}|\\end\{array\}|\\hline\b", re.IGNORECASE)
_BLANK_LOOP_RE = re.compile(r"(?:\[\s*blank\s*\]\s*){2,}", re.IGNORECASE)
_BLURRY_BOILERPLATE_RE = re.compile(
    r"^\s*the image (?:is too blurry to recognize|contains (?:a |an )?(?:printed |handwritten )?table).*$",
    re.IGNORECASE | re.DOTALL,
)
_META_PLACEHOLDER_RE = re.compile(
    r"\[\s*(?:no\s+text\s+(?:or\s+math\s+)?detected|shorthand\s+text|unreadable|illegible|empty\s+cell)\s*\]",
    re.IGNORECASE,
)
_DISPLAY_LATEX_CELL_RE = re.compile(r"^\s*\$\$(.+)\$\$\s*$", re.DOTALL)
_LATEX_CMD_NOISE_RE = re.compile(r"\\(?:text|frac|mathrm|mathbf|mathit|underline|hspace|sqrt|sum|int)\b|[_^]\{?")
_NESTED_TABLE_TAG_RE = re.compile(r"<\s*/?\s*(?:table|tbody|thead|tfoot|tr|td|th)\b[^>]*>", re.IGNORECASE)
_NESTED_TR_RE = re.compile(r"<\s*tr\b[^>]*>(.*?)</\s*tr\s*>", re.IGNORECASE | re.DOTALL)
_NESTED_CELL_RE = re.compile(r"<\s*(?:td|th)\b[^>]*>(.*?)</\s*(?:td|th)\s*>", re.IGNORECASE | re.DOTALL)
_UNEXPECTED_SCRIPT_TOKEN_RE = re.compile(r"[\u0600-\u06FF\u0590-\u05FF\u4E00-\u9FFF]+")
_EXPECTED_SCRIPT_CHAR_RE = re.compile(r"[A-Za-z\u0900-\u097F]")


def _unwrap_nested_table_html(text: str) -> str:
    """Convert raw nested `<table>/<tr>/<td>` HTML returned inside a single cell into plain text lines."""
    rows_out: list[str] = []
    tr_matches = _NESTED_TR_RE.findall(text)
    if tr_matches:
        for row_html in tr_matches:
            cells = _NESTED_CELL_RE.findall(row_html)
            if cells:
                parts = []
                for raw_cell in cells:
                    plain = re.sub(r"<[^>]+>", " ", raw_cell)
                    plain = " ".join(html.unescape(plain).split())
                    if plain:
                        parts.append(plain)
                if parts:
                    rows_out.append(" | ".join(parts))
            else:
                plain = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", row_html)).split())
                if plain:
                    rows_out.append(plain)
        return "\n".join(rows_out)
    # Fallback for unclosed/partial table tags: strip tags while preserving line breaks.
    stripped = _NESTED_TABLE_TAG_RE.sub("", text)
    return "\n".join(ln.strip() for ln in html.unescape(stripped).splitlines() if ln.strip())


def _collapse_exact_repetition_loops(lines: list[str]) -> tuple[list[str], bool]:
    """Collapse consecutive identical multi-line blocks (>=2x) or long single-line loops (>=3x)."""
    if len(lines) < 2:
        return lines, False

    out: list[str] = []
    collapsed = False
    i = 0
    n = len(lines)
    while i < n:
        matched = False
        # Prefer larger repeating blocks first (e.g. "10/7/2000", "3 PM" repeated 3x).
        for block_len in (3, 2):
            if i + block_len * 2 > n:
                continue
            block = lines[i : i + block_len]
            if not any(block) or sum(len(x) for x in block) < 8:
                continue
            repeats = 1
            while i + (repeats + 1) * block_len <= n and lines[i + repeats * block_len : i + (repeats + 1) * block_len] == block:
                repeats += 1
            if repeats >= 2:
                out.extend(block)
                i += repeats * block_len
                collapsed = True
                matched = True
                break
        if matched:
            continue

        line = lines[i]
        is_loopable = bool(line) and (len(line) >= 6 or bool(re.search(r"[A-Za-z/]", line)))
        if is_loopable:
            repeats = 1
            while i + repeats < n and lines[i + repeats] == line:
                repeats += 1
            if repeats >= 3:
                out.append(line)
                i += repeats
                collapsed = True
                continue

        out.append(line)
        i += 1
    return out, collapsed


def sanitize_cell_ocr_text(text: str) -> tuple[str, list[str]]:
    r"""Strip stray LaTeX/HTML/placeholder/loop junk and flag glitches for review.

    - Converts `$\underline{\hspace{3cm}}$` into blank spacing.
    - Strips `[Blank] [Blank]...`, `[No text or math detected]`, `[Shorthand text]`, etc.
    - Clears pure display-LaTeX math hallucinations (`$$ \text{or } K_{11} = 1 $$`) and runaway
      `\frac` loops (`>= 4` `\frac` tokens with negligible prose).
    - Unwraps raw nested `<table><tr><td>...` HTML returned inside a single cell so tags never
      print literally in HTML/Word/PDF exports.
    - Collapses consecutive exact repetition loops (`>= 2x` for 2-3 line blocks, `>= 3x` for lines).
    - Flags (without deleting real prose) isolated Arabic/Hebrew/CJK tokens inside cells that
      are predominantly Latin/Devanagari (`>= 85%` letters).
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    flags: list[str] = []
    if not raw.strip():
        return "", flags

    cleaned = _LATEX_UNDERLINE_RE.sub("", raw)
    if cleaned != raw:
        flags.append("stripped_latex_underline")

    if _BLANK_LOOP_RE.search(cleaned):
        cleaned = _BLANK_LOOP_RE.sub("", cleaned)
        flags.append("stripped_blank_loop")

    if _BLURRY_BOILERPLATE_RE.match(cleaned.strip()):
        if len(_LATEX_FRAC_RE.findall(cleaned)) >= 4:
            flags.append("latex_fraction_loop")
        else:
            flags.append("empty_ocr_with_ink")
        return "", flags

    m_disp = _DISPLAY_LATEX_CELL_RE.match(cleaned)
    if m_disp:
        inner = m_disp.group(1).strip()
        if len(_LATEX_FRAC_RE.findall(inner)) >= 4:
            non_math = _LATEX_FRAC_RE.sub("", inner)
            non_math = re.sub(r"[x_\d\s\\{}=+$]+", "", non_math)
            if len(non_math) < 20:
                flags.append("latex_fraction_loop")
                return "", flags
        if len(inner) <= 120 and _LATEX_CMD_NOISE_RE.search(inner):
            flags.append("latex_math_hallucination")
            return "", flags

    if _NESTED_TABLE_TAG_RE.search(cleaned):
        cleaned = _unwrap_nested_table_html(cleaned)
        flags.append("stripped_nested_table_html")

    if _META_PLACEHOLDER_RE.search(cleaned):
        cleaned = _META_PLACEHOLDER_RE.sub("", cleaned)
        flags.append("stripped_meta_placeholder")

    frac_count = len(_LATEX_FRAC_RE.findall(cleaned))
    if frac_count >= 4:
        non_math = _LATEX_FRAC_RE.sub("", cleaned)
        non_math = re.sub(r"[x_\d\s\\{}=+$]+", "", non_math)
        if len(non_math) < 20:
            flags.append("latex_fraction_loop")
            return "", flags
        flags.append("unexpected_latex")
    elif frac_count >= 1 or _LATEX_ARRAY_RE.search(cleaned):
        flags.append("unexpected_latex")

    expected_chars = len(_EXPECTED_SCRIPT_CHAR_RE.findall(cleaned))
    unexpected_hits = _UNEXPECTED_SCRIPT_TOKEN_RE.findall(cleaned)
    if unexpected_hits and expected_chars >= 12:
        unexpected_chars = sum(len(tok) for tok in unexpected_hits)
        if (expected_chars / float(expected_chars + unexpected_chars)) >= 0.85:
            flags.append("unexpected_script_token")

    cleaned_lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in cleaned.split("\n")]
    while cleaned_lines and not cleaned_lines[0]:
        cleaned_lines.pop(0)
    while cleaned_lines and not cleaned_lines[-1]:
        cleaned_lines.pop()

    cleaned_lines, did_collapse = _collapse_exact_repetition_loops(cleaned_lines)
    if did_collapse:
        flags.append("collapsed_repetition_loop")
    return "\n".join(cleaned_lines), flags


def is_grid_table_fallback_enabled() -> bool:
    raw = os.environ.get("PADDLEOCR_GRID_TABLE_FALLBACK", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _cluster_indices(indices: np.ndarray, max_gap: int) -> list[int]:
    if indices.size == 0:
        return []
    groups: list[list[int]] = []
    for raw_idx in indices:
        idx = int(raw_idx)
        if not groups or idx > groups[-1][-1] + max_gap:
            groups.append([idx])
        else:
            groups[-1].append(idx)
    return [int(round(float(np.mean(g)))) for g in groups]


def _content_outer_bounds(gray: np.ndarray, white_thresh: int = 248) -> tuple[int, int, int, int]:
    """Find non-white content bounds (x0, y0, x1, y1) inside a possibly white-padded image."""
    h, w = gray.shape[:2]
    ys, xs = np.where(gray < white_thresh)
    if xs.size == 0:
        return 0, 0, w, h
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _segment_coverage(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int, axis: str) -> float:
    """Measure fraction of a vertical (`axis='v'`) or horizontal (`axis='h'`) line segment present."""
    h, w = mask.shape[:2]
    cx0, cx1 = max(0, min(w, x0)), max(0, min(w, x1))
    cy0, cy1 = max(0, min(h, y0)), max(0, min(h, y1))
    if cx1 <= cx0 or cy1 <= cy0:
        return 0.0
    patch = mask[cy0:cy1, cx0:cx1] > 0
    if axis == "v":
        return float(patch.any(axis=1).mean())
    return float(patch.any(axis=0).mean())


def _build_merged_cells(
    col_xs: list[int],
    row_ys: list[int],
    inv: np.ndarray,
) -> tuple[list[GridCellSpec], dict[tuple[int, int], bool], dict[tuple[int, int], bool]]:
    """Infer rectangular colspan/rowspan merges from missing internal grid divider segments.

    Uses per-segment adaptive morphological kernels sized to each cell's height/width so
    short header rows (e.g. 24px tall) keep their printed dividers while genuinely missing
    internal lines still produce exact colspan/rowspan merges.
    """
    n_rows = len(row_ys) - 1
    n_cols = len(col_xs) - 1
    h, w = inv.shape[:2]
    v_tol = max(4, min(10, w // 90))
    h_tol = max(4, min(10, h // 120))

    # Measure internal vertical dividers between col c and c+1 on row r.
    v_present: dict[tuple[int, int], bool] = {}
    for c in range(n_cols - 1):
        vx = col_xs[c + 1]
        for r in range(n_rows):
            cell_h = max(1, row_ys[r + 1] - row_ys[r])
            seg_k = max(8, min(cell_h // 2, max(20, h // 32)))
            roi = inv[max(0, row_ys[r]) : min(h, row_ys[r + 1]), max(0, vx - v_tol) : min(w, vx + v_tol + 1)]
            if roi.size == 0 or roi.shape[0] < seg_k:
                cov = _segment_coverage(inv, vx - v_tol, row_ys[r], vx + v_tol + 1, row_ys[r + 1], "v")
            else:
                v_seg = cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, seg_k)))
                cov = float((v_seg > 0).any(axis=1).mean())
            v_present[(r, c)] = cov >= 0.28

    # Measure internal horizontal dividers between row r and r+1 inside col c.
    h_present: dict[tuple[int, int], bool] = {}
    for r in range(n_rows - 1):
        hy = row_ys[r + 1]
        for c in range(n_cols):
            cell_w = max(1, col_xs[c + 1] - col_xs[c])
            seg_k = max(10, min(cell_w // 2, max(24, w // 20)))
            roi = inv[max(0, hy - h_tol) : min(h, hy + h_tol + 1), max(0, col_xs[c]) : min(w, col_xs[c + 1])]
            if roi.size == 0 or roi.shape[1] < seg_k:
                cov = _segment_coverage(inv, col_xs[c], hy - h_tol, col_xs[c + 1], hy + h_tol + 1, "h")
            else:
                h_seg = cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (seg_k, 1)))
                cov = float((h_seg > 0).any(axis=0).mean())
            h_present[(r, c)] = cov >= 0.28

    # Never infer a merge if the ENTIRE line is absent everywhere (that means it wasn't a border line).
    # For colspan, only merge row r across (c, c+1) when divider c exists on at least one OTHER row.
    # For rowspan, only merge body rows (r >= 1) when divider r exists in at least one OTHER column;
    # this prevents a torn/faint corner on a header rule from fusing header row 0 into body row 1.
    def _can_merge_right(r: int, c: int) -> bool:
        if c >= n_cols - 1:
            return False
        if v_present[(r, c)]:
            return False
        return any(v_present[(rr, c)] for rr in range(n_rows) if rr != r)

    def _can_merge_down(r: int, c: int) -> bool:
        if r == 0 or r >= n_rows - 1:
            return False
        if h_present[(r, c)]:
            return False
        return any(h_present[(r, cc)] for cc in range(n_cols) if cc != c)

    visited = [[False] * n_cols for _ in range(n_rows)]
    cells: list[GridCellSpec] = []

    for r in range(n_rows):
        for c in range(n_cols):
            if visited[r][c]:
                continue
            # Expand right first (horizontal colspan)
            c_end = c
            while c_end < n_cols - 1 and not visited[r][c_end + 1] and _can_merge_right(r, c_end):
                c_end += 1

            # Expand down only when ALL columns in [c..c_end] agree the horizontal divider is missing
            # and internal vertical dividers inside the expanded rectangle match.
            r_end = r
            while r_end < n_rows - 1:
                if any(visited[r_end + 1][cc] for cc in range(c, c_end + 1)):
                    break
                if not all(_can_merge_down(r_end, cc) for cc in range(c, c_end + 1)):
                    break
                if c_end > c and not all(_can_merge_right(r_end + 1, cc) for cc in range(c, c_end)):
                    break
                r_end += 1

            for rr in range(r, r_end + 1):
                for cc in range(c, c_end + 1):
                    visited[rr][cc] = True

            cells.append(
                GridCellSpec(
                    row_start=r,
                    col_start=c,
                    row_end=r_end,
                    col_end=c_end,
                    x0=col_xs[c],
                    y0=row_ys[r],
                    x1=col_xs[c_end + 1],
                    y1=row_ys[r_end + 1],
                )
            )

    return cells, v_present, h_present


def _is_ruled_notebook_margin_grid(
    inv: np.ndarray,
    h_mask: np.ndarray,
    v_mask: np.ndarray,
    col_xs: list[int],
    row_ys: list[int],
    col_widths: list[float],
    h_seg: dict[tuple[int, int], bool],
) -> bool:
    """Reject 2-column grids formed by a ruled notebook's mostly-empty narrow margin + essay lines.

    Keeps real 2-column tables untouched:
    - 3+ column tables (e.g. archival PROCEEDINGS SHEET forms) are never filtered.
    - Balanced 2-column tables (narrow column > 16% or wide column < 84%) are kept.
    - Short 2-column tables (< 6 rows) are kept.
    - Narrow `Sr. No. | Particulars` registers where > 25% of rows carry interior ink are kept.
    - 2-column `rowspan` sidebar tables without horizontal rules crossing the narrow column are kept.
    """
    n_rows = len(row_ys) - 1
    if len(col_xs) != 3 or n_rows < 6:
        return False
    narrow_idx = 0 if col_widths[0] <= col_widths[1] else 1
    narrow_w = col_widths[narrow_idx]
    wide_w = col_widths[1 - narrow_idx]
    if narrow_w > 0.16 or wide_w < 0.84:
        return False

    # Ruled notebooks run horizontal lines straight across the empty margin on most rows.
    h_cross_ratio = sum(
        1 for r in range(n_rows - 1) if h_seg.get((r, narrow_idx), False)
    ) / float(max(1, n_rows - 1))
    if h_cross_ratio < 0.50:
        print(
            f"  [Grid] Kept 2-col table ({n_rows} rows, col_widths={col_widths}): "
            f"h_cross={h_cross_ratio:.2f} < 0.50 (rowspan sidebar)"
        )
        return False

    # Strip dilated horizontal/vertical rules so border bleed never masquerades as cell entries.
    line_mask = cv2.dilate(h_mask | v_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    no_lines = inv & (~line_mask)

    nx0, nx1 = col_xs[narrow_idx], col_xs[narrow_idx + 1]
    # Trim 18% from each side of the narrow column so slanted scanner frames & rule tails are excluded
    # while keeping real centered Sr.No./Date glyphs intact.
    npad_x = max(4, min(18, int(round((nx1 - nx0) * 0.18))))
    wx0, wx1 = col_xs[1 - narrow_idx], col_xs[2 - narrow_idx]
    wpad_x = max(4, min(12, (wx1 - wx0) // 20))

    row_heights = [max(1, row_ys[r + 1] - row_ys[r]) for r in range(n_rows)]
    median_rh = float(np.median(row_heights)) if row_heights else 1.0

    filled_narrow = 0
    filled_wide = 0
    eval_rows = 0
    for r in range(n_rows):
        # Skip an oversized top title/pencil banner row when counting margin-vs-body entries.
        if r == 0 and row_heights[0] > (1.8 * median_rh):
            continue
        ry0, ry1 = row_ys[r] + 3, row_ys[r + 1] - 3
        if ry1 <= ry0:
            continue
        eval_rows += 1
        if (nx1 - npad_x) > (nx0 + npad_x):
            n_roi = no_lines[ry0:ry1, nx0 + npad_x : nx1 - npad_x]
            if n_roi.size:
                n_u8 = (n_roi > 0).astype(np.uint8) * 255
                n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(n_u8)
                roi_w = n_roi.shape[1]
                interior_px = 0
                for lid in range(1, n_lbl):
                    lx = int(stats[lid, cv2.CC_STAT_LEFT])
                    lw = int(stats[lid, cv2.CC_STAT_WIDTH])
                    area = int(stats[lid, cv2.CC_STAT_AREA])
                    # Ignore slanted dark borders/tails hugging the left/right edges and tiny grain specks.
                    if area < 12 or lx <= 0 or (lx + lw) >= roi_w:
                        continue
                    interior_px += area
                if interior_px >= 20 and (interior_px / float(n_roi.size)) >= 0.015:
                    filled_narrow += 1
        if (wx1 - wpad_x) > (wx0 + wpad_x):
            w_roi = no_lines[ry0:ry1, wx0 + wpad_x : wx1 - wpad_x]
            if w_roi.size:
                w_px = int((w_roi > 0).sum())
                if w_px >= 20 and (w_px / float(w_roi.size)) >= 0.01:
                    filled_wide += 1

    narrow_ratio = filled_narrow / float(max(1, eval_rows))
    wide_ratio = filled_wide / float(max(1, eval_rows))
    is_notebook = narrow_ratio <= 0.25 and wide_ratio >= 0.50
    action = "Rejected ruled-notebook margin grid" if is_notebook else "Kept 2-col table"
    print(
        f"  [Grid] {action} ({eval_rows} rows, col_widths={col_widths}, "
        f"h_cross={h_cross_ratio:.2f}, narrow={narrow_ratio:.2f}, wide={wide_ratio:.2f})"
    )
    return is_notebook


def detect_physical_table_grid(
    img_or_path: np.ndarray | str | Path,
) -> Optional[PhysicalTableGrid]:
    """Detect a real bordered multi-column table grid using OpenCV morphology.

    Returns `PhysicalTableGrid` only when strict multi-column vertical lines, horizontal
    lines, and line-intersection checks succeed. Returns `None` on prose, clean handwriting,
    ruled notebooks, or unreadable images.
    """
    if isinstance(img_or_path, (str, Path)):
        try:
            raw_bytes = np.fromfile(str(img_or_path), dtype=np.uint8)
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR) if raw_bytes.size else None
        except Exception:
            return None
    else:
        img = img_or_path

    if img is None or not hasattr(img, "shape") or min(img.shape[:2]) < 120:
        return None

    gray = _to_gray(img)
    h, w = gray.shape[:2]
    content_x0, content_y0, content_x1, content_y1 = _content_outer_bounds(gray)
    content_w = max(1, content_x1 - content_x0)
    content_h = max(1, content_y1 - content_y0)

    # Adaptive mean threshold catches solid printed rules even across faint archival scans or light tape.
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 10)

    v_len = max(25, h // 28)
    h_len = max(25, w // 18)
    v_mask = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
    h_mask = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))

    # Slightly bridge tiny scanner/tape gaps for intersection counting only (not used in cell masks).
    v_proj = (v_mask > 0).sum(axis=0) / float(content_h)
    h_proj = (h_mask > 0).sum(axis=1) / float(content_w)

    v_candidates = _cluster_indices(np.where(v_proj >= 0.22)[0], max_gap=max(10, w // 55))
    h_candidates = _cluster_indices(np.where(h_proj >= 0.30)[0], max_gap=max(6, h // 120))

    edge_x_pad = max(8, int(round(content_w * 0.03)))
    inner_v = [x for x in v_candidates if (content_x0 + edge_x_pad) < x < (content_x1 - edge_x_pad)]

    # Strict anti-false-positive guard:
    # - 3+ columns: >= 2 inner vertical dividers and >= 2 horizontal rules (handles PROCEEDINGS SHEET).
    # - 2 columns: require >= 1 inner vertical divider and >= 3 solid horizontal rules (blocks single-margin notebooks).
    if len(h_candidates) < 2:
        return None
    if len(inner_v) >= 2:
        pass
    elif len(inner_v) == 1 and len(h_candidates) >= 3:
        pass
    else:
        return None

    y_top, y_bottom = min(h_candidates), max(h_candidates)
    table_h = y_bottom - y_top
    if table_h < content_h * 0.08:
        return None

    # Keep only vertical dividers that genuinely traverse the table body span.
    active_v: list[int] = []
    v_tol = max(4, min(10, w // 90))
    for vx in v_candidates:
        cov = _segment_coverage(v_mask, vx - v_tol, y_top, vx + v_tol + 1, y_bottom, "v")
        if cov >= 0.25:
            active_v.append(vx)

    active_inner_v = [x for x in active_v if (content_x0 + edge_x_pad) < x < (content_x1 - edge_x_pad)]
    # Strict guard against ruled notebooks with a single left/right margin line:
    # - 3+ column forms need >= 2 real inner vertical dividers (e.g. PROCEEDINGS SHEET has 3 inner + 1 right).
    # - 2-column tables need ALL 3 real vertical borders (left, inner, right) detected, never invented from horizontal line ends.
    if len(active_inner_v) >= 2:
        pass
    elif len(active_inner_v) == 1 and len(active_v) >= 3:
        pass
    else:
        return None

    col_xs = sorted(active_v)
    # Add outer left/right borders when a borderless outer margin holds a real column (e.g. Date column left of x=87).
    if col_xs[0] - content_x0 >= max(36, int(round(content_w * 0.08))):
        left_band = inv[y_top:y_bottom, content_x0 : col_xs[0]]
        if left_band.size and float((left_band > 0).mean()) >= 0.008:
            col_xs.insert(0, content_x0)
    if content_x1 - col_xs[-1] >= max(36, int(round(content_w * 0.08))):
        right_band = inv[y_top:y_bottom, col_xs[-1] : content_x1]
        if right_band.size and float((right_band > 0).mean()) >= 0.008:
            col_xs.append(content_x1)

    if len(col_xs) < 3:
        return None

    # Verify table width and real horizontal-vertical line intersections inside the candidate box.
    x_left, x_right = col_xs[0], col_xs[-1]
    table_w = x_right - x_left
    if table_w < content_w * 0.30:
        return None

    # Keep only horizontal rules that span across a meaningful portion of the table width.
    h_tol = max(4, min(10, h // 120))
    row_ys: list[int] = []
    for hy in sorted(h_candidates):
        cov = _segment_coverage(h_mask, x_left, hy - h_tol, x_right, hy + h_tol + 1, "h")
        if cov >= 0.30:
            if not row_ys or hy - row_ys[-1] >= max(12, h // 75):
                row_ys.append(hy)
    if len(row_ys) < 2:
        return None

    y_top, y_bottom = row_ys[0], row_ys[-1]
    if (y_bottom - y_top) < content_h * 0.08:
        return None

    # Count distinct grid intersections to reject unrelated strokes.
    inter_k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    inter_mask = cv2.dilate(v_mask[y_top : min(h, y_bottom + 4), x_left : min(w, x_right + 4)], inter_k) & cv2.dilate(
        h_mask[y_top : min(h, y_bottom + 4), x_left : min(w, x_right + 4)], inter_k
    )
    num_labels, _ = cv2.connectedComponents(inter_mask)
    intersections = max(0, int(num_labels) - 1)
    if intersections < 4:
        return None

    # Drop degenerate edge slivers narrower than 3% of the table width.
    cleaned_col_xs = [col_xs[0]]
    for x in col_xs[1:]:
        if (x - cleaned_col_xs[-1]) >= max(16, int(round(table_w * 0.03))):
            cleaned_col_xs.append(x)
    if len(cleaned_col_xs) < 3:
        return None
    col_xs = cleaned_col_xs
    x_left, x_right = col_xs[0], col_xs[-1]
    table_w = max(1, x_right - x_left)
    col_widths = [round((col_xs[i + 1] - col_xs[i]) / float(table_w), 4) for i in range(len(col_xs) - 1)]

    cells, v_seg, h_seg = _build_merged_cells(col_xs, row_ys, inv)
    if _is_ruled_notebook_margin_grid(inv, h_mask, v_mask, col_xs, row_ys, col_widths, h_seg):
        return None
    return PhysicalTableGrid(
        col_xs=col_xs,
        row_ys=row_ys,
        cells=cells,
        bbox=(x_left, y_top, x_right, y_bottom),
        col_widths=col_widths,
        image_size=(w, h),
        intersections=intersections,
        vertical_segments=v_seg,
        horizontal_segments=h_seg,
    )


def _crop_cell_inner(gray_or_bgr: np.ndarray, cell: GridCellSpec) -> tuple[np.ndarray, int]:
    """Crop cell interior while trimming outer physical grid border lines without clipping text."""
    h, w = gray_or_bgr.shape[:2]
    cw = max(1, cell.x1 - cell.x0)
    ch = max(1, cell.y1 - cell.y0)
    # Trim just enough to shed 1-3px solid border strokes while keeping short entries near edges intact.
    pad_x = max(2, min(6, int(round(cw * 0.04))))
    pad_y = max(2, min(5, int(round(ch * 0.05))))
    if cw <= pad_x * 2 + 4:
        pad_x = 1
    if ch <= pad_y * 2 + 4:
        pad_y = 1
    x0 = max(0, cell.x0 + pad_x)
    y0 = max(0, cell.y0 + pad_y)
    x1 = min(w, cell.x1 - pad_x)
    y1 = min(h, cell.y1 - pad_y)
    if x1 <= x0 or y1 <= y0:
        return gray_or_bgr[max(0, cell.y0) : min(h, cell.y1), max(0, cell.x0) : min(w, cell.x1)], 0
    return gray_or_bgr[y0:y1, x0:x1], min(pad_x, pad_y)


def cell_ink_stats(cell_img: np.ndarray) -> tuple[int, float]:
    """Return `(dark_ink_pixels, dark_ink_ratio)` for blank-cell detection."""
    if cell_img is None or cell_img.size == 0:
        return 0, 0.0
    gray = _to_gray(cell_img)
    ink = gray < 185
    count = int(ink.sum())
    return count, float(count) / float(max(1, gray.size))


def is_cell_blank(cell_img: np.ndarray, *, min_pixels: int = 18, min_ratio: float = 0.002) -> bool:
    """Return True if a trimmed cell crop contains no meaningful ink strokes."""
    ink_px, ink_ratio = cell_ink_stats(cell_img)
    return ink_px < min_pixels or ink_ratio < min_ratio


def _prepare_cell_crop_for_ocr(
    cell_img: np.ndarray,
    border_pad: int = 20,
    max_cell_pixels: int = DEFAULT_MAX_CELL_PIXELS,
    max_cell_dim: int = 1280,
) -> np.ndarray:
    """Upscale small cell crops 2x-3x while capping large cells to keep token counts bounded."""
    h, w = cell_img.shape[:2]
    longest = max(1, max(w, h))
    area = max(1, w * h)
    scale = 1.0
    if longest < 600 and area < max_cell_pixels:
        scale = min(3.0, 900.0 / float(longest))
        scale = min(scale, 2.5 if area > 120_000 else 3.0)
        scale = min(scale, max_cell_dim / float(longest), math.sqrt(max_cell_pixels / float(area)))
    elif longest > max_cell_dim or area > max_cell_pixels:
        scale = min(max_cell_dim / float(longest), math.sqrt(max_cell_pixels / float(area)))
    if abs(scale - 1.0) > 0.05:
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        out = cv2.resize(
            cell_img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=interp,
        )
    else:
        out = cell_img
    border_val = (255, 255, 255) if out.ndim == 3 else 255
    return cv2.copyMakeBorder(
        out,
        border_pad,
        border_pad,
        border_pad,
        border_pad,
        cv2.BORDER_CONSTANT,
        value=border_val,
    )


def _prepare_whole_table_crop(
    page_img: np.ndarray,
    grid: PhysicalTableGrid,
    border_pad: int = 16,
    max_dim: int = DEFAULT_WHOLE_TABLE_MAX_DIM,
    max_pixels: int = DEFAULT_WHOLE_TABLE_MAX_PIXELS,
) -> np.ndarray:
    """Crop the entire detected table bbox with white margin matching IndicOCR's native budget."""
    h, w = page_img.shape[:2]
    x0, y0, x1, y1 = grid.bbox
    crop = page_img[max(0, y0 - 4) : min(h, y1 + 4), max(0, x0 - 4) : min(w, x1 + 4)]
    ch, cw = crop.shape[:2]
    longest = max(1, max(cw, ch))
    area = max(1, cw * ch)
    scale = min(
        1.8,
        max_dim / float(longest),
        math.sqrt(max_pixels / float(area)),
    )
    if scale > 1.05:
        crop = cv2.resize(
            crop,
            (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
    elif scale < 0.95:
        crop = cv2.resize(
            crop,
            (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    border_val = (255, 255, 255) if crop.ndim == 3 else 255
    return cv2.copyMakeBorder(
        crop,
        border_pad,
        border_pad,
        border_pad,
        border_pad,
        cv2.BORDER_CONSTANT,
        value=border_val,
    )


def _grid_cells_to_html_and_rows(
    grid: PhysicalTableGrid,
    cell_texts: dict[tuple[int, int], str],
) -> tuple[str, list[list[str]]]:
    """Serialize cell OCR outputs into exact HTML `<table>` (with spans & `<br/>`) and 2D rows."""
    n_rows = grid.num_rows
    n_cols = grid.num_cols
    rows_2d: list[list[str]] = [[""] * n_cols for _ in range(n_rows)]
    origin_map: dict[tuple[int, int], GridCellSpec] = {}
    for spec in grid.cells:
        origin_map[(spec.row_start, spec.col_start)] = spec
        text = str(cell_texts.get((spec.row_start, spec.col_start), "") or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        rows_2d[spec.row_start][spec.col_start] = text

    colgroup = (
        "<colgroup>"
        + "".join(f'<col style="width:{w_frac * 100:.2f}%">' for w_frac in grid.col_widths)
        + "</colgroup>"
    )
    html_parts = [f'<table class="ocr-table">{colgroup}']
    for r in range(n_rows):
        tag = "th" if r == 0 else "td"
        tr_parts = ["<tr>"]
        for c in range(n_cols):
            spec = origin_map.get((r, c))
            if spec is None:
                continue
            attrs = ""
            if spec.rowspan > 1:
                attrs += f' rowspan="{spec.rowspan}"'
            if spec.colspan > 1:
                attrs += f' colspan="{spec.colspan}"'
            text = rows_2d[r][c]
            safe_html = html.escape(text, quote=False).replace("\n", "<br/>")
            tr_parts.append(f"<{tag}{attrs}>{safe_html}</{tag}>")
        tr_parts.append("</tr>")
        html_parts.append("".join(tr_parts))
    html_parts.append("</table>")
    return "".join(html_parts), rows_2d


def ocr_physical_grid_table(
    image_path: str | Path,
    grid: PhysicalTableGrid,
    *,
    ocr_cell_fn: Callable[[Path, GridCellSpec], str],
    temp_dir: Path,
    page_number: int = 1,
    region_id: int = 0,
    engine_label: str = "grid_ocr",
    keep_temp: bool = False,
    review_dir: Optional[Path] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    max_cell_by_cell: Optional[int] = None,
    ocr_whole_table_fn: Optional[Callable[[Path, PhysicalTableGrid], Optional[dict]]] = None,
    cell_progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Optional[dict]:
    """Run cell-by-cell OCR (or 1-shot whole-table OCR on dense grids) over `PhysicalTableGrid`.

    When a detected grid has more than `max_cell_by_cell` non-blank cells (default 16,
    configurable via `PADDLEOCR_GRID_MAX_CELLS`), runs a single whole-table call via
    `ocr_whole_table_fn` instead of dozens of slow per-cell LLM calls while keeping
    `has_physical_grid=True` and proportional `col_widths`.
    """
    if cancel_check is not None and cancel_check():
        raise GridOCRCancelledError("Grid OCR cancelled by user.")

    raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    page_img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if page_img is None:
        raise RuntimeError(f"Could not read page image for grid OCR: {image_path}")

    cell_limit = get_max_cell_by_cell_count() if max_cell_by_cell is None else max(1, int(max_cell_by_cell))

    # Pre-scan cell ink in 0ms so blank skips and total non-blank cell count are known upfront.
    cell_plans: list[tuple[int, GridCellSpec, np.ndarray, int, float, bool]] = []
    non_blank_count = 0
    for idx, spec in enumerate(grid.cells):
        crop_inner, _ = _crop_cell_inner(page_img, spec)
        ink_px, ink_ratio = cell_ink_stats(crop_inner)
        blank = is_cell_blank(crop_inner)
        if not blank:
            non_blank_count += 1
        cell_plans.append((idx, spec, crop_inner, ink_px, ink_ratio, blank))

    if non_blank_count > cell_limit:
        if ocr_whole_table_fn is None:
            return None
        if cancel_check is not None and cancel_check():
            raise GridOCRCancelledError("Grid OCR cancelled by user.")
        if cell_progress_callback is not None:
            try:
                cell_progress_callback(0, 1)
            except Exception:
                pass
        whole_crop = _prepare_whole_table_crop(page_img, grid)
        whole_path = Path(temp_dir) / f"grid_whole_p{page_number}_r{region_id}.png"
        ok_w, buf_w = cv2.imencode(".png", whole_crop)
        if not ok_w:
            return None
        whole_path.write_bytes(buf_w.tobytes())
        try:
            candidate = ocr_whole_table_fn(whole_path, grid)
        except Exception:
            if cancel_check is not None and cancel_check():
                raise GridOCRCancelledError("Grid OCR cancelled by user.")
            return None
        finally:
            if not keep_temp:
                whole_path.unlink(missing_ok=True)
        if cancel_check is not None and cancel_check():
            raise GridOCRCancelledError("Grid OCR cancelled by user.")
        if cell_progress_callback is not None:
            try:
                cell_progress_callback(1, 1)
            except Exception:
                pass
        if not isinstance(candidate, dict) or not (candidate.get("table_html") or candidate.get("table_data")):
            return None
        return {
            "region_id": region_id,
            "order": region_id,
            "type": "table",
            "bbox": [int(v) for v in grid.bbox],
            "content": candidate.get("content") or candidate.get("table_html") or "",
            "table_html": candidate.get("table_html") or "",
            "table_data": candidate.get("table_data") or [],
            "has_physical_grid": True,
            "col_widths": list(grid.col_widths),
            "grid_table_ocr": {
                "engine": engine_label,
                "mode": "whole_table_cap",
                "rows": grid.num_rows,
                "cols": grid.num_cols,
                "intersections": grid.intersections,
                "non_blank_cells": non_blank_count,
                "max_cells": cell_limit,
                "cells_ocrd": 1,
                "blank_cells_skipped": len(cell_plans) - non_blank_count,
                "review_cells": 0,
            },
        }

    cell_texts: dict[tuple[int, int], str] = {}
    review_cells: list[dict] = []
    blank_skipped = 0
    cells_ocrd = 0

    for idx, spec, crop_inner, ink_px, ink_ratio, blank in cell_plans:
        if cancel_check is not None and cancel_check():
            raise GridOCRCancelledError("Grid OCR cancelled by user.")
        if blank:
            cell_texts[(spec.row_start, spec.col_start)] = ""
            blank_skipped += 1
            continue

        prepared = _prepare_cell_crop_for_ocr(crop_inner)
        crop_path = Path(temp_dir) / f"grid_p{page_number}_r{region_id}_c{idx}_{spec.row_start}_{spec.col_start}.png"
        ok, buf = cv2.imencode(".png", prepared)
        if not ok:
            cell_texts[(spec.row_start, spec.col_start)] = ""
            review_cells.append({
                "row": spec.row_start,
                "column": spec.col_start,
                "reason": "encode_failed",
                "ink_ratio": round(ink_ratio, 4),
            })
            continue
        crop_path.write_bytes(buf.tobytes())

        try:
            text = str(ocr_cell_fn(crop_path, spec) or "").replace("\r\n", "\n").replace("\r", "\n").strip()
            cells_ocrd += 1
        except Exception as exc:
            text = ""
            review_cells.append({
                "row": spec.row_start,
                "column": spec.col_start,
                "reason": f"ocr_error: {exc}",
                "ink_ratio": round(ink_ratio, 4),
            })
        finally:
            if not keep_temp:
                crop_path.unlink(missing_ok=True)

        if cancel_check is not None and cancel_check():
            raise GridOCRCancelledError("Grid OCR cancelled by user.")

        text, sanity_flags = sanitize_cell_ocr_text(text)
        cell_texts[(spec.row_start, spec.col_start)] = text
        if cell_progress_callback is not None:
            try:
                cell_progress_callback(cells_ocrd, max(1, non_blank_count))
            except Exception:
                pass

        # Flag ink-bearing cells whose OCR came back empty or contained LaTeX/HTML/loop/wrong-script glitches.
        flagged_reason = None
        if not text and "latex_fraction_loop" in sanity_flags:
            flagged_reason = "latex_fraction_loop"
        elif not text and "latex_math_hallucination" in sanity_flags:
            flagged_reason = "latex_math_hallucination"
        elif not text and ink_px >= 40:
            flagged_reason = "empty_ocr_with_ink"
        elif "stripped_nested_table_html" in sanity_flags:
            flagged_reason = "stripped_nested_table_html"
        elif "collapsed_repetition_loop" in sanity_flags:
            flagged_reason = "collapsed_repetition_loop"
        elif "unexpected_script_token" in sanity_flags:
            flagged_reason = "unexpected_script_token"
        elif "unexpected_latex" in sanity_flags:
            flagged_reason = "unexpected_latex"
        if flagged_reason:
            entry = {
                "row": spec.row_start,
                "column": spec.col_start,
                "reason": flagged_reason,
                "ink_ratio": round(ink_ratio, 4),
            }
            if review_dir is not None:
                Path(review_dir).mkdir(parents=True, exist_ok=True)
                review_png = Path(review_dir) / f"grid_review_p{page_number}_r{spec.row_start}_c{spec.col_start}.png"
                ok_r, buf_r = cv2.imencode(".png", prepared)
                if ok_r:
                    review_png.write_bytes(buf_r.tobytes())
                    entry["crop_png"] = str(review_png)
            review_cells.append(entry)

    table_html, table_data = _grid_cells_to_html_and_rows(grid, cell_texts)
    return {
        "region_id": region_id,
        "order": region_id,
        "type": "table",
        "bbox": [int(v) for v in grid.bbox],
        "content": table_html,
        "table_html": table_html,
        "table_data": table_data,
        "has_physical_grid": True,
        "col_widths": list(grid.col_widths),
        "grid_table_ocr": {
            "engine": engine_label,
            "rows": grid.num_rows,
            "cols": grid.num_cols,
            "intersections": grid.intersections,
            "cells_ocrd": cells_ocrd,
            "blank_cells_skipped": blank_skipped,
            "review_cells": len(review_cells),
        },
        **({"grid_review_cells": review_cells} if review_cells else {}),
    }


def extract_digital_grid_table(
    fitz_page,
    grid: PhysicalTableGrid,
    *,
    region_id: int = 0,
) -> dict:
    """Read exact selectable PDF text inside each detected cell via `fitz_page.get_text(..., clip=...)`."""
    import pymupdf as fitz

    img_w, img_h = grid.image_size
    page_rect = fitz_page.rect
    sx = float(page_rect.width) / float(max(1, img_w))
    sy = float(page_rect.height) / float(max(1, img_h))

    cell_texts: dict[tuple[int, int], str] = {}
    for spec in grid.cells:
        clip_rect = fitz.Rect(
            page_rect.x0 + spec.x0 * sx,
            page_rect.y0 + spec.y0 * sy,
            page_rect.x0 + spec.x1 * sx,
            page_rect.y0 + spec.y1 * sy,
        )
        try:
            raw_text = fitz_page.get_text("text", clip=clip_rect)
        except Exception:
            raw_text = ""
        lines = [" ".join(ln.split()) for ln in str(raw_text or "").splitlines() if ln.strip()]
        cell_texts[(spec.row_start, spec.col_start)] = "\n".join(lines)

    table_html, table_data = _grid_cells_to_html_and_rows(grid, cell_texts)
    bx0, by0, bx1, by1 = grid.bbox
    pdf_bbox = [
        round(page_rect.x0 + bx0 * sx, 2),
        round(page_rect.y0 + by0 * sy, 2),
        round(page_rect.x0 + bx1 * sx, 2),
        round(page_rect.y0 + by1 * sy, 2),
    ]
    return {
        "region_id": region_id,
        "order": region_id,
        "type": "table",
        "bbox": pdf_bbox,
        "content": table_html,
        "table_html": table_html,
        "table_data": table_data,
        "has_physical_grid": True,
        "col_widths": list(grid.col_widths),
        "grid_table_ocr": {
            "engine": "pymupdf_clip",
            "rows": grid.num_rows,
            "cols": grid.num_cols,
            "intersections": grid.intersections,
            "cells_ocrd": len(grid.cells),
            "blank_cells_skipped": 0,
            "review_cells": 0,
        },
    }


def merge_grid_table_into_regions(
    regions: list[dict],
    grid_region: dict,
    *,
    overlap_threshold: float = 0.50,
) -> list[dict]:
    """Replace fragmented loose boxes inside `grid_region['bbox']` while keeping all outside regions."""
    gx0, gy0, gx1, gy1 = grid_region["bbox"]
    kept: list[dict] = []
    for reg in regions:
        bbox = reg.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            kept.append(reg)
            continue
        rx0, ry0, rx1, ry1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        area = max(0.0, rx1 - rx0) * max(0.0, ry1 - ry0)
        if area <= 0.0:
            kept.append(reg)
            continue
        inter_w = max(0.0, min(rx1, gx1) - max(rx0, gx0))
        inter_h = max(0.0, min(ry1, gy1) - max(ry0, gy0))
        overlap = (inter_w * inter_h) / area
        if overlap >= overlap_threshold:
            continue
        kept.append(reg)

    next_id = max((int(r.get("region_id", 0)) for r in kept if isinstance(r.get("region_id"), int)), default=-1) + 1
    placed = dict(grid_region)
    placed["region_id"] = next_id
    placed["order"] = next_id
    kept.append(placed)
    return kept
