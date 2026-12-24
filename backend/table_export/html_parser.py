"""
HTML Table Parser for PP-StructureV2 output.

Extracts tabular data from HTML strings into pandas DataFrames while:
- Tracking cell merges (colspan & rowspan) with exact 1-based coordinates for openpyxl.
- Preserving empty cells without shifting neighboring columns or injecting 'NaN'.
- Supporting single or multiple HTML <table> tags per document.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import List, Dict, Optional

import pandas as pd
from bs4 import BeautifulSoup


@dataclass
class CellMerge:
    """Represents a merged cell range in 1-based indexing (compatible with openpyxl)."""
    start_row: int
    start_col: int
    end_row: int
    end_col: int
    value: str

    @property
    def is_merged(self) -> bool:
        return self.start_row != self.end_row or self.start_col != self.end_col


@dataclass
class ExtractedTable:
    """Represents an extracted table with its DataFrame and layout metadata."""
    df: pd.DataFrame
    grid: List[List[str]]  # Full 2D row/col matrix of cell text
    merges: List[CellMerge]  # List of merged cell ranges
    has_header: bool = False
    title: str = ""
    raw_html: str = ""

    @property
    def row_count(self) -> int:
        return len(self.grid)

    @property
    def col_count(self) -> int:
        return len(self.grid[0]) if self.grid else 0


def clean_cell_text(cell_tag) -> str:
    """Extract and normalize text inside a table cell tag (td / th).
    
    Converts <br> to newline or space, strips surrounding whitespace,
    and decodes HTML entities.
    """
    if cell_tag is None:
        return ""

    # Replace <br> or <br/> with a real newline to preserve multi-line cell content
    for br in cell_tag.find_all(["br", "br/"]):
        br.replace_with("\n")

    text = cell_tag.get_text()
    if text is None:
        return ""

    # Unescape HTML entities (e.g. &amp;, &nbsp;, &gt;)
    text = html.unescape(text)
    # Replace non-breaking spaces and CRLF line endings
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Clean horizontal whitespace per line while keeping internal newlines intact
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _deduplicate_headers(headers: List[str]) -> List[str]:
    """Ensure all column headers in a list are non-empty and unique."""
    seen: Dict[str, int] = {}
    unique_headers: List[str] = []

    for i, h in enumerate(headers):
        col_name = str(h).strip()
        if not col_name:
            col_name = f"Column_{i + 1}"

        if col_name in seen:
            seen[col_name] += 1
            unique_headers.append(f"{col_name}_{seen[col_name]}")
        else:
            seen[col_name] = 0
            unique_headers.append(col_name)

    return unique_headers


def parse_single_table_tag(table_tag, table_title: str = "") -> Optional[ExtractedTable]:
    """Parse a single BeautifulSoup <table> tag into an ExtractedTable.
    
    Correctly accounts for rowspan and colspan across a 2D coordinate grid.
    Uses 1-based indexing for row and col coordinates.
    """
    rows = table_tag.find_all("tr", recursive=False)
    if not rows:
        # Check inside <tbody> / <thead> / <tfoot>
        rows = table_tag.find_all("tr")

    if not rows:
        return None

    # Track cell values and merges on a 1-based coordinate grid: (row_idx, col_idx)
    grid_cells: Dict[tuple[int, int], str] = {}
    merges: List[CellMerge] = []
    max_row = 0
    max_col = 0
    first_row_is_th = False

    for r_idx, tr in enumerate(rows, start=1):
        c_idx = 1
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            cells = tr.find_all(["th", "td"])

        # Check if first row exclusively or mostly contains <th>
        if r_idx == 1 and any(cell.name == "th" for cell in cells):
            first_row_is_th = True

        for cell in cells:
            # Advance col index past any cells occupied by previous rowspans
            while (r_idx, c_idx) in grid_cells:
                c_idx += 1

            # Read rowspan and colspan attributes safely
            try:
                rowspan = int(cell.get("rowspan", 1))
            except (ValueError, TypeError):
                rowspan = 1
            try:
                colspan = int(cell.get("colspan", 1))
            except (ValueError, TypeError):
                colspan = 1

            rowspan = max(1, rowspan)
            colspan = max(1, colspan)

            cell_text = clean_cell_text(cell)

            # Record merge if cell spans more than 1x1
            if rowspan > 1 or colspan > 1:
                merges.append(CellMerge(
                    start_row=r_idx,
                    start_col=c_idx,
                    end_row=r_idx + rowspan - 1,
                    end_col=c_idx + colspan - 1,
                    value=cell_text
                ))

            # Fill all occupied grid positions
            for dr in range(rowspan):
                for dc in range(colspan):
                    pos = (r_idx + dr, c_idx + dc)
                    # The primary (top-left) cell holds the text; covered cells are empty string
                    grid_cells[pos] = cell_text if (dr == 0 and dc == 0) else ""
                    if pos[0] > max_row:
                        max_row = pos[0]
                    if pos[1] > max_col:
                        max_col = pos[1]

            c_idx += colspan

    if max_row == 0 or max_col == 0:
        return None

    # Reconstruct 2D matrix
    grid: List[List[str]] = []
    for r in range(1, max_row + 1):
        row_vals: List[str] = []
        for c in range(1, max_col + 1):
            row_vals.append(grid_cells.get((r, c), ""))
        grid.append(row_vals)

    # Convert to DataFrame
    # If the first row was <th> or has distinct headers, treat as header row
    if len(grid) > 1 and first_row_is_th:
        raw_headers = grid[0]
        dedup_headers = _deduplicate_headers(raw_headers)
        df = pd.DataFrame(grid[1:], columns=dedup_headers)
        has_header = True
    else:
        # Default: treat first row as header if there are multiple rows
        if len(grid) > 1 and all(isinstance(c, str) for c in grid[0]):
            raw_headers = grid[0]
            dedup_headers = _deduplicate_headers(raw_headers)
            df = pd.DataFrame(grid[1:], columns=dedup_headers)
            has_header = True
        else:
            df = pd.DataFrame(grid)
            has_header = False

    # Ensure empty cells are blank strings, not NaN
    df = df.fillna("")

    return ExtractedTable(
        df=df,
        grid=grid,
        merges=merges,
        has_header=has_header,
        title=table_title,
        raw_html=str(table_tag)
    )


def parse_html_tables(html_content: str, default_title: str = "Table") -> List[ExtractedTable]:
    """Parse an HTML string that may contain one or multiple <table> tags.
    
    Returns a list of ExtractedTable instances.
    """
    if not html_content or not str(html_content).strip():
        return []

    soup = BeautifulSoup(str(html_content), "lxml")
    table_tags = soup.find_all("table")

    if not table_tags:
        # Fallback with html.parser if lxml did not detect tables
        soup = BeautifulSoup(str(html_content), "html.parser")
        table_tags = soup.find_all("table")

    extracted: List[ExtractedTable] = []
    for idx, table_tag in enumerate(table_tags, start=1):
        # Look for table caption or preceding heading if available
        caption_tag = table_tag.find("caption")
        caption = clean_cell_text(caption_tag) if caption_tag else ""
        table_title = caption or f"{default_title}_{idx}" if len(table_tags) > 1 else default_title

        tbl = parse_single_table_tag(table_tag, table_title=table_title)
        if tbl:
            extracted.append(tbl)

    return extracted


def html_to_dataframes(html_content: str) -> List[pd.DataFrame]:
    """Convenience helper to extract only pandas DataFrames from an HTML string."""
    tables = parse_html_tables(html_content)
    return [t.df for t in tables]
