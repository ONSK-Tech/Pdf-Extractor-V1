"""
Multi-page Table Merger for OCR table extraction.

Detects when a table on page N+1 is a continuation of a table on page N,
strips repeated header rows, and combines the DataFrames and openpyxl merge ranges.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import List

import pandas as pd

from .html_parser import ExtractedTable, CellMerge


@dataclass
class PageTable:
    """Represents a table associated with a specific PDF page and region."""
    page_number: int
    table: ExtractedTable
    region_id: int = 0
    pages_spanned: List[int] = field(default_factory=list)
    title: str = ""

    def __post_init__(self):
        if not self.pages_spanned:
            self.pages_spanned = [self.page_number]
        if not self.title:
            self.title = self.table.title or f"Table_p{self.page_number:02d}_r{self.region_id}"


def _normalize_text(s: str) -> str:
    """Normalize text for header comparison (lowercase, alphanumeric)."""
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


_PLACEHOLDER_HEADER_RE = re.compile(r"^(?:column_\d+|\d+)$", re.IGNORECASE)


def _headers_match(headers1: List[str], headers2: List[str], threshold: float = 0.8) -> bool:
    """Determine whether two lists of meaningful column headers match closely."""
    if len(headers1) != len(headers2) or len(headers1) == 0:
        return False

    # Never treat generic placeholder headers (Column_1/Column_2) or blank headers as proof of match.
    if all(not str(h or "").strip() or _PLACEHOLDER_HEADER_RE.match(str(h).strip()) for h in headers1):
        return False
    if all(not str(h or "").strip() or _PLACEHOLDER_HEADER_RE.match(str(h).strip()) for h in headers2):
        return False

    matches = 0
    for h1, h2 in zip(headers1, headers2):
        n1, n2 = _normalize_text(h1), _normalize_text(h2)
        if not n1 and not n2:
            matches += 1
        elif n1 == n2:
            matches += 1
        elif n1 and n2 and SequenceMatcher(None, n1, n2).ratio() >= threshold:
            matches += 1

    return (matches / len(headers1)) >= threshold


def is_continuation(prev: PageTable, curr: PageTable, threshold: float = 0.8) -> bool:
    """Determine if `curr` is a multi-page continuation of `prev`.
    
    Rules (conservative to avoid fusing unrelated tables):
    1. Must be consecutive pages (curr.page_number == max(prev.pages_spanned) + 1).
    2. Column count in DataFrames/grids must match.
    3. Either:
       a) Meaningful headers match directly.
       b) First row of curr matches prev meaningful headers (repeated header row).
    """
    # 1. Page continuity: curr must be immediately after the last spanned page
    last_page = max(prev.pages_spanned)
    if curr.page_number != last_page + 1:
        return False

    prev_cols = prev.table.col_count
    curr_cols = curr.table.col_count

    # 2. Column count check
    if prev_cols == 0 or prev_cols != curr_cols:
        return False

    # Extract headers
    prev_headers = [str(c) for c in prev.table.df.columns]
    curr_headers = [str(c) for c in curr.table.df.columns]

    # Check 3a: Both tables have matching meaningful DataFrame columns
    if _headers_match(prev_headers, curr_headers, threshold=threshold):
        return True

    # Check 3b: First row of curr grid matches prev meaningful headers
    if curr.table.grid and len(curr.table.grid) > 0:
        curr_first_row = [str(c) for c in curr.table.grid[0]]
        if _headers_match(prev_headers, curr_first_row, threshold=threshold):
            return True

    return False


def _combine_tables(base: PageTable, continuation: PageTable) -> PageTable:
    """Combine a continuation table into the base table."""
    base_df = base.table.df.copy()
    cont_df = continuation.table.df.copy()

    prev_headers = [str(c) for c in base_df.columns]
    cont_headers = [str(c) for c in cont_df.columns]

    # Check if cont_df has the same headers as base_df or if row 0 repeats the header
    strip_header_row = False
    if continuation.table.grid and len(continuation.table.grid) > 0:
        first_grid_row = [str(c) for c in continuation.table.grid[0]]
        if _headers_match(prev_headers, first_grid_row):
            # If cont_df was created with row 0 as header, cont_df data doesn't contain it.
            # But if cont_df was created with default columns and row 0 as data, drop row 0:
            if not _headers_match(prev_headers, cont_headers):
                cont_df = cont_df.iloc[1:].reset_index(drop=True)
                strip_header_row = True

    # Align columns for concatenation
    cont_df.columns = base_df.columns

    # Concatenate DataFrames
    combined_df = pd.concat([base_df, cont_df], ignore_index=True)
    combined_df = combined_df.fillna("")

    # Combine grids
    base_grid = [list(r) for r in base.table.grid]
    cont_grid_rows = continuation.table.grid
    if strip_header_row and len(cont_grid_rows) > 0:
        cont_grid_rows = cont_grid_rows[1:]
    elif not strip_header_row and continuation.table.has_header and len(cont_grid_rows) > 0:
        # If continuation table had header row that was also in its DataFrame columns,
        # we skip the repeated header row in the combined grid
        cont_grid_rows = cont_grid_rows[1:]

    combined_grid = base_grid + [list(r) for r in cont_grid_rows]

    # Adjust merge cell coordinates for continuation table
    # Row offset in grid is len(base_grid)
    row_offset = len(base_grid)
    adjusted_merges = list(base.table.merges)

    # Note: if continuation header was stripped, shift continuation merges accordingly
    for m in continuation.table.merges:
        if strip_header_row or continuation.table.has_header:
            if m.start_row == 1:
                # Merge was on the repeated header that is now stripped
                continue
            shift = row_offset - 1
        else:
            shift = row_offset

        adjusted_merges.append(CellMerge(
            start_row=m.start_row + shift,
            start_col=m.start_col,
            end_row=m.end_row + shift,
            end_col=m.end_col,
            value=m.value
        ))

    # Update spanned pages and title
    combined_spanned = sorted(list(set(base.pages_spanned + continuation.pages_spanned)))
    page_str = f"Pages {combined_spanned[0]}–{combined_spanned[-1]}" if len(combined_spanned) > 1 else f"Page {combined_spanned[0]}"
    combined_title = f"{base.title.split(' (')[0]} ({page_str})"

    new_extracted_table = ExtractedTable(
        df=combined_df,
        grid=combined_grid,
        merges=adjusted_merges,
        has_header=base.table.has_header,
        title=combined_title,
        raw_html=f"{base.table.raw_html}\n<!-- continuation -->\n{continuation.table.raw_html}"
    )

    return PageTable(
        page_number=base.page_number,
        table=new_extracted_table,
        region_id=base.region_id,
        pages_spanned=combined_spanned,
        title=combined_title
    )


def merge_multipage_tables(page_tables: List[PageTable], threshold: float = 0.8) -> List[PageTable]:
    """Inspect an ordered list of PageTable items and merge multi-page continuations.
    
    Tables are evaluated sequentially by page number.
    Returns a consolidated list of PageTable items.
    """
    if not page_tables:
        return []

    # Sort strictly by page_number, then region_id
    sorted_tables = sorted(page_tables, key=lambda pt: (pt.page_number, pt.region_id))

    merged_list: List[PageTable] = []

    for curr in sorted_tables:
        if not merged_list:
            merged_list.append(curr)
            continue

        prev = merged_list[-1]

        if is_continuation(prev, curr, threshold=threshold):
            # Combine curr into prev
            combined = _combine_tables(prev, curr)
            merged_list[-1] = combined
        else:
            merged_list.append(curr)

    return merged_list
