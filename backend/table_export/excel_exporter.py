"""
Excel Exporter using openpyxl for PP-StructureV2 extracted tables.

Exports extracted tables (DataFrames & grids) into a single Excel workbook (.xlsx):
- Each distinct table is placed in its own worksheet.
- Merged cells (colspan / rowspan) are formatted using ws.merge_cells().
- Empty cells are written as blanks without displaying 'NaN' or 'None'.
- Adds clean styling (headers, borders, auto-adjusted column widths).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Union

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from .html_parser import ExtractedTable
from .table_merger import PageTable


# Styling definitions
HEADER_FILL = PatternFill(start_color="EAF0F7", end_color="EAF0F7", fill_type="solid")
HEADER_FONT = Font(name="Segoe UI", size=11, bold=True, color="1B2A3A")
DATA_FONT = Font(name="Segoe UI", size=10, color="202938")
CELL_ALIGNMENT = Alignment(vertical="top", wrap_text=True)
HEADER_ALIGNMENT = Alignment(horizontal="center", vertical="center", wrap_text=True)

THIN_BORDER_SIDE = Side(style="thin", color="CBD3DF")
CELL_BORDER = Border(
    left=THIN_BORDER_SIDE,
    right=THIN_BORDER_SIDE,
    top=THIN_BORDER_SIDE,
    bottom=THIN_BORDER_SIDE
)


def sanitize_sheet_title(raw_title: str, max_len: int = 31) -> str:
    """Sanitize a string to be a valid, unique Excel worksheet name.
    
    Excel constraints:
    - Maximum 31 characters.
    - Cannot contain: \\ / ? * [ ] :
    - Cannot be empty.
    """
    if not raw_title or not str(raw_title).strip():
        return "Sheet"

    # Replace forbidden characters with underscore
    clean = re.sub(r'[\\/*?:\[\]]', '_', str(raw_title).strip())
    # Collapse multiple whitespace/underscores
    clean = re.sub(r'[\s_]+', '_', clean).strip('_')

    if not clean:
        clean = "Table"

    return clean[:max_len]


_STRICT_NUMERIC_RE = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.\d+)?$")


def _should_store_as_number(str_val: str) -> bool:
    """Return True only when converting `str_val` to int/float cannot lose digits or formatting."""
    if not _STRICT_NUMERIC_RE.match(str_val):
        return False
    unsigned = str_val.lstrip("-")
    int_part, _, frac_part = unsigned.partition(".")
    # Excel floats lose precision beyond 15 significant digits (bank/Aadhaar/case IDs).
    if len(int_part) + len(frac_part) > 15:
        return False
    # Preserve trailing-zero decimals like "12.50" or "100.00" as exact text.
    if frac_part.endswith("0"):
        return False
    return True


def _write_table_to_worksheet(ws: openpyxl.worksheet.worksheet.Worksheet, table_obj: Union[ExtractedTable, PageTable]):
    """Write an ExtractedTable or PageTable into an openpyxl Worksheet."""
    if isinstance(table_obj, PageTable):
        extracted = table_obj.table
    else:
        extracted = table_obj

    grid = extracted.grid
    merges = extracted.merges

    # If grid is empty but DataFrame has data, build grid from DataFrame
    if not grid and not extracted.df.empty:
        grid = [list(extracted.df.columns)] + extracted.df.values.tolist()

    if not grid:
        return

    # 1. Write all cells
    num_rows = len(grid)
    num_cols = len(grid[0]) if num_rows > 0 else 0

    is_header_row = extracted.has_header

    for r_idx, row in enumerate(grid, start=1):
        for c_idx, val in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx)

            # Keep empty cells clean (None or blank string)
            if val is None or str(val).strip() == "" or str(val).lower() == "nan":
                cell.value = ""
            else:
                str_val = str(val).replace("\r\n", "\n").replace("\r", "\n").strip()
                if _should_store_as_number(str_val):
                    try:
                        cell.value = float(str_val) if "." in str_val else int(str_val)
                    except ValueError:
                        cell.value = str_val
                        cell.number_format = "@"
                else:
                    # Force Excel Text format ('@') so dates (6/7/2000), fractions/survey IDs (197/0, 3/10),
                    # leading-zero codes (00124), and long IDs are never auto-reformatted or truncated.
                    cell.value = str_val
                    cell.number_format = "@"

            # Apply cell styles
            cell.border = CELL_BORDER
            if r_idx == 1 and is_header_row:
                cell.fill = HEADER_FILL
                cell.font = HEADER_FONT
                cell.alignment = HEADER_ALIGNMENT
            else:
                cell.font = DATA_FONT
                cell.alignment = CELL_ALIGNMENT

    # 2. Apply merged cells
    for m in merges:
        if m.is_merged:
            try:
                ws.merge_cells(
                    start_row=m.start_row,
                    start_column=m.start_col,
                    end_row=m.end_row,
                    end_column=m.end_col
                )
                # Ensure top-left cell formatting
                top_cell = ws.cell(row=m.start_row, column=m.start_col)
                if m.start_row == 1 and is_header_row:
                    top_cell.fill = HEADER_FILL
                    top_cell.font = HEADER_FONT
                    top_cell.alignment = HEADER_ALIGNMENT
            except Exception:
                # Safely ignore overlapping or out-of-bound merge errors
                pass

    # 3. Auto-adjust column widths and multi-line row heights
    for col_idx in range(1, num_cols + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 0
        for r_idx in range(1, num_rows + 1):
            cell_val = ws.cell(row=r_idx, column=col_idx).value
            if cell_val is not None:
                # Approximate display length (considering newlines)
                for line in str(cell_val).split("\n"):
                    max_len = max(max_len, len(line))

        # Clamp width between 10 and 60 characters
        adjusted_width = min(max(max_len + 3, 10), 60)
        ws.column_dimensions[col_letter].width = adjusted_width

    for r_idx in range(1, num_rows + 1):
        max_lines = 1
        for col_idx in range(1, num_cols + 1):
            cell_val = ws.cell(row=r_idx, column=col_idx).value
            if cell_val is not None and "\n" in str(cell_val):
                max_lines = max(max_lines, len(str(cell_val).split("\n")))
        if max_lines > 1:
            ws.row_dimensions[r_idx].height = max(18.0, max_lines * 15.0)


def export_tables_to_excel(
    tables: List[Union[PageTable, ExtractedTable]],
    output_path: Union[str, Path],
    sheet_prefix: str = "Table"
) -> Path:
    """Export a list of extracted tables into a single Excel workbook.
    
    Each table is saved to a distinct worksheet.
    
    Parameters:
        tables: List of PageTable or ExtractedTable objects.
        output_path: Destination path for the .xlsx file.
        sheet_prefix: Prefix used when numbering worksheets.
        
    Returns:
        Path to the saved .xlsx file.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not tables:
        raise ValueError("Cannot export empty table list to Excel.")

    wb = openpyxl.Workbook()
    # Remove initial default sheet
    wb.remove(wb.active)

    used_titles = set()

    for idx, tbl in enumerate(tables, start=1):
        # Determine candidate title
        title_candidate = ""
        if isinstance(tbl, PageTable):
            if len(tbl.pages_spanned) > 1:
                title_candidate = f"{sheet_prefix}_{idx}_p{tbl.pages_spanned[0]}-{tbl.pages_spanned[-1]}"
            else:
                title_candidate = f"{sheet_prefix}_{idx}_p{tbl.page_number}"
        elif isinstance(tbl, ExtractedTable) and tbl.title:
            title_candidate = tbl.title
        else:
            title_candidate = f"{sheet_prefix}_{idx}"

        sheet_title = sanitize_sheet_title(title_candidate)

        # Ensure sheet title uniqueness within workbook
        base_title = sheet_title
        counter = 1
        while sheet_title in used_titles:
            suffix = f"_{counter}"
            avail_len = 31 - len(suffix)
            sheet_title = f"{base_title[:avail_len]}{suffix}"
            counter += 1

        used_titles.add(sheet_title)

        ws = wb.create_sheet(title=sheet_title)
        _write_table_to_worksheet(ws, tbl)

    wb.save(str(out_file))
    return out_file
