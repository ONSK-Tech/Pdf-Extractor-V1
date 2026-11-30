"""
Table Export Module
Provides HTML table parsing, multi-page table continuation detection, and Excel workbook export.
"""

from .html_parser import ExtractedTable, CellMerge, parse_html_tables, html_to_dataframes
from .table_merger import PageTable, merge_multipage_tables, is_continuation
from .excel_exporter import export_tables_to_excel, sanitize_sheet_title

__all__ = [
    "ExtractedTable",
    "CellMerge",
    "parse_html_tables",
    "html_to_dataframes",
    "PageTable",
    "merge_multipage_tables",
    "is_continuation",
    "export_tables_to_excel",
    "sanitize_sheet_title",
]
