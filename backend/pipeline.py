"""Backwards-compatible facade for the modularized PDF OCR pipeline.

Core functionality now lives in focused modules:
- vlm_server: managed llama.cpp server lifecycle and PaddleOCR-VL creation
- layout_sort: geometry normalization, reading-order sorting, and box grouping
- exporters: structured JSON, HTML, PNG previews, and Excel workbook exports
- pdf_extractor: PDF validation, PyMuPDF digital-PDF bypass, and OCR orchestration
- cli: command-line entrypoint
"""

import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)

from translator import (
    TranslationUnavailableError,
    detect_language,
    get_translation_capabilities,
    translate_batch,
    translate_document,
    translate_text,
)
from vlm_server import (
    _optimal_cpu_threads,
    _BASE_DIR,
    _DEFAULT_LLAMA_SERVER_EXE,
    _DEFAULT_LLAMA_MODEL,
    _DEFAULT_LLAMA_MMPROJ,
    get_active_vl_backend,
    get_llama_log_tail,
    get_managed_llama_status,
    ensure_vlm_healthy,
    recover_managed_llama_server,
    _llama_assets_available,
    _is_llama_server_ready,
    _pick_llama_port,
    stop_managed_llama_server,
    start_managed_llama_server,
    create_ocr_pipeline,
)
from layout_sort import (
    package_version,
    plain_text,
    to_builtin,
    TableHTMLParser,
    markdown_table_to_rows,
    rows_to_html,
    table_representation,
    normalize_label,
    get_result_payload,
    build_regions,
    bbox_to_xyxy,
    detect_columns,
    assign_columns,
    sort_reading_order,
    clean_and_reflow_regions,
    reflow_text_lines,
    regions_to_text,
    _GROUPABLE_TEXT_LABELS,
    _boxes_intersect,
    _can_merge_text_pair,
    group_adjacent_text_boxes,
)
from exporters import (
    format_extracted_text,
    build_structured_result,
    html_page,
    render_table_to_png,
    write_html_outputs,
    export_documents_tables_to_excel,
    export_document_to_docx,
    export_document_to_pdf_report,
    save_browser_screenshots,
    save_browser_screenshot,
)
from pdf_extractor import (
    PDFError,
    PDFCorruptError,
    PDFPasswordProtectedError,
    PDFZeroPagesError,
    ExtractionStoppedError,
    SUPPORTED_IMAGE_EXTENSIONS,
    is_supported_image_path,
    validate_image_file,
    parse_page_range,
    masked_password_input,
    _predict_with_grouped_text,
    _page_has_extractable_text,
    _rect_overlap_ratio,
    _pymupdf_table_to_html,
    _extract_page_via_pymupdf,
    process_pdf,
    process_pdf_safe,
    log_ocr_event,
)
from llm_corrector import correct_ocr_blocks, correct_ocr_text
from cli import main

__all__ = [
    "_optimal_cpu_threads",
    "_BASE_DIR",
    "_DEFAULT_LLAMA_SERVER_EXE",
    "_DEFAULT_LLAMA_MODEL",
    "_DEFAULT_LLAMA_MMPROJ",
    "get_active_vl_backend",
    "_llama_assets_available",
    "_is_llama_server_ready",
    "_pick_llama_port",
    "stop_managed_llama_server",
    "start_managed_llama_server",
    "create_ocr_pipeline",
    "package_version",
    "plain_text",
    "to_builtin",
    "TableHTMLParser",
    "markdown_table_to_rows",
    "rows_to_html",
    "table_representation",
    "normalize_label",
    "get_result_payload",
    "build_regions",
    "bbox_to_xyxy",
    "detect_columns",
    "assign_columns",
    "sort_reading_order",
    "clean_and_reflow_regions",
    "reflow_text_lines",
    "regions_to_text",
    "_GROUPABLE_TEXT_LABELS",
    "_boxes_intersect",
    "_can_merge_text_pair",
    "group_adjacent_text_boxes",
    "format_extracted_text",
    "build_structured_result",
    "html_page",
    "render_table_to_png",
    "write_html_outputs",
    "export_documents_tables_to_excel",
    "save_browser_screenshots",
    "save_browser_screenshot",
    "PDFError",
    "PDFCorruptError",
    "PDFPasswordProtectedError",
    "PDFZeroPagesError",
    "parse_page_range",
    "masked_password_input",
    "_predict_with_grouped_text",
    "_page_has_extractable_text",
    "_rect_overlap_ratio",
    "_pymupdf_table_to_html",
    "_extract_page_via_pymupdf",
    "process_pdf",
    "process_pdf_safe",
    "log_ocr_event",
    "correct_ocr_blocks",
    "correct_ocr_text",
    "TranslationUnavailableError",
    "detect_language",
    "get_translation_capabilities",
    "translate_batch",
    "translate_document",
    "translate_text",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
