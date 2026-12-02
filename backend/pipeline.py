"""
Structured PDF extraction with PaddleOCR-VL 1.5.

"""
from __future__ import annotations

import argparse
import atexit
import getpass
import glob
import html
import json
import logging
import math
import os
import re
import socket
import subprocess
import sys
import time
import tempfile
import traceback
import urllib.error
import urllib.request
import warnings
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

# Suppress verbose warnings that interrupt the progress bar
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)

try:
    from table_export import (
        ExtractedTable,
        CellMerge,
        PageTable,
        parse_html_tables,
        merge_multipage_tables,
        export_tables_to_excel,
    )
    _TABLE_EXPORT_AVAILABLE = True
except ImportError:
    _TABLE_EXPORT_AVAILABLE = False

try:
    from tqdm import tqdm
except ImportError:
    print("Please install tqdm: pip install tqdm", file=sys.stderr)
    sys.exit(1)

# Optional: image preprocessing from pdf_to_images.py (grayscale, denoise, CLAHE, deskew)
try:
    import numpy as np
    import cv2
    from pdf_to_images import preprocess as _preprocess_image, save_png as _save_png
    _PREPROCESSING_AVAILABLE = True
except ImportError:
    _PREPROCESSING_AVAILABLE = False


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def parse_page_range(pages_str: str | None, total_pages: int) -> list[int]:
    """Parse and validate 1-based page numbers from a string like '1-10', '5', or '1,3,5-8'.
    
    Returns a sorted list of unique 1-based page numbers.
    Raises ValueError if input format is invalid or page is out of bounds.
    """
    if total_pages <= 0:
        return []
    if not pages_str or not str(pages_str).strip():
        return list(range(1, total_pages + 1))

    selected = set()
    parts = [p.strip() for p in str(pages_str).split(",") if p.strip()]
    if not parts:
        return list(range(1, total_pages + 1))

    for part in parts:
        if "-" in part:
            sub = [s.strip() for s in part.split("-")]
            if len(sub) != 2 or not sub[0].isdigit() or not sub[1].isdigit():
                raise ValueError(f"Invalid page range format: '{part}'. Expected format like '1-10'.")
            start, end = int(sub[0]), int(sub[1])
            if start < 1:
                raise ValueError(f"Page numbers must start from 1, got start={start} in '{part}'.")
            if start > end:
                raise ValueError(f"Start page cannot be greater than end page: '{part}'.")
            if end > total_pages:
                raise ValueError(
                    f"Page range '{part}' exceeds total pages ({total_pages})."
                )
            selected.update(range(start, end + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid page number: '{part}'. Must be an integer.")
            page_no = int(part)
            if page_no < 1:
                raise ValueError(f"Page numbers must start from 1, got '{page_no}'.")
            if page_no > total_pages:
                raise ValueError(
                    f"Requested page {page_no} exceeds total pages ({total_pages})."
                )
            selected.add(page_no)

    return sorted(selected)


def plain_text(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(plain_text(x) for x in value)
    return str(value).strip()


def to_builtin(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return to_builtin(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return to_builtin(value.item())
        except Exception:
            pass
    return str(value)


class TableHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None
        self.in_cell = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
            self.in_cell = True

    def handle_data(self, data):
        if self.in_cell and self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("td", "th") and self.in_cell:
            self.row.append("".join(self.cell).strip())
            self.cell = None
            self.in_cell = False
        elif tag == "tr" and self.row is not None:
            if self.row:
                self.rows.append(self.row)
            self.row = None


# ---------------------------------------------------------------------------
# Robust PDF Exceptions
# ---------------------------------------------------------------------------
class PDFError(Exception):
    """Base exception for PDF processing."""
    pass


class PDFCorruptError(PDFError):
    """Raised when a PDF file is corrupt, unreadable, or not a valid document."""
    pass


class PDFPasswordProtectedError(PDFError):
    """Raised when an encrypted PDF requires password authentication."""
    pass


class PDFZeroPagesError(PDFError):
    """Raised when a PDF contains zero pages."""
    pass


def markdown_table_to_rows(content):
    rows = []
    for line in content.splitlines():
        line = line.strip()
        if not line.startswith("|") or "|" not in line[1:]:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in cells):
            continue
        rows.append(cells)
    return rows


def rows_to_html(rows):
    if not rows:
        return ""
    out = ['<table class="ocr-table"><tbody>']
    for ridx, row in enumerate(rows):
        out.append("<tr>")
        for cell in row:
            tag = "th" if ridx == 0 else "td"
            out.append(f"<{tag}>{html.escape(str(cell))}</{tag}>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def table_representation(content):
    content = plain_text(content)
    if not content:
        return "", []

    if re.search(r"<table\b", content, flags=re.I):
        if _TABLE_EXPORT_AVAILABLE:
            try:
                extracted = parse_html_tables(content)
                if extracted and extracted[0].grid:
                    return content, extracted[0].grid
            except Exception:
                pass
        parser = TableHTMLParser()
        try:
            parser.feed(content)
        except Exception:
            pass
        rows = parser.rows
        if rows:
            return content, rows

    rows = markdown_table_to_rows(content)
    if rows:
        return rows_to_html(rows), rows

    rows = [[content]]
    return rows_to_html(rows), rows


def normalize_label(label):
    raw = str(label or "text").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in {"doc_title", "title", "paragraph_title", "section_title", "heading"}:
        return "title"
    if raw in {"table", "table_body", "table_caption"}:
        return "table"
    if raw in {"image", "figure", "chart", "illustration", "graph"}:
        return "figure"
    if raw in {"header", "page_header", "running_header"}:
        return "header"
    if raw in {"footer", "page_footer", "running_footer", "vision_footnote"}:
        return "footer"
    if raw in {"text", "paragraph", "list", "list_item", "caption", "footnote"}:
        return "text"
    return raw or "text"


def get_result_payload(result):
    data = None
    try:
        data = result.json
        if callable(data):
            data = data()
    except Exception:
        pass
    if not isinstance(data, dict):
        try:
            data = dict(result)
        except Exception:
            data = {}
    if isinstance(data, dict) and isinstance(data.get("res"), dict):
        data = data["res"]
    return data if isinstance(data, dict) else {}


def build_regions(payload):
    regions = []
    parsing = payload.get("parsing_res_list") or []
    for idx, block in enumerate(parsing):
        if not isinstance(block, dict):
            continue
        label = normalize_label(block.get("block_label") or block.get("label"))
        content = plain_text(block.get("block_content") or block.get("content"))
        bbox = to_builtin(block.get("block_bbox") or block.get("bbox"))
        region = {
            "region_id": block.get("block_id", idx),
            "order": block.get("block_order", idx),
            "type": label,
            "bbox": bbox,
            "content": content,
        }
        if label == "table":
            table_html, table_data = table_representation(content)
            region["table_html"] = table_html
            region["table_data"] = table_data
        regions.append(region)

    if not regions:
        layout = payload.get("layout_det_res") or {}
        boxes = layout.get("boxes") or []
        for idx, box in enumerate(boxes):
            if not isinstance(box, dict):
                continue
            regions.append({
                "region_id": idx,
                "order": idx,
                "type": normalize_label(box.get("label")),
                "bbox": to_builtin(box.get("coordinate") or box.get("bbox")),
                "content": "",
            })
    return regions


def bbox_to_xyxy(bbox):
    """Convert common PaddleOCR bbox formats into (x1, y1, x2, y2)."""
    if isinstance(bbox, dict):
        key_sets = (
            ("x1", "y1", "x2", "y2"),
            ("left", "top", "right", "bottom"),
        )
        for keys in key_sets:
            if all(k in bbox for k in keys):
                try:
                    values = tuple(float(bbox[k]) for k in keys)
                    return values if values[2] >= values[0] and values[3] >= values[1] else None
                except (TypeError, ValueError):
                    return None
        bbox = bbox.get("coordinate") or bbox.get("bbox")

    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None
    try:
        # PaddleOCR-VL block boxes are normally [x1, y1, x2, y2].
        values = [float(v) for v in bbox[:4]]
    except (TypeError, ValueError):
        return None

    x1, y1, x2, y2 = values
    # Also tolerate reversed coordinates from unusual exporters.
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def detect_columns(regions, page_width, page_height=None):
    """Infer 1-3 text columns from region bounding-box x-centres.

    Full-width titles, figures and tables are excluded from column clustering.
    The detector intentionally falls back to one column when the evidence is
    weak, which protects ordinary single-column reports from false splitting.
    """
    if not page_width or page_width <= 0:
        return {"column_count": 1, "column_centers": [], "column_boundaries": []}

    candidates = []
    widths = []
    excluded_types = {"figure", "table", "header", "footer"}
    for region in regions:
        box = bbox_to_xyxy(region.get("bbox"))
        if not box:
            continue
        x1, y1, x2, y2 = box
        width = x2 - x1
        if region.get("type") in excluded_types:
            continue
        # Wide regions are likely titles or spanning paragraphs, not column evidence.
        if width >= page_width * 0.90:
            continue
        candidates.append((x1 + x2) / 2.0)
        widths.append(width)

    if len(candidates) < 2:
        return {"column_count": 1, "column_centers": candidates, "column_boundaries": []}

    sorted_centers = sorted(candidates)
    median_width = sorted(widths)[len(widths) // 2]
    # A gap must be substantial relative to both the page and a typical text block.
    gap_threshold = max(page_width * 0.085, median_width * 0.38)

    clusters = [[sorted_centers[0]]]
    for center in sorted_centers[1:]:
        if center - clusters[-1][-1] > gap_threshold:
            clusters.append([center])
        else:
            clusters[-1].append(center)

    # The task targets 1-3 columns. Merge closest neighbouring clusters if
    # noisy coordinates produce more than three groups.
    while len(clusters) > 3:
        gaps = [clusters[i + 1][0] - clusters[i][-1] for i in range(len(clusters) - 1)]
        merge_at = min(range(len(gaps)), key=gaps.__getitem__)
        clusters[merge_at].extend(clusters.pop(merge_at + 1))

    # Require at least two meaningful groups, each supported by a region.
    if len(clusters) < 2:
        return {"column_count": 1, "column_centers": [sum(sorted_centers) / len(sorted_centers)], "column_boundaries": []}

    centers = [sum(group) / len(group) for group in clusters]
    boundaries = [(centers[i] + centers[i + 1]) / 2.0 for i in range(len(centers) - 1)]
    return {
        "column_count": len(centers),
        "column_centers": centers,
        "column_boundaries": boundaries,
    }


def assign_columns(regions, page_width, layout):
    """Add a 1-based column to each region; column 0 means full-width/spanning."""
    centers = layout.get("column_centers") or []
    column_count = layout.get("column_count", 1)

    for region in regions:
        box = bbox_to_xyxy(region.get("bbox"))
        region["column"] = 1
        region["_bbox_xyxy"] = box
        if not box:
            # Missing coordinates cannot be spatially classified. Keep the
            # single-column-safe default rather than dropping the region.
            continue

        x1, y1, x2, y2 = box
        width = x2 - x1
        is_spanning = width >= page_width * 0.90 if page_width else False

        # A region that crosses one or more detected gutters is also spanning.
        if centers and column_count > 1 and not is_spanning:
            crossed = sum(1 for boundary in layout.get("column_boundaries", []) if x1 < boundary < x2)
            if crossed:
                is_spanning = True

        if is_spanning:
            region["column"] = 0
        elif centers:
            x_center = (x1 + x2) / 2.0
            nearest = min(range(len(centers)), key=lambda i: abs(x_center - centers[i]))
            region["column"] = nearest + 1
        else:
            region["column"] = 1

    return regions


def sort_reading_order(regions, page_width, page_height=None):
    """Sort regions column-wise, while keeping spanning blocks as section anchors."""
    layout = detect_columns(regions, page_width, page_height)
    assign_columns(regions, page_width, layout)

    anchors = []
    for index, region in enumerate(regions):
        box = region.get("_bbox_xyxy")
        if region.get("column") == 0 and box:
            anchors.append((box[1], box[3], index))
    anchors.sort(key=lambda item: (item[0], item[1], item[2]))

    def sort_key(item):
        region, original_index = item
        box = region.get("_bbox_xyxy")
        if box:
            x1, y1, x2, y2 = box
        else:
            x1 = y1 = 0.0

        if region.get("column") == 0 and box:
            anchor_position = next(
                (i for i, anchor in enumerate(anchors) if anchor[2] == original_index),
                len(anchors),
            )
            return (anchor_position, 1, 0, y1, x1, original_index)

        section = sum(1 for anchor_y, _anchor_bottom, _idx in anchors if anchor_y < y1)
        column = int(region.get("column", 1) or 1)
        if layout["column_count"] <= 1:
            return (section, 0, 1, y1, x1, original_index)
        return (section, 0, column, y1, x1, original_index)

    indexed = list(enumerate(regions))
    indexed.sort(key=lambda pair: sort_key((pair[1], pair[0])))
    ordered = [region for _index, region in indexed]

    for index, region in enumerate(ordered, start=1):
        region["reading_order"] = index
        region.pop("_bbox_xyxy", None)

    layout.pop("column_centers", None)
    return ordered, layout


def regions_to_text(regions):
    """Render region content as plain text for exports and order comparison."""
    lines = []
    for region in regions:
        content = region.get("content") or ""
        if region.get("type") == "table":
            lines.append("[TABLE]")
            for row in region.get("table_data", []):
                lines.append(" | ".join(str(cell) for cell in row))
        elif content:
            lines.append(f"[{region.get('type', 'TEXT').upper()}] {content}")
    return "\n".join(lines)


def format_extracted_text(documents, extra_timings=None):
    """Format extracted text output with document-level and per-page OCR timings."""
    lines = []
    for doc in documents:
        dt = doc.get("timings", {})
        pages = doc.get("pages", [])
        lines.append(f"========== {doc['filename']} ==========")
        lines.append(
            f"[TIMING] Pages: {doc.get('page_count', len(pages))} | "
            f"PDF Load: {dt.get('pdf_loading_seconds', 0):.2f}s | "
            f"Preprocessing: {dt.get('total_preprocessing_seconds', 0):.2f}s | "
            f"OCR Inference: {dt.get('total_inference_seconds', 0):.2f}s | "
            f"Total Extraction: {dt.get('processing_seconds', 0):.2f}s"
        )
        if extra_timings:
            extras = " | ".join(f"{label}: {val:.2f}s" for label, val in extra_timings.items())
            if extras:
                lines.append(f"[EXPORT TIMING] {extras}")
        for page in pages:
            pt = page.get("timings", {})
            lines.append(
                f"========== PAGE {page['page_number']} "
                f"(Prep: {pt.get('preprocessing_seconds', 0):.2f}s, "
                f"OCR: {pt.get('inference_seconds', 0):.2f}s) =========="
            )
            lines.append(regions_to_text(page.get("regions", [])))
    return "\n".join(lines)


def build_structured_result(
    documents,
    errors=None,
    performance=None,
    total_submitted=None,
    successful_count=None,
    skipped_count=0,
    failed_count=0,
):
    """Build the standardized structured_output.json dictionary."""
    errors = errors or []
    total_pages = sum(d.get("page_count", len(d.get("pages", []))) for d in documents)
    empty_pages = sum(1 for d in documents for p in d.get("pages", []) if not p.get("regions"))
    all_regions = [r for d in documents for p in d.get("pages", []) for r in p.get("regions", [])]
    table_count = sum(1 for r in all_regions if r.get("type") == "table")

    return {
        "run": {
            "model": "PaddleOCR-VL 1.5",
            "vl_backend": get_active_vl_backend(),
            "layout_detection": True,
            "reading_order_correction": "bbox_column_clustering_with_spanning_regions",
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "paddleocr_version": package_version("paddleocr"),
            "paddlepaddle_version": package_version("paddlepaddle"),
            "status": "ok" if documents and not errors else ("partial" if documents else "failed"),
        },
        "performance": performance or {},
        "summary": {
            "total_submitted": len(documents) if total_submitted is None else total_submitted,
            "successful_count": len(documents) if successful_count is None else successful_count,
            "skipped_count": skipped_count,
            "failed_count": failed_count,
            "pdf_count": len(documents),
            "page_count": total_pages,
            "empty_pages": empty_pages,
            "region_count": len(all_regions),
            "table_count": table_count,
        },
        "documents": documents,
        "errors": errors,
    }


def html_page(title, body):
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ color-scheme: light; }}
body {{ margin:0; padding:32px; font:15px/1.55 Segoe UI,Arial,sans-serif; color:#202938; background:#f3f5f8; }}
main {{ max-width:1000px; margin:auto; background:#fff; padding:28px; border-radius:14px; box-shadow:0 5px 24px #1b2a3a12; }}
h1 {{ margin-top:0; font-size:24px; }}
h2 {{ margin:28px 0 10px; font-size:18px; }}
.meta {{ color:#687386; font-size:13px; }}
table.ocr-table {{ width:100%; border-collapse:collapse; margin:12px 0 24px; background:white; }}
table.ocr-table th, table.ocr-table td {{ border:1px solid #cbd3df; padding:11px 13px; text-align:left; vertical-align:top; }}
table.ocr-table th {{ background:#eaf0f7; font-weight:650; }}
table.ocr-table tr:nth-child(even) td {{ background:#f8fafc; }}
a {{ color:#185abd; }}
.empty {{ color:#687386; padding:16px; background:#f8fafc; border-radius:8px; }}
</style></head><body><main>{body}</main></body></html>"""


def write_html_outputs(documents, out_dir):
    table_dir = out_dir / "table_html"
    table_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for doc in documents:
        for page in doc["pages"]:
            for region in page["regions"]:
                if region["type"] != "table":
                    continue
                table_html = region.get("table_html") or rows_to_html(region.get("table_data") or [])
                if not table_html:
                    continue
                stem = Path(doc['filename']).stem
                pg = page['page_number']
                rid = region['region_id']
                filename = f"table_{stem}_p{pg:02d}_r{rid}.html"
                title = f"{doc['filename']} — page {pg} — table {rid}"
                body = (
                    f"<h1>{html.escape(title)}</h1>"
                    f"<p class='meta'>Rendered table output from PaddleOCR-VL 1.5 structured extraction.</p>"
                    f"{table_html}"
                )
                (table_dir / filename).write_text(html_page(title, body), encoding="utf-8")

                # Auto-render a PNG for every table (Pillow-based, no Playwright needed)
                rows = region.get("table_data") or []
                png_name = f"table_render_{stem}_p{pg:02d}_r{rid}.png"
                png_path = table_dir / png_name
                rendered = render_table_to_png(rows, png_path, title=title)
                region["table_png"] = str(png_path) if rendered else None

                entries.append((title, filename, table_html, png_name if rendered else None))

    cards = []
    for title, filename, table_html, png_name in entries:
        png_tag = (
            f"<p><img src='{html.escape(png_name)}' alt='Table render' style='max-width:100%;border:1px solid #cbd3df;border-radius:6px;margin:8px 0;'></p>"
            if png_name else ""
        )
        cards.append(
            f"<section><h2>{html.escape(title)}</h2>"
            f"<p class='meta'><a href='{html.escape(filename)}'>Open standalone HTML</a></p>"
            f"{table_html}{png_tag}</section>"
        )
    if not cards:
        cards = ["<p class='empty'>No table regions were returned by the model for the processed PDFs.</p>"]
    index_body = "<h1>Extracted tables</h1><p class='meta'>PaddleOCR-VL 1.5 table rendering gallery</p>" + "".join(cards)
    index_path = table_dir / "index.html"
    index_path.write_text(html_page("Extracted tables", index_body), encoding="utf-8")
    return index_path, table_dir, len(entries)


def export_documents_tables_to_excel(documents, out_dir):
    """Convert extracted HTML tables in documents to DataFrames and export to multi-sheet Excel files.
    
    For each PDF:
    - Collects all table regions from all processed pages.
    - Resolves multi-page table continuations (consecutive pages with matching structures).
    - Writes each distinct table to a separate worksheet in outputs/excel/<pdf_stem>_tables.xlsx.
    """
    if not _TABLE_EXPORT_AVAILABLE:
        print("  [Notice] table_export module not available; skipping Excel export.")
        return []

    excel_dir = out_dir / "excel"
    excel_dir.mkdir(parents=True, exist_ok=True)
    exported_files = []

    for doc in documents:
        doc_filename = doc.get("filename", "document")
        stem = Path(doc_filename).stem
        doc_page_tables = []

        for page in doc.get("pages", []):
            pg_no = page.get("page_number", 1)
            for region in page.get("regions", []):
                if region.get("type") != "table":
                    continue
                table_html = region.get("table_html") or region.get("content") or ""
                if not table_html or not re.search(r"<table\b", table_html, flags=re.I):
                    continue

                rid = region.get("region_id", 0)
                extracted_tables = parse_html_tables(table_html, default_title=f"Table_p{pg_no:02d}_r{rid}")
                for ext_tbl in extracted_tables:
                    doc_page_tables.append(
                        PageTable(
                            page_number=pg_no,
                            table=ext_tbl,
                            region_id=rid,
                            title=ext_tbl.title or f"Table_p{pg_no:02d}_r{rid}"
                        )
                    )

        if not doc_page_tables:
            continue

        # Merge multi-page table continuations
        merged_tables = merge_multipage_tables(doc_page_tables)

        excel_path = excel_dir / f"{stem}_tables.xlsx"
        try:
            saved_path = export_tables_to_excel(merged_tables, excel_path)
            doc["excel_tables"] = str(saved_path)
            exported_files.append(saved_path)
            print(f"  -> Exported {len(merged_tables)} table(s) to Excel: {saved_path}")
        except Exception as exc:
            print(f"  [Warning] Failed to export Excel for {doc_filename}: {exc}")

    return exported_files


def render_table_to_png(rows, png_path, title=""):
    """Render a table (list of row lists) to a PNG image using Pillow.
    Falls back silently if Pillow is not installed.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False

    if not rows:
        return False

    # ---- Fonts (use a default if truetype not available) -------------------
    try:
        font_header = ImageFont.truetype("arial.ttf", 15)
        font_cell   = ImageFont.truetype("arial.ttf", 14)
        font_title  = ImageFont.truetype("arial.ttf", 16)
    except (IOError, OSError):
        font_header = ImageFont.load_default()
        font_cell   = font_header
        font_title  = font_header

    PAD        = 10   # cell padding px
    BORDER     = 1
    TITLE_H    = 32 if title else 0
    MIN_COL_W  = 80
    MAX_COL_W  = 320

    # ---- Measure columns ---------------------------------------------------
    n_cols = max(len(r) for r in rows)
    col_widths = [MIN_COL_W] * n_cols

    # Dummy image to measure text
    dummy = Image.new("RGB", (1, 1))
    dd = ImageDraw.Draw(dummy)

    for ri, row in enumerate(rows):
        font = font_header if ri == 0 else font_cell
        for ci, cell in enumerate(row):
            if ci >= n_cols:
                continue
            bbox = dd.textbbox((0, 0), str(cell), font=font)
            w = bbox[2] - bbox[0] + PAD * 2
            col_widths[ci] = min(MAX_COL_W, max(col_widths[ci], w))

    row_heights = []
    for ri, row in enumerate(rows):
        font = font_header if ri == 0 else font_cell
        h = 0
        for ci, cell in enumerate(row):
            if ci >= n_cols:
                continue
            # Rough multi-line height estimate
            text = str(cell)
            cw = col_widths[ci] - PAD * 2
            lines = max(1, math.ceil(len(text) * 8 / max(cw, 1)))
            bbox = dd.textbbox((0, 0), text, font=font)
            cell_h = (bbox[3] - bbox[1]) * lines + PAD * 2
            h = max(h, cell_h)
        row_heights.append(max(h, 24))

    total_w = sum(col_widths) + BORDER * (n_cols + 1)
    total_h = sum(row_heights) + BORDER * (len(rows) + 1) + TITLE_H

    img = Image.new("RGB", (total_w, total_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # ---- Title -------------------------------------------------------------
    if title:
        draw.rectangle([0, 0, total_w, TITLE_H], fill=(24, 90, 189))
        draw.text((PAD, (TITLE_H - 16) // 2), title, fill="white", font=font_title)

    # ---- Draw rows ---------------------------------------------------------
    y = TITLE_H + BORDER
    for ri, row in enumerate(rows):
        x = BORDER
        is_header = ri == 0
        row_h = row_heights[ri]
        for ci in range(n_cols):
            cw = col_widths[ci]
            bg = (234, 240, 247) if is_header else ((248, 250, 252) if ri % 2 == 0 else (255, 255, 255))
            draw.rectangle([x, y, x + cw - 1, y + row_h - 1], fill=bg)
            draw.rectangle([x, y, x + cw - 1, y + row_h - 1], outline=(203, 211, 223))
            if ci < len(row):
                font = font_header if is_header else font_cell
                draw.text((x + PAD, y + PAD), str(row[ci]), fill=(32, 41, 56), font=font)
            x += cw + BORDER
        y += row_h + BORDER

    png_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(png_path), "PNG")
    return True


def save_browser_screenshots(html_png_pairs):
    """Capture Chromium screenshots for one or more (html_path, png_path) pairs in a single browser launch."""
    if not html_png_pairs:
        return []
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError("Playwright is not installed.") from exc

    saved = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
            for html_path, screenshot_path in html_png_pairs:
                screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                page.goto(Path(html_path).resolve().as_uri(), wait_until="load")
                page.screenshot(path=str(screenshot_path), full_page=True)
                saved.append(str(screenshot_path))
        finally:
            browser.close()
    return saved


def save_browser_screenshot(index_path, screenshot_path):
    save_browser_screenshots([(Path(index_path), Path(screenshot_path))])


def masked_password_input(prompt="Password: "):
    """Read a password from the terminal, echoing '*' for each character typed.

    Supports:
      - Printable characters  → echo '*' and append to buffer
      - Backspace / Delete    → erase last '*' and remove last char from buffer
      - Enter                 → finish
      - Ctrl-C / Ctrl-Z / ESC → abort (return empty string)

    Falls back to getpass.getpass() on non-Windows or when stdin is not a tty.
    """
    import sys, os

    # Only do character-by-character masking on Windows with an interactive tty.
    if os.name != "nt" or not (sys.stdin and hasattr(sys.stdin, "isatty") and sys.stdin.isatty()):
        import getpass as _gp
        return _gp.getpass(prompt)

    try:
        import msvcrt
    except ImportError:
        import getpass as _gp
        return _gp.getpass(prompt)

    sys.stdout.write(prompt)
    sys.stdout.flush()

    chars = []
    while True:
        ch = msvcrt.getwch()

        # Enter / CR / LF → done
        if ch in ("\r", "\n"):
            sys.stdout.write("\n")
            sys.stdout.flush()
            break

        # Ctrl-C, Ctrl-Z, ESC → abort
        if ch in ("\x03", "\x1a", "\x1b"):
            sys.stdout.write("\n")
            sys.stdout.flush()
            return ""

        # Backspace (0x08) or Delete (0x7f)
        if ch in ("\x08", "\x7f"):
            if chars:
                chars.pop()
                # Erase the last '*' on screen: move back, overwrite with space, move back again
                sys.stdout.write("\b \b")
                sys.stdout.flush()
            continue

        # Special keys on Windows send a null byte followed by a scan code — skip both bytes
        if ch in ("\x00", "\xe0"):
            msvcrt.getwch()   # consume the scan-code byte
            continue

        # Ordinary printable character
        chars.append(ch)
        sys.stdout.write("*")
        sys.stdout.flush()

    return "".join(chars)


def _optimal_cpu_threads() -> int:
    """Pick a physical-core-friendly CPU thread count to avoid HT contention.

    Honors the PADDLEOCR_CPU_THREADS environment variable when set to a
    positive integer; otherwise caps at 4 threads on <=8-logical-CPU systems
    (such as laptop P+E / Hyper-Threaded CPUs) and 6 on larger CPUs.
    """
    override = os.environ.get("PADDLEOCR_CPU_THREADS", "").strip()
    if override.isdigit() and int(override) >= 1:
        return int(override)
    logical = os.cpu_count() or 4
    if logical <= 4:
        return logical
    if logical <= 8:
        return 4
    return min(6, logical // 2)


_BASE_DIR = Path(__file__).resolve().parent
_DEFAULT_LLAMA_SERVER_EXE = _BASE_DIR / "tools" / "llama_cpp" / "llama-server.exe"
_DEFAULT_LLAMA_MODEL = _BASE_DIR / "models" / "PaddleOCR-VL-1.5-GGUF" / "PaddleOCR-VL-1.5.gguf"
_DEFAULT_LLAMA_MMPROJ = _BASE_DIR / "models" / "PaddleOCR-VL-1.5-GGUF" / "PaddleOCR-VL-1.5-mmproj.gguf"
_MANAGED_LLAMA_PROC: subprocess.Popen | None = None
_MANAGED_LLAMA_URL: str | None = None
_MANAGED_LLAMA_LOG_PATH: Path | None = None
_ACTIVE_VL_BACKEND: str = "native"


def get_active_vl_backend() -> str:
    """Return the active VLM recognition backend ('llama-cpp-server' or 'native')."""
    return _ACTIVE_VL_BACKEND


def _llama_assets_available() -> bool:
    return (
        _DEFAULT_LLAMA_SERVER_EXE.is_file()
        and _DEFAULT_LLAMA_MODEL.is_file()
        and _DEFAULT_LLAMA_MMPROJ.is_file()
    )


def _is_llama_server_ready(base_url: str, timeout: float = 1.5) -> bool:
    """Return True if an OpenAI-compatible llama-server endpoint is responding."""
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    try:
        req = urllib.request.Request(f"{url}/models", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("data") or data.get("models"))
    except Exception:
        return False


def _pick_llama_port(preferred_port: int = 8080) -> int:
    for port in (preferred_port, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("Could not bind a local port for llama-server.")


def stop_managed_llama_server() -> None:
    """Terminate the managed llama-server subprocess if this process started one."""
    global _MANAGED_LLAMA_PROC, _MANAGED_LLAMA_URL, _MANAGED_LLAMA_LOG_PATH
    proc = _MANAGED_LLAMA_PROC
    _MANAGED_LLAMA_PROC = None
    _MANAGED_LLAMA_URL = None
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    if _MANAGED_LLAMA_LOG_PATH is not None:
        try:
            _MANAGED_LLAMA_LOG_PATH.unlink(missing_ok=True)
        except Exception:
            pass
        _MANAGED_LLAMA_LOG_PATH = None


def start_managed_llama_server(
    concurrency: int = 2,
    gpu_layers: int | None = None,
    startup_timeout: float = 180.0,
) -> str:
    """Start local llama-server (Vulkan iGPU + CPU) if not already running and return /v1 URL."""
    global _MANAGED_LLAMA_PROC, _MANAGED_LLAMA_URL, _MANAGED_LLAMA_LOG_PATH

    if _MANAGED_LLAMA_PROC is not None and _MANAGED_LLAMA_PROC.poll() is None and _MANAGED_LLAMA_URL:
        if _is_llama_server_ready(_MANAGED_LLAMA_URL):
            return _MANAGED_LLAMA_URL

    preferred_url = f"http://127.0.0.1:{os.environ.get('PADDLEOCR_LLAMA_PORT', '8080')}/v1"
    if _is_llama_server_ready(preferred_url):
        return preferred_url

    if not _llama_assets_available():
        raise FileNotFoundError(
            "Local llama-server executable or PaddleOCR-VL-1.5 GGUF/mmproj weights not found."
        )

    preferred_port = int(os.environ.get("PADDLEOCR_LLAMA_PORT", "8080"))
    port = _pick_llama_port(preferred_port)
    ngl = str(gpu_layers if gpu_layers is not None else os.environ.get("PADDLEOCR_LLAMA_NGL", "99"))
    n_slots = max(1, int(concurrency))
    ctx_size = max(4096, 4096 * n_slots)
    threads = _optimal_cpu_threads()

    log_fd, log_name = tempfile.mkstemp(prefix="llama_server_", suffix=".log")
    os.close(log_fd)
    log_path = Path(log_name)
    _MANAGED_LLAMA_LOG_PATH = log_path

    cmd = [
        str(_DEFAULT_LLAMA_SERVER_EXE),
        "-m", str(_DEFAULT_LLAMA_MODEL),
        "--mmproj", str(_DEFAULT_LLAMA_MMPROJ),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--temp", "0",
        "-ngl", ngl,
        "-c", str(ctx_size),
        "-np", str(n_slots),
        "-t", str(threads),
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with open(log_path, "wb") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )

    _MANAGED_LLAMA_PROC = proc
    server_url = f"http://127.0.0.1:{port}/v1"
    _MANAGED_LLAMA_URL = server_url
    atexit.register(stop_managed_llama_server)

    deadline = time.perf_counter() + startup_timeout
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            tail = ""
            try:
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:])
            except Exception:
                pass
            stop_managed_llama_server()
            if proc.returncode == 3236495362 and not tail:
                tail = (
                    "Blocked by Windows Smart App Control / Code Integrity "
                    "(0xC0E90002 / STATUS_SYSTEM_INTEGRITY_POLICY_VIOLATION). "
                    "Retry once after Windows security/OneDrive finishes syncing, "
                    "or check Windows Security -> App & browser control -> Smart App Control."
                )
            raise RuntimeError(f"llama-server exited early (code {proc.returncode}):\n{tail}")
        if _is_llama_server_ready(server_url, timeout=1.0):
            return server_url
        time.sleep(0.5)

    stop_managed_llama_server()
    raise RuntimeError(f"llama-server did not become ready within {startup_timeout:.0f}s.")


def create_ocr_pipeline(
    vl_backend: str | None = None,
    vl_server_url: str | None = None,
    vl_max_concurrency: int | None = None,
):
    """Initialize PaddleOCR-VL 1.5 using llama-cpp-server (Vulkan/CPU) by default."""
    global _ACTIVE_VL_BACKEND
    cpu_threads = _optimal_cpu_threads()
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)

    try:
        import paddle
        if hasattr(paddle, "set_num_threads"):
            paddle.set_num_threads(cpu_threads)
    except Exception:
        pass

    backend = (vl_backend or os.environ.get("PADDLEOCR_VL_BACKEND", "llama-cpp-server")).strip().lower()
    server_url = (vl_server_url or os.environ.get("PADDLEOCR_VL_SERVER_URL", "")).strip() or None
    conc_env = os.environ.get("PADDLEOCR_VL_CONCURRENCY", "2").strip()
    concurrency = vl_max_concurrency if vl_max_concurrency is not None else (int(conc_env) if conc_env.isdigit() else 2)

    active_server_url = None
    if backend == "llama-cpp-server" or (backend == "auto" and (server_url or _llama_assets_available())):
        if server_url:
            if not _is_llama_server_ready(server_url):
                if backend == "llama-cpp-server":
                    raise RuntimeError(f"Configured llama-cpp-server is not reachable at {server_url}")
                print(f"  [Backend] Server {server_url} unreachable; falling back to native Paddle CPU.")
            else:
                active_server_url = server_url
        else:
            try:
                active_server_url = start_managed_llama_server(concurrency=concurrency)
            except Exception as exc:
                if backend == "llama-cpp-server":
                    raise
                print(
                    f"  [WARNING] Could not start llama-server ({exc}); "
                    "falling back to slow native Paddle CPU."
                )

    from paddleocr import PaddleOCRVL
    kwargs = dict(
        pipeline_version="v1.5",
        device="cpu",
        use_layout_detection=True,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        enable_mkldnn=True,
        mkldnn_cache_capacity=200,
        cpu_threads=cpu_threads,
    )
    if active_server_url:
        _ACTIVE_VL_BACKEND = "llama-cpp-server"
        print(f"  [Backend] Using llama-cpp-server at {active_server_url} (concurrency={concurrency})")
        kwargs.update({
            "vl_rec_backend": "llama-cpp-server",
            "vl_rec_server_url": active_server_url,
            "vl_rec_max_concurrency": concurrency,
        })
    else:
        _ACTIVE_VL_BACKEND = "native"
        print("  [Backend] Using native PaddlePaddle CPU engine")

    return PaddleOCRVL(**kwargs)


_GROUPABLE_TEXT_LABELS = frozenset({"text", "paragraph", "content"})


def _boxes_intersect(a_xyxy, b_xyxy, pad: float = 2.0) -> bool:
    """Return True if two (x1, y1, x2, y2) boxes overlap (within optional padding)."""
    return (
        min(a_xyxy[2], b_xyxy[2] + pad) > max(a_xyxy[0], b_xyxy[0] - pad)
        and min(a_xyxy[3], b_xyxy[3] + pad) > max(a_xyxy[1], b_xyxy[1] - pad)
    )


def _can_merge_text_pair(
    a_box: dict,
    b_box: dict,
    all_items: list[tuple[int, dict, tuple[float, float, float, float]]],
    skip_ids: set[int],
    page_width: float,
    page_height: float,
    max_group_pixels: int,
) -> tuple[bool, tuple[float, float, float, float] | None]:
    """Check whether text box B directly below A can be safely merged into one VLM crop."""
    a_xyxy = bbox_to_xyxy(a_box.get("coordinate") or a_box.get("bbox"))
    b_xyxy = bbox_to_xyxy(b_box.get("coordinate") or b_box.get("bbox"))
    if not a_xyxy or not b_xyxy:
        return False, None

    ax1, ay1, ax2, ay2 = a_xyxy
    bx1, by1, bx2, by2 = b_xyxy
    if by1 < ay1:
        return False, None

    # Require same horizontal column (significant x-overlap and aligned edges/center)
    x_overlap = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    min_w = max(1.0, min(ax2 - ax1, bx2 - bx1))
    if (x_overlap / min_w) < 0.50:
        return False, None

    x_tol = max(page_width * 0.08, 60.0) if page_width else 60.0
    a_center = (ax1 + ax2) * 0.5
    b_center = (bx1 + bx2) * 0.5
    if abs(ax1 - bx1) > x_tol and abs(a_center - b_center) > x_tol:
        return False, None

    # Require close vertical proximity
    v_gap = by1 - ay2
    max_v_gap = max(90.0, (page_height * 0.06) if page_height else 0.0, max(ay2 - ay1, by2 - by1) * 0.9)
    if v_gap < -15.0 or v_gap > max_v_gap:
        return False, None

    # Union pixel & aspect-ratio guard so ocr_max_pixels never shrinks merged text
    ux1, uy1 = min(ax1, bx1), min(ay1, by1)
    ux2, uy2 = max(ax2, bx2), max(ay2, by2)
    uw, uh = ux2 - ux1, uy2 - uy1
    if uw * uh > max_group_pixels or (uh / max(1.0, uw)) > 2.5:
        return False, None

    union_xyxy = (ux1, uy1, ux2, uy2)
    # Never swallow tables, figures, titles, headers, footers, or neighboring columns
    for item_id, other_box, other_xyxy in all_items:
        if item_id in skip_ids:
            continue
        other_label = str(other_box.get("label", "")).strip().lower()
        if other_label in _GROUPABLE_TEXT_LABELS:
            # Ignore minor bbox jitter (<15px) from text blocks strictly above A or below B
            if other_xyxy[1] >= by2 - 15.0 or other_xyxy[3] <= ay1 + 15.0:
                continue
            pad = -1.0
        else:
            pad = 2.0
        if _boxes_intersect(union_xyxy, other_xyxy, pad=pad):
            return False, None

    return True, union_xyxy


def group_adjacent_text_boxes(
    boxes: list[dict],
    page_width: float,
    page_height: float,
    max_group_pixels: int = 850000,
) -> list[dict]:
    """Group vertically adjacent same-column body-text boxes to reduce VLM calls.

    Tables, titles, figures, headers, footers, and formulas remain untouched, and
    merges are rejected if the union box touches any other region or exceeds
    max_group_pixels (keeping full native resolution in ocr_max_pixels).
    """
    if not boxes or len(boxes) < 2:
        return list(boxes)

    working = [dict(b) for b in boxes]
    removed_indices: set[int] = set()

    changed = True
    while changed:
        changed = False
        active = []
        for idx, box in enumerate(working):
            if idx in removed_indices:
                continue
            xyxy = bbox_to_xyxy(box.get("coordinate") or box.get("bbox"))
            if xyxy:
                active.append((idx, box, xyxy))

        # Candidate text boxes ordered column-aware top-to-bottom
        text_candidates = [
            item for item in active
            if str(item[1].get("label", "")).strip().lower() in _GROUPABLE_TEXT_LABELS
        ]
        text_candidates.sort(key=lambda it: (it[2][1], it[2][0]))

        for pos, (idx_a, box_a, _xyxy_a) in enumerate(text_candidates):
            if idx_a in removed_indices:
                continue
            # Find the closest valid subsequent text box in the same column
            for idx_b, box_b, _xyxy_b in text_candidates[pos + 1 :]:
                if idx_b in removed_indices:
                    continue
                ok, union_xyxy = _can_merge_text_pair(
                    box_a,
                    box_b,
                    active,
                    {idx_a, idx_b},
                    page_width,
                    page_height,
                    max_group_pixels,
                )
                if not ok or union_xyxy is None:
                    continue

                ux1, uy1, ux2, uy2 = [round(v, 2) for v in union_xyxy]
                merged = dict(box_a)
                merged["coordinate"] = [ux1, uy1, ux2, uy2]
                if "polygon_points" in merged and merged["polygon_points"] is not None:
                    merged["polygon_points"] = [
                        [ux1, uy1],
                        [ux2, uy1],
                        [ux2, uy2],
                        [ux1, uy2],
                    ]
                if "score" in box_a and "score" in box_b:
                    try:
                        merged["score"] = min(float(box_a["score"]), float(box_b["score"]))
                    except (TypeError, ValueError):
                        pass

                working[idx_a] = merged
                removed_indices.add(idx_b)
                changed = True
                break
            if changed:
                break

    return [box for idx, box in enumerate(working) if idx not in removed_indices]


def _predict_with_grouped_text(pipeline, batch_paths: list[str], vlm_extra_args: dict, max_new_tokens: int = 1024):
    """Run PaddleOCR-VL with safe adjacent text-region grouping to reduce VLM calls.

    Falls back to pipeline.predict(...) cleanly for mock pipelines or unexpected layouts.
    """
    paddlex_pipe = getattr(pipeline, "paddlex_pipeline", None)
    required_attrs = ("img_reader", "layout_det_model", "get_layout_parsing_results", "get_model_settings")
    if paddlex_pipe is None or not all(hasattr(paddlex_pipe, attr) for attr in required_attrs):
        predict_input = batch_paths[0] if len(batch_paths) == 1 else batch_paths
        return list(pipeline.predict(
            input=predict_input,
            use_layout_detection=True,
            format_block_content=True,
            use_queues=len(batch_paths) > 1,
            max_new_tokens=max_new_tokens,
            vlm_extra_args=vlm_extra_args,
        ))

    from paddlex.inference.pipelines.layout_parsing.utils import gather_imgs
    from paddlex.inference.pipelines.paddleocr_vl.result import PaddleOCRVLResult
    from paddlex.inference.pipelines.paddleocr_vl.uilts import filter_overlap_boxes

    image_arrays = paddlex_pipe.img_reader(batch_paths)
    layout_det_results = list(
        paddlex_pipe.layout_det_model(image_arrays, filter_overlap_boxes=False)
    )

    grouped_layout_results = []
    imgs_in_doc = []
    for img_arr, det_res in zip(image_arrays, layout_det_results):
        filtered = filter_overlap_boxes(det_res, "auto")
        orig_boxes = filtered.get("boxes") or []
        h, w = img_arr.shape[:2]
        grouped_boxes = group_adjacent_text_boxes(
            orig_boxes,
            page_width=float(w),
            page_height=float(h),
            max_group_pixels=min(int(vlm_extra_args.get("ocr_max_pixels", 850000)), 850000),
        )
        if len(grouped_boxes) < len(orig_boxes):
            print(f"  [Speed] Grouped text regions: {len(orig_boxes)} -> {len(grouped_boxes)} layout blocks")
        filtered["boxes"] = grouped_boxes
        grouped_layout_results.append(filtered)
        imgs_in_doc.append(gather_imgs(img_arr, grouped_boxes))

    model_settings = paddlex_pipe.get_model_settings(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_layout_detection=True,
        use_chart_recognition=None,
        use_seal_recognition=None,
        use_ocr_for_image_block=None,
        format_block_content=True,
        # Disable PaddleX's secondary cross-column merge_blocks() since
        # group_adjacent_text_boxes() already handles safe column-aware merging
        # without producing empty phantom regions.
        merge_layout_blocks=False,
        markdown_ignore_labels=None,
    )
    model_settings["return_layout_polygon_points"] = True

    parsing_res_lists, table_res_lists, spotting_res_list, imgs_in_doc = paddlex_pipe.get_layout_parsing_results(
        images=image_arrays,
        layout_det_results=grouped_layout_results,
        imgs_in_doc=imgs_in_doc,
        use_chart_recognition=model_settings["use_chart_recognition"],
        use_seal_recognition=model_settings["use_seal_recognition"],
        use_ocr_for_image_block=model_settings["use_ocr_for_image_block"],
        vlm_kwargs={"max_new_tokens": max_new_tokens, **vlm_extra_args},
        merge_layout_blocks=model_settings["merge_layout_blocks"],
        layout_shape_mode="auto",
    )

    results = []
    for idx, (path, img_arr, det_res, table_res, parsing_res, spotting_res, doc_imgs) in enumerate(
        zip(batch_paths, image_arrays, grouped_layout_results, table_res_lists, parsing_res_lists, spotting_res_list, imgs_in_doc)
    ):
        results.append(PaddleOCRVLResult({
            "input_path": path,
            "page_index": idx if len(batch_paths) > 1 else None,
            "page_count": len(batch_paths) if len(batch_paths) > 1 else None,
            "width": img_arr.shape[1],
            "height": img_arr.shape[0],
            "doc_preprocessor_res": {"output_img": img_arr},
            "layout_det_res": det_res,
            "table_res_list": table_res,
            "parsing_res_list": parsing_res,
            "spotting_res": spotting_res,
            "imgs_in_doc": doc_imgs,
            "model_settings": model_settings,
        }))
    return results


def _page_has_extractable_text(fitz_page, min_chars: int = 50) -> bool:
    """Return True if the page contains enough selectable text to skip VLM OCR.

    A threshold of 50 characters avoids triggering on pages that have only a
    stray character or a page number, while reliably detecting normal digital text.
    """
    try:
        text = fitz_page.get_text("text").strip()
        return len(text) >= min_chars
    except Exception:
        return False


def _extract_page_via_pymupdf(fitz_page, page_no: int, prep_start: float) -> dict:
    """Fast digital-PDF extraction using PyMuPDF — no VLM needed.

    Builds a region list compatible with the VLM-based path so the rest of
    the pipeline (reading-order sort, HTML export, Excel, etc.) works unchanged.
    """
    # get_text("dict") returns blocks with bbox, type, lines, spans
    page_dict = fitz_page.get_text("dict", flags=11)  # flags=11 → include images in layout
    pw = page_dict.get("width", fitz_page.rect.width)
    ph = page_dict.get("height", fitz_page.rect.height)

    regions = []
    for idx, block in enumerate(page_dict.get("blocks", [])):
        btype = block.get("type", 0)
        bbox_raw = block.get("bbox")  # (x0, y0, x1, y1)
        if bbox_raw and len(bbox_raw) == 4:
            bbox = list(bbox_raw)
        else:
            bbox = None

        if btype == 0:  # text block
            lines_text = []
            for line in block.get("lines", []):
                span_texts = [s.get("text", "") for s in line.get("spans", [])]
                line_str = "".join(span_texts).strip()
                if line_str:
                    lines_text.append(line_str)
            content = "\n".join(lines_text).strip()
            if not content:
                continue
            regions.append({
                "region_id": idx,
                "order": idx,
                "type": "text",
                "bbox": bbox,
                "content": content,
            })
        elif btype == 1:  # image block — mark as figure
            regions.append({
                "region_id": idx,
                "order": idx,
                "type": "figure",
                "bbox": bbox,
                "content": "[IMAGE]",
            })

    prep_time = time.perf_counter() - prep_start
    return {
        "regions": regions,
        "width": pw,
        "height": ph,
        "prep_time": prep_time,
        "extraction_method": "pymupdf",
    }


def process_pdf(pdf_path, pipeline, output_dir, pages=None, password=None, interactive=True):
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required. Install with: python -m pip install pymupdf") from exc

    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pdf_load_start = time.perf_counter()
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        raise PDFCorruptError(f"Failed to open PDF (corrupt or invalid format): {exc}") from exc

    # Password / encryption handling
    if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
        authenticated = False
        if password is not None:
            authenticated = bool(doc.authenticate(password))
        elif interactive and sys.stdin and hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
            try:
                entered_pwd = masked_password_input(f"\n[PASSWORD REQUIRED] Enter password for '{pdf_path.name}' (or press Enter to skip): ").strip()
                if entered_pwd:
                    authenticated = bool(doc.authenticate(entered_pwd))
            except (EOFError, KeyboardInterrupt):
                authenticated = False

        if not authenticated:
            doc.close()
            raise PDFPasswordProtectedError(f"Password required for encrypted PDF: {pdf_path.name}")

    page_count = len(doc)
    if page_count == 0:
        doc.close()
        raise PDFZeroPagesError(f"PDF contains zero pages: {pdf_path.name}")

    pdf_load_time = time.perf_counter() - pdf_load_start

    try:
        # Resolve selected page numbers (1-based)
        target_pages = parse_page_range(pages, page_count)

        doc_start = time.perf_counter()

        pages_data = []
        total_prep_time = 0.0
        total_inf_time = 0.0

        # Accuracy-first VLM pixel bounds: avoid 2x-5x upscaling of tiny text blocks
        # while keeping full high-resolution pixel budget (<= mmproj 1,003,520 px)
        # for merged text blocks and tables.
        vlm_extra_args = {
            "ocr_min_pixels": 25088,
            "ocr_max_pixels": 850000,
            "table_min_pixels": 112896,
            "table_max_pixels": 1003520,
        }
        # Smaller page batch keeps peak RAM lower on 8 GB laptops
        page_batch_size = 2

        # -----------------------------------------------------------------------
        # Classify each target page BEFORE rendering:
        #   - digital: has extractable text → use PyMuPDF fast-path (no VLM)
        #   - scanned:  image-based → must go through VLM pipeline
        # -----------------------------------------------------------------------
        digital_pages = set()
        for page_no in target_pages:
            if _page_has_extractable_text(doc[page_no - 1]):
                digital_pages.add(page_no)

        scanned_pages = [p for p in target_pages if p not in digital_pages]
        has_mixed = bool(digital_pages) and bool(scanned_pages)
        if digital_pages:
            method_summary = (
                f"Fast-path (PyMuPDF): {len(digital_pages)} page(s), "
                f"VLM (PaddleOCR-VL): {len(scanned_pages)} page(s)"
            )
            print(f"  [Speed] {method_summary}")

        with tempfile.TemporaryDirectory() as temp_dir:
            # TQDM progress bar specifically for the selected pages
            with tqdm(total=len(target_pages), desc="Extracting pages", unit="page", leave=True) as pbar:

                # ---------------------------------------------------------------
                # Pass 1: digital pages — instant PyMuPDF extraction
                # ---------------------------------------------------------------
                digital_results: dict[int, dict] = {}
                for page_no in target_pages:
                    if page_no not in digital_pages:
                        continue
                    prep_start = time.perf_counter()
                    page_obj = doc[page_no - 1]
                    result = _extract_page_via_pymupdf(page_obj, page_no, prep_start)
                    digital_results[page_no] = result
                    total_prep_time += result["prep_time"]

                # ---------------------------------------------------------------
                # Pass 2: scanned pages — VLM batched pipeline
                # ---------------------------------------------------------------
                for start_idx in range(0, len(scanned_pages), page_batch_size):
                    batch_page_nos = scanned_pages[start_idx : start_idx + page_batch_size]
                    batch_meta = []
                    batch_paths = []

                    for page_no in batch_page_nos:
                        prep_start = time.perf_counter()
                        page = doc[page_no - 1]

                        # Adaptive render resolution:
                        # Pages that contain embedded images (likely mixed/scanned)
                        # benefit from full 2× zoom for the VLM.
                        # Text-heavy-but-scanned pages use 1.5× which is 44% fewer
                        # pixels and noticeably faster while still readable.
                        page_images = page.get_images(full=False)
                        zoom = 2.0 if page_images else 1.5
                        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))

                        img_path = Path(temp_dir) / f"page_{page_no}.png"
                        if _PREPROCESSING_AVAILABLE:
                            # Convert pix → numpy → preprocess (grayscale, denoise, CLAHE, deskew)
                            raw = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                            if pix.n == 3:
                                raw = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
                            elif pix.n == 4:
                                raw = cv2.cvtColor(raw, cv2.COLOR_RGBA2BGR)
                            processed, _ = _preprocess_image(raw, binarize=False)
                            _save_png(img_path, processed)
                        else:
                            pix.save(str(img_path))
                        prep_time = time.perf_counter() - prep_start
                        total_prep_time += prep_time
                        batch_meta.append({
                            "page_no": page_no,
                            "width": pix.width,
                            "height": pix.height,
                            "prep_time": prep_time,
                            "img_path": img_path,
                        })
                        batch_paths.append(str(img_path))

                    inf_start = time.perf_counter()
                    predictions = _predict_with_grouped_text(
                        pipeline,
                        batch_paths,
                        vlm_extra_args=vlm_extra_args,
                        max_new_tokens=1024,
                    )
                    inf_time = time.perf_counter() - inf_start
                    total_inf_time += inf_time
                    per_page_inf = inf_time / len(batch_meta)

                    for idx, meta in enumerate(batch_meta):
                        pred = predictions[idx] if idx < len(predictions) else None
                        if pred is not None:
                            payload = get_result_payload(pred)
                            original_regions = build_regions(payload)
                        else:
                            original_regions = []

                        # Keep the model's original order for the requested before/after
                        # comparison, then apply spatial column-aware reading order.
                        before_text = regions_to_text(original_regions)
                        regions, page_layout = sort_reading_order(
                            original_regions, page_width=meta["width"], page_height=meta["height"]
                        )
                        after_text = regions_to_text(regions)

                        pages_data.append({
                            "page_number": meta["page_no"],
                            "extraction_method": "paddleocr_vl",
                            "status": "ok" if regions else "empty",
                            "layout": {
                                "column_count": page_layout["column_count"],
                                "column_boundaries": [round(v, 2) for v in page_layout.get("column_boundaries", [])],
                                "coordinate_space": "rendered_page_pixels",
                            },
                            "timings": {
                                "preprocessing_seconds": round(meta["prep_time"], 2),
                                "inference_seconds": round(per_page_inf, 2),
                            },
                            "regions": regions,
                            "_comparison": {
                                "before": before_text,
                                "after": after_text,
                            },
                        })

                        pbar.set_postfix({"inf_time": f"{per_page_inf:.1f}s", "regions": len(regions)})
                        pbar.update(1)

                        try:
                            meta["img_path"].unlink(missing_ok=True)
                        except Exception:
                            pass

                # ---------------------------------------------------------------
                # Pass 3: assemble digital-page results into pages_data
                # ---------------------------------------------------------------
                for page_no, result in digital_results.items():
                    original_regions = result["regions"]
                    before_text = regions_to_text(original_regions)
                    regions, page_layout = sort_reading_order(
                        original_regions,
                        page_width=result["width"],
                        page_height=result["height"],
                    )
                    after_text = regions_to_text(regions)
                    pages_data.append({
                        "page_number": page_no,
                        "extraction_method": result["extraction_method"],
                        "status": "ok" if regions else "empty",
                        "layout": {
                            "column_count": page_layout["column_count"],
                            "column_boundaries": [round(v, 2) for v in page_layout.get("column_boundaries", [])],
                            "coordinate_space": "document_points",
                        },
                        "timings": {
                            "preprocessing_seconds": round(result["prep_time"], 2),
                            "inference_seconds": 0.0,
                        },
                        "regions": regions,
                        "_comparison": {
                            "before": before_text,
                            "after": after_text,
                        },
                    })
                    pbar.set_postfix({"method": "pymupdf", "regions": len(regions)})
                    pbar.update(1)

        # Sort pages_data by page_number so output is always in document order
        pages_data.sort(key=lambda p: p["page_number"])

        elapsed = time.perf_counter() - doc_start

        return {
            "filename": pdf_path.name,
            "source_path": str(pdf_path.resolve()),
            "page_count": len(pages_data),
            "total_document_pages": page_count,
            "selected_pages": target_pages,
            "timings": {
                "pdf_loading_seconds": round(pdf_load_time, 2),
                "total_preprocessing_seconds": round(total_prep_time, 2),
                "total_inference_seconds": round(total_inf_time, 2),
                "processing_seconds": round(elapsed, 2),
            },
            "pages": pages_data,
        }
    finally:
        try:
            doc.close()
        except Exception:
            pass


def process_pdf_safe(pdf, pipeline, out_dir, pages=None, password=None):
    try:
        return process_pdf(pdf, pipeline, out_dir, pages=pages, password=password), None
    except PDFPasswordProtectedError as exc:
        return None, {
            "file": str(pdf),
            "status": "skipped",
            "reason": "password_protected",
            "type": type(exc).__name__,
            "message": str(exc),
        }
    except PDFZeroPagesError as exc:
        return None, {
            "file": str(pdf),
            "status": "skipped",
            "reason": "zero_pages",
            "type": type(exc).__name__,
            "message": str(exc),
        }
    except PDFCorruptError as exc:
        return None, {
            "file": str(pdf),
            "status": "failed",
            "reason": "corrupt_pdf",
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc().splitlines()[-6:],
        }
    except Exception as exc:
        err = {
            "file": str(pdf),
            "status": "failed",
            "reason": "unhandled_exception",
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc().splitlines()[-8:],
        }
        return None, err


def log_ocr_event(log_path: Path, level: str, filename: str, message: str):
    """Append a structured log entry to the OCR errors/events log file."""
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{timestamp}] [{level.upper()}] {filename} - {message}\n"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(entry)
    except Exception:
        pass


def main():
    pipeline_start = time.perf_counter()

    parser = argparse.ArgumentParser(
        description="Structured PDF extraction using PaddleOCR-VL 1.5 with layout analysis."
    )
    parser.add_argument("pdfs", nargs="+", help="One or more PDF files")
    parser.add_argument("--out", default="outputs/structured_output.json",
                        help="Structured JSON output path")
    parser.add_argument("--pages", type=str, default=None,
                        help="Page range to process (e.g. '1-10', '5', or '1,3,5-8')")
    parser.add_argument("--password", type=str, default=None,
                        help="Optional password for encrypted PDFs (will prompt interactively if omitted)")
    parser.add_argument("--screenshot", action="store_true",
                        help="Render table HTML in Chromium and save a screenshot")
    parser.add_argument("--comparison-out", default="outputs/before_after_comparison.txt",
                        help="Before/after reading-order comparison text output")
    parser.add_argument("--no-excel", action="store_true",
                        help="Disable automatic multi-sheet Excel export for tables")
    parser.add_argument("--vl-backend", choices=["llama-cpp-server", "auto", "native"], default=None,
                        help="VLM recognition backend (default: llama-cpp-server; never falls back unless set to auto/native)")
    parser.add_argument("--vl-server-url", type=str, default=None,
                        help="URL of a running llama-cpp-server OpenAI endpoint (e.g. http://127.0.0.1:8080/v1)")
    args = parser.parse_args()

    pdf_paths = []
    for p in args.pdfs:
        if '*' in p or '?' in p:
            pdf_paths.extend(Path(f) for f in glob.glob(p))
        else:
            pdf_paths.append(Path(p))
    
    pdf_paths = [p.resolve() for p in dict.fromkeys(pdf_paths)]

    if not pdf_paths:
        print("No valid PDFs found matching the input. Please check your folder.", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    error_log_path = out_dir / "ocr_errors.log"

    print(f"Found {len(pdf_paths)} PDFs for processing.")
    if args.pages:
        print(f"Selected page range filter: '{args.pages}'")
    print("Initializing PaddleOCR-VL 1.5 (CPU unless configured otherwise)...")
    init_start = time.perf_counter()
    try:
        global_pipeline = create_ocr_pipeline(
            vl_backend=args.vl_backend,
            vl_server_url=args.vl_server_url,
        )
    except Exception as exc:
        print(f"\nCould not initialize PaddleOCR-VL 1.5: {exc}", file=sys.stderr)
        return 2
    
    init_seconds = time.perf_counter() - init_start
    print(f"Model initialized in {init_seconds:.1f}s")

    documents = []
    errors = []
    successful_files = []
    skipped_files = []
    failed_files = []
    
    print("\n" + "-"*50)
    print("Starting Batch Extraction")
    print("-" * 50)
    
    # Process sequentially with resilient error handling and status tracking
    for idx, pdf in enumerate(pdf_paths, 1):
        print(f"\n[{idx}/{len(pdf_paths)}] Processing: {pdf.name}")
        doc, err = process_pdf_safe(
            pdf,
            global_pipeline,
            out_dir,
            pages=args.pages,
            password=args.password,
        )
        if doc:
            documents.append(doc)
            successful_files.append(pdf.name)
            p_count = doc.get("page_count", 0)
            tot_count = doc.get("total_document_pages", p_count)
            if args.pages:
                print(f"  [SUCCESS] {pdf.name} - {p_count} page(s) processed (out of {tot_count} in doc)")
            else:
                print(f"  [SUCCESS] {pdf.name} - {p_count} page(s) processed")
        elif err:
            errors.append(err)
            status = err.get("status", "failed")
            msg = err.get("message", "Unknown error")
            if status == "skipped":
                skipped_files.append((pdf.name, msg))
                print(f"  [WARNING] {pdf.name} - {msg} (Skipping)")
                log_ocr_event(error_log_path, "WARNING", pdf.name, f"Skipped: {msg}")
            else:
                failed_files.append((pdf.name, msg))
                print(f"  [ERROR] {pdf.name} - {msg} (Failed)")
                log_ocr_event(error_log_path, "ERROR", pdf.name, f"Failed: {msg}")

    total_pages = sum(d["page_count"] for d in documents)
    empty_pages = sum(1 for d in documents for p in d["pages"] if not p["regions"])
    all_regions = [r for d in documents for p in d["pages"] for r in p["regions"]]
    table_count = sum(1 for r in all_regions if r["type"] == "table")

    result = build_structured_result(
        documents=documents,
        errors=errors,
        performance={"model_initialization_seconds": round(init_seconds, 2)},
        total_submitted=len(pdf_paths),
        successful_count=len(successful_files),
        skipped_count=len(skipped_files),
        failed_count=len(failed_files),
    )

    comparison_lines = [
        "PADDLEOCR-VL READING-ORDER COMPARISON",
        "Before = original region sequence returned by the model.",
        "After  = column-aware sequence written to extracted_text.txt.",
        "Note: this compares ordering, not OCR character accuracy.\n",
    ]
    for doc in documents:
        comparison_lines.append(f"\n########## {doc['filename']} ##########")
        for page in doc["pages"]:
            comparison = page.pop("_comparison", {})
            comparison_lines.append(f"\n--- PAGE {page['page_number']} | columns detected: {page.get('layout', {}).get('column_count', 1)} ---")
            comparison_lines.append("\n[BEFORE: MODEL REGION ORDER]\n")
            comparison_lines.append(comparison.get("before", ""))
            comparison_lines.append("\n[AFTER: COLUMN-AWARE READING ORDER]\n")
            comparison_lines.append(comparison.get("after", ""))
    comparison_path = Path(args.comparison_out)
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_path.write_text("\n".join(comparison_lines), encoding="utf-8")

    html_start = time.perf_counter()
    index_path, table_dir, html_table_count = write_html_outputs(documents, out_dir)
    if args.screenshot:
        screenshot_path = table_dir / "table_render.png"
        try:
            save_browser_screenshot(index_path, screenshot_path)
        except Exception as exc:
            errors.append({"stage": "screenshot", "type": type(exc).__name__, "message": str(exc)})
    html_seconds = time.perf_counter() - html_start

    excel_start = time.perf_counter()
    excel_files = []
    if not getattr(args, "no_excel", False):
        excel_files = export_documents_tables_to_excel(documents, out_dir)
    excel_seconds = time.perf_counter() - excel_start

    (out_dir / "extracted_text.txt").write_text(
        format_extracted_text(
            documents,
            extra_timings={"HTML": html_seconds, "Excel": excel_seconds},
        ),
        encoding="utf-8",
    )
    
    json_start = time.perf_counter()
    out_path.write_text(json.dumps(to_builtin(result), ensure_ascii=False, indent=2), encoding="utf-8")
    json_seconds = time.perf_counter() - json_start

    total_pipeline_seconds = time.perf_counter() - pipeline_start
    
    result["performance"].update({
        "json_generation_seconds": round(json_seconds, 2),
        "html_generation_seconds": round(html_seconds, 2),
        "excel_generation_seconds": round(excel_seconds, 2),
        "total_pipeline_seconds": round(total_pipeline_seconds, 2)
    })
    result["errors"] = errors
    out_path.write_text(json.dumps(to_builtin(result), ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 58)
    print("BATCH EXTRACTION SUMMARY")
    print("=" * 58)
    print(f"Total Submitted: {len(pdf_paths)}")
    print(f"Successful     : {len(successful_files)}")
    print(f"Skipped        : {len(skipped_files)}")
    print(f"Failed         : {len(failed_files)}")
    print(f"Pages Processed: {total_pages}")
    print(f"Empty Pages    : {empty_pages}")
    print(f"Total Regions  : {len(all_regions)}")
    print(f"Total Tables   : {table_count}")
    print(f"Excel Workbooks: {len(excel_files)}")
    print(f"JSON Export    : {out_path}")
    print(f"Text Export    : {out_dir / 'extracted_text.txt'}")
    if error_log_path.exists():
        print(f"Error/Skip Log : {error_log_path}")
    print(f"Order Compare  : {comparison_path}")
    print(f"HTML Gallery   : {index_path}")

    print("\n" + "=" * 58)
    print("PERFORMANCE TIMINGS")
    print("=" * 58)
    print(f"Total Pipeline : {total_pipeline_seconds:.2f}s")
    print(f"Model Init     : {init_seconds:.2f}s")
    
    for doc in documents:
        dt = doc.get("timings", {})
        print(f"\n[{doc['filename']}] Loading: {dt.get('pdf_loading_seconds', 0):.2f}s | Prep: {dt.get('total_preprocessing_seconds', 0):.2f}s | OCR: {dt.get('total_inference_seconds', 0):.2f}s")

    return 0 if documents and not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())