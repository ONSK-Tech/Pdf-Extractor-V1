"""Text, structured JSON, HTML gallery, PNG, Playwright screenshot, and Excel exporters."""
from __future__ import annotations

import html
import math
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

from layout_sort import package_version, regions_to_text, rows_to_html
from vlm_server import get_active_vl_backend

try:
    from table_export import (
        PageTable,
        export_tables_to_excel,
        merge_multipage_tables,
        parse_html_tables,
    )
    _TABLE_EXPORT_AVAILABLE = True
except ImportError:
    _TABLE_EXPORT_AVAILABLE = False


def format_extracted_text(documents, extra_timings=None):
    """Format extracted text output with document-level and per-page OCR timings."""
    lines = []
    for doc in documents:
        dt = doc.get("timings", {})
        pages = doc.get("pages", [])
        lines.append(f"========== {doc['filename']} ==========")
        if doc.get("ocr_engine") and doc.get("ocr_engine") != "vl":
            lines.append(f"[OCR ENGINE] {doc.get('ocr_model') or doc.get('ocr_engine')}")
        trans = doc.get("translation")
        if isinstance(trans, dict) and trans.get("target_language"):
            src_lbl = trans.get("source_language_name") or trans.get("source_language") or "auto"
            tgt_lbl = trans.get("target_language_name") or trans.get("target_language")
            eng_lbl = trans.get("engine") or "offline"
            lines.append(
                f"[TRANSLATION] {src_lbl} -> {tgt_lbl} | Engine: {eng_lbl} | "
                f"Translation Time: {trans.get('translation_seconds', 0):.2f}s"
            )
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
    doc_engines = {d.get("ocr_engine") for d in documents if d.get("ocr_engine")}
    doc_models = {d.get("ocr_model") for d in documents if d.get("ocr_model")}
    run_engine = next(iter(doc_engines)) if len(doc_engines) == 1 else "vl"
    run_model = next(iter(doc_models)) if len(doc_models) == 1 else "PaddleOCR-VL 1.5"
    if run_engine == "marathi":
        vl_backend = "paddleocr-mr-cpu"
    elif run_engine == "indic":
        vl_backend = "indic-ocr-llama-cpp"
    else:
        vl_backend = get_active_vl_backend()

    return {
        "run": {
            "model": run_model,
            "ocr_engine": run_engine,
            "vl_backend": vl_backend,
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


def _has_extended_unicode(texts: list[str]) -> bool:
    for item in texts:
        for ch in str(item or ""):
            if ord(ch) > 0x024F:
                return True
    return False


def _document_needs_unicode_font(pages: list[dict]) -> bool:
    """Return True when any page region or table cell contains extended non-Latin characters."""
    samples = [
        str(region.get("content") or "")
        for page in pages
        for region in page.get("regions", [])
    ] + [
        str(cell)
        for page in pages
        for region in page.get("regions", [])
        for row in (region.get("table_data") or [])
        for cell in row
    ]
    return _has_extended_unicode(samples)


def _find_unicode_font_path(prefer_non_latin: bool = False) -> Optional[Path]:
    """Locate a Unicode-capable TrueType/TTC font for Pillow/PyMuPDF rendering."""
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates: list[Path] = []
    if prefer_non_latin:
        candidates.extend([
            win_fonts / "Nirmala.ttc",
            win_fonts / "segoeui.ttf",
            win_fonts / "arialuni.ttf",
            win_fonts / "arial.ttf",
            Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ])
    else:
        candidates.extend([
            win_fonts / "segoeui.ttf",
            win_fonts / "arial.ttf",
            win_fonts / "Nirmala.ttc",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        ])
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def render_table_to_png(rows, png_path, title=""):
    """Render a table (list of row lists) to a PNG image using Pillow."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False

    if not rows:
        return False

    all_cells = [str(title or "")] + [str(cell) for row in rows for cell in row]
    prefer_unicode = _has_extended_unicode(all_cells)
    font_path = _find_unicode_font_path(prefer_non_latin=prefer_unicode)

    font_header = font_cell = font_title = None
    font_candidates: list[str] = []
    if font_path is not None:
        font_candidates.append(str(font_path))
    font_candidates.extend(["arial.ttf", "segoeui.ttf"])
    for cand in font_candidates:
        try:
            font_header = ImageFont.truetype(cand, 15)
            font_cell = ImageFont.truetype(cand, 14)
            font_title = ImageFont.truetype(cand, 16)
            break
        except (IOError, OSError):
            continue
    if font_header is None:
        font_header = ImageFont.load_default()
        font_cell = font_header
        font_title = font_header

    PAD = 10
    BORDER = 1
    TITLE_H = 32 if title else 0
    MIN_COL_W = 80
    MAX_COL_W = 320

    n_cols = max(len(r) for r in rows)
    col_widths = [MIN_COL_W] * n_cols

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

    if title:
        draw.rectangle([0, 0, total_w, TITLE_H], fill=(24, 90, 189))
        draw.text((PAD, (TITLE_H - 16) // 2), title, fill="white", font=font_title)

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
                stem = Path(doc["filename"]).stem
                pg = page["page_number"]
                rid = region["region_id"]
                filename = f"table_{stem}_p{pg:02d}_r{rid}.html"
                title = f"{doc['filename']} — page {pg} — table {rid}"
                body = (
                    f"<h1>{html.escape(title)}</h1>"
                    f"<p class='meta'>Rendered table output from PaddleOCR-VL 1.5 structured extraction.</p>"
                    f"{table_html}"
                )
                (table_dir / filename).write_text(html_page(title, body), encoding="utf-8")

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
    """Convert extracted HTML tables in documents to DataFrames and export to multi-sheet Excel files."""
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
                            title=ext_tbl.title or f"Table_p{pg_no:02d}_r{rid}",
                        )
                    )

        if not doc_page_tables:
            continue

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


def _estimate_page_line_load(page: dict, *, include_header: bool = False) -> float:
    """Rough vertical line-load estimate on A4 so dense pages can tighten font/spacing."""
    load = 4.0 if include_header else 2.5  # Page heading + optional compact document banner
    regions = page.get("regions", [])
    if not regions:
        return load + 1.0
    for region in regions:
        rtype = str(region.get("type") or "text").lower()
        if rtype == "table":
            rows = region.get("table_data") or []
            if not rows and region.get("content"):
                rows = [ln for ln in str(region["content"]).splitlines() if ln.strip()]
            for row in rows:
                if isinstance(row, (list, tuple)):
                    max_cell_lines = max(
                        (
                            max(1, math.ceil(len(str(cell or "")) / 24.0))
                            for cell in row
                        ),
                        default=1,
                    )
                    load += 1.25 * max_cell_lines
                else:
                    load += max(1.0, math.ceil(len(str(row)) / 80.0))
            load += 1.0
            continue
        text = str(region.get("content") or "").strip()
        if not text:
            continue
        if rtype in ("title", "doc_title", "paragraph_title"):
            load += 1.8 * max(1, math.ceil(len(text) / 60.0))
        else:
            for para in text.split("\n\n"):
                for line in para.splitlines():
                    load += max(1.0, math.ceil(len(line.strip()) / 86.0))
                load += 0.45
    return load


def _choose_docx_font_sizes(line_load: float) -> tuple[float, float, float]:
    """Return `(body_pt, table_pt, space_after_pt)` tuned to fit one input page onto one A4 Word page."""
    if line_load <= 44:
        return 10.5, 9.5, 4.0
    if line_load <= 56:
        return 9.5, 8.5, 2.5
    if line_load <= 70:
        return 8.5, 7.5, 1.8
    if line_load <= 88:
        return 7.5, 7.0, 1.2
    if line_load <= 112:
        return 6.8, 6.2, 0.8
    return 6.0, 5.5, 0.5


def export_document_to_docx(document: dict, docx_path: Path) -> Path:
    """Export an extracted document (text + tables) to a Word (.docx) file with 1 output page per input page."""
    from docx import Document
    from docx.shared import Inches, Pt

    docx_path = Path(docx_path)
    docx_path.parent.mkdir(parents=True, exist_ok=True)

    word_doc = Document()
    for section in word_doc.sections:
        section.page_width = Inches(8.27)   # A4
        section.page_height = Inches(11.69)
        section.top_margin = Inches(0.45)
        section.bottom_margin = Inches(0.45)
        section.left_margin = Inches(0.55)
        section.right_margin = Inches(0.55)

    filename = str(document.get("filename") or "document.pdf")
    pages = document.get("pages", [])

    needs_unicode_font = _document_needs_unicode_font(pages)
    doc_font_name = "Nirmala UI" if needs_unicode_font else "Calibri"

    normal_style = word_doc.styles["Normal"]
    normal_style.font.name = doc_font_name
    normal_style.font.size = Pt(10.5)
    normal_style.paragraph_format.space_before = Pt(0)
    normal_style.paragraph_format.space_after = Pt(3)
    normal_style.paragraph_format.line_spacing = 1.12
    if needs_unicode_font:
        from docx.oxml.ns import qn

        for style_name in ("Normal", "Heading 1", "Heading 2", "Heading 3"):
            if style_name in word_doc.styles:
                st = word_doc.styles[style_name]
                st.font.name = "Nirmala UI"
                rpr = st.element.get_or_add_rPr()
                rfonts = rpr.find(qn("w:rFonts"))
                if rfonts is None:
                    rfonts = rpr.makeelement(qn("w:rFonts"), {})
                    rpr.append(rfonts)
                rfonts.set(qn("w:ascii"), "Nirmala UI")
                rfonts.set(qn("w:hAnsi"), "Nirmala UI")
                rfonts.set(qn("w:cs"), "Nirmala UI")

    trans = document.get("translation")
    trans_line = ""
    if isinstance(trans, dict) and trans.get("target_language"):
        src_lbl = trans.get("source_language_name") or trans.get("source_language") or "auto"
        tgt_lbl = trans.get("target_language_name") or trans.get("target_language")
        trans_line = f"Translation: {src_lbl} -> {tgt_lbl} ({trans.get('engine') or 'offline'})"

    def _add_doc_banner() -> None:
        h = word_doc.add_heading(f"Extracted Document: {filename}", level=1)
        h.paragraph_format.space_before = Pt(0)
        h.paragraph_format.space_after = Pt(2)
        if h.runs:
            h.runs[0].font.size = Pt(12)
        meta_parts = [f"Pages processed: {document.get('page_count', len(pages))}"]
        if trans_line:
            meta_parts.append(trans_line)
        meta_p = word_doc.add_paragraph(" | ".join(meta_parts))
        meta_p.paragraph_format.space_before = Pt(0)
        meta_p.paragraph_format.space_after = Pt(4)
        if meta_p.runs:
            meta_p.runs[0].font.size = Pt(8.5)

    if not pages:
        _add_doc_banner()
        word_doc.add_paragraph("No content extracted.")
        word_doc.save(str(docx_path))
        return docx_path

    for page_idx, page in enumerate(pages):
        if page_idx > 0:
            word_doc.add_page_break()
        else:
            _add_doc_banner()

        body_pt, table_pt, space_after_pt = _choose_docx_font_sizes(
            _estimate_page_line_load(page, include_header=(page_idx == 0))
        )
        page_no = page.get("page_number", page_idx + 1)
        page_heading = word_doc.add_heading(f"Page {page_no}", level=2)
        page_heading.paragraph_format.space_before = Pt(0)
        page_heading.paragraph_format.space_after = Pt(max(1.5, space_after_pt))
        if page_heading.runs:
            page_heading.runs[0].font.size = Pt(min(11.5, body_pt + 1.0))

        regions = page.get("regions", [])
        if not regions:
            empty_p = word_doc.add_paragraph("No content extracted on this page.")
            empty_p.paragraph_format.space_after = Pt(space_after_pt)
            if empty_p.runs:
                empty_p.runs[0].font.size = Pt(body_pt)
            continue

        for region in regions:
            rtype = str(region.get("type") or "text").lower()
            if rtype == "table":
                rows = region.get("table_data") or []
                if not rows and region.get("content"):
                    rows = [[c.strip() for c in line.split("|")] for line in str(region["content"]).splitlines() if line.strip()]
                if rows:
                    max_cols = max((len(r) for r in rows), default=1)
                    tbl = word_doc.add_table(rows=len(rows), cols=max_cols)
                    tbl.style = "Table Grid"
                    for r_idx, row in enumerate(rows):
                        for c_idx in range(max_cols):
                            cell = tbl.cell(r_idx, c_idx)
                            cell.text = str(row[c_idx]) if c_idx < len(row) else ""
                            for cp in cell.paragraphs:
                                cp.paragraph_format.space_before = Pt(0)
                                cp.paragraph_format.space_after = Pt(0)
                                cp.paragraph_format.line_spacing = 1.05
                                for run in cp.runs:
                                    run.font.size = Pt(table_pt)
                                    if r_idx == 0:
                                        run.bold = True
                    spacer = word_doc.add_paragraph("")
                    spacer.paragraph_format.space_before = Pt(0)
                    spacer.paragraph_format.space_after = Pt(max(0.5, space_after_pt))
                continue

            text = str(region.get("content") or "").strip()
            if not text:
                continue
            if rtype == "figure" and re.search(r"<img\b|<div\b", text, re.I) and not re.sub(r"<[^>]+>", "", text).strip():
                fig_p = word_doc.add_paragraph("[Figure / Image]")
                fig_p.paragraph_format.space_after = Pt(space_after_pt)
                if fig_p.runs:
                    fig_p.runs[0].font.size = Pt(body_pt)
                continue
            if rtype in ("title", "doc_title", "paragraph_title"):
                heading_text = re.sub(r"^#+\s*", "", text)
                t_heading = word_doc.add_heading(heading_text or text, level=3)
                t_heading.paragraph_format.space_before = Pt(1.0)
                t_heading.paragraph_format.space_after = Pt(max(1.0, space_after_pt))
                if t_heading.runs:
                    t_heading.runs[0].font.size = Pt(min(11.0, body_pt + 0.5))
            else:
                for para in text.split("\n\n"):
                    clean_para = para.strip()
                    if clean_para:
                        p = word_doc.add_paragraph(clean_para)
                        p.paragraph_format.space_before = Pt(0)
                        p.paragraph_format.space_after = Pt(space_after_pt)
                        p.paragraph_format.line_spacing = 1.08
                        for run in p.runs:
                            run.font.size = Pt(body_pt)

    word_doc.save(str(docx_path))
    return docx_path


def _render_html_to_pdf_via_chromium(html_content: str, pdf_path: Path, expected_pages: int = 0) -> bool:
    """Render HTML to PDF using Chromium for accurate Indic/Unicode shaping and 1-to-1 page fitting."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_page()
                page.set_content(html_content, wait_until="load")
                # Scale down any oversized single-page section so each input page fits on exactly 1 A4 page.
                page.evaluate(
                    """() => {
                        const targetHeightPx = 1040; // ~275mm at 96dpi inside 10mm A4 vertical margins
                        const sections = Array.from(document.querySelectorAll('.report-page'));
                        for (const sec of sections) {
                            const h = sec.scrollHeight;
                            if (h > targetHeightPx) {
                                const ratio = Math.max(0.28, targetHeightPx / h * 0.96);
                                sec.style.zoom = String(ratio);
                            }
                        }
                    }"""
                )
                page.pdf(
                    path=str(pdf_path),
                    format="A4",
                    print_background=True,
                    margin={"top": "10mm", "right": "10mm", "bottom": "10mm", "left": "10mm"},
                )
            finally:
                browser.close()
        if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
            return False
        if expected_pages > 0:
            import pymupdf as fitz

            with fitz.open(str(pdf_path)) as chk:
                if len(chk) != expected_pages:
                    return False
        return True
    except Exception:
        return False


def _build_report_html(
    page_blocks: list[str],
    font_family: str,
    font_face_css: str = "",
    *,
    font_size_pt: float = 10.0,
    line_height: float = 1.38,
    paginated: bool = True,
) -> str:
    """Wrap per-page HTML sections with print/Story typography and optional page breaks."""
    table_pt = max(4.5, round(font_size_pt - 0.8, 1))
    page_break_css = (
        "@page{size:A4;margin:10mm}"
        ".report-page{break-after:page;page-break-after:always}"
        ".report-page:last-child{break-after:auto;page-break-after:auto}"
        if paginated
        else ""
    )
    body_html = "".join(
        f"<section class='report-page'>{block}</section>" if paginated else block
        for block in page_blocks
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        f"{font_face_css}"
        f"{page_break_css}"
        f"body{{font-family:{font_family};font-size:{font_size_pt}pt;line-height:{line_height};color:#17213b;margin:0;padding:0}}"
        "h1{font-size:12.5pt;color:#242457;border-bottom:1px solid #cbd3df;padding-bottom:3px;margin:0 0 4px 0}"
        "h2{font-size:11pt;color:#3c33a5;margin:4px 0 4px 0}"
        "h3{font-size:10pt;color:#17213b;margin:4px 0 2px 0}"
        "p{margin:3px 0}"
        f"table{{border-collapse:collapse;width:100%;margin:5px 0;font-size:{table_pt}pt}}"
        "th,td{border:1px solid #cbd3df;padding:3px 5px;text-align:left;vertical-align:top}"
        "th{background:#eef2ff;font-weight:bold}"
        "</style></head><body>" + body_html + "</body></html>"
    )


def _page_sections_html(page: dict, page_no: int) -> str:
    parts = [f"<h2>Page {page_no}</h2>"]
    regions = page.get("regions", [])
    if not regions:
        parts.append("<p><em>No content extracted on this page.</em></p>")
        return "".join(parts)

    for region in regions:
        rtype = str(region.get("type") or "text").lower()
        if rtype == "table":
            tbl_html = region.get("table_html") or rows_to_html(region.get("table_data") or [])
            if tbl_html:
                parts.append(tbl_html)
            elif region.get("content"):
                parts.append(f"<pre>{html.escape(str(region['content']))}</pre>")
            continue

        text = str(region.get("content") or "").strip()
        if not text:
            continue
        if rtype == "figure" and re.search(r"<img\b|<div\b", text, re.I) and not re.sub(r"<[^>]+>", "", text).strip():
            parts.append("<p><em>[Figure / Image]</em></p>")
            continue
        if rtype in ("title", "doc_title", "paragraph_title"):
            clean_title = re.sub(r"^#+\s*", "", text)
            parts.append(f"<h3>{html.escape(clean_title or text)}</h3>")
        else:
            for para in text.split("\n\n"):
                clean_para = para.strip()
                if clean_para:
                    parts.append(f"<p>{html.escape(clean_para).replace(chr(10), '<br/>')}</p>")
    return "".join(parts)


def _fit_story_block_to_single_a4_pdf(
    fitz,
    page_block: str,
    font_family: str,
    font_face_css: str,
    archive,
) -> bytes:
    """Render one input page block into exactly 1 searchable vector A4 PDF page."""
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (28, 28, -28, -28)
    for font_pt, line_h in (
        (10.0, 1.38),
        (9.0, 1.30),
        (8.2, 1.24),
        (7.4, 1.20),
        (6.6, 1.16),
        (5.8, 1.12),
        (5.0, 1.10),
    ):
        single_html = _build_report_html(
            [page_block],
            font_family,
            font_face_css,
            font_size_pt=font_pt,
            line_height=line_h,
            paginated=False,
        )
        story = fitz.Story(single_html, archive=archive) if archive is not None else fitz.Story(single_html)
        more, _ = story.place(where)
        if not more:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                writer = fitz.DocumentWriter(str(tmp_path))
                try:
                    dev = writer.begin_page(mediabox)
                    story.place(where)
                    story.draw(dev, None)
                    writer.end_page()
                finally:
                    writer.close()
                    del writer
                return tmp_path.read_bytes()
            finally:
                tmp_path.unlink(missing_ok=True)

    # Extreme overflow fallback: render onto a taller virtual page, then vector-fit onto 1 A4 page.
    fallback_html = _build_report_html(
        [page_block],
        font_family,
        font_face_css,
        font_size_pt=5.0,
        line_height=1.10,
        paginated=False,
    )
    tall_h = mediabox.height * 4.0
    tall_box = fitz.Rect(0, 0, mediabox.width, tall_h)
    tall_where = tall_box + (28, 28, -28, -28)
    story = fitz.Story(fallback_html, archive=archive) if archive is not None else fitz.Story(fallback_html)
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        writer = fitz.DocumentWriter(str(tmp_path))
        try:
            dev = writer.begin_page(tall_box)
            story.place(tall_where)
            story.draw(dev, None)
            writer.end_page()
        finally:
            writer.close()
            del writer
        with fitz.open(str(tmp_path)) as src_doc:
            out_doc = fitz.open()
            try:
                out_page = out_doc.new_page(width=mediabox.width, height=mediabox.height)
                out_page.show_pdf_page(mediabox, src_doc, 0, keep_proportion=True)
                return out_doc.tobytes()
            finally:
                out_doc.close()
    finally:
        tmp_path.unlink(missing_ok=True)


def export_document_to_pdf_report(document: dict, pdf_path: Path) -> Path:
    """Export extracted text and tables to a searchable PDF (.pdf) report with 1 output page per input page."""
    import pymupdf as fitz

    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    filename = html.escape(str(document.get("filename") or "document.pdf"))
    pages = document.get("pages", [])
    header_parts = [f"<h1>Extracted Document: {filename}</h1>"]
    trans = document.get("translation")
    if isinstance(trans, dict) and trans.get("target_language"):
        src_lbl = html.escape(str(trans.get("source_language_name") or trans.get("source_language") or "auto"))
        tgt_lbl = html.escape(str(trans.get("target_language_name") or trans.get("target_language")))
        eng_lbl = html.escape(str(trans.get("engine") or "offline"))
        header_parts.append(f"<p style='color:#4b3cbd;font-size:8.5pt;margin:0 0 4px 0'><b>Translation:</b> {src_lbl} &rarr; {tgt_lbl} ({eng_lbl})</p>")
    banner_html = "".join(header_parts)

    page_blocks: list[str] = []
    if not pages:
        page_blocks.append(banner_html + "<p><em>No content extracted.</em></p>")
    else:
        for idx, page in enumerate(pages):
            block = _page_sections_html(page, page.get("page_number", idx + 1))
            if idx == 0:
                block = banner_html + block
            page_blocks.append(block)

    needs_unicode_font = _document_needs_unicode_font(pages)
    if needs_unicode_font:
        chromium_html = _build_report_html(page_blocks, "'Nirmala UI','Segoe UI',Arial,sans-serif", paginated=True)
        if _render_html_to_pdf_via_chromium(chromium_html, pdf_path, expected_pages=len(page_blocks)):
            return pdf_path

    font_path = _find_unicode_font_path(prefer_non_latin=True) if needs_unicode_font else None
    font_face_css = ""
    font_family = "sans-serif"
    archive = None
    if font_path is not None:
        try:
            archive = fitz.Archive(str(font_path.parent))
            safe_font_name = font_path.name.replace("'", "")
            font_face_css = f"@font-face{{font-family:ReportUnicode;src:url('{safe_font_name}');}}"
            font_family = "ReportUnicode,sans-serif"
        except Exception:
            archive = None

    final_doc = fitz.open()
    try:
        for page_block in page_blocks:
            one_page_bytes = _fit_story_block_to_single_a4_pdf(
                fitz, page_block, font_family, font_face_css, archive
            )
            with fitz.open(stream=one_page_bytes, filetype="pdf") as one_page_doc:
                final_doc.insert_pdf(one_page_doc)
        final_doc.save(str(pdf_path), deflate=True)
    finally:
        final_doc.close()
    return pdf_path
