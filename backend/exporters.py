"""Text, structured JSON, HTML gallery, PNG, Playwright screenshot, and Excel exporters."""
from __future__ import annotations

import html
import math
import os
import re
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
    vl_backend = "paddleocr-mr-cpu" if run_engine == "marathi" else get_active_vl_backend()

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


def export_document_to_docx(document: dict, docx_path: Path) -> Path:
    """Export an extracted document (text + tables) to a Word (.docx) file."""
    from docx import Document
    from docx.shared import Pt

    docx_path = Path(docx_path)
    docx_path.parent.mkdir(parents=True, exist_ok=True)

    word_doc = Document()
    filename = str(document.get("filename") or "document.pdf")
    pages = document.get("pages", [])

    needs_unicode_font = _document_needs_unicode_font(pages)
    doc_font_name = "Nirmala UI" if needs_unicode_font else "Calibri"

    normal_style = word_doc.styles["Normal"]
    normal_style.font.name = doc_font_name
    normal_style.font.size = Pt(11)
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

    word_doc.add_heading(f"Extracted Document: {filename}", level=1)
    word_doc.add_paragraph(f"Pages processed: {document.get('page_count', len(pages))}")
    trans = document.get("translation")
    if isinstance(trans, dict) and trans.get("target_language"):
        src_lbl = trans.get("source_language_name") or trans.get("source_language") or "auto"
        tgt_lbl = trans.get("target_language_name") or trans.get("target_language")
        word_doc.add_paragraph(f"Translation: {src_lbl} -> {tgt_lbl} ({trans.get('engine') or 'offline'})")

    for page in pages:
        page_no = page.get("page_number", 1)
        word_doc.add_heading(f"Page {page_no}", level=2)
        regions = page.get("regions", [])
        if not regions:
            word_doc.add_paragraph("No content extracted on this page.")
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
                            if r_idx == 0 and cell.paragraphs and cell.paragraphs[0].runs:
                                cell.paragraphs[0].runs[0].bold = True
                    word_doc.add_paragraph("")
                continue

            text = str(region.get("content") or "").strip()
            if not text:
                continue
            if rtype == "figure" and re.search(r"<img\b|<div\b", text, re.I) and not re.sub(r"<[^>]+>", "", text).strip():
                word_doc.add_paragraph("[Figure / Image]")
                continue
            if rtype in ("title", "doc_title", "paragraph_title"):
                heading_text = re.sub(r"^#+\s*", "", text)
                word_doc.add_heading(heading_text or text, level=3)
            else:
                for para in text.split("\n\n"):
                    clean_para = para.strip()
                    if clean_para:
                        word_doc.add_paragraph(clean_para)

    word_doc.save(str(docx_path))
    return docx_path


def _render_html_to_pdf_via_chromium(html_content: str, pdf_path: Path) -> bool:
    """Render HTML to PDF using Chromium for accurate Indic/Unicode shaping and searchable ToUnicode maps."""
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
                page.pdf(
                    path=str(pdf_path),
                    format="A4",
                    print_background=True,
                    margin={"top": "14mm", "right": "14mm", "bottom": "14mm", "left": "14mm"},
                )
            finally:
                browser.close()
        return pdf_path.is_file() and pdf_path.stat().st_size > 0
    except Exception:
        return False


def _build_report_html(sections: list[str], font_family: str, font_face_css: str = "") -> str:
    """Wrap report HTML sections with print/Story typography and table styles."""
    return (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        f"{font_face_css}"
        f"body{{font-family:{font_family};font-size:10.5pt;line-height:1.45;color:#17213b}}"
        "h1{font-size:15pt;color:#242457;border-bottom:1px solid #cbd3df;padding-bottom:6px}"
        "h2{font-size:12.5pt;color:#3c33a5;margin-top:16px}"
        "h3{font-size:11pt;color:#17213b;margin-top:10px}"
        "p{margin:6px 0}"
        "table{border-collapse:collapse;width:100%;margin:10px 0;font-size:9.5pt}"
        "th,td{border:1px solid #cbd3df;padding:5px 7px;text-align:left;vertical-align:top}"
        "th{background:#eef2ff;font-weight:bold}"
        "</style></head><body>" + "".join(sections) + "</body></html>"
    )


def export_document_to_pdf_report(document: dict, pdf_path: Path) -> Path:
    """Export extracted text and tables to a searchable PDF (.pdf) report."""
    import pymupdf as fitz

    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    filename = html.escape(str(document.get("filename") or "document.pdf"))
    pages = document.get("pages", [])
    sections = [f"<h1>Extracted Document: {filename}</h1>"]
    trans = document.get("translation")
    if isinstance(trans, dict) and trans.get("target_language"):
        src_lbl = html.escape(str(trans.get("source_language_name") or trans.get("source_language") or "auto"))
        tgt_lbl = html.escape(str(trans.get("target_language_name") or trans.get("target_language")))
        eng_lbl = html.escape(str(trans.get("engine") or "offline"))
        sections.append(f"<p style='color:#4b3cbd;font-size:9.5pt'><b>Translation:</b> {src_lbl} &rarr; {tgt_lbl} ({eng_lbl})</p>")

    for page in pages:
        page_no = page.get("page_number", 1)
        sections.append(f"<h2>Page {page_no}</h2>")
        regions = page.get("regions", [])
        if not regions:
            sections.append("<p><em>No content extracted on this page.</em></p>")
            continue

        for region in regions:
            rtype = str(region.get("type") or "text").lower()
            if rtype == "table":
                tbl_html = region.get("table_html") or rows_to_html(region.get("table_data") or [])
                if tbl_html:
                    sections.append(tbl_html)
                elif region.get("content"):
                    sections.append(f"<pre>{html.escape(str(region['content']))}</pre>")
                continue

            text = str(region.get("content") or "").strip()
            if not text:
                continue
            if rtype == "figure" and re.search(r"<img\b|<div\b", text, re.I) and not re.sub(r"<[^>]+>", "", text).strip():
                sections.append("<p><em>[Figure / Image]</em></p>")
                continue
            if rtype in ("title", "doc_title", "paragraph_title"):
                clean_title = re.sub(r"^#+\s*", "", text)
                sections.append(f"<h3>{html.escape(clean_title or text)}</h3>")
            else:
                for para in text.split("\n\n"):
                    clean_para = para.strip()
                    if clean_para:
                        sections.append(f"<p>{html.escape(clean_para).replace(chr(10), '<br/>')}</p>")

    needs_unicode_font = _document_needs_unicode_font(pages)
    if needs_unicode_font:
        chromium_html = _build_report_html(sections, "'Nirmala UI','Segoe UI',Arial,sans-serif")
        if _render_html_to_pdf_via_chromium(chromium_html, pdf_path):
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

    story_html = _build_report_html(sections, font_family, font_face_css)

    story = fitz.Story(story_html, archive=archive) if archive is not None else fitz.Story(story_html)
    writer = fitz.DocumentWriter(str(pdf_path))
    try:
        mediabox = fitz.paper_rect("a4")
        where = mediabox + (36, 36, -36, -36)
        more = True
        while more:
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev, None)
            writer.end_page()
    finally:
        writer.close()
        del writer
    return pdf_path
