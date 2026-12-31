"""Text, structured JSON, HTML gallery, PNG, Playwright screenshot, and Excel exporters."""
from __future__ import annotations

import html
import logging
import math
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

from layout_sort import package_version, regions_to_text, rows_to_html
from vlm_server import get_active_vl_backend

logger = logging.getLogger(__name__)
_MAX_CHROMIUM_PDF_PAGES = 200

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
table.ocr-table {{ width:100%; table-layout:fixed; border-collapse:collapse; margin:12px 0 24px; background:white; }}
table.ocr-table th, table.ocr-table td {{ border:1px solid #cbd3df; padding:11px 13px; text-align:left; vertical-align:top; word-wrap:break-word; overflow-wrap:anywhere; }}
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


def _compute_col_width_fractions(
    rows: list,
    col_count: int,
    hint_widths: list | tuple | None = None,
) -> list[float]:
    """Return positive normalized column width fractions summing to 1.0."""
    if col_count <= 0:
        return []
    if isinstance(hint_widths, (list, tuple)) and len(hint_widths) == col_count:
        cleaned: list[float] = []
        valid = True
        for val in hint_widths:
            try:
                f = float(val)
            except (TypeError, ValueError):
                valid = False
                break
            if not math.isfinite(f) or f <= 0:
                valid = False
                break
            cleaned.append(f)
        if valid and sum(cleaned) > 0:
            total = sum(cleaned)
            return [w / total for w in cleaned]

    # Fall back to content-proportional weights with a sensible minimum so narrow columns stay legible.
    weights = [4.0] * col_count
    for row in rows or []:
        if not isinstance(row, (list, tuple)):
            continue
        for c_idx in range(min(col_count, len(row))):
            text = str(row[c_idx] or "")
            longest_line = max((len(ln.strip()) for ln in text.splitlines()), default=0)
            weights[c_idx] = max(weights[c_idx], min(48.0, float(longest_line) + 2.0))
    total = sum(weights)
    fracs = [w / total for w in weights]
    floor = min(0.07, 0.5 / col_count)
    floored = [max(floor, f) for f in fracs]
    f_total = sum(floored)
    return [f / f_total for f in floored]


def _inject_colgroup_html(table_html: str, col_fracs: list[float]) -> str:
    """Inject `<colgroup>` proportional widths right after `<table ...>` if not already present."""
    if not table_html or not col_fracs or re.search(r"<colgroup\b", table_html, flags=re.I):
        return table_html
    colgroup = (
        "<colgroup>"
        + "".join(f'<col style="width:{frac * 100:.2f}%">' for frac in col_fracs)
        + "</colgroup>"
    )
    return re.sub(
        r"(<table\b[^>]*>)",
        lambda m: m.group(1) + colgroup,
        table_html,
        count=1,
        flags=re.I,
    )


def _apply_docx_table_layout(tbl, col_twips: list[int]) -> None:
    """Apply fixed table layout, `<w:tblGrid>`, and `<w:tcW>` widths in twips (DXA)."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    total_twips = sum(col_twips)
    tbl.autofit = False
    tbl_el = tbl._tbl
    tbl_pr = tbl_el.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        existing = tbl_pr.find(qn(tag))
        if existing is not None:
            tbl_pr.remove(existing)
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(total_twips))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_w)

    tbl_layout = OxmlElement("w:tblLayout")
    tbl_layout.set(qn("w:type"), "fixed")
    tbl_pr.append(tbl_layout)

    old_grid = tbl_el.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl_el.remove(old_grid)
    new_grid = OxmlElement("w:tblGrid")
    for width_dxa in col_twips:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(width_dxa))
        new_grid.append(grid_col)
    tbl_pr.addnext(new_grid)

    # Set explicit <w:tcW> on every unique <w:tc> respecting <w:gridSpan>.
    for tr in tbl_el.findall(qn("w:tr")):
        col_cursor = 0
        for tc in tr.findall(qn("w:tc")):
            tc_pr = tc.find(qn("w:tcPr"))
            if tc_pr is None:
                tc_pr = OxmlElement("w:tcPr")
                tc.insert(0, tc_pr)
            grid_span_el = tc_pr.find(qn("w:gridSpan"))
            span = int(grid_span_el.get(qn("w:val"), "1")) if grid_span_el is not None else 1
            span = max(1, span)
            span_width = sum(col_twips[col_cursor : col_cursor + span]) or col_twips[-1]
            old_tc_w = tc_pr.find(qn("w:tcW"))
            if old_tc_w is not None:
                tc_pr.remove(old_tc_w)
            tc_w = OxmlElement("w:tcW")
            tc_w.set(qn("w:w"), str(span_width))
            tc_w.set(qn("w:type"), "dxa")
            tc_pr.append(tc_w)
            col_cursor += span


def _find_fallback_chromium_exe() -> Optional[Path]:
    """Locate an already-installed local Playwright Chromium build when revision differs."""
    import os

    roots: list[Path] = []
    env_root = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
    if env_root and env_root != "0":
        roots.append(Path(env_root))
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        roots.append(Path(local_app_data) / "ms-playwright")

    candidates: list[Path] = []
    patterns = (
        "chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe",
        "chromium-*/chrome-win64/chrome.exe",
    )
    for root in roots:
        if not root.is_dir():
            continue
        for pat in patterns:
            candidates.extend(p for p in root.glob(pat) if p.is_file())
    if not candidates:
        return None
    # Prefer headless shell and the newest revision number.
    def _sort_key(p: Path) -> tuple[int, int]:
        is_shell = 1 if "headless_shell" in p.as_posix() else 0
        m = re.search(r"-(\d+)", p.parents[1].name)
        rev = int(m.group(1)) if m else 0
        return (is_shell, rev)

    return max(candidates, key=_sort_key)


def _launch_playwright_chromium(playwright_obj):
    """Launch Playwright Chromium, falling back to any local ms-playwright build if revision drifted."""
    try:
        return playwright_obj.chromium.launch(headless=True)
    except Exception:
        fallback_exe = _find_fallback_chromium_exe()
        if fallback_exe is None:
            raise
        return playwright_obj.chromium.launch(headless=True, executable_path=str(fallback_exe))


def _extract_region_table_for_export(region: dict) -> tuple[list[list[str]], list, bool, str]:
    """Return `(grid, merges, has_header, table_html)` preserving HTML merges & `<br/>` newlines."""
    cand_html = str(region.get("table_html") or "")
    if not cand_html or not re.search(r"<table\b", cand_html, flags=re.I):
        content_str = str(region.get("content") or "")
        if re.search(r"<table\b", content_str, flags=re.I):
            cand_html = content_str
        else:
            cand_html = ""
    raw_html = cand_html
    if raw_html and _TABLE_EXPORT_AVAILABLE and re.search(r"<table\b", raw_html, flags=re.I):
        try:
            parsed = parse_html_tables(raw_html)
            if parsed and parsed[0].grid:
                ext = parsed[0]
                return ext.grid, ext.merges, bool(ext.has_header), raw_html
        except Exception:
            pass

    rows = region.get("table_data") or []
    if not rows and region.get("content") and not raw_html:
        rows = [
            [c.strip() for c in line.split("|")]
            for line in str(region["content"]).splitlines()
            if line.strip()
        ]
    normalized_rows = [
        [str(c if c is not None else "").replace("\r\n", "\n").replace("\r", "\n") for c in r]
        for r in rows
        if isinstance(r, (list, tuple))
    ]
    if not raw_html and normalized_rows:
        raw_html = rows_to_html(normalized_rows)
    return normalized_rows, [], bool(normalized_rows), raw_html


def write_html_outputs(documents, out_dir, *, render_pngs: bool = True):
    table_dir = out_dir / "table_html"
    table_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for doc in documents:
        for page in doc["pages"]:
            for region in page["regions"]:
                if region["type"] != "table":
                    continue
                grid, _merges, _has_hdr, table_html = _extract_region_table_for_export(region)
                if not table_html:
                    continue
                n_cols = max((len(r) for r in grid), default=0)
                if n_cols > 0:
                    col_fracs = _compute_col_width_fractions(grid, n_cols, region.get("col_widths"))
                    table_html = _inject_colgroup_html(table_html, col_fracs)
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

                png_name = f"table_render_{stem}_p{pg:02d}_r{rid}.png"
                png_path = table_dir / png_name
                if render_pngs:
                    rows = region.get("table_data") or []
                    rendered = render_table_to_png(rows, png_path, title=title)
                    region["table_png"] = str(png_path) if rendered else None
                    entries.append((title, filename, table_html, png_name if rendered else None))
                else:
                    # Caller (api.py) generates Chromium screenshots right after, with Pillow fallback on error.
                    region["table_png"] = None
                    entries.append((title, filename, table_html, png_name))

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
        browser = _launch_playwright_chromium(p)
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


EXPORT_BODY_FONT_PT = 10.0
EXPORT_HEADER_FONT_PT = 12.0


def _set_docx_run_size_pt(run, size_pt: float) -> None:
    """Lock both w:sz and Complex Script w:szCs so Word renders every script at the exact size."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    run.font.size = Pt(size_pt)
    half_pts = str(int(round(size_pt * 2)))
    rpr = run._r.get_or_add_rPr()
    for tag in ("w:sz", "w:szCs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            rpr.append(el)
        el.set(qn("w:val"), half_pts)


def export_document_to_docx(
    document: dict,
    docx_path: Path,
    *,
    justify_text: Optional[bool] = None,
) -> Path:
    """Export an extracted document (text + tables) to Word (.docx) with uniform 10pt body/tables & 12pt headers."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    is_justified = bool(document.get("justify_text", False) if justify_text is None else justify_text)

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

    from docx.oxml.ns import qn

    for style_name, st_pt in (
        ("Normal", EXPORT_BODY_FONT_PT),
        ("Heading 1", EXPORT_HEADER_FONT_PT),
        ("Heading 2", EXPORT_HEADER_FONT_PT),
        ("Heading 3", EXPORT_HEADER_FONT_PT),
    ):
        if style_name not in word_doc.styles:
            continue
        st = word_doc.styles[style_name]
        st.font.name = doc_font_name
        st.font.size = Pt(st_pt)
        if style_name == "Normal":
            st.paragraph_format.space_before = Pt(0)
            st.paragraph_format.space_after = Pt(3)
            st.paragraph_format.line_spacing = 1.12
        rpr = st.element.get_or_add_rPr()
        if needs_unicode_font:
            rfonts = rpr.find(qn("w:rFonts"))
            if rfonts is None:
                rfonts = rpr.makeelement(qn("w:rFonts"), {})
                rpr.append(rfonts)
            rfonts.set(qn("w:ascii"), "Nirmala UI")
            rfonts.set(qn("w:hAnsi"), "Nirmala UI")
            rfonts.set(qn("w:cs"), "Nirmala UI")
        half_pts = str(int(round(st_pt * 2)))
        for tag in ("w:sz", "w:szCs"):
            el = rpr.find(qn(tag))
            if el is None:
                el = rpr.makeelement(qn(tag), {})
                rpr.append(el)
            el.set(qn("w:val"), half_pts)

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
        for run in h.runs:
            _set_docx_run_size_pt(run, EXPORT_HEADER_FONT_PT)
        meta_parts = [f"Pages processed: {document.get('page_count', len(pages))}"]
        if trans_line:
            meta_parts.append(trans_line)
        meta_p = word_doc.add_paragraph(" | ".join(meta_parts))
        meta_p.paragraph_format.space_before = Pt(0)
        meta_p.paragraph_format.space_after = Pt(4)
        for run in meta_p.runs:
            _set_docx_run_size_pt(run, EXPORT_BODY_FONT_PT)

    body_pt = EXPORT_BODY_FONT_PT
    table_pt = EXPORT_BODY_FONT_PT
    space_after_pt = 4.0

    if not pages:
        _add_doc_banner()
        empty_doc_p = word_doc.add_paragraph("No content extracted.")
        for run in empty_doc_p.runs:
            _set_docx_run_size_pt(run, body_pt)
        word_doc.save(str(docx_path))
        return docx_path

    for page_idx, page in enumerate(pages):
        if page_idx > 0:
            word_doc.add_page_break()
        else:
            _add_doc_banner()

        page_no = page.get("page_number", page_idx + 1)
        page_heading = word_doc.add_heading(f"Page {page_no}", level=2)
        page_heading.paragraph_format.space_before = Pt(0)
        page_heading.paragraph_format.space_after = Pt(space_after_pt)
        for run in page_heading.runs:
            _set_docx_run_size_pt(run, EXPORT_HEADER_FONT_PT)

        regions = page.get("regions", [])
        if not regions:
            empty_p = word_doc.add_paragraph("No content extracted on this page.")
            empty_p.paragraph_format.space_after = Pt(space_after_pt)
            for run in empty_p.runs:
                _set_docx_run_size_pt(run, body_pt)
            continue

        for region in regions:
            rtype = str(region.get("type") or "text").lower()
            if rtype == "table":
                rows, merges, has_header, _tbl_html = _extract_region_table_for_export(region)
                if rows:
                    max_cols = max((len(r) for r in rows), default=1)
                    tbl = word_doc.add_table(rows=len(rows), cols=max_cols)
                    tbl.style = "Table Grid"

                    # Cache flat cell grid once; tbl.cell(r, c) rescans the XML table on every call (O(R^2*C^2)).
                    from docx.table import _Cell

                    trs = list(tbl._tbl.tr_lst)
                    row_cells = [list(tr.tc_lst) for tr in trs]
                    # Populate unmerged cells directly via XML <w:tc> elements in O(R*C).
                    for r_idx, row in enumerate(rows):
                        tcs = row_cells[r_idx]
                        for c_idx in range(min(max_cols, len(tcs))):
                            _Cell(tcs[c_idx], tbl).text = str(row[c_idx]) if c_idx < len(row) else ""

                    if any(m.is_merged for m in merges):
                        flat_cells = tbl._cells
                        for m in merges:
                            if not m.is_merged:
                                continue
                            r0, c0 = m.start_row - 1, m.start_col - 1
                            r1, c1 = min(m.end_row - 1, len(rows) - 1), min(m.end_col - 1, max_cols - 1)
                            if r0 < 0 or c0 < 0 or r1 < r0 or c1 < c0:
                                continue
                            try:
                                target_cell = flat_cells[r0 * max_cols + c0].merge(
                                    flat_cells[r1 * max_cols + c1]
                                )
                                # Assign text after merge so empty covered cells do not append extra newlines.
                                target_cell.text = str(m.value or "")
                            except Exception:
                                continue

                    # Format every unique cell XML element directly in O(R*C) (preserves Unicode w:cs & multi-line text).
                    seen_tcs: set[int] = set()
                    for r_idx, tr in enumerate(tbl._tbl.tr_lst):
                        is_header_row = has_header and r_idx == 0
                        for tc in tr.tc_lst:
                            tc_id = id(tc)
                            if tc_id in seen_tcs:
                                continue
                            seen_tcs.add(tc_id)
                            cell = _Cell(tc, tbl)
                            for cp in cell.paragraphs:
                                cp.paragraph_format.space_before = Pt(0)
                                cp.paragraph_format.space_after = Pt(0)
                                cp.paragraph_format.line_spacing = 1.05
                                for run in cp.runs:
                                    run.font.name = doc_font_name
                                    _set_docx_run_size_pt(run, table_pt)
                                    if is_header_row:
                                        run.bold = True

                    col_fracs = _compute_col_width_fractions(rows, max_cols, region.get("col_widths"))
                    total_twips = 10325  # Printable A4 width: (8.27 - 0.55 - 0.55) * 1440 twips
                    col_twips = [max(360, int(round(f * total_twips))) for f in col_fracs]
                    if col_twips:
                        col_twips[-1] += total_twips - sum(col_twips)
                        _apply_docx_table_layout(tbl, col_twips)

                    spacer = word_doc.add_paragraph("")
                    spacer.paragraph_format.space_before = Pt(0)
                    spacer.paragraph_format.space_after = Pt(2.0)
                continue

            text = str(region.get("content") or "").strip()
            if not text:
                continue
            if rtype == "figure" and re.search(r"<img\b|<div\b", text, re.I) and not re.sub(r"<[^>]+>", "", text).strip():
                fig_p = word_doc.add_paragraph("[Figure / Image]")
                fig_p.paragraph_format.space_after = Pt(space_after_pt)
                for run in fig_p.runs:
                    _set_docx_run_size_pt(run, body_pt)
                continue
            if rtype in ("title", "doc_title", "paragraph_title"):
                heading_text = re.sub(r"^#+\s*", "", text)
                t_heading = word_doc.add_heading(heading_text or text, level=3)
                t_heading.paragraph_format.space_before = Pt(2.0)
                t_heading.paragraph_format.space_after = Pt(space_after_pt)
                for run in t_heading.runs:
                    _set_docx_run_size_pt(run, EXPORT_HEADER_FONT_PT)
            else:
                for para in text.split("\n\n"):
                    clean_para = para.strip()
                    if clean_para:
                        p = word_doc.add_paragraph(clean_para)
                        p.paragraph_format.space_before = Pt(0)
                        p.paragraph_format.space_after = Pt(space_after_pt)
                        p.paragraph_format.line_spacing = 1.12
                        if is_justified:
                            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                        for run in p.runs:
                            _set_docx_run_size_pt(run, body_pt)

    word_doc.save(str(docx_path))
    return docx_path


def _render_html_to_pdf_via_chromium(html_content: str, pdf_path: Path) -> bool:
    """Render HTML to PDF using Chromium for accurate Indic/Unicode shaping at fixed 10pt/12pt sizes."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        logger.info("Playwright is unavailable; using the PyMuPDF PDF report fallback: %s", exc)
        return False

    try:
        with sync_playwright() as p:
            browser = _launch_playwright_chromium(p)
            try:
                page = browser.new_page()
                page.set_content(html_content, wait_until="load")
                page.pdf(
                    path=str(pdf_path),
                    format="A4",
                    print_background=True,
                    margin={"top": "10mm", "right": "10mm", "bottom": "10mm", "left": "10mm"},
                )
            finally:
                browser.close()
        return pdf_path.is_file() and pdf_path.stat().st_size > 0
    except Exception as exc:
        logger.warning("Chromium PDF rendering failed; using the PyMuPDF report fallback: %s", exc)
        return False


def _build_report_html(
    page_blocks: list[str],
    font_family: str,
    font_face_css: str = "",
    *,
    font_size_pt: float = EXPORT_BODY_FONT_PT,
    line_height: float = 1.32,
    paginated: bool = True,
    justify_text: bool = False,
) -> str:
    """Wrap per-page HTML sections with uniform 10pt body/tables and 12pt headers."""
    table_pt = font_size_pt
    justify_css = (
        "p.body-text{text-align:justify;text-justify:inter-word;text-align-last:left;hyphens:auto}"
        if justify_text
        else ""
    )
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
        f"h1{{font-size:{EXPORT_HEADER_FONT_PT}pt;color:#242457;border-bottom:1px solid #cbd3df;padding-bottom:3px;margin:0 0 4px 0}}"
        f"h2{{font-size:{EXPORT_HEADER_FONT_PT}pt;color:#3c33a5;margin:4px 0 4px 0}}"
        f"h3{{font-size:{EXPORT_HEADER_FONT_PT}pt;color:#17213b;margin:4px 0 2px 0}}"
        "p{margin:3px 0}"
        f"{justify_css}"
        f"table{{border-collapse:collapse;table-layout:fixed;width:100%;margin:5px 0;font-size:{table_pt}pt}}"
        "th,td{border:1px solid #cbd3df;padding:2px 4px;text-align:left;vertical-align:top;word-wrap:break-word;overflow-wrap:anywhere}"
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
            grid, _merges, _has_hdr, tbl_html = _extract_region_table_for_export(region)
            if tbl_html:
                n_cols = max((len(r) for r in grid), default=0)
                if n_cols > 0:
                    col_fracs = _compute_col_width_fractions(grid, n_cols, region.get("col_widths"))
                    tbl_html = _inject_colgroup_html(tbl_html, col_fracs)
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
                    parts.append(f"<p class='body-text'>{html.escape(clean_para).replace(chr(10), '<br/>')}</p>")
    return "".join(parts)


def export_document_to_pdf_report(
    document: dict,
    pdf_path: Path,
    *,
    justify_text: Optional[bool] = None,
) -> Path:
    """Export extracted text and tables to a searchable PDF (.pdf) report with uniform 10pt/12pt sizes."""
    import pymupdf as fitz

    is_justified = bool(document.get("justify_text", False) if justify_text is None else justify_text)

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
        header_parts.append(
            f"<p style='color:#4b3cbd;font-size:{EXPORT_BODY_FONT_PT}pt;margin:0 0 4px 0'>"
            f"<b>Translation:</b> {src_lbl} &rarr; {tgt_lbl} ({eng_lbl})</p>"
        )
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
    if needs_unicode_font and len(page_blocks) <= _MAX_CHROMIUM_PDF_PAGES:
        chromium_html = _build_report_html(
            page_blocks,
            "'Nirmala UI','Segoe UI',Arial,sans-serif",
            paginated=True,
            justify_text=is_justified,
        )
        if _render_html_to_pdf_via_chromium(chromium_html, pdf_path):
            return pdf_path
    elif needs_unicode_font:
        logger.info(
            "Using the PyMuPDF PDF report fallback for %s pages to avoid high Chromium memory use.",
            len(page_blocks),
        )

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

    with tempfile.NamedTemporaryFile(
        suffix=".pdf",
        dir=pdf_path.parent,
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        writer = fitz.DocumentWriter(str(tmp_path))
        try:
            mediabox = fitz.paper_rect("a4")
            where = mediabox + (28, 28, -28, -28)
            for page_block in page_blocks:
                block_html = _build_report_html(
                    [page_block],
                    font_family,
                    font_face_css,
                    font_size_pt=EXPORT_BODY_FONT_PT,
                    line_height=1.32,
                    paginated=False,
                    justify_text=is_justified,
                )
                story = fitz.Story(block_html, archive=archive) if archive is not None else fitz.Story(block_html)
                more = 1
                while more:
                    dev = writer.begin_page(mediabox)
                    more, _ = story.place(where)
                    story.draw(dev, None)
                    writer.end_page()
        finally:
            writer.close()
            del writer
        tmp_path.replace(pdf_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return pdf_path
