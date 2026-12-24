"""Offline tests for deterministic OpenCV physical grid-table detection & cell-by-cell OCR."""
from __future__ import annotations

import re
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import openpyxl
import pymupdf as fitz

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import exporters
import grid_table_ocr as gto
import layout_sort
import pdf_to_images as pti
from table_export.excel_exporter import export_tables_to_excel
from table_export.html_parser import parse_html_tables
from table_export.table_merger import PageTable


def _make_merged_grid_image() -> np.ndarray:
    """Create a 3-col x 4-row bordered table with colspan=2 on header (r=0, c=1..2) & rowspan=2 (r=1..2, c=0) + blank cell."""
    img = np.full((520, 760, 3), 255, dtype=np.uint8)
    xs = [60, 220, 480, 700]
    ys = [60, 140, 260, 380, 480]

    # Outer border
    cv2.rectangle(img, (xs[0], ys[0]), (xs[-1], ys[-1]), (25, 25, 25), 2)
    # Full horizontal rules
    for y in ys[1:-1]:
        if y == ys[2]:
            # Leave gap in col 0 (xs[0]..xs[1]) for rowspan=2 merge across rows 1..2!
            cv2.line(img, (xs[1], y), (xs[-1], y), (25, 25, 25), 2)
        else:
            cv2.line(img, (xs[0], y), (xs[-1], y), (25, 25, 25), 2)
    # Vertical rules
    cv2.line(img, (xs[1], ys[0]), (xs[1], ys[-1]), (25, 25, 25), 2)
    # Leave gap in row 0 (ys[0]..ys[1]) at xs[2] for colspan=2 header across cols 1..2!
    cv2.line(img, (xs[2], ys[1]), (xs[2], ys[-1]), (25, 25, 25), 2)

    # Cell text (leave row 3 col 1 blank to verify 0-call blank skip!)
    cv2.putText(img, "Date", (95, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.putText(img, "Case Details", (340, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.putText(img, "6/7/2000", (78, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    cv2.putText(img, "Notice", (260, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    cv2.putText(img, "3 PM", (520, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    cv2.putText(img, "Adjourned", (255, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    cv2.putText(img, "18/8/2000", (505, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    cv2.putText(img, "3/10", (95, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    # Row 3 col 1 intentionally blank; row 3 col 2 has ink (test review flagging if OCR returns "")
    cv2.putText(img, "197/0", (525, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    return img


def run_tests() -> None:
    print("=" * 60)
    print("RUNNING OPENCV GRID-TABLE OCR TEST SUITE")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1. Corrupt/mock bytes safely return None
        mock_png = tmp_dir / "mock.png"
        mock_png.write_bytes(b"mock image")
        assert gto.detect_physical_table_grid(mock_png) is None
        print("[PASS] Unreadable/mock image bytes safely return None")

        # 2. Ruled notebook paper (horizontal lines + 1 left red margin line, OR plain horizontal lines) -> None
        ruled = np.full((900, 680, 3), 255, dtype=np.uint8)
        cv2.line(ruled, (95, 30), (95, 870), (60, 60, 200), 2)
        for y in range(100, 860, 42):
            cv2.line(ruled, (30, y), (650, y), (190, 190, 190), 1)
        assert gto.detect_physical_table_grid(ruled) is None, "Ruled notebook with red margin must NOT trigger grid OCR"
        ruled_gray_plain = np.full((900, 680, 3), 255, dtype=np.uint8)
        for y in range(100, 860, 42):
            cv2.line(ruled_gray_plain, (30, y), (650, y), (170, 170, 170), 1)
        assert gto.detect_physical_table_grid(ruled_gray_plain) is None
        print("[PASS] Ruled notebook paper (plain & with red margin line) does not trigger grid detection")

        # 2a. Framed ruled notebook (outer left & right page borders + narrow empty left margin + 15 prose rows) -> None
        framed_nb = np.full((960, 820, 3), 255, dtype=np.uint8)
        nb_xs = [45, 115, 765]  # col0 = 70/720 = 9.7% (matches M1.pdf Page 2 [0.086, 0.914]!)
        nb_ys = [80 + i * 50 for i in range(17)]
        for y in nb_ys:
            cv2.line(framed_nb, (nb_xs[0], y), (nb_xs[-1], y), (90, 90, 90), 2)
        for x in nb_xs:
            cv2.line(framed_nb, (x, nb_ys[0]), (x, nb_ys[-1]), (90, 90, 90), 2)
        for r in range(16):
            cv2.putText(framed_nb, "Marathi essay ruled line prose here", (nb_xs[1] + 18, nb_ys[r] + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 25, 25), 2)
        # Single stray tick mark crossing the left margin (must still reject as ruled notebook!)
        cv2.line(framed_nb, (55, nb_ys[4] + 36), (125, nb_ys[4] + 12), (25, 25, 25), 2)
        assert gto.detect_physical_table_grid(framed_nb) is None, "Framed ruled notebook with empty margin must NOT trigger grid OCR"

        # 2a-ii. Real 2-col 10-row Sr.No. | Particulars table (same ~10%/90% width ratio!) MUST still detect
        sr_tbl = np.full((700, 800, 3), 255, dtype=np.uint8)
        sr_xs = [40, 115, 760]
        sr_ys = [60 + i * 52 for i in range(11)]
        for y in sr_ys:
            cv2.line(sr_tbl, (sr_xs[0], y), (sr_xs[-1], y), (25, 25, 25), 2)
        for x in sr_xs:
            cv2.line(sr_tbl, (x, sr_ys[0]), (x, sr_ys[-1]), (25, 25, 25), 2)
        for r in range(10):
            lbl = "No." if r == 0 else str(r)
            cv2.putText(sr_tbl, lbl, (sr_xs[0] + 15, sr_ys[r] + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
            cv2.putText(sr_tbl, f"Item description row number {r} here", (sr_xs[1] + 20, sr_ys[r] + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
        sr_grid = gto.detect_physical_table_grid(sr_tbl)
        assert sr_grid is not None and sr_grid.num_cols == 2 and sr_grid.num_rows == 10, sr_grid

        # 2a-iii. Real 2-col table with narrow rowspan sidebar (no horizontal dividers in col 0) MUST still detect
        rs_tbl = np.full((700, 800, 3), 255, dtype=np.uint8)
        for i, y in enumerate(sr_ys):
            x_start = sr_xs[0] if i in (0, 1, len(sr_ys) - 1) else sr_xs[1]
            cv2.line(rs_tbl, (x_start, y), (sr_xs[-1], y), (25, 25, 25), 2)
        for x in sr_xs:
            cv2.line(rs_tbl, (x, sr_ys[0]), (x, sr_ys[-1]), (25, 25, 25), 2)
        cv2.putText(rs_tbl, "Grp", (sr_xs[0] + 12, sr_ys[4] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
        for r in range(10):
            cv2.putText(rs_tbl, f"Entry line inside rowspan {r}", (sr_xs[1] + 20, sr_ys[r] + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
        rs_grid = gto.detect_physical_table_grid(rs_tbl)
        assert rs_grid is not None and rs_grid.num_cols == 2 and rs_grid.num_rows == 10, rs_grid
        print("[PASS] Framed ruled notebook rejected; real 2-col Sr.No. & rowspan sidebar tables preserved")

        # 2a-iv. Real tilted-edge Marathi ruled notebook (exact reproduction of M1.pdf Page 2) -> None
        marathi_nb_p = Path(
            r"C:\Users\Nilesh Pawar\.gemini\antigravity\brain\868268cb-200f-4aa5-9ef1-1967915ce51e\.user_uploaded\media_1797935279907_5d62910d.jpg"
        )
        if marathi_nb_p.is_file():
            m_img = cv2.imread(str(marathi_nb_p))
            m_img = cv2.resize(m_img, (1020, 1180), interpolation=cv2.INTER_CUBIC)
            cv2.fillPoly(m_img, [np.array([[0, 0], [18, 0], [6, 1180], [0, 1180]])], (40, 40, 40))
            cv2.line(m_img, (960, 0), (960, 1180), (60, 60, 60), 2)
            m_prep, _ = pti.preprocess_adaptive(m_img, preserve_color=True, remove_stamps=True)
            assert gto.detect_physical_table_grid(m_prep) is None, "Tilted-edge Marathi ruled notebook must NOT trigger grid OCR"
            print("[PASS] Tilted-edge Marathi ruled notebook (M1.pdf P2 repro) rejected cleanly")

        # 2a-v. Real 2-col balanced English table (Metric | Value, 6 rows) MUST still detect
        en_2col = np.full((560, 640, 3), 255, dtype=np.uint8)
        ex = [40, 320, 600]
        ey = [40 + i * 75 for i in range(7)]
        for y in ey:
            cv2.line(en_2col, (ex[0], y), (ex[-1], y), (20, 20, 20), 2)
        for x in ex:
            cv2.line(en_2col, (x, ey[0]), (x, ey[-1]), (20, 20, 20), 2)
        for r in range(6):
            cv2.putText(en_2col, f"Metric {r}", (ex[0] + 20, ey[r] + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
            cv2.putText(en_2col, f"{100 + r * 20}%", (ex[1] + 20, ey[r] + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
        en_grid = gto.detect_physical_table_grid(en_2col)
        assert en_grid is not None and en_grid.num_cols == 2 and en_grid.num_rows == 6, en_grid
        print("[PASS] Real 2-col English Metric|Value table preserved")

        # 2b. Real closed 2-column bordered table (3 real vertical lines + 3 horizontal lines) MUST detect
        two_col = np.full((420, 600, 3), 255, dtype=np.uint8)
        cv2.rectangle(two_col, (60, 60), (540, 360), (20, 20, 20), 2)
        cv2.line(two_col, (180, 60), (180, 360), (20, 20, 20), 2)
        cv2.line(two_col, (60, 140), (540, 140), (20, 20, 20), 2)
        cv2.line(two_col, (60, 250), (540, 250), (20, 20, 20), 2)
        two_col_grid = gto.detect_physical_table_grid(two_col)
        assert two_col_grid is not None and two_col_grid.num_cols == 2 and two_col_grid.num_rows == 3
        print("[PASS] Closed 2-column bordered table (3 real vertical borders) detected accurately")

        # 3. Real images (if present in workspace artifacts)
        raw_form_p = Path(
            r"C:\Users\Nilesh Pawar\.gemini\antigravity\brain\868268cb-200f-4aa5-9ef1-1967915ce51e\.user_uploaded\media_1797838233409_cb2e4b10.jpg"
        )
        clean_en_p = Path(
            r"C:\Users\Nilesh Pawar\.gemini\antigravity\brain\868268cb-200f-4aa5-9ef1-1967915ce51e\.user_uploaded\media_1797662806803_17518e0c.jpg"
        )
        if clean_en_p.is_file():
            clean_img = cv2.imread(str(clean_en_p))
            clean_prep, _ = pti.preprocess_adaptive(clean_img, preserve_color=True, remove_stamps=True)
            assert gto.detect_physical_table_grid(clean_img) is None
            assert gto.detect_physical_table_grid(clean_prep) is None
            print("[PASS] Clean English handwriting image does not trigger grid detection")
        if raw_form_p.is_file():
            form_img = cv2.imread(str(raw_form_p))
            form_prep, _ = pti.preprocess_adaptive(form_img, preserve_color=True, remove_stamps=True)
            form_grid = gto.detect_physical_table_grid(form_prep)
            assert form_grid is not None, "Expected physical grid on PROCEEDINGS SHEET"
            assert form_grid.num_cols == 4 and form_grid.num_rows == 2, (form_grid.num_cols, form_grid.num_rows)
            # Header cell c=2 ("Case No...") and c=3 ("Date to which...") MUST NOT be fused together!
            hdr_spans = {(c.col_start, c.col_end) for c in form_grid.cells if c.row_start == 0}
            assert (2, 2) in hdr_spans and (3, 3) in hdr_spans, hdr_spans
            assert 0.40 <= form_grid.col_widths[2] <= 0.48, form_grid.col_widths
            print(f"[PASS] PROCEEDINGS SHEET detected: {form_grid.num_cols}x{form_grid.num_rows}, col_widths={form_grid.col_widths}")

        # 4. Synthetic merged table (colspan=2, rowspan=2, blank skip, upscale, review flag, Step 2 exports)
        merged_img = _make_merged_grid_image()
        merged_png = tmp_dir / "merged_grid.png"
        cv2.imwrite(str(merged_png), merged_img)
        grid = gto.detect_physical_table_grid(merged_png)
        assert grid is not None
        assert grid.num_rows == 4 and grid.num_cols == 3, (grid.num_rows, grid.num_cols)

        spans = {(c.row_start, c.col_start): (c.row_end, c.col_end) for c in grid.cells}
        assert spans[(0, 1)] == (0, 2), f"Expected colspan=2 at (0,1), got {spans}"
        assert spans[(1, 0)] == (2, 0), f"Expected rowspan=2 at (1,0), got {spans}"

        seen_calls: list[tuple[int, int, tuple[int, int]]] = []
        fake_text = {
            (0, 0): "Date",
            (0, 1): "Case Details",
            (1, 0): "6/7/2000\nRowspan",
            (1, 1): "Notice",
            (1, 2): "3 PM",
            (2, 1): "Adjourned",
            (2, 2): "18/8/2000",
            (3, 0): "3/10",
            (3, 2): "",  # simulate failed OCR on ink-bearing cell -> must flag for review!
        }

        def _fake_ocr(crop_path: Path, spec: gto.GridCellSpec) -> str:
            crop_im = cv2.imread(str(crop_path))
            seen_calls.append((spec.row_start, spec.col_start, (crop_im.shape[1], crop_im.shape[0])))
            return fake_text[(spec.row_start, spec.col_start)]

        review_dir = tmp_dir / "review_crops"
        region = gto.ocr_physical_grid_table(
            merged_png,
            grid,
            ocr_cell_fn=_fake_ocr,
            temp_dir=tmp_dir,
            page_number=1,
            engine_label="mock_cell_ocr",
            review_dir=review_dir,
        )
        assert region["has_physical_grid"] is True
        assert region["grid_table_ocr"]["blank_cells_skipped"] == 1
        assert all((r, c) != (3, 1) for r, c, _ in seen_calls), "Blank cell (3,1) must be skipped"
        assert region["grid_table_ocr"]["review_cells"] == 1
        assert region["grid_review_cells"][0]["row"] == 3 and region["grid_review_cells"][0]["column"] == 2
        assert Path(region["grid_review_cells"][0]["crop_png"]).is_file()
        # Small cell crops were upscaled cleanly with 20px border
        assert all(w >= 250 for _, _, (w, _h) in seen_calls), seen_calls

        # Ensure layout_sort preserves has_physical_grid even for 2-column marker+prose tables
        assert layout_sort.table_to_list_text(
            "<table><tr><td>(1)</td><td>Physical grid cell prose</td></tr><tr><td>(2)</td><td>Second row</td></tr></table>",
            [["(1)", "Physical grid cell prose"], ["(2)", "Second row"]],
            has_physical_grid=True,
        ) is None

        # Verify seamless merge replacing fragmented boxes inside grid while keeping outside header
        loose_regions = [
            {"region_id": 0, "type": "title", "bbox": [60, 10, 400, 45], "content": "PROCEEDINGS SHEET"},
            {"region_id": 1, "type": "text", "bbox": [240, 180, 420, 230], "content": "fragmented notice"},
            {"region_id": 2, "type": "text", "bbox": [500, 300, 650, 360], "content": "fragmented date"},
        ]
        merged_regs = gto.merge_grid_table_into_regions(loose_regions, region)
        assert [r["type"] for r in merged_regs] == ["title", "table"]
        assert merged_regs[0]["content"] == "PROCEEDINGS SHEET"

        # Feed straight into Step 2 DOCX, PDF, Excel, and TXT exporters
        doc_obj = {
            "filename": "grid_test.pdf",
            "page_count": 1,
            "pages": [{"page_number": 1, "regions": merged_regs}],
        }
        docx_out = tmp_dir / "grid_out.docx"
        pdf_out = tmp_dir / "grid_out.pdf"
        xlsx_out = tmp_dir / "grid_out.xlsx"
        exporters.export_document_to_docx(doc_obj, docx_out)
        exporters.export_document_to_pdf_report(doc_obj, pdf_out)
        ext_tbl = parse_html_tables(region["table_html"])[0]
        export_tables_to_excel([PageTable(page_number=1, table=ext_tbl, region_id=1)], xlsx_out)

        with zipfile.ZipFile(docx_out) as dz:
            dxml = dz.read("word/document.xml").decode("utf-8", errors="ignore")
            assert 'w:gridSpan w:val="2"' in dxml
            assert "w:vMerge" in dxml
            grid_cols = [int(v) for v in re.findall(r'<w:gridCol w:w="(\d+)"', dxml)]
            assert len(grid_cols) == 3 and grid_cols[1] > grid_cols[2] > grid_cols[0], grid_cols
        wb = openpyxl.load_workbook(xlsx_out)
        ws = wb[wb.sheetnames[0]]
        assert ws["A4"].value == "3/10" and ws["A4"].number_format == "@"
        assert "B1:C1" in {str(r) for r in ws.merged_cells.ranges}
        assert "A2:A3" in {str(r) for r in ws.merged_cells.ranges}
        with fitz.open(str(pdf_out)) as pdf_chk:
            assert len(pdf_chk) == 1
            txt = pdf_chk[0].get_text()
            assert "PROCEEDINGS SHEET" in txt and "Case Details" in txt and "18/8/2000" in txt
        print("[PASS] Merged grid OCR, blank skip, upscale, review crop & Step 2 DOCX/PDF/XLSX exports verified")

        # 5. Digital PDF exact cell clipping
        dig_pdf = tmp_dir / "digital_grid.pdf"
        ddoc = fitz.open()
        dp = ddoc.new_page(width=595, height=842)
        xs_pt = [60, 170, 390, 520]
        ys_pt = [80, 120, 170, 220]
        for y in ys_pt:
            dp.draw_line((xs_pt[0], y), (xs_pt[-1], y), width=1.2)
        for x in xs_pt:
            dp.draw_line((x, ys_pt[0]), (x, ys_pt[-1]), width=1.2)
        vals = [
            ["Date", "Proceedings", "Next Date"],
            ["6/7/2000", "Survey 197/0", "18/8/2000"],
            ["3/10/2000", "Adjourned", "10/11/2000"],
        ]
        for r, row in enumerate(vals):
            for c, val in enumerate(row):
                dp.insert_text((xs_pt[c] + 8, ys_pt[r] + 24), val, fontsize=10)
        ddoc.save(str(dig_pdf))
        ddoc.close()

        with fitz.open(str(dig_pdf)) as dchk:
            pix = dchk[0].get_pixmap(dpi=150, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            dgrid = gto.detect_physical_table_grid(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY))
            assert dgrid is not None and dgrid.num_rows == 3 and dgrid.num_cols == 3
            dreg = gto.extract_digital_grid_table(dchk[0], dgrid, region_id=0)
            assert dreg["table_data"] == vals, dreg["table_data"]
            assert dreg["has_physical_grid"] is True
        print("[PASS] Digital PDF physical grid exact clip extraction verified")

        # 6. Cancellation stops cell-by-cell grid OCR immediately after the active cell (releasing ocr_lock promptly)
        stop_calls = []

        def _stop_after_one(_crop_path: Path, spec: gto.GridCellSpec) -> str:
            stop_calls.append((spec.row_start, spec.col_start))
            return "first"

        cancelled = False
        try:
            gto.ocr_physical_grid_table(
                merged_png,
                grid,
                ocr_cell_fn=_stop_after_one,
                temp_dir=tmp_dir,
                page_number=1,
                cancel_check=lambda: len(stop_calls) >= 1,
            )
        except gto.GridOCRCancelledError:
            cancelled = True
        assert cancelled is True and len(stop_calls) == 1, f"Expected immediate stop after 1 cell, got {stop_calls}"
        print("[PASS] cancel_check aborts grid OCR immediately after active cell")

        # 7. Option A: Dense grid (>16 non-blank cells) uses 1-shot whole-table OCR; live cell_progress_callback fires
        dense = np.full((620, 760, 3), 255, dtype=np.uint8)
        d_xs = [40, 180, 320, 460, 600, 720]
        d_ys = [40, 130, 220, 310, 400, 490, 580]
        for y in d_ys:
            cv2.line(dense, (d_xs[0], y), (d_xs[-1], y), (25, 25, 25), 2)
        for x in d_xs:
            cv2.line(dense, (x, d_ys[0]), (x, d_ys[-1]), (25, 25, 25), 2)
        for r in range(len(d_ys) - 1):
            for c in range(len(d_xs) - 1):
                cv2.putText(dense, f"R{r}C{c}", (d_xs[c] + 15, d_ys[r] + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
        dense_png = tmp_dir / "dense_grid.png"
        cv2.imwrite(str(dense_png), dense)
        dense_grid = gto.detect_physical_table_grid(dense_png)
        assert dense_grid is not None and dense_grid.num_rows == 6 and dense_grid.num_cols == 5

        whole_calls = []
        prog_events = []

        def _fail_cell(_p, _s):
            raise AssertionError("Dense 30-cell grid must NOT invoke cell-by-cell OCR")

        def _mock_whole(crop_path: Path, _g):
            im = cv2.imread(str(crop_path))
            whole_calls.append(im.shape[:2])
            return {
                "type": "table",
                "content": "<table><tr><th>H</th></tr><tr><td>V</td></tr></table>",
                "table_html": "<table><tr><th>H</th></tr><tr><td>V</td></tr></table>",
                "table_data": [["H"], ["V"]],
            }

        dense_reg = gto.ocr_physical_grid_table(
            dense_png,
            dense_grid,
            ocr_cell_fn=_fail_cell,
            ocr_whole_table_fn=_mock_whole,
            temp_dir=tmp_dir,
            page_number=1,
            cell_progress_callback=lambda d, t: prog_events.append((d, t)),
        )
        assert dense_reg is not None and len(whole_calls) == 1
        assert dense_reg["grid_table_ocr"]["mode"] == "whole_table_cap"
        assert dense_reg["grid_table_ocr"]["cells_ocrd"] == 1
        assert dense_reg["has_physical_grid"] is True and len(dense_reg["col_widths"]) == 5
        assert prog_events == [(0, 1), (1, 1)], prog_events

        # Cell-crop cap: tiny cells upscale sharply, huge cells stay bounded (<= 900k px + border)
        tiny_crop = gto._prepare_cell_crop_for_ocr(np.full((40, 120, 3), 255, dtype=np.uint8), border_pad=20)
        assert tiny_crop.shape[1] >= 360
        huge_crop = gto._prepare_cell_crop_for_ocr(np.full((1200, 1000, 3), 255, dtype=np.uint8), border_pad=0)
        assert huge_crop.shape[0] * huge_crop.shape[1] <= 905_000

        # Table-assist scale cap matches IndicOCR native budget (1440px / 1.45M px), small tables stay 2.0x
        import pdf_extractor
        assert pdf_extractor._compute_table_assist_scale(500, 300) == 2.0
        big_scale = pdf_extractor._compute_table_assist_scale(1400, 1400)
        assert 1400 * big_scale <= 1440.1 and (1400 * big_scale) ** 2 <= 1_455_000
        print("[PASS] Option A: 16-cell whole-table cap, 1440px/1.45M px assist cap & live progress verified")

        # 8. Exact trained idp_contract.py prompts (no negative OOD instructions); cell sanitizer catches loops/captions/wrong-script
        import indic_ocr
        assert indic_ocr.INDIC_TEXT_PROMPT.startswith("Transcribe the text in this image.")
        assert indic_ocr.INDIC_TABLE_HTML_PROMPT.startswith("Convert this table image to HTML.")
        assert "Do NOT use" not in indic_ocr.INDIC_PLAIN_TEXT_PROMPT
        t_u, f_u = gto.sanitize_cell_ocr_text(r"$\underline{\hspace{3cm}}$ of Exhibit")
        assert t_u == "of Exhibit" and "stripped_latex_underline" in f_u, (t_u, f_u)
        t_l, f_l = gto.sanitize_cell_ocr_text(r"$$ \frac{1}{3} \frac{1}{4} \frac{1}{5} \frac{1}{6} \frac{1}{7} $$")
        assert t_l == "" and "latex_fraction_loop" in f_l, (t_l, f_l)
        t_b, f_b = gto.sanitize_cell_ocr_text("[Blank] [Blank] [Blank] Notice issued")
        assert t_b == "Notice issued" and "stripped_blank_loop" in f_b, (t_b, f_b)
        t_c, f_c = gto.sanitize_cell_ocr_text(r"The image contains a printed table. $$x_1 = \frac{1}{x_2}$$ $$x_2 = \frac{1}{x_3}$$ $$x_3 = \frac{1}{x_4}$$ $$x_4 = \frac{1}{x_5}$$")
        assert t_c == "" and "latex_fraction_loop" in f_c, (t_c, f_c)
        t_s, f_s = gto.sanitize_cell_ocr_text("Notice issued to their persons by فتح sent")
        assert "unexpected_script_token" in f_s and "Notice issued" in t_s, (t_s, f_s)

        # Real extraction_040 regressions: meta-placeholders, display LaTeX, nested <table> HTML, repetition loops
        t_m, f_m = gto.sanitize_cell_ocr_text("[No text or math detected]")
        assert t_m == "" and "stripped_meta_placeholder" in f_m, (t_m, f_m)
        t_sh, f_sh = gto.sanitize_cell_ocr_text("[Shorthand text]\n3/10/2000")
        assert t_sh == "3/10/2000" and "stripped_meta_placeholder" in f_sh, (t_sh, f_sh)
        t_math, f_math = gto.sanitize_cell_ocr_text(r"$$ \text{or } K_{11} = 1 $$")
        assert t_math == "" and "latex_math_hallucination" in f_math, (t_math, f_math)
        t_nested, f_nested = gto.sanitize_cell_ocr_text(
            "<table>\n<tr>\n<td>Reorder Section</td>\n<td></td>\n</tr>\n<tr>\n<td>No 5990</td>\n<td></td>\n</tr>\n</table>"
        )
        assert "<table" not in t_nested and "Reorder Section" in t_nested and "No 5990" in t_nested
        assert "stripped_nested_table_html" in f_nested, (t_nested, f_nested)
        t_rep, f_rep = gto.sanitize_cell_ocr_text(
            "6/7/2000\n3 PM\n18/8/2000\n3 PM\n10/7/2000\n3 PM\n10/7/2000\n3 PM\n10/7/2000\n3 PM"
        )
        assert t_rep == "6/7/2000\n3 PM\n18/8/2000\n3 PM\n10/7/2000\n3 PM" and "collapsed_repetition_loop" in f_rep, (t_rep, f_rep)
        t_num, f_num = gto.sanitize_cell_ocr_text("100\n100\n100")
        assert t_num == "100\n100\n100" and "collapsed_repetition_loop" not in f_num, (t_num, f_num)
        t_rep1, f_rep1 = gto.sanitize_cell_ocr_text("COLLECTORING\nCOLLECTORING\nCOLLECTORING")
        assert t_rep1 == "COLLECTORING" and "collapsed_repetition_loop" in f_rep1, (t_rep1, f_rep1)
        # Ensure normal inline prose containing $50 is preserved untouched
        t_prose, f_prose = gto.sanitize_cell_ocr_text("Total amount due is $50 for 2 items.")
        assert t_prose == "Total amount due is $50 for 2 items." and not f_prose, (t_prose, f_prose)

        import diagnostics
        q = diagnostics.inspect_extraction_quality({
            "pages": [{
                "page_number": 1,
                "extraction_method": "paddleocr_vl",
                "regions": [{
                    "type": "table",
                    "content": "<table><tr><td>ok</td></tr></table>",
                    "grid_review_cells": [{"row": 1, "column": 0, "reason": "latex_math_hallucination"}],
                }],
            }]
        })
        assert any(w["code"] == "grid_cells_need_review" and "latex_math_hallucination" in w["message"] for w in q["warnings"]), q
        print("[PASS] Exact trained idp_contract prompts & cell sanitizer/review flags verified")

    print("\nALL STEP 3 GRID-TABLE OCR TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
