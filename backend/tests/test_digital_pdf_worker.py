"""Tests for parallel digital-PDF extraction (parity, threshold, encryption, cancel)."""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import digital_pdf_worker as worker
import pdf_extractor


class _NoOCRAllowedPipeline:
    def predict(self, *args, **kwargs):
        raise AssertionError("Digital PDF must not invoke VLM predict().")


def _make_multipage_digital_pdf(path: Path, page_count: int, password: str | None = None) -> None:
    doc = fitz.open()
    for pno in range(1, page_count + 1):
        page = doc.new_page(width=595, height=842)
        page.insert_text(
            (60, 48),
            f"Quarterly Report Page {pno}: Acme Industrial Corp summary metrics and notes.",
            fontsize=11,
        )
        rows = [
            ["Sr", "Item", "Qty", "Amount"],
            [str(pno), f"Bolt-{pno}", str(pno * 5), f"${pno * 25}"],
            [str(pno + 1), f"Nut-{pno}", str(pno * 8), f"${pno * 16}"],
        ]
        x0, y0, col_w, row_h = 60, 90, 110, 26
        for r_idx, row in enumerate(rows):
            for c_idx, val in enumerate(row):
                rect = fitz.Rect(
                    x0 + c_idx * col_w,
                    y0 + r_idx * row_h,
                    x0 + (c_idx + 1) * col_w,
                    y0 + (r_idx + 1) * row_h,
                )
                page.draw_rect(rect)
                page.insert_text((rect.x0 + 6, rect.y0 + 17), val, fontsize=10)
    save_kwargs = {}
    if password:
        save_kwargs = {
            "encryption": fitz.PDF_ENCRYPT_AES_256,
            "user_pw": password,
            "owner_pw": password + "_owner",
        }
    doc.save(str(path), **save_kwargs)
    doc.close()


def _strip_timings(doc_payload: dict) -> list[dict]:
    cleaned = []
    for p in doc_payload["pages"]:
        cleaned.append({
            "page_number": p["page_number"],
            "extraction_method": p["extraction_method"],
            "status": p["status"],
            "layout": p["layout"],
            "regions": p["regions"],
        })
    return cleaned


def run_tests() -> None:
    print("=" * 60)
    print("RUNNING DIGITAL PDF WORKER TEST SUITE")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1. Worker config bounds
        with patch.dict(os.environ, {"PDF_DIGITAL_WORKERS": "999", "PDF_DIGITAL_PARALLEL_MIN_PAGES": "0"}):
            assert worker.get_digital_worker_count() == max(1, os.cpu_count() or 2)
            assert worker.get_digital_parallel_min_pages() == 1
        with patch.dict(os.environ, {"PDF_DIGITAL_WORKERS": "invalid", "PDF_DIGITAL_PARALLEL_MIN_PAGES": "bad"}):
            assert worker.get_digital_worker_count() == 1
            assert worker.get_digital_parallel_min_pages() == 10
        print("  [PASS] Worker env configuration bounds")

        # 1b. Exact cell parity: single-pass get_text("words") vs legacy per-cell get_text(clip=...)
        pdf_parity = tmp_dir / "parity_words.pdf"
        _make_multipage_digital_pdf(pdf_parity, 1)
        pdoc = fitz.open(str(pdf_parity))
        ppage = pdoc[0]
        tabs = ppage.find_tables().tables
        assert tabs, "Expected synthetic bordered table"
        old_html, old_data = worker._pymupdf_table_to_html(ppage, tabs[0], page_words=None)
        new_html, new_data = worker._pymupdf_table_to_html(ppage, tabs[0], page_words=ppage.get_text("words"))
        pdoc.close()
        assert old_html == new_html and old_data == new_data, "words extraction diverged from clip="
        print("  [PASS] Single-pass get_text('words') matches legacy per-cell clip=")

        # 2. Exact parity: sequential (1 worker) vs parallel (2 workers) on 12-page table PDF
        pdf_12 = tmp_dir / "digital_12.pdf"
        _make_multipage_digital_pdf(pdf_12, 12)

        with patch.dict(os.environ, {"PDF_DIGITAL_WORKERS": "1"}):
            seq_doc = pdf_extractor.process_pdf(pdf_12, _NoOCRAllowedPipeline(), tmp_dir, interactive=False)
        progress_seen: list[tuple[int, int]] = []
        with patch.dict(os.environ, {"PDF_DIGITAL_WORKERS": "2", "PDF_DIGITAL_PARALLEL_MIN_PAGES": "10"}):
            par_doc = pdf_extractor.process_pdf(
                pdf_12,
                _NoOCRAllowedPipeline(),
                tmp_dir,
                interactive=False,
                progress_callback=lambda done, total: progress_seen.append((done, total)),
            )

        assert seq_doc["page_count"] == 12 and par_doc["page_count"] == 12
        assert _strip_timings(seq_doc) == _strip_timings(par_doc), "Parallel output diverged from sequential!"
        assert len(progress_seen) == 12 and progress_seen[-1] == (12, 12)
        assert [p["page_number"] for p in par_doc["pages"]] == list(range(1, 13))
        print("  [PASS] Exact parity across 12 digital table pages (seq == parallel)")

        # 3. Threshold check: < 10 pages stays sequential (never calls parallel helper)
        pdf_4 = tmp_dir / "digital_4.pdf"
        _make_multipage_digital_pdf(pdf_4, 4)
        with patch.dict(os.environ, {"PDF_DIGITAL_WORKERS": "3", "PDF_DIGITAL_PARALLEL_MIN_PAGES": "10"}):
            with patch.object(
                pdf_extractor,
                "extract_digital_pages_parallel",
                side_effect=AssertionError("Should stay sequential below min page threshold"),
            ):
                small_doc = pdf_extractor.process_pdf(pdf_4, _NoOCRAllowedPipeline(), tmp_dir, interactive=False)
        assert small_doc["page_count"] == 4
        print("  [PASS] Small PDF (<10 pages) stays sequential")

        # 4. Encrypted PDF passes password cleanly to workers
        pdf_enc = tmp_dir / "digital_enc_10.pdf"
        _make_multipage_digital_pdf(pdf_enc, 10, password="secret")
        with patch.dict(os.environ, {"PDF_DIGITAL_WORKERS": "2", "PDF_DIGITAL_PARALLEL_MIN_PAGES": "10"}):
            enc_doc = pdf_extractor.process_pdf(
                pdf_enc, _NoOCRAllowedPipeline(), tmp_dir, password="secret", interactive=False
            )
        assert enc_doc["page_count"] == 10
        assert all(p["extraction_method"] == "pymupdf" for p in enc_doc["pages"])
        print("  [PASS] Password-protected digital PDF works across workers")

        # 5. Cancellation shuts down workers promptly and raises ExtractionStoppedError
        stop_flag = threading.Event()
        seen_before_stop = 0

        def _cancel_after_first(done: int, _total: int) -> None:
            nonlocal seen_before_stop
            seen_before_stop = done
            if done >= 1:
                stop_flag.set()

        t0 = time.perf_counter()
        stopped = False
        try:
            with patch.dict(os.environ, {"PDF_DIGITAL_WORKERS": "2", "PDF_DIGITAL_PARALLEL_MIN_PAGES": "10"}):
                pdf_extractor.process_pdf(
                    pdf_12,
                    _NoOCRAllowedPipeline(),
                    tmp_dir,
                    interactive=False,
                    cancel_check=stop_flag.is_set,
                    progress_callback=_cancel_after_first,
                )
        except pdf_extractor.ExtractionStoppedError:
            stopped = True
        elapsed = time.perf_counter() - t0
        assert stopped, "Expected ExtractionStoppedError when cancel_check flips True"
        assert seen_before_stop >= 1 and elapsed < 10.0, f"Cancel too slow: {elapsed:.2f}s"
        print(f"  [PASS] Cancellation stopped workers cleanly in {elapsed:.2f}s")

    print("\nALL 6 DIGITAL PDF WORKER TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
