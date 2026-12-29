from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import exporters


def test_large_unicode_pdf_report_uses_shared_story_writer(tmp_path, monkeypatch):
    def chromium_must_be_skipped(*_args, **_kwargs):
        raise AssertionError("Large reports should use the bounded-memory PyMuPDF renderer.")

    monkeypatch.setattr(exporters, "_render_html_to_pdf_via_chromium", chromium_must_be_skipped)
    pages = [
        {
            "page_number": page_number,
            "regions": [{"type": "text", "content": f"Report page {page_number} \u2014 retained"}],
        }
        for page_number in range(1, 251)
    ]
    pdf_path = tmp_path / "large_report.pdf"

    exporters.export_document_to_pdf_report(
        {"filename": "large_report.pdf", "pages": pages},
        pdf_path,
    )

    with pymupdf.open(pdf_path) as document:
        assert len(document) == len(pages)
        first_page_text = document[0].get_text().replace("\xa0", " ")
        last_page_text = document[-1].get_text().replace("\xa0", " ")
        assert "Report page 1" in first_page_text
        assert "Report page 250" in last_page_text
    assert pdf_path.stat().st_size < 10 * 1024 * 1024
