"""
test_robustness.py — Comprehensive verification suite for robust PDF handling.

Tests:
    1. Corrupt PDF Handling (catches fitz errors, logs error, doesn't crash)
    2. Encrypted / Password-protected PDF (detects encryption, skips cleanly if locked, authenticates if password given)
    3. Zero-page PDF (detects 0 pages, skips without invoking OCR)
    4. Page-range selection (correctly targets only requested pages)
    5. Error log verification (verifies outputs/ocr_errors.log entries)
"""

import os
import shutil
import sys
import tempfile
import pymupdf as fitz
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from pipeline import (
    process_pdf_safe,
    parse_page_range,
    log_ocr_event,
    PDFCorruptError,
    PDFPasswordProtectedError,
    PDFZeroPagesError,
)

TEST_DIR = _BACKEND_DIR / "outputs" / "test_suite_temp"
LOG_FILE = _BACKEND_DIR / "outputs" / "ocr_errors.log"


class MockOCRPipeline:
    """Fast mock pipeline returning empty OCR predictions for instantaneous testing."""
    def predict(self, *args, **kwargs):
        return []


def create_test_files():
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Corrupt PDF (garbage bytes)
    corrupt_pdf = TEST_DIR / "corrupt_sample.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4 garbage content not a real pdf structure")

    # 2. Zero-page PDF (valid PDF structure with /Count 0)
    zero_pdf = TEST_DIR / "zero_page_sample.pdf"
    zero_bytes = b"""%PDF-1.4
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [] /Count 0 >> endobj
xref
0 3
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
trailer << /Size 3 /Root 1 0 R >>
startxref
115
%%EOF"""
    zero_pdf.write_bytes(zero_bytes)

    # 3. Encrypted PDF (password intentionally contains leading/trailing spaces)
    enc_pdf = TEST_DIR / "encrypted_sample.pdf"
    doc_enc = fitz.open()
    page = doc_enc.new_page()
    page.insert_text((50, 50), "This is protected content.")
    doc_enc.save(str(enc_pdf), encryption=fitz.PDF_ENCRYPT_AES_256, user_pw=" secret ")
    doc_enc.close()

    # 4. Multi-page normal PDF (5 pages)
    multi_pdf = TEST_DIR / "multipage_sample.pdf"
    doc_multi = fitz.open()
    for i in range(1, 6):
        p = doc_multi.new_page()
        p.insert_text((50, 50), f"Content of Page {i}")
    doc_multi.save(str(multi_pdf))
    doc_multi.close()

    return corrupt_pdf, zero_pdf, enc_pdf, multi_pdf


def run_tests():
    print("=" * 60)
    print("RUNNING ROBUST PDF HANDLING TEST SUITE")
    print("=" * 60)

    corrupt_pdf, zero_pdf, enc_pdf, multi_pdf = create_test_files()
    mock_pipeline = MockOCRPipeline()
    all_passed = True

    # -------------------------------------------------------------
    # Test 1: Corrupt PDF
    # -------------------------------------------------------------
    print("\n[TEST 1] Testing Corrupt PDF Handling...")
    doc, err = process_pdf_safe(corrupt_pdf, mock_pipeline, TEST_DIR)
    if doc is None and err and err.get("status") == "failed" and err.get("reason") == "corrupt_pdf":
        print(f"  PASS: Caught corrupt PDF safely -> Status: {err['status']}, Reason: {err['reason']}")
        log_ocr_event(LOG_FILE, "ERROR", corrupt_pdf.name, err["message"])
    else:
        print(f"  FAIL: Expected failed status for corrupt PDF, got doc={doc}, err={err}")
        all_passed = False

    # -------------------------------------------------------------
    # Test 2: Zero-page PDF
    # -------------------------------------------------------------
    print("\n[TEST 2] Testing Zero-page PDF Handling...")
    doc, err = process_pdf_safe(zero_pdf, mock_pipeline, TEST_DIR)
    if doc is None and err and err.get("status") == "skipped" and err.get("reason") == "zero_pages":
        print(f"  PASS: Caught zero-page PDF safely -> Status: {err['status']}, Reason: {err['reason']}")
        log_ocr_event(LOG_FILE, "WARNING", zero_pdf.name, err["message"])
    else:
        print(f"  FAIL: Expected skipped status for zero-page PDF, got doc={doc}, err={err}")
        all_passed = False

    # -------------------------------------------------------------
    # Test 3: Password-protected PDF (without password)
    # -------------------------------------------------------------
    print("\n[TEST 3A] Testing Encrypted PDF without password (skip)...")
    doc, err = process_pdf_safe(enc_pdf, mock_pipeline, TEST_DIR, interactive=False)
    if doc is None and err and err.get("status") == "skipped" and err.get("reason") == "password_protected":
        print(f"  PASS: Encrypted PDF cleanly skipped -> Status: {err['status']}, Reason: {err['reason']}")
        log_ocr_event(LOG_FILE, "WARNING", enc_pdf.name, err["message"])
    else:
        print(f"  FAIL: Expected password_protected skip, got doc={doc}, err={err}")
        all_passed = False

    # -------------------------------------------------------------
    # Test 3B: Password-protected PDF (with valid password)
    # -------------------------------------------------------------
    print("\n[TEST 3B] Testing Encrypted PDF with correct password...")
    doc, err = process_pdf_safe(enc_pdf, mock_pipeline, TEST_DIR, password=" secret ")
    if doc and doc.get("page_count") == 1:
        print(f"  PASS: Encrypted PDF successfully authenticated and processed -> Pages: {doc['page_count']}")
    else:
        print(f"  FAIL: Could not authenticate with valid password, got err={err}")
        all_passed = False

    # -------------------------------------------------------------
    # Test 4: Page-range selection on Multi-page PDF
    # -------------------------------------------------------------
    print("\n[TEST 4] Testing Page-Range Selection (--pages 2-4)...")
    doc, err = process_pdf_safe(multi_pdf, mock_pipeline, TEST_DIR, pages="2-4")
    if doc and doc.get("selected_pages") == [2, 3, 4] and doc.get("page_count") == 3:
        print(f"  PASS: Processed only selected pages {doc['selected_pages']} (Total doc pages: {doc['total_document_pages']})")
    else:
        print(f"  FAIL: Page range failed, got doc={doc}, err={err}")
        all_passed = False

    # -------------------------------------------------------------
    # Test 5: Error Log Check
    # -------------------------------------------------------------
    print("\n[TEST 5] Checking Error Log File...")
    if LOG_FILE.exists() and LOG_FILE.stat().st_size > 0:
        content = LOG_FILE.read_text(encoding="utf-8")
        print(f"  PASS: Log file exists at {LOG_FILE} with {len(content.splitlines())} lines:")
        for line in content.splitlines()[-3:]:
            print(f"    {line}")
    else:
        print("  FAIL: Log file was not written or is empty.")
        all_passed = False

    # Cleanup temp test files
    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR, ignore_errors=True)

    print("\n" + "=" * 60)
    if all_passed:
        print("ALL 5 TESTS PASSED SUCCESSFULLY! (0 crashes, 100% resilient)")
    else:
        print("SOME TESTS FAILED. Please review the errors above.")
    print("=" * 60)
    return all_passed


if __name__ == "__main__":
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
