"""
test_api.py — Quick test script for the PaddleOCR FastAPI server.

Usage:
    venv\\Scripts\\python tests\\test_api.py                      # uses tables.pdf by default
    venv\\Scripts\\python tests\\test_api.py sample8.pdf          # test with a specific PDF
    venv\\Scripts\\python tests\\test_api.py column12.pdf --save  # save the JSON response to file
"""

import sys
import json
import time
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

try:
    import requests
except ImportError:
    print("ERROR: 'requests' is not installed.")
    print("Run: venv\\Scripts\\python -m pip install requests")
    sys.exit(1)

API_URL = "http://127.0.0.1:8000"
EXTRACT_ENDPOINT = f"{API_URL}/extract"


def check_server():
    """Check if the API server is running."""
    try:
        resp = requests.get(API_URL, timeout=5)
        if resp.status_code == 200:
            print("Server is running.")
            print(f"  Status : {resp.json().get('status')}")
            print(f"  Model  : {resp.json().get('model')}")
            return True
    except requests.ConnectionError:
        pass
    print("ERROR: Cannot connect to the API server.")
    print("Make sure the server is running with:")
    print("  venv\\Scripts\\python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload")
    return False


def test_extract(pdf_path: Path, save_response: bool = False):
    """Send a PDF to POST /extract and print the result."""
    if not pdf_path.is_file():
        print(f"ERROR: PDF not found: {pdf_path}")
        return False

    print(f"\nUploading: {pdf_path.name} ({pdf_path.stat().st_size / 1024:.1f} KB)")
    print(f"Endpoint : POST {EXTRACT_ENDPOINT}")
    print("-" * 50)

    start = time.perf_counter()
    with pdf_path.open("rb") as f:
        response = requests.post(
            EXTRACT_ENDPOINT,
            files={"file": (pdf_path.name, f, "application/pdf")},
            timeout=1800,  # 30 min timeout — OCR on CPU is slow
        )
    elapsed = time.perf_counter() - start

    print(f"HTTP Status  : {response.status_code}")
    print(f"Time taken   : {elapsed:.1f}s")

    if response.status_code == 200:
        data = response.json()
        if data.get("status") == "skipped":
            print("\nFILE SKIPPED")
            print(f"  Filename     : {data.get('filename')}")
            print(f"  Reason       : {data.get('reason')}")
            print(f"  Message      : {data.get('message')}")
            print("\nTest PASSED ✅ (File skipped safely)")
            return True

        summary = data.get("summary", {})
        print("\nEXTRACTION SUMMARY")
        print(f"  Filename     : {data.get('filename')}")
        print(f"  Model        : {data.get('model')}")
        print(f"  Pages        : {summary.get('page_count')}")
        print(f"  Regions      : {summary.get('region_count')}")
        print(f"  Tables       : {summary.get('table_count')}")
        excel_tables = data.get("outputs", {}).get("excel_tables", [])
        if excel_tables:
            print(f"  Excel Workbooks: {excel_tables}")

        timings = summary.get("timings", {})
        if timings:
            print("\nTIMINGS")
            for key, val in timings.items():
                print(f"  {key:<35}: {val}s")

        # Print first region of first page as a preview
        pages = data.get("document", {}).get("pages", [])
        if pages and pages[0].get("regions"):
            first = pages[0]["regions"][0]
            print("\nFIRST REGION PREVIEW")
            print(f"  Type    : {first.get('type')}")
            print(f"  Column  : {first.get('column')}")
            content = first.get("content", "")
            print(f"  Content : {content[:200]}{'...' if len(content) > 200 else ''}")

        if save_response:
            out_path = _BACKEND_DIR / "outputs" / f"api_response_{pdf_path.stem}.json"
            out_path.parent.mkdir(exist_ok=True)
            out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"\nFull JSON saved to: {out_path}")

        print("\nTest PASSED ✅")
        return True

    else:
        print(f"\nERROR Response: {response.text}")
        print("\nTest FAILED ❌")
        return False


def test_invalid_file():
    """Test that the API correctly rejects a non-PDF file."""
    print("\n--- Testing invalid file rejection ---")
    response = requests.post(
        EXTRACT_ENDPOINT,
        files={"file": ("test.txt", b"this is not a pdf", "text/plain")},
        timeout=10,
    )
    if response.status_code == 400:
        print("Correctly rejected non-PDF file. ✅")
    else:
        print(f"Unexpected status {response.status_code} for invalid file. ❌")


if __name__ == "__main__":
    # Parse arguments
    raw_pdf = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else Path("tables.pdf")
    if not raw_pdf.is_file() and (_BACKEND_DIR / raw_pdf).is_file():
        pdf_file = _BACKEND_DIR / raw_pdf
    elif not raw_pdf.is_file() and (_BACKEND_DIR / "sample_pdfs" / raw_pdf).is_file():
        pdf_file = _BACKEND_DIR / "sample_pdfs" / raw_pdf
    else:
        pdf_file = raw_pdf
    save = "--save" in sys.argv

    print("=" * 50)
    print("PaddleOCR API — Test Script")
    print("=" * 50)

    # 1. Check server is up
    if not check_server():
        sys.exit(1)

    # 2. Test valid PDF upload
    test_extract(pdf_file, save_response=save)

    # 3. Test invalid file rejection
    test_invalid_file()
