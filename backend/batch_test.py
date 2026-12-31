"""Run the existing OCR pipeline on every PDF in sample_pdfs/ and write a Markdown report."""
from pathlib import Path
import json
import subprocess
import sys
import time

from app_paths import APP_DIR, DATA_DIR

PROJECT_DIR = APP_DIR
PDF_DIR = APP_DIR / "sample_pdfs"   # Change this if your PDFs are stored elsewhere.
RESULTS_DIR = DATA_DIR / "results"
JSON_DIR = RESULTS_DIR / "json"
PIPELINE = APP_DIR / "pipeline.py"
REPORT_PATH = RESULTS_DIR / "batch_report.md"


def markdown_cell(value):
    """Keep table cells on one line and escape Markdown separators."""
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ").strip()


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_DIR.mkdir(parents=True, exist_ok=True)

    if not PIPELINE.is_file():
        raise SystemExit(f"pipeline.py not found: {PIPELINE}")
    if not PDF_DIR.is_dir():
        raise SystemExit(
            f"PDF folder not found: {PDF_DIR}\n"
            "Create sample_pdfs next to batch_test.py and put the 10 sample PDFs inside it, "
            "or edit PDF_DIR in this script."
        )

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        raise SystemExit(f"No PDF files found in: {PDF_DIR}")

    rows = []
    print(f"Found {len(pdf_files)} PDF(s) in {PDF_DIR}\n")

    for index, pdf_path in enumerate(pdf_files, start=1):
        json_path = JSON_DIR / f"{pdf_path.stem}_result.json"
        command = [
            sys.executable, str(PIPELINE), str(pdf_path),
            "--out", str(json_path),
        ]

        print(f"[{index}/{len(pdf_files)}] Testing {pdf_path.name} ...", flush=True)
        started = time.perf_counter()
        process_error = ""

        try:
            completed = subprocess.run(
                command,
                cwd=PROJECT_DIR,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            elapsed = time.perf_counter() - started
            if completed.returncode != 0:
                process_error = (completed.stderr or completed.stdout or
                                 f"Pipeline exited with code {completed.returncode}")
        except Exception as exc:
            elapsed = time.perf_counter() - started
            process_error = f"Could not start pipeline: {type(exc).__name__}: {exc}"
            completed = None

        pages = "-"
        pages_ok = 0
        pages_failed = "-"
        time_taken = round(elapsed, 2)
        failure_reasons = []
        notes = []

        if json_path.is_file():
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                run = data.get("run", {})
                summary = data.get("summary", {})
                page_records = data.get("pages", [])
                pages = summary.get("pages_in_pdf", len(page_records))
                pages_ok = summary.get("pages_ok", sum(p.get("status") == "ok" for p in page_records))
                pages_failed = max(0, int(pages) - int(pages_ok)) if str(pages).isdigit() else "-"
                time_taken = run.get("total_seconds", time_taken)

                for error in data.get("errors", []):
                    where = f"page {error.get('page')}" if error.get("page") else error.get("stage", "pipeline")
                    failure_reasons.append(
                        f"{where}: {error.get('type', 'Error')}: {error.get('message', 'Unknown error')}"
                    )
                for page in page_records:
                    if page.get("status") not in ("ok", None):
                        failure_reasons.append(
                            f"page {page.get('page')}: status={page.get('status')}"
                        )
                notes.append(f"pipeline status: {run.get('status', 'unknown')}")
                notes.append(f"JSON: {json_path.relative_to(PROJECT_DIR)}")
            except Exception as exc:
                failure_reasons.append(f"Could not read result JSON: {type(exc).__name__}: {exc}")
        else:
            failure_reasons.append("Pipeline did not produce a result JSON")

        if process_error:
            # Keep the report readable; the detailed traceback remains in the console output.
            short_error = " ".join(process_error.split())[-500:]
            if not failure_reasons:
                failure_reasons.append(short_error)
            notes.append(f"process exit code: {completed.returncode if completed else 'not started'}")

        rows.append({
            "filename": pdf_path.name,
            "pages": pages,
            "time_taken": f"{time_taken}s",
            "pages_ok": pages_ok,
            "pages_failed": pages_failed,
            "failure_reason": "; ".join(failure_reasons) if failure_reasons else "None",
            "note": "; ".join(notes) if notes else "Completed",
        })

        status = "OK" if not failure_reasons else "CHECK"
        print(f"    {status} | pages: {pages} | successful: {pages_ok} | time: {time_taken}s", flush=True)
        if process_error and completed is not None and completed.stdout:
            print("    Pipeline output (last lines):")
            print("\n".join(completed.stdout.splitlines()[-5:]))

    headers = ["filename", "pages", "time_taken", "pages_ok", "pages_failed", "failure_reason", "note"]
    lines = [
        "# OCR Batch Test Report",
        "",
        f"- PDFs tested: {len(rows)}",
        f"- PDF folder: `{PDF_DIR.name}`",
        "- Pipeline: `pipeline.py` (standard PaddleOCR)",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(markdown_cell(row[h]) for h in headers) + " |")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- `time_taken` is the pipeline's recorded total runtime when its JSON is available.")
    lines.append("- `pages_failed` is calculated as total pages minus successfully processed pages.")
    lines.append("- Review each per-PDF JSON file in `results/json/` for detailed page and error information.")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nBatch testing finished. Report saved to: {REPORT_PATH}")
    print(f"Individual JSON results saved in: {JSON_DIR}")


if __name__ == "__main__":
    main()
