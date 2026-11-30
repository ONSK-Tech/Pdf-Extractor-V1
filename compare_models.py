"""Compare PP-OCRv6 Medium and PaddleOCR-VL 1.5 on the same PDF pages.

First run (performs OCR and creates reference-text templates):
    python compare_models.py sample3.pdf

Edit outputs/model_comparison/sample3/reference.txt with the exact, manually
verified text, then score the saved OCR output without rerunning either model:
    python compare_models.py sample3.pdf --reuse

Batch run:
    python compare_models.py --input-dir sample_pdfs
    # After correcting each generated reference.txt:
    python compare_models.py --input-dir sample_pdfs --reuse

Both models receive the SAME rendered and preprocessed page images. This keeps
image input consistent; model-specific internal processing is not disabled.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pdf_to_images import preprocess, render_page, save_png

DEFAULT_OUT = Path("outputs") / "model_comparison"


def result_json(result: Any) -> dict:
    """Read PaddleOCR result JSON across the result wrappers used by v3.x."""
    try:
        data = result.json
        if callable(data):
            data = data()
        if isinstance(data, str):
            data = json.loads(data)
        if isinstance(data, dict):
            return data.get("res", data)
    except Exception:
        pass
    try:
        data = result["res"]
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def standard_text(result: Any) -> str:
    data = result_json(result)
    texts = data.get("rec_texts", [])
    return "\n".join(str(t).strip() for t in texts if str(t).strip())


def vl_text(result: Any) -> str:
    data = result_json(result)
    blocks = data.get("parsing_res_list", [])
    lines = []
    for block in blocks:
        if isinstance(block, dict):
            content = block.get("block_content", "")
        else:
            content = getattr(block, "block_content", "") or getattr(block, "content", "")
        content = str(content or "").strip()
        if content:
            lines.append(content)
    if lines:
        return "\n".join(lines)

    # Markdown is a documented fallback for PaddleOCR-VL results.
    try:
        markdown = result.markdown
        if isinstance(markdown, dict):
            value = markdown.get("markdown_texts", "")
            if isinstance(value, list):
                return "\n".join(str(x) for x in value)
            return str(value or "")
    except Exception:
        pass
    return ""


def normalize_chars(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(text.split())


def normalize_words(text: str) -> list[str]:
    out = []
    for raw in normalize_chars(text).split():
        token = raw
        while token and unicodedata.category(token[0])[0] in "PS":
            token = token[1:]
        while token and unicodedata.category(token[-1])[0] in "PS":
            token = token[:-1]
        if token:
            out.append(token)
    return out


def levenshtein(a, b) -> int:
    """Memory-efficient Levenshtein distance; accepts strings or token lists."""
    try:
        from rapidfuzz.distance import Levenshtein
        return int(Levenshtein.distance(a, b))
    except Exception:
        if len(a) < len(b):
            a, b = b, a
        previous = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            current = [i]
            for j, cb in enumerate(b, 1):
                current.append(min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                ))
            previous = current
        return previous[-1]


def score_text(reference: str, prediction: str) -> dict:
    ref_chars = normalize_chars(reference)
    pred_chars = normalize_chars(prediction)
    ref_words = normalize_words(reference)
    pred_words = normalize_words(prediction)
    if not ref_chars or not ref_words:
        raise ValueError("Reference text is empty. Fill reference.txt before scoring.")
    char_errors = levenshtein(ref_chars, pred_chars)
    word_errors = levenshtein(ref_words, pred_words)
    return {
        "reference_words": len(ref_words),
        "predicted_words": len(pred_words),
        "character_errors": char_errors,
        "word_errors": word_errors,
        "CER_percent": round(char_errors / max(1, len(ref_chars)) * 100, 2),
        "WER_percent": round(word_errors / max(1, len(ref_words)) * 100, 2),
    }


def read_result_file(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Saved OCR result not found: {path}. Run without --reuse first.")
    return json.loads(path.read_text(encoding="utf-8"))


def write_reference_template(path: Path, pdf_name: str) -> None:
    if path.exists():
        return
    template = (
        f"# Ground-truth transcription for {pdf_name}\n"
        "# IMPORTANT: Replace the text below with a complete manual transcription.\n"
        "# Do not copy either model's OCR output without checking it against the PDF.\n"
        "# Preserve every visible word; spelling and punctuation should match the page.\n"
        "# Page boundaries can be marked with a blank line. Lines beginning with # are ignored.\n\n"
    )
    path.write_text(template, encoding="utf-8")


def load_reference(path: Path) -> str:
    if not path.is_file():
        return ""
    return "\n".join(
        line for line in path.read_text(encoding="utf-8-sig").splitlines()
        if not line.lstrip().startswith("#")
    ).strip()


def run_one_pdf(pdf_path: Path, args, out_root: Path, engines=None) -> dict:
    pdf_dir = out_root / pdf_path.stem
    image_dir = pdf_dir / "pages"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    cache_path = pdf_dir / "ocr_results.json"
    reference_path = pdf_dir / "reference.txt"

    if args.reuse:
        cached = read_result_file(cache_path)
        reference = load_reference(reference_path)
        scored = {}
        if reference:
            for model_key in ("ppocrv6_medium", "paddleocr_vl_1_5"):
                scored[model_key] = score_text(reference, cached["models"][model_key]["text"])
        else:
            print(f"  Reference not completed: {reference_path}")
        cached["scores"] = scored
        cached["reference_file"] = str(reference_path)
        return cached

    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    doc = fitz.open(str(pdf_path))
    if doc.needs_pass:
        doc.close()
        raise RuntimeError(f"PDF is password-protected: {pdf_path}")
    if len(doc) == 0:
        doc.close()
        raise RuntimeError(f"PDF has no pages: {pdf_path}")

    models = {
        "ppocrv6_medium": {"label": "PP-OCRv6 Medium", "pages": [], "init_seconds": engines["pp_init"]},
        "paddleocr_vl_1_5": {"label": "PaddleOCR-VL 1.5", "pages": [], "init_seconds": engines["vl_init"]},
    }
    page_count = len(doc)
    print(f"\n{pdf_path.name}: {page_count} page(s)")

    try:
        for page_index in range(page_count):
            page_number = page_index + 1
            page_start = time.perf_counter()
            raw = render_page(doc[page_index], args.dpi)
            if args.raw:
                image = raw
                prep_seconds = 0.0
            else:
                prep_start = time.perf_counter()
                image, _ = preprocess(raw, binarize=args.binarize)
                prep_seconds = time.perf_counter() - prep_start
            image_path = image_dir / f"page_{page_number:03d}.png"
            save_png(image_path, image)
            del raw, image

            # PP-OCRv6 Medium (standard PaddleOCR 3.x API)
            start = time.perf_counter()
            pp_text = ""
            pp_error = None
            try:
                predictions = list(engines["pp"].predict(str(image_path)))
                pp_text = "\n".join(standard_text(r) for r in predictions).strip()
            except Exception as exc:
                pp_error = f"{type(exc).__name__}: {exc}"
            pp_seconds = time.perf_counter() - start
            models["ppocrv6_medium"]["pages"].append({
                "page": page_number, "text": pp_text, "seconds": round(pp_seconds, 2), "error": pp_error
            })

            # PaddleOCR-VL 1.5 (same exact PNG input)
            start = time.perf_counter()
            vl_text_value = ""
            vl_error = None
            try:
                predictions = list(engines["vl"].predict(str(image_path)))
                vl_text_value = "\n\n".join(vl_text(r) for r in predictions).strip()
            except Exception as exc:
                vl_error = f"{type(exc).__name__}: {exc}"
            vl_seconds = time.perf_counter() - start
            models["paddleocr_vl_1_5"]["pages"].append({
                "page": page_number, "text": vl_text_value, "seconds": round(vl_seconds, 2), "error": vl_error
            })

            print(
                f"  Page {page_number}/{page_count} | preprocess {prep_seconds:.1f}s | "
                f"PP-OCRv6 {pp_seconds:.1f}s ({'OK' if not pp_error else 'ERROR'}) | "
                f"VL 1.5 {vl_seconds:.1f}s ({'OK' if not vl_error else 'ERROR'})"
            )
    finally:
        doc.close()

    for model_key, model_data in models.items():
        model_data["text"] = "\n\n".join(
            f"========== PAGE {p['page']} ==========\n{p['text']}"
            for p in model_data["pages"]
        ).strip()
        model_data["total_inference_seconds"] = round(sum(p["seconds"] for p in model_data["pages"]), 2)
        (pdf_dir / f"{model_key}.txt").write_text(model_data["text"] + "\n", encoding="utf-8")

    write_reference_template(reference_path, pdf_path.name)
    result = {
        "pdf": pdf_path.name,
        "pages": page_count,
        "dpi": args.dpi,
        "input_mode": "raw" if args.raw else "preprocessed",
        "models": models,
        "scores": {},
        "reference_file": str(reference_path),
    }
    cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def write_report(results: list[dict], out_root: Path) -> None:
    lines = [
        "# PaddleOCR model comparison", "",
        "Models: PP-OCRv6 Medium vs PaddleOCR-VL 1.5", "",
        "CER/WER are calculated only when a manually verified reference.txt exists. Lower is better.", "",
        "| PDF | Pages | Model | CER (%) | WER (%) | Inference (s) | Status |",
        "|---|---:|---|---:|---:|---:|---|",
    ]
    csv_rows = ["pdf,pages,model,CER_percent,WER_percent,inference_seconds,status"]
    for result in results:
        pdf_name = result.get("pdf", "unknown")
        pages = result.get("pages", 0)
        scores = result.get("scores", {})
        for key, label in (("ppocrv6_medium", "PP-OCRv6 Medium"), ("paddleocr_vl_1_5", "PaddleOCR-VL 1.5")):
            model = result.get("models", {}).get(key, {})
            score = scores.get(key)
            cer = f"{score['CER_percent']:.2f}" if score else "Not scored"
            wer = f"{score['WER_percent']:.2f}" if score else "Not scored"
            seconds = model.get("total_inference_seconds", "")
            status = "Scored" if score else "Reference needed"
            if model.get("pages") and all(p.get("error") for p in model["pages"]):
                status = "OCR failed"
            lines.append(f"| {pdf_name} | {pages} | {label} | {cer} | {wer} | {seconds} | {status} |")
            csv_rows.append(f'"{pdf_name}",{pages},"{label}",{score["CER_percent"] if score else ""},{score["WER_percent"] if score else ""},{seconds},{status}')

        if len(scores) == 2:
            pp = scores["ppocrv6_medium"]
            vl = scores["paddleocr_vl_1_5"]
            winner = "PP-OCRv6 Medium" if (pp["WER_percent"], pp["CER_percent"]) < (vl["WER_percent"], vl["CER_percent"]) else "PaddleOCR-VL 1.5"
            lines.append(f"\n**Lower WER/CER on {pdf_name}: {winner}.**")
        lines.append("")

    lines += [
        "", "## How to interpret", "",
        "- CER = character error rate; WER = word error rate. Lower is better.",
        "- Inference time excludes model initialization and PDF preprocessing.",
        "- A blank score means the reference transcription is not yet completed.",
        "- Confidence scores are intentionally not used to decide the winner.",
        "- Review OCR text and page images for reading-order issues and missed lines.",
    ]
    (out_root / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_root / "comparison_report.csv").write_text("\n".join(csv_rows) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare PP-OCRv6 Medium and PaddleOCR-VL 1.5 on identical PDF page images.")
    parser.add_argument("pdfs", nargs="*", help="PDF file(s) to compare")
    parser.add_argument("--input-dir", help="Process every PDF in this folder")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help=f"Output directory (default: {DEFAULT_OUT})")
    parser.add_argument("--dpi", type=int, default=200, help="PDF render DPI (default: 200)")
    parser.add_argument("--raw", action="store_true", help="Skip the project's preprocessing; both models still get identical raw images")
    parser.add_argument("--binarize", action="store_true", help="Apply adaptive thresholding during preprocessing")
    parser.add_argument("--reuse", action="store_true", help="Reuse saved OCR output; score after reference.txt has been corrected")
    args = parser.parse_args()

    pdfs = [Path(p) for p in args.pdfs]
    if args.input_dir:
        folder = Path(args.input_dir)
        if not folder.is_dir():
            parser.error(f"Input directory does not exist: {folder}")
        pdfs.extend(sorted(folder.glob("*.pdf")))
    if not pdfs:
        parser.error("Provide one or more PDF paths, or use --input-dir sample_pdfs")
    missing = [p for p in pdfs if not p.is_file()]
    if missing:
        parser.error("PDF file(s) not found: " + ", ".join(str(p) for p in missing))

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    engines = None
    results = []

    try:
        if not args.reuse:
            print("Loading PP-OCRv6 Medium (PaddleOCR lang='en')...")
            t0 = time.perf_counter()
            from paddleocr import PaddleOCR, PaddleOCRVL
            try:
                pp_engine = PaddleOCR(
                    lang="en",
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                )
            except Exception:
                pp_engine = PaddleOCR(lang="en")
            pp_init = time.perf_counter() - t0
            print(f"PP-OCRv6 engine initialized in {pp_init:.1f}s")

            print("Loading PaddleOCR-VL 1.5 (this may require substantial RAM and CPU time)...")
            t0 = time.perf_counter()
            vl_engine = PaddleOCRVL(pipeline_version="v1.5")
            vl_init = time.perf_counter() - t0
            print(f"PaddleOCR-VL 1.5 initialized in {vl_init:.1f}s")
            engines = {"pp": pp_engine, "vl": vl_engine, "pp_init": round(pp_init, 2), "vl_init": round(vl_init, 2)}

        for pdf in pdfs:
            try:
                result = run_one_pdf(pdf, args, out_root, engines)
                results.append(result)
            except Exception as exc:
                print(f"ERROR processing {pdf}: {type(exc).__name__}: {exc}")

        if results:
            write_report(results, out_root)
            print("\nComparison files saved:")
            print(f"  Report: {out_root / 'comparison_report.md'}")
            print(f"  CSV:    {out_root / 'comparison_report.csv'}")
            if not args.reuse:
                print("\nNEXT STEP: Open each PDF's reference.txt, manually transcribe the true text, then run the same command with --reuse.")
            else:
                print("\nScoring complete. Check comparison_report.md for CER/WER results.")
        else:
            print("No PDFs were successfully processed.")
            return 1
    except KeyboardInterrupt:
        print("\nStopped by user. Any completed per-PDF outputs remain saved.")
        return 130
    except Exception as exc:
        print(f"\nFatal error: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
