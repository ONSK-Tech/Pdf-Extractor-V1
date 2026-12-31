"""CLI entrypoint for batch/single PDF extraction."""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

from app_paths import DATA_DIR

from diagnostics import create_extraction_output_dir
from exporters import (
    build_structured_result,
    export_document_to_docx,
    export_document_to_pdf_report,
    export_documents_tables_to_excel,
    format_extracted_text,
    save_browser_screenshot,
    write_html_outputs,
)
from layout_sort import to_builtin
from ocr_engines import (
    OCR_ENGINE_INDIC,
    OCR_ENGINE_VL,
    get_ocr_engine_display_name,
    normalize_ocr_engine,
)
from translator import get_translation_capabilities, normalize_lang_code, translate_document
from pdf_extractor import log_ocr_event, process_pdf_safe
from vlm_server import create_ocr_pipeline, indic_llama_assets_available, start_managed_llama_server, stop_managed_llama_server


def main():
    pipeline_start = time.perf_counter()

    parser = argparse.ArgumentParser(
        description="Structured PDF & image extraction using PaddleOCR-VL 1.5 with layout analysis."
    )
    parser.add_argument("pdfs", nargs="+", help="One or more PDF or image files (.pdf, .png, .jpg, .webp, .bmp, .tif)")
    parser.add_argument("--out", default=None,
                        help="Structured JSON output path (defaults to outputs/extraction_NNN/structured_output.json)")
    parser.add_argument("--pages", type=str, default=None,
                        help="Page range to process (e.g. '1-10', '5', or '1,3,5-8')")
    parser.add_argument("--password", type=str, default=None,
                        help="Optional password for encrypted PDFs (will prompt interactively if omitted)")
    parser.add_argument("--screenshot", action="store_true",
                        help="Render table HTML in Chromium and save a screenshot")
    parser.add_argument("--comparison-out", default=None,
                        help="Before/after reading-order comparison text output (defaults inside extraction folder)")
    parser.add_argument("--no-excel", action="store_true",
                        help="Disable automatic multi-sheet Excel export for tables")
    parser.add_argument("--vl-backend", choices=["llama-cpp-server", "auto", "native"], default=None,
                        help="VLM recognition backend (default: llama-cpp-server; never falls back unless set to auto/native)")
    parser.add_argument("--vl-server-url", type=str, default=None,
                        help="URL of a running llama-cpp-server OpenAI endpoint (e.g. http://127.0.0.1:8080/v1)")
    parser.add_argument("--llm-correct", action="store_true",
                        help="Run optional local LLM post-correction on OCR prose text (skips digital PDF pages)")
    parser.add_argument("--handwriting-table-assist", action="store_true", default=None,
                        help="Re-OCR detected VL table crops with local IndicOCR (auto-enabled by default for --ocr-engine vl when assets exist)")
    parser.add_argument("--no-handwriting-table-assist", action="store_true",
                        help="Disable automatic IndicOCR handwriting table assist")
    parser.add_argument("--remove-stamps", action="store_true", default=True,
                        help="Remove colored ink stamps/seals during preprocessing and skip seal layout boxes (enabled by default)")
    parser.add_argument("--no-remove-stamps", action="store_true",
                        help="Disable automatic colored stamp removal and seal box filtering")
    parser.add_argument("--ocr-engine", choices=[OCR_ENGINE_VL, OCR_ENGINE_INDIC], default=OCR_ENGINE_VL,
                        help="OCR engine: 'vl' (default PaddleOCR-VL 1.5) or 'indic' (offline AI4Bharat IndicOCR Q8_0)")
    parser.add_argument("--translate", type=str, default=None,
                        help="Translate extracted content offline to target language code (e.g. 'en', 'pt', 'hi')")
    parser.add_argument("--source-lang", type=str, default="auto",
                        help="Source language code for --translate (default: auto)")
    args = parser.parse_args()

    selected_engine = normalize_ocr_engine(args.ocr_engine)
    if args.no_handwriting_table_assist:
        use_table_assist = False
    elif args.handwriting_table_assist:
        if selected_engine != OCR_ENGINE_VL:
            print("--handwriting-table-assist requires --ocr-engine vl.", file=sys.stderr)
            return 2
        if not indic_llama_assets_available():
            print(
                "--handwriting-table-assist requires IndicOCR GGUF weights under "
                "backend/models/indic-ocr-GGUF/ "
                "(IndicBlockOCR-Q8_0.gguf + mmproj-IndicBlockOCR-Q8_0.gguf).",
                file=sys.stderr,
            )
            return 2
        use_table_assist = True
    else:
        use_table_assist = selected_engine == OCR_ENGINE_VL and indic_llama_assets_available()

    use_stamp_removal = not bool(args.no_remove_stamps)

    pdf_paths = []
    for p in args.pdfs:
        if "*" in p or "?" in p:
            pdf_paths.extend(Path(f) for f in glob.glob(p))
        else:
            pdf_paths.append(Path(p))

    pdf_paths = [p.resolve() for p in dict.fromkeys(pdf_paths)]

    if not pdf_paths:
        print("No valid PDF or image files found matching the input. Please check your folder.", file=sys.stderr)
        return 1

    if args.out:
        base_out_dir = None
        out_path = Path(args.out)
        out_dir = out_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        error_log_path = out_dir / "ocr_errors.log"
    else:
        base_out_dir = DATA_DIR / "outputs"
        out_dir = create_extraction_output_dir(base_out_dir)
        out_path = out_dir / "structured_output.json"
        error_log_path = base_out_dir / "ocr_errors.log"

    print(f"Output folder: {out_dir}")

    print(f"Found {len(pdf_paths)} file(s) for processing.")
    if args.pages:
        print(f"Selected page range filter: '{args.pages}'")
    if args.llm_correct:
        print("Optional LLM OCR post-correction: ENABLED (skips digital PDF pages)")
    if use_table_assist:
        print("Handwriting table assist (IndicOCR): ENABLED by default")
    if use_stamp_removal:
        print("Colored stamp removal & seal box filtering: ENABLED by default")
    if selected_engine == OCR_ENGINE_INDIC:
        print(f"OCR Engine mode: {get_ocr_engine_display_name(selected_engine)}")
    if args.translate:
        tgt_check = normalize_lang_code(args.translate)
        caps = get_translation_capabilities()
        supported_targets = {item["code"] for item in caps.get("target_languages", [])}
        if tgt_check not in supported_targets:
            print(
                f"Offline translation target '{args.translate}' is not installed. "
                "Run `python setup_translation_models.py` first.",
                file=sys.stderr,
            )
            return 2
        print(f"Offline translation enabled: {args.source_lang} -> {tgt_check}")
    if selected_engine == OCR_ENGINE_INDIC:
        if not indic_llama_assets_available():
            print(
                "IndicOCR GGUF weights not found under backend/models/indic-ocr-GGUF/ "
                "(IndicBlockOCR-Q8_0.gguf + mmproj-IndicBlockOCR-Q8_0.gguf).",
                file=sys.stderr,
            )
            return 2
        print("Initializing offline IndicOCR Q8_0 (AI4Bharat / Bodhan AI) via llama-server...")
    else:
        print("Initializing PaddleOCR-VL 1.5 (CPU unless configured otherwise)...")
    init_start = time.perf_counter()
    try:
        if selected_engine == OCR_ENGINE_INDIC:
            start_managed_llama_server(concurrency=1, profile="indic")
            global_pipeline = None
        else:
            global_pipeline = create_ocr_pipeline(
                vl_backend=args.vl_backend,
                vl_server_url=args.vl_server_url,
            )
    except Exception as exc:
        print(f"\nCould not initialize {get_ocr_engine_display_name(selected_engine)}: {exc}", file=sys.stderr)
        return 2

    init_seconds = time.perf_counter() - init_start
    print(f"Model initialized in {init_seconds:.1f}s")

    try:
        documents = []
        errors = []
        successful_files = []
        skipped_files = []
        failed_files = []

        print("\n" + "-" * 50)
        print("Starting Batch Extraction")
        print("-" * 50)

        for idx, pdf in enumerate(pdf_paths, 1):
            print(f"\n[{idx}/{len(pdf_paths)}] Processing: {pdf.name}")
            doc, err = process_pdf_safe(
                pdf,
                global_pipeline,
                out_dir,
                pages=args.pages,
                password=args.password,
                enable_llm_correction=bool(args.llm_correct),
                enable_handwriting_table_assist=use_table_assist,
                enable_stamp_removal=use_stamp_removal,
                ocr_engine=selected_engine,
            )
            if doc:
                documents.append(doc)
                successful_files.append(pdf.name)
                p_count = doc.get("page_count", 0)
                tot_count = doc.get("total_document_pages", p_count)
                if args.pages:
                    print(f"  [SUCCESS] {pdf.name} - {p_count} page(s) processed (out of {tot_count} in doc)")
                else:
                    print(f"  [SUCCESS] {pdf.name} - {p_count} page(s) processed")
            elif err:
                errors.append(err)
                status = err.get("status", "failed")
                msg = err.get("message", "Unknown error")
                if status == "skipped":
                    skipped_files.append((pdf.name, msg))
                    print(f"  [WARNING] {pdf.name} - {msg} (Skipping)")
                    log_ocr_event(error_log_path, "WARNING", pdf.name, f"Skipped: {msg}")
                else:
                    failed_files.append((pdf.name, msg))
                    print(f"  [ERROR] {pdf.name} - {msg} (Failed)")
                    log_ocr_event(error_log_path, "ERROR", pdf.name, f"Failed: {msg}")

        total_pages = sum(d["page_count"] for d in documents)
        empty_pages = sum(1 for d in documents for p in d["pages"] if not p["regions"])
        all_regions = [r for d in documents for p in d["pages"] for r in p["regions"]]
        table_count = sum(1 for r in all_regions if r["type"] == "table")

        result = build_structured_result(
            documents=documents,
            errors=errors,
            performance={"model_initialization_seconds": round(init_seconds, 2)},
            total_submitted=len(pdf_paths),
            successful_count=len(successful_files),
            skipped_count=len(skipped_files),
            failed_count=len(failed_files),
        )

        comparison_lines = [
            "PADDLEOCR-VL READING-ORDER COMPARISON",
            "Before = original region sequence returned by the model.",
            "After  = column-aware sequence written to extracted_text.txt.",
            "Note: this compares ordering, not OCR character accuracy.\n",
        ]
        for doc in documents:
            comparison_lines.append(f"\n########## {doc['filename']} ##########")
            for page in doc["pages"]:
                comparison = page.pop("_comparison", {})
                comparison_lines.append(f"\n--- PAGE {page['page_number']} | columns detected: {page.get('layout', {}).get('column_count', 1)} ---")
                comparison_lines.append("\n[BEFORE: MODEL REGION ORDER]\n")
                comparison_lines.append(comparison.get("before", ""))
                comparison_lines.append("\n[AFTER: COLUMN-AWARE READING ORDER]\n")
                comparison_lines.append(comparison.get("after", ""))
        comparison_path = Path(args.comparison_out) if args.comparison_out else (out_dir / "before_after_comparison.txt")
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        comparison_path.write_text("\n".join(comparison_lines), encoding="utf-8")

        html_start = time.perf_counter()
        index_path, table_dir, html_table_count = write_html_outputs(documents, out_dir)
        if args.screenshot:
            screenshot_path = table_dir / "table_render.png"
            try:
                save_browser_screenshot(index_path, screenshot_path)
            except Exception as exc:
                errors.append({"stage": "screenshot", "type": type(exc).__name__, "message": str(exc)})
        html_seconds = time.perf_counter() - html_start

        excel_start = time.perf_counter()
        excel_files = []
        if not getattr(args, "no_excel", False):
            excel_files = export_documents_tables_to_excel(documents, out_dir)
        excel_seconds = time.perf_counter() - excel_start

        extracted_text = format_extracted_text(
            documents,
            extra_timings={"HTML": html_seconds, "Excel": excel_seconds},
        )
        (out_dir / "extracted_text.txt").write_text(extracted_text, encoding="utf-8")
        if base_out_dir is not None and out_dir != base_out_dir:
            (base_out_dir / "extracted_text.txt").write_text(extracted_text, encoding="utf-8")

        json_start = time.perf_counter()
        out_path.write_text(json.dumps(to_builtin(result), ensure_ascii=False, indent=2), encoding="utf-8")
        json_seconds = time.perf_counter() - json_start

        total_pipeline_seconds = time.perf_counter() - pipeline_start

        result["performance"].update({
            "json_generation_seconds": round(json_seconds, 2),
            "html_generation_seconds": round(html_seconds, 2),
            "excel_generation_seconds": round(excel_seconds, 2),
            "total_pipeline_seconds": round(total_pipeline_seconds, 2),
        })
        result["errors"] = errors
        out_path.write_text(json.dumps(to_builtin(result), ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n" + "=" * 58)
        print("BATCH EXTRACTION SUMMARY")
        print("=" * 58)
        print(f"Total Submitted: {len(pdf_paths)}")
        print(f"Successful     : {len(successful_files)}")
        print(f"Skipped        : {len(skipped_files)}")
        print(f"Failed         : {len(failed_files)}")
        print(f"Pages Processed: {total_pages}")
        print(f"Empty Pages    : {empty_pages}")
        print(f"Total Regions  : {len(all_regions)}")
        print(f"Total Tables   : {table_count}")
        print(f"Excel Workbooks: {len(excel_files)}")
        print(f"JSON Export    : {out_path}")
        print(f"Text Export    : {out_dir / 'extracted_text.txt'}")
        if error_log_path.exists():
            print(f"Error/Skip Log : {error_log_path}")
        print(f"Order Compare  : {comparison_path}")
        print(f"HTML Gallery   : {index_path}")

        if args.translate and documents:
            tgt_lang = normalize_lang_code(args.translate)
            trans_root = out_dir / "translations" / tgt_lang
            trans_root.mkdir(parents=True, exist_ok=True)
            translated_docs = [
                translate_document(d, target_language=tgt_lang, source_language=args.source_lang)
                for d in documents
            ]
            write_html_outputs(translated_docs, trans_root)
            if not getattr(args, "no_excel", False):
                export_documents_tables_to_excel(translated_docs, trans_root)
            trans_text = format_extracted_text(translated_docs)
            (trans_root / "extracted_text.txt").write_text(trans_text, encoding="utf-8")
            trans_json = build_structured_result(documents=translated_docs, errors=errors)
            (trans_root / "structured_output.json").write_text(
                json.dumps(to_builtin(trans_json), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            for tdoc in translated_docs:
                tstem = Path(tdoc.get("filename") or "document").stem
                try:
                    export_document_to_docx(tdoc, trans_root / f"{tstem}_extracted.docx")
                    export_document_to_pdf_report(tdoc, trans_root / f"{tstem}_extracted.pdf")
                except Exception as exc:
                    print(f"  [Warning] Translated DOCX/PDF export issue: {exc}")
            print(f"Translated Out : {trans_root}")

        print("\n" + "=" * 58)
        print("PERFORMANCE TIMINGS")
        print("=" * 58)
        print(f"Total Pipeline : {total_pipeline_seconds:.2f}s")
        print(f"Model Init     : {init_seconds:.2f}s")

        for doc in documents:
            dt = doc.get("timings", {})
            print(f"\n[{doc['filename']}] Loading: {dt.get('pdf_loading_seconds', 0):.2f}s | Prep: {dt.get('total_preprocessing_seconds', 0):.2f}s | OCR: {dt.get('total_inference_seconds', 0):.2f}s")

        return 0 if documents and not errors else 1
    finally:
        stop_managed_llama_server()


if __name__ == "__main__":
    raise SystemExit(main())
