"""Unit & integration tests for IndicOCR Q8_0 mode, adaptive preprocessing & Marathi post-processor."""
from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import cv2
import numpy as np
import pymupdf as fitz
from fastapi import UploadFile
from starlette.datastructures import Headers

import api
import cli
import exporters
import indic_ocr
import marathi_postprocessor
import ocr_engines
import pdf_extractor
import pdf_to_images
import pipeline
import post_processor


class _FailIfVlCalled:
    def predict(self, *args, **kwargs):
        raise AssertionError("PaddleOCRVL predict() must not run when ocr_engine='indic'")


def _fake_request(request_id: str = "req-indic-test"):
    return SimpleNamespace(headers={"X-Request-ID": request_id}, state=SimpleNamespace(request_id=request_id))


def _make_upload(filename: str, payload: bytes) -> UploadFile:
    return UploadFile(
        file=io.BytesIO(payload),
        filename=filename,
        headers=Headers({"content-type": "application/pdf"}),
    )


def run_tests() -> None:
    print("=" * 60)
    print("RUNNING INDICOCR, ADAPTIVE PREP & MARATHI POST-PROC TESTS")
    print("=" * 60)

    # 1. Adaptive preprocessing chooses clean_color on crisp pages, enhanced_gray on faint pages
    clean_img = np.full((600, 800, 3), 250, dtype=np.uint8)
    cv2.putText(clean_img, "Crisp Scan 123", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 140), 4)
    out_clean, info_clean = pdf_to_images.preprocess_adaptive(clean_img, preserve_color=True)
    assert info_clean["strategy"] == "clean_color", info_clean
    assert out_clean.ndim == 3, out_clean.shape

    faint_img = np.full((600, 800, 3), 175, dtype=np.uint8)
    cv2.putText(faint_img, "Faint Ink", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (125, 125, 125), 3)
    out_faint, info_faint = pdf_to_images.preprocess_adaptive(faint_img, preserve_color=True)
    assert info_faint["strategy"] == "enhanced_gray", info_faint
    assert out_faint.ndim == 2, out_faint.shape
    print("[PASS] Adaptive preprocessing protects crisp color scans and enhances faint scans")

    # 2. English ligature + Devanagari safe regex cleanup in post_processor.py
    en_fixed = post_processor.preprocess_ocr_text("ofﬁce ﬂow and eﬀect\u200b cleanly.")
    assert en_fixed == "office flow and effect cleanly.", repr(en_fixed)
    mr_norm = post_processor.preprocess_ocr_text("मराठी वाक्य आहे|")
    assert mr_norm == "मराठी वाक्य आहे।", repr(mr_norm)
    print("[PASS] Post-processor expands English ligatures and normalizes Devanagari danda")

    # 3. Offline Marathi dictionary + visual confusion corrector
    sample_mr = "शंमर धागे वस्भ स्वामाविक स्हणजे त्यामुले पंजाव उथल अति करीत 123 English"
    vocab = marathi_postprocessor.load_marathi_dictionary()
    if vocab:
        fixed_mr, n_fixes = marathi_postprocessor.correct_marathi_text(sample_mr)
        assert n_fixes >= 5, (n_fixes, fixed_mr)
        assert "शंभर" in fixed_mr
        assert "वस्त्र" in fixed_mr
        assert "स्वाभाविक" in fixed_mr
        assert "म्हणजे" in fixed_mr
        assert "त्यामुळे" in fixed_mr
        assert "पंजाब" in fixed_mr
        assert "उथळ" in fixed_mr
        assert "अति" in fixed_mr and "करीत" in fixed_mr
        assert "123 English" in fixed_mr
        print(f"[PASS] Offline Marathi dictionary corrector fixed {n_fixes} visual errors with zero English/num drift")
    else:
        print("[SKIP] mr_IN.dic not present; verified graceful fallback")

    # Table protection in correct_marathi_blocks
    table_blk = {"type": "table", "content": "शंमर | वस्भ", "table_html": "<table><tr><td>शंमर</td></tr></table>"}
    out_blks, _ = marathi_postprocessor.correct_marathi_blocks([table_blk])
    assert out_blks[0]["content"] == "शंमर | वस्भ"

    # 4. IndicOCR markdown/HTML region parser
    raw_indic = (
        "# Quarterly Review\n\n"
        "During the last quarter, response times improved.\n\n"
        "<table><thead><tr><th>Metric</th><th>Value</th></tr></thead>"
        "<tbody><tr><td>Completed</td><td>1,480</td></tr></tbody></table>\n\n"
        "Summary paragraph here."
    )
    regs = indic_ocr.parse_indic_markdown_to_regions(raw_indic, page_width=1000, page_height=1400)
    assert [r["type"] for r in regs] == ["title", "text", "table", "text"], regs
    assert regs[0]["content"] == "Quarterly Review"
    assert regs[2]["table_data"] == [["Metric", "Value"], ["Completed", "1,480"]]
    assert "<table>" in regs[2]["table_html"].lower()

    md_table_regs = indic_ocr.parse_indic_markdown_to_regions(
        "Intro\n\n| Col A | Col B |\n| --- | --- |\n| 1 | 2 |\n\nOutro"
    )
    assert [r["type"] for r in md_table_regs] == ["text", "table", "text"], md_table_regs
    print("[PASS] IndicOCR parser converts headings, prose, HTML tables & Markdown tables into regions")

    # 5. Facade & alias checks
    assert pipeline.OCR_ENGINE_INDIC == "indic"
    assert ocr_engines.normalize_ocr_engine("indic") == "indic"
    assert ocr_engines.normalize_ocr_engine("Indic-OCR") == "indic"
    assert ocr_engines.normalize_ocr_engine("ai4bharat") == "indic"
    assert ocr_engines.get_ocr_engine_display_name("indic") == "IndicOCR Q8_0 (AI4Bharat / Bodhan AI)"
    engines = ocr_engines.get_supported_ocr_engines()
    assert {e["id"] for e in engines} == {"vl", "indic"}
    try:
        ocr_engines.normalize_ocr_engine("marathi")
    except ValueError:
        pass
    else:
        raise AssertionError("The removed Marathi PaddleOCR engine must not be accepted")
    legacy_engine_response = api.extract_pdf(
        request=_fake_request("req-removed-marathi-engine"),
        file=_make_upload("legacy.pdf", b""),
        ocr_engine="marathi",
    )
    assert legacy_engine_response.status_code == 400
    assert json.loads(legacy_engine_response.body)["stage"] == "ocr_engine_validation"

    # 6. End-to-end mocked scanned PDF, API & CLI routing for ocr_engine="indic"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        scanned_pdf = tmp_dir / "mixed_scan.pdf"
        doc = fitz.open()
        doc.new_page(width=595, height=842)
        doc.save(str(scanned_pdf))
        doc.close()

        mock_reply = (
            "# शिक्षण\n\n"
            "एक धागा सुखाचा, शंमर धागे दुःखाचे.\n\n"
            "<table><tr><th>Item</th><th>Qty</th></tr><tr><td>Pen</td><td>10</td></tr></table>"
        )
        orig_transcribe = indic_ocr._transcribe_with_recovery
        orig_avail = indic_ocr.indic_llama_assets_available
        orig_api_avail = api.indic_llama_assets_available
        orig_ensure = api.ensure_vlm_healthy
        orig_out = api.OUT_DIR
        orig_log = api.LOG_PATH
        orig_shots = api.save_browser_screenshots
        orig_pipe = getattr(api.app.state, "ocr_pipeline", None)
        orig_lock = getattr(api.app.state, "ocr_lock", None)

        indic_ocr._transcribe_with_recovery = lambda path, **kw: mock_reply
        indic_ocr.indic_llama_assets_available = lambda: True
        api.indic_llama_assets_available = lambda: True
        api.OUT_DIR = tmp_dir / "outputs"
        api.LOG_PATH = api.OUT_DIR / "ocr_errors.log"
        api.save_browser_screenshots = lambda pairs: []
        api.app.state.ocr_pipeline = _FailIfVlCalled()
        api.app.state.ocr_lock = Lock()
        ensure_calls = []
        api.ensure_vlm_healthy = lambda auto_restart=True, profile=None: (
            ensure_calls.append(profile) or {"ready": True, "profile": profile, "server_url": "http://127.0.0.1:8080/v1"}
        )

        try:
            r_api = api.extract_pdf(
                request=_fake_request("req-indic-api"),
                file=_make_upload("mixed_scan.pdf", scanned_pdf.read_bytes()),
                ocr_engine="indic",
            )
            assert r_api.status_code == 200
            body = json.loads(r_api.body)
            assert body["ocr_engine"] == "indic"
            assert body["model"] == "IndicOCR Q8_0 (AI4Bharat / Bodhan AI)"
            assert body["vl_backend"] == "indic-ocr-llama-cpp"
            assert body["summary"]["table_count"] == 1
            assert body["summary"]["excel_workbook_count"] == 1
            assert ensure_calls == ["indic"], ensure_calls
            if vocab:
                assert "शंभर" in json.dumps(body["document"], ensure_ascii=False)
            assert Path(body["outputs"]["excel_tables"][0]).is_file()
            print("[PASS] API /extract(ocr_engine='indic') switches profile, runs dict cleanup & exports Excel")

            # CLI test
            orig_argv = list(sys.argv)
            orig_cli_avail = cli.indic_llama_assets_available
            orig_cli_start = cli.start_managed_llama_server
            orig_cli_stop = cli.stop_managed_llama_server
            started_profiles = []
            try:
                cli.indic_llama_assets_available = lambda: True
                cli.start_managed_llama_server = lambda concurrency=1, profile="vl": (
                    started_profiles.append(profile) or "http://127.0.0.1:8080/v1"
                )
                cli.stop_managed_llama_server = lambda: None
                sys.argv = ["cli.py", str(scanned_pdf), "--ocr-engine", "indic", "--out", str(tmp_dir / "indic_cli.json")]
                assert cli.main() == 0
                assert started_profiles == ["indic"], started_profiles
                cli_data = json.loads((tmp_dir / "indic_cli.json").read_text(encoding="utf-8"))
                assert cli_data["run"]["ocr_engine"] == "indic"
                assert cli_data["run"]["vl_backend"] == "indic-ocr-llama-cpp"
                print("[PASS] CLI --ocr-engine indic starts indic profile and exports structured output")
            finally:
                cli.indic_llama_assets_available = orig_cli_avail
                cli.start_managed_llama_server = orig_cli_start
                cli.stop_managed_llama_server = orig_cli_stop
                sys.argv = orig_argv
        finally:
            indic_ocr._transcribe_with_recovery = orig_transcribe
            indic_ocr.indic_llama_assets_available = orig_avail
            api.indic_llama_assets_available = orig_api_avail
            api.ensure_vlm_healthy = orig_ensure
            api.OUT_DIR = orig_out
            api.LOG_PATH = orig_log
            api.save_browser_screenshots = orig_shots
            api.app.state.ocr_pipeline = orig_pipe
            api.app.state.ocr_lock = orig_lock

    print("\nALL INDICOCR, ADAPTIVE PREPROCESSING & MARATHI POST-PROCESSOR TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
