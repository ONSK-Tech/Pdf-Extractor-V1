"""Offline unit & API integration tests for optional Marathi / Devanagari OCR mode."""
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

import pymupdf as fitz
from fastapi import UploadFile
from PIL import Image
from starlette.datastructures import Headers

import api
import cli
import exporters
import marathi_ocr
import pdf_extractor
import pipeline


class _FailIfVlmCalledPipeline:
    def predict(self, *args, **kwargs):
        raise AssertionError("Default VLM predict() must not run when ocr_engine='marathi'")


class _MockMarathiPaddleOCR:
    is_marathi_ocr = True

    def __init__(self):
        self.calls: list[str] = []

    def predict(self, image_path: str):
        self.calls.append(str(image_path))
        payload = {
            "res": {
                "rec_texts": [
                    "PAGE No.",
                    "DATE / /",
                    "शिक्षण..... शाळेतलं अन् व्यवहारातलं",
                    "लेखक : व पु काळे",
                    "सुलेखन: माणिक पासलकर",
                ],
                "rec_scores": [0.95, 0.90, 0.88, 0.91, 0.89],
                "rec_boxes": [
                    [20, 15, 180, 40],
                    [20, 42, 180, 68],
                    [60, 120, 680, 170],
                    [60, 210, 420, 250],
                    [60, 260, 450, 300],
                ],
            }
        }
        return [SimpleNamespace(json=lambda: payload)]


def _fake_request(request_id: str = "req-mr-test"):
    return SimpleNamespace(headers={"X-Request-ID": request_id}, state=SimpleNamespace(request_id=request_id))


def _make_upload(filename: str, payload: bytes, content_type: str = "application/pdf") -> UploadFile:
    return UploadFile(
        file=io.BytesIO(payload),
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


def run_tests() -> None:
    print("=" * 60)
    print("RUNNING MARATHI / DEVANAGARI OCR MODE TEST SUITE")
    print("=" * 60)

    # 1. Normalization & facade exports
    assert pipeline.OCR_ENGINE_VL == "vl"
    assert pipeline.OCR_ENGINE_MARATHI == "marathi"
    assert marathi_ocr.normalize_ocr_engine(None) == "vl"
    assert marathi_ocr.normalize_ocr_engine("") == "vl"
    assert marathi_ocr.normalize_ocr_engine("VL") == "vl"
    assert marathi_ocr.normalize_ocr_engine("marathi") == "marathi"
    assert marathi_ocr.normalize_ocr_engine("mr") == "marathi"
    assert marathi_ocr.normalize_ocr_engine("Devanagari") == "marathi"
    assert marathi_ocr.get_ocr_engine_display_name("vl") == "PaddleOCR-VL 1.5"
    assert marathi_ocr.get_ocr_engine_display_name("marathi") == "PaddleOCR Marathi (devanagari_PP-OCRv5)"
    try:
        marathi_ocr.normalize_ocr_engine("unknown_engine")
        raise AssertionError("Expected ValueError for unsupported ocr_engine")
    except ValueError:
        pass
    print("[PASS] OCR engine normalization, aliases & facade exports verified")

    # 2. Poly fallback and region conversion
    poly_pred = {
        "res": {
            "rec_texts": ["   ", "मराठी ओळ एक", "पुढील ओळ"],
            "rec_scores": [0.99, 0.87, 0.42],
            "rec_polys": [
                [[0, 0], [10, 0], [10, 10], [0, 10]],
                [[50, 100], [420, 105], [418, 145], [48, 140]],
                [[50, 160], [320, 160], [320, 200], [50, 200]],
            ],
        }
    }
    regs = marathi_ocr.extract_marathi_regions(poly_pred)
    assert len(regs) == 2
    assert regs[0]["content"] == "मराठी ओळ एक"
    assert regs[0]["bbox"] == [48.0, 100.0, 420.0, 145.0]
    assert regs[0]["confidence"] == 0.87
    filtered_regs = marathi_ocr.extract_marathi_regions(poly_pred, score_threshold=0.5)
    assert len(filtered_regs) == 1
    print("[PASS] Polygon fallback & confidence filtering work cleanly")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 3. Scanned PDF & Image processing with ocr_engine="marathi" (VLM untouched)
        scanned_pdf = tmp_dir / "marathi_scan.pdf"
        doc = fitz.open()
        doc.new_page(width=595, height=842)
        doc.save(str(scanned_pdf))
        doc.close()

        scan_img = tmp_dir / "marathi_note.png"
        Image.new("RGB", (600, 400), (255, 255, 255)).save(scan_img)

        mock_mr = _MockMarathiPaddleOCR()
        orig_get_mr = pdf_extractor.get_marathi_ocr_pipeline
        orig_api_get_mr = api.get_marathi_ocr_pipeline
        pdf_extractor.get_marathi_ocr_pipeline = lambda: mock_mr
        api.get_marathi_ocr_pipeline = lambda: mock_mr

        orig_out = api.OUT_DIR
        orig_log = api.LOG_PATH
        orig_ensure = api.ensure_vlm_healthy
        orig_shots = api.save_browser_screenshots
        orig_pipe = getattr(api.app.state, "ocr_pipeline", None)
        orig_lock = getattr(api.app.state, "ocr_lock", None)

        api.OUT_DIR = tmp_dir / "outputs"
        api.LOG_PATH = api.OUT_DIR / "ocr_errors.log"
        api.app.state.ocr_pipeline = _FailIfVlmCalledPipeline()
        api.app.state.ocr_lock = Lock()
        api.save_browser_screenshots = lambda pairs: []

        def _fail_if_vlm_health_checked(*args, **kwargs):
            raise AssertionError("ensure_vlm_healthy must not run when ocr_engine='marathi'")

        api.ensure_vlm_healthy = _fail_if_vlm_health_checked

        try:
            pdf_result = pdf_extractor.process_pdf(
                scanned_pdf,
                _FailIfVlmCalledPipeline(),
                tmp_dir,
                interactive=False,
                ocr_engine="marathi",
            )
            assert pdf_result["ocr_engine"] == "marathi"
            assert pdf_result["ocr_model"] == "PaddleOCR Marathi (devanagari_PP-OCRv5)"
            assert pdf_result["pages"][0]["extraction_method"] == "paddleocr_mr"
            texts = [r["content"] for r in pdf_result["pages"][0]["regions"]]
            merged = "\n".join(texts)
            assert "PAGE No." not in merged and "DATE / /" not in merged
            assert "शिक्षण..... शाळेतलं अन् व्यवहारातलं" in merged
            assert "लेखक : व पु काळे" in merged
            assert "सुलेखन: माणिक पासलकर" in merged

            img_result = pdf_extractor.process_pdf(
                scan_img,
                _FailIfVlmCalledPipeline(),
                tmp_dir,
                interactive=False,
                ocr_engine="mr",
            )
            assert img_result["input_type"] == "image"
            assert img_result["ocr_engine"] == "marathi"
            assert img_result["pages"][0]["extraction_method"] == "paddleocr_mr"
            assert len(mock_mr.calls) == 2

            structured = exporters.build_structured_result([pdf_result])
            assert structured["run"]["ocr_engine"] == "marathi"
            assert structured["run"]["model"] == "PaddleOCR Marathi (devanagari_PP-OCRv5)"
            assert structured["run"]["vl_backend"] == "paddleocr-mr-cpu"
            txt_out = exporters.format_extracted_text([pdf_result])
            assert "[OCR ENGINE] PaddleOCR Marathi (devanagari_PP-OCRv5)" in txt_out
            print("[PASS] Scanned PDF, image extraction & exporters work with Marathi engine")

            # 4. API endpoints (/health, /languages, /extract with vl default vs marathi vs invalid)
            r_langs = api.list_languages()
            assert any(e["id"] == "vl" and e["default"] is True for e in r_langs["ocr_engines"])
            assert any(e["id"] == "marathi" and e["default"] is False for e in r_langs["ocr_engines"])

            r_bad = api.extract_pdf(
                request=_fake_request("req-mr-bad"),
                file=_make_upload("doc.pdf", scanned_pdf.read_bytes()),
                ocr_engine="invalid_engine",
            )
            assert r_bad.status_code == 400
            assert json.loads(r_bad.body)["stage"] == "ocr_engine_validation"

            r_api = api.extract_pdf(
                request=_fake_request("req-mr-api"),
                file=_make_upload("marathi_scan.pdf", scanned_pdf.read_bytes()),
                ocr_engine="marathi",
            )
            assert r_api.status_code == 200
            body = json.loads(r_api.body)
            assert body["status"] == "success"
            assert body["ocr_engine"] == "marathi"
            assert body["model"] == "PaddleOCR Marathi (devanagari_PP-OCRv5)"
            assert body["vl_backend"] == "paddleocr-mr-cpu"
            assert "सुलेखन: माणिक पासलकर" in json.dumps(body["document"], ensure_ascii=False)

            listed = api.list_extractions(limit=25)["extractions"]
            assert listed[0]["ocr_engine"] == "marathi"
            loaded = json.loads(api.load_saved_extraction(listed[0]["extraction_id"], _fake_request()).body)
            assert loaded["ocr_engine"] == "marathi"
            assert loaded["model"] == "PaddleOCR Marathi (devanagari_PP-OCRv5)"
            print("[PASS] FastAPI /languages, /extract(ocr_engine='marathi'), /extractions & exports work")

            # 5. CLI parser flag check (--ocr-engine default vs marathi)
            orig_argv = list(sys.argv)
            try:
                sys.argv = ["cli.py", str(scanned_pdf), "--ocr-engine", "marathi", "--out", str(tmp_dir / "cli_out.json")]
                orig_cli_mr = cli.get_marathi_ocr_pipeline
                orig_cli_create = cli.create_ocr_pipeline
                cli.get_marathi_ocr_pipeline = lambda: mock_mr
                cli.create_ocr_pipeline = lambda **kw: (_ for _ in ()).throw(
                    AssertionError("create_ocr_pipeline must not be called for --ocr-engine marathi")
                )
                rc = cli.main()
                assert rc == 0
                cli_json = json.loads((tmp_dir / "cli_out.json").read_text(encoding="utf-8"))
                assert cli_json["run"]["ocr_engine"] == "marathi"
                assert cli_json["run"]["model"] == "PaddleOCR Marathi (devanagari_PP-OCRv5)"
                print("[PASS] CLI --ocr-engine marathi skips VLM init and exports structured output")
            finally:
                cli.get_marathi_ocr_pipeline = orig_cli_mr
                cli.create_ocr_pipeline = orig_cli_create
                sys.argv = orig_argv
        finally:
            pdf_extractor.get_marathi_ocr_pipeline = orig_get_mr
            api.get_marathi_ocr_pipeline = orig_api_get_mr
            api.OUT_DIR = orig_out
            api.LOG_PATH = orig_log
            api.ensure_vlm_healthy = orig_ensure
            api.save_browser_screenshots = orig_shots
            api.app.state.ocr_pipeline = orig_pipe
            api.app.state.ocr_lock = orig_lock

    print("\nALL MARATHI OCR MODE TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
