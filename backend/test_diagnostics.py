"""Offline test suite for production observability, tracing, quarantine, health & feedback."""
from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import pymupdf as fitz
from fastapi import Response, UploadFile
from starlette.datastructures import Headers

import api
import diagnostics
import vlm_server


def _make_digital_pdf(
    path: Path,
    text: str = (
        "Invoice #12345 for Acme Industrial Supply Co. Total amount due: $99.00. "
        "Please remit payment within 30 days to account 4401-9982."
    ),
) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 90), text, fontsize=12)
    doc.save(str(path))
    doc.close()


class _DummyPipeline:
    def predict(self, *args, **kwargs):
        raise AssertionError("Digital PDF fast-path should bypass VLM predict()")


def _fake_request(request_id: str | None = None) -> SimpleNamespace:
    headers = {"X-Request-ID": request_id} if request_id else {}
    return SimpleNamespace(headers=headers, state=SimpleNamespace(request_id=request_id))


def _make_upload(filename: str, payload: bytes) -> UploadFile:
    return UploadFile(
        file=io.BytesIO(payload),
        filename=filename,
        headers=Headers({"content-type": "application/pdf"}),
    )


def _run_coroutine_sync(coro):
    """Step an async middleware/coroutine without opening an asyncio socketpair."""
    try:
        while True:
            coro.send(None)
    except StopIteration as done:
        return done.value


def run_tests() -> None:
    print("=" * 60)
    print("RUNNING PRODUCTION OBSERVABILITY TEST SUITE")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        orig_out = api.OUT_DIR
        orig_log = api.LOG_PATH
        orig_llama_log = vlm_server._LLAMA_LOG_FILE
        orig_backend = vlm_server._ACTIVE_VL_BACKEND
        orig_process_pdf = api.process_pdf

        api.OUT_DIR = tmp_dir
        api.LOG_PATH = tmp_dir / "ocr_errors.log"
        vlm_server._LLAMA_LOG_FILE = tmp_dir / "logs" / "llama_server.log"
        vlm_server._ACTIVE_VL_BACKEND = "native"
        vlm_server._LLAMA_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        vlm_server._LLAMA_LOG_FILE.write_text("line1: Vulkan device ready\nline2: slot 0 ok\n", encoding="utf-8")

        try:
            api.app.state.ocr_pipeline = _DummyPipeline()
            api.app.state.vl_backend = "native"
            api.app.state.ocr_lock = Lock()

            # 1. X-Request-ID middleware + GET / + GET /health
            req_mw = _fake_request("custom-trace-77")
            async def _next_ok(r):
                return Response(content="ok", status_code=200)
            resp_mw = _run_coroutine_sync(api.attach_request_id(req_mw, _next_ok))
            assert resp_mw.headers["X-Request-ID"] == "custom-trace-77"
            assert req_mw.state.request_id == "custom-trace-77"

            home_data = api.home()
            assert home_data["status"] == "running"
            assert home_data["health_url"] == "/health"

            r_health = api.health_check(recover=False)
            assert r_health.status_code == 200
            h_body = json.loads(r_health.body)
            assert h_body["status"] == "healthy"
            assert any("Vulkan device ready" in l for l in h_body["vlm"]["last_log_lines"])
            print("[PASS] Request ID middleware, GET /, and GET /health work cleanly")

            # Degraded /health when pipeline missing
            api.app.state.ocr_pipeline = None
            r_deg = api.health_check(recover=False)
            assert r_deg.status_code == 503
            assert json.loads(r_deg.body)["status"] == "degraded"
            api.app.state.ocr_pipeline = _DummyPipeline()
            print("[PASS] GET /health returns 503 degraded when model is unloaded")

            # 2. Sequential extraction_NNN directories (no overwriting)
            pdf_ok = tmp_dir / "sample_ok.pdf"
            _make_digital_pdf(pdf_ok)
            r_ext = api.extract_pdf(
                request=_fake_request("req-good-001"),
                file=_make_upload("sample_ok.pdf", pdf_ok.read_bytes()),
                password=None,
            )
            assert r_ext.status_code == 200
            body = json.loads(r_ext.body)
            assert body["request_id"] == "req-good-001"
            assert body["diagnostics"]["extraction_id"] == "extraction_001"
            assert body["diagnostics"]["pymupdf_pages"] == 1
            dir1 = tmp_dir / "extraction_001"
            assert Path(body["outputs"]["structured_json"]) == dir1 / "structured_output.json"
            assert (dir1 / "structured_output.json").is_file()
            assert (dir1 / "extracted_text.txt").is_file()
            assert (dir1 / "excel").is_dir()
            assert (dir1 / "table_html").is_dir()
            assert not (tmp_dir / "structured_output.json").exists()

            r_ext2 = api.extract_pdf(
                request=_fake_request("req-good-002"),
                file=_make_upload("sample_ok.pdf", pdf_ok.read_bytes()),
                password=None,
            )
            assert r_ext2.status_code == 200
            body2 = json.loads(r_ext2.body)
            assert body2["diagnostics"]["extraction_id"] == "extraction_002"
            dir2 = tmp_dir / "extraction_002"
            assert (dir2 / "structured_output.json").is_file()
            assert (dir1 / "structured_output.json").is_file()
            assert (tmp_dir / "extracted_text.txt").is_file()
            assert (tmp_dir / "extracted_text.txt").read_text(encoding="utf-8") == (dir2 / "extracted_text.txt").read_text(encoding="utf-8")
            assert (dir1 / "extracted_text.txt").is_file()

            # Shared CLI/API allocator continues sequentially (extraction_003)
            dir3 = diagnostics.create_extraction_output_dir(tmp_dir)
            assert dir3.name == "extraction_003"
            print("[PASS] Sequential outputs/extraction_001, extraction_002, extraction_003 isolated")

            # 3. Corrupt PDF rejection + quarantine
            r_bad = api.extract_pdf(
                request=_fake_request("req-corrupt-002"),
                file=_make_upload("broken.pdf", b"%PDF-1.4 corrupt bytes"),
                password=None,
            )
            assert r_bad.status_code == 400
            bad_json = json.loads(r_bad.body)
            assert bad_json["request_id"] == "req-corrupt-002"
            assert bad_json["stage"] == "encryption_check"
            assert (tmp_dir / "failed_jobs" / "req-corrupt-002" / "error.json").is_file()
            assert (tmp_dir / "failed_jobs" / "req-corrupt-002" / "broken.pdf").is_file()
            print("[PASS] Corrupt PDF returns request_id, stage, and quarantines input + error.json")

            # 4. Unhandled 500 error during extraction -> quarantined with llama log tail
            def _boom(*args, **kwargs):
                raise RuntimeError("Simulated VLM inference crash")

            api.process_pdf = _boom
            r_500 = api.extract_pdf(
                request=_fake_request("req-crash-003"),
                file=_make_upload("crash_doc.pdf", pdf_ok.read_bytes()),
                password=None,
            )
            assert r_500.status_code == 500
            c_json = json.loads(r_500.body)
            assert c_json["request_id"] == "req-crash-003"
            assert c_json["stage"] == "ocr_extraction"
            err_meta_path = tmp_dir / "failed_jobs" / "req-crash-003" / "error.json"
            assert err_meta_path.is_file()
            err_meta = json.loads(err_meta_path.read_text(encoding="utf-8"))
            assert "Simulated VLM inference crash" in err_meta["message"]
            assert any("Vulkan device ready" in l for l in err_meta["llama_log_tail"])
            api.process_pdf = orig_process_pdf
            print("[PASS] HTTP 500 captures stage, traceback, failed PDF & llama log tail")

            # 5. Quality inspection catches empty/low-text/slow pages
            quality = diagnostics.inspect_extraction_quality({
                "pages": [
                    {"page_number": 1, "extraction_method": "vlm", "status": "empty", "regions": [], "timings": {"inference_seconds": 1.0}},
                    {"page_number": 2, "extraction_method": "vlm", "status": "ok", "regions": [{"type": "text", "content": "abc"}], "timings": {"inference_seconds": 42.5}},
                ]
            })
            codes = {w["code"] for w in quality["warnings"]}
            assert {"empty_page", "low_text_vlm_page", "slow_vlm_page"} <= codes
            print("[PASS] inspect_extraction_quality flags empty, low-text, and slow pages")

            # 6. POST /feedback & GET /diagnostics/logs
            fb_res = api.submit_feedback(
                api.FeedbackRequest(
                    request_id="req-good-001",
                    issue_type="handwriting_error",
                    page_number=1,
                    notes="Digit 8 misread as 3",
                ),
                request=_fake_request("fb-001"),
            )
            assert fb_res["status"] == "recorded"
            assert (tmp_dir / "extraction_001" / "feedback.json").is_file()

            logs_data = api.get_diagnostics_logs(limit=20, level="ERROR")
            assert logs_data["stats"]["failed"] >= 2
            assert len(logs_data["quarantined_jobs"]) >= 2
            assert len(logs_data["recent_feedback"]) == 1
            print("[PASS] POST /feedback & GET /diagnostics/logs return correlated telemetry")

            print("\nALL 6 OBSERVABILITY TESTS PASSED!")
        finally:
            api.OUT_DIR = orig_out
            api.LOG_PATH = orig_log
            vlm_server._LLAMA_LOG_FILE = orig_llama_log
            vlm_server._ACTIVE_VL_BACKEND = orig_backend
            api.process_pdf = orig_process_pdf


if __name__ == "__main__":
    run_tests()
