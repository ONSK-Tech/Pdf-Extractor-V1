"""Offline test suite for production observability, tracing, quarantine, health & feedback."""
from __future__ import annotations

import io
import json
import os
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from threading import Lock, Thread
from types import SimpleNamespace
from urllib.parse import unquote

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pymupdf as fitz
from fastapi import HTTPException, Response, UploadFile
from starlette.datastructures import Headers

import api
import diagnostics
import layout_sort
import llm_corrector
import pdf_extractor
import pipeline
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


def _make_digital_table_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 48), "Quarterly Summary Report for Acme Industrial Corp", fontsize=12)
    rows = [["Item", "Qty", "Total"], ["Bolt", "10", "$50"], ["Nut", "20", "$30"]]
    x0, y0, col_w, row_h = 60, 80, 140, 28
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            rect = fitz.Rect(x0 + c_idx * col_w, y0 + r_idx * row_h, x0 + (c_idx + 1) * col_w, y0 + (r_idx + 1) * row_h)
            page.draw_rect(rect)
            page.insert_text((rect.x0 + 8, rect.y0 + 18), val, fontsize=11)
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
            api._set_progress("test-queued-progress", "waiting", 0, 2)
            queued_progress = api.get_extract_progress("test-queued-progress")
            assert queued_progress["fraction"] == 0.0
            assert queued_progress["indeterminate"] is True
            api._set_progress("test-queued-progress", "grid_ocr", 1, 2, detail="Grid OCR page 3 (1/2) · cell 4/8")
            grid_prog = api.get_extract_progress("test-queued-progress")
            assert 0.86 <= grid_prog["fraction"] <= 0.885 and grid_prog["detail"] == "Grid OCR page 3 (1/2) · cell 4/8"
            api._set_progress("test-queued-progress", "table_assist", 1, 2, detail="Table assist page 4 (1/2) · table 1/1")
            assist_prog = api.get_extract_progress("test-queued-progress")
            assert 0.885 <= assist_prog["fraction"] <= 0.91 and assist_prog["detail"] == "Table assist page 4 (1/2) · table 1/1"
            api._PROGRESS_STATE.pop("test-queued-progress", None)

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

            # 7. /inspect + /progress + Word/PDF/ZIP exports + /downloads/... + /workspace
            orig_shots = api.save_browser_screenshots
            orig_dist = api._FRONTEND_DIST_DIR
            try:
                api.save_browser_screenshots = lambda pairs: [dst.write_bytes(b"PNG") for _, dst in pairs if not dst.is_file()]
                pdf_tbl = tmp_dir / "table doc.pdf"
                _make_digital_table_pdf(pdf_tbl)

                # /inspect normal PDF
                insp_ok = api.inspect_pdf_upload(file=_make_upload("table doc.pdf", pdf_tbl.read_bytes()))
                assert insp_ok["page_count"] == 1 and insp_ok["password_protected"] is False

                # /inspect encrypted PDF (without password)
                enc_pdf = tmp_dir / "enc_inspect.pdf"
                edoc = fitz.open()
                edoc.new_page()
                edoc.new_page()
                edoc.save(str(enc_pdf), encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
                edoc.close()
                insp_enc = api.inspect_pdf_upload(file=_make_upload("enc_inspect.pdf", enc_pdf.read_bytes()))
                assert insp_enc["page_count"] == 2 and insp_enc["password_protected"] is True

                # /inspect corrupt PDF -> 400
                insp_bad = api.inspect_pdf_upload(file=_make_upload("bad.pdf", b"%PDF-1.4 broken"))
                assert insp_bad.status_code == 400 and "detail" in json.loads(insp_bad.body)

                # /extract with progress_token + /progress/{token} + Word/PDF downloads
                r_tbl = api.extract_pdf(
                    request=_fake_request("req-tbl-004"),
                    file=_make_upload("table doc.pdf", pdf_tbl.read_bytes()),
                    password=None,
                    progress_token="tok-tbl-004",
                )
                assert r_tbl.status_code == 200
                prog = api.get_extract_progress("tok-tbl-004")
                assert prog["phase"] == "completed" and prog["active"] is False and prog["completed_pages"] == 1 and prog["total_pages"] == 1
                assert prog["fraction"] == 1.0

                # Stop extraction endpoint -> clean status="stopped"
                stop_resp = api.stop_extract_progress("tok-stop-005")
                assert stop_resp["stop_requested"] is True
                r_stopped = api.extract_pdf(
                    request=_fake_request("req-stop-005"),
                    file=_make_upload("table doc.pdf", pdf_tbl.read_bytes()),
                    password=None,
                    progress_token="tok-stop-005",
                )
                assert r_stopped.status_code == 200
                assert json.loads(r_stopped.body)["status"] == "stopped"

                tbl_body = json.loads(r_tbl.body)
                kinds = {d["kind"] for d in tbl_body["downloads"]}
                assert {"Word", "PDF", "Text", "JSON", "Excel", "HTML gallery", "Image"} <= kinds, kinds

                for item in tbl_body["downloads"]:
                    rel = unquote(item["path"].removeprefix("/downloads/"))
                    resp_dl = api.download_output_file(rel)
                    assert Path(resp_dl.path).is_file()
                    if item["kind"] == "HTML gallery":
                        with zipfile.ZipFile(resp_dl.path, "r") as zf:
                            assert "index.html" in zf.namelist()
                    elif item["kind"] == "PDF":
                        with fitz.open(resp_dl.path) as rpdf:
                            assert len(rpdf) >= 1 and "Quarterly" in rpdf[0].get_text()
                    elif item["kind"] == "Word":
                        from docx import Document as _DocxDoc
                        wdoc = _DocxDoc(resp_dl.path)
                        assert len(wdoc.tables) == 1

                # Block path traversal and restricted logs via /downloads
                for forbidden in ("../api.py", "logs/llama_server.log"):
                    try:
                        api.download_output_file(forbidden)
                        raise AssertionError(f"Expected 403 for {forbidden}")
                    except HTTPException as exc:
                        assert exc.status_code == 403

                # /workspace when dist not built -> 503 help HTML; when built -> FileResponse
                missing_dist = tmp_dir / "no_dist"
                api._FRONTEND_DIST_DIR = missing_dist
                ws_503 = api.serve_workspace("")
                assert ws_503.status_code == 503

                mock_dist = tmp_dir / "dist"
                (mock_dist / "assets").mkdir(parents=True)
                (mock_dist / "index.html").write_text("<html><body>Workspace UI</body></html>", encoding="utf-8")
                (mock_dist / "assets" / "bundle.js").write_text("console.log('ok');", encoding="utf-8")
                api._FRONTEND_DIST_DIR = mock_dist
                ws_ok = api.serve_workspace("")
                assert Path(ws_ok.path) == (mock_dist / "index.html").resolve()
                asset_ok = api.serve_root_assets("bundle.js")
                assert Path(asset_ok.path) == (mock_dist / "assets" / "bundle.js").resolve()
                assert api.home()["frontend_built"] is True
                print("[PASS] Frontend downloads, HTML ZIP, security checks, and /workspace serving work")
            finally:
                api.save_browser_screenshots = orig_shots
                api._FRONTEND_DIST_DIR = orig_dist

            # 8. Vulkan ErrorDeviceLost detection + mid-PDF recovery with CPU fallback
            orig_proc = vlm_server._MANAGED_LLAMA_PROC
            orig_port = vlm_server._MANAGED_LLAMA_PORT
            orig_url = vlm_server._MANAGED_LLAMA_URL
            orig_cfg_url = vlm_server._CONFIGURED_VL_SERVER_URL
            orig_ready_fn = vlm_server._is_llama_server_ready
            orig_pred_fn = pdf_extractor._predict_with_grouped_text
            orig_rec_fn = pdf_extractor.recover_managed_llama_server
            orig_log_path = vlm_server._MANAGED_LLAMA_LOG_PATH
            orig_start_fn = vlm_server.start_managed_llama_server
            orig_stop_fn = vlm_server.stop_managed_llama_server
            try:
                assert vlm_server._cpu_only_device_args("0") == [
                    "--device", "none", "--mmproj-device", "none",
                ]
                assert vlm_server._cpu_only_device_args("99") == []

                fake_proc = SimpleNamespace(pid=99999, poll=lambda: None)
                vlm_server._MANAGED_LLAMA_PROC = fake_proc
                vlm_server._MANAGED_LLAMA_PORT = 8080
                vlm_server._MANAGED_LLAMA_URL = "http://127.0.0.1:8080/v1"
                vlm_server._CONFIGURED_VL_SERVER_URL = None
                vlm_server._ACTIVE_VL_BACKEND = "llama-cpp-server"
                vlm_server._MANAGED_LLAMA_LOG_PATH = vlm_server._LLAMA_LOG_FILE
                vlm_server._is_llama_server_ready = lambda url, timeout=1.0: True

                # Active run logged ErrorDeviceLost -> status must mark vulkan_device_lost & ready=False
                vlm_server._LLAMA_LOG_FILE.write_text(
                    "=== starting llama-server on port 8080 ===\n"
                    "ggml_vulkan: device lost on Vulkan0\n"
                    "vk::Queue::submit: ErrorDeviceLost\n",
                    encoding="utf-8",
                )
                st_lost = vlm_server.get_managed_llama_status()
                assert st_lost["vulkan_device_lost"] is True
                assert st_lost["ready"] is False

                # Subsequent clean startup banner clears previous ErrorDeviceLost
                vlm_server._LLAMA_LOG_FILE.write_text(
                    "ggml_vulkan: device lost on Vulkan0\n"
                    "=== starting llama-server on port 8080 ===\n"
                    "srv server_on_li: listening on http://127.0.0.1:8080\n",
                    encoding="utf-8",
                )
                st_clean = vlm_server.get_managed_llama_status()
                assert st_clean["vulkan_device_lost"] is False
                assert st_clean["ready"] is True

                # Mid-PDF recovery: fails twice on GPU (Connection error), restarts on GPU then CPU fallback
                attempts = []
                recovers = []

                def _flaky_predict(pipeline, batch_paths, vlm_extra_args, max_new_tokens=1024, max_group_pixels=450000):
                    attempts.append(max_group_pixels)
                    if len(attempts) <= 2:
                        raise ConnectionError("Connection error.")
                    return [{"res": {"parsing_res_list": []}}]

                def _fake_recover(force_cpu=False):
                    recovers.append(force_cpu)
                    return {"restarted": True, "port_changed": False, "server_url": "http://127.0.0.1:8080/v1", "cpu_fallback": force_cpu}

                pdf_extractor._predict_with_grouped_text = _flaky_predict
                pdf_extractor.recover_managed_llama_server = _fake_recover
                preds, _ = pdf_extractor._predict_batch_with_recovery(_DummyPipeline(), ["page_1.png"], {})
                assert len(preds) == 1
                assert recovers == [False, True], recovers
                assert attempts == [450000, 300000, 300000], attempts

                # Confirmed device loss should skip another GPU restart and retry on CPU.
                vlm_server._LLAMA_LOG_FILE.write_text(
                    "=== starting llama-server on port 8080 ===\n"
                    "ggml_vulkan: device lost on Vulkan0\n"
                    "vk::Queue::submit: ErrorDeviceLost\n",
                    encoding="utf-8",
                )
                attempts.clear()
                recovers.clear()

                def _vulkan_failure_then_success(
                    pipeline, batch_paths, vlm_extra_args, max_new_tokens=1024, max_group_pixels=450000,
                ):
                    attempts.append(max_group_pixels)
                    if len(attempts) == 1:
                        raise RuntimeError("InternalServerError: failed to process mtmd chunk")
                    return [{"res": {"parsing_res_list": []}}]

                pdf_extractor._predict_with_grouped_text = _vulkan_failure_then_success
                preds, _ = pdf_extractor._predict_batch_with_recovery(_DummyPipeline(), ["page_1.png"], {})
                assert len(preds) == 1
                assert recovers == [True], recovers
                assert attempts == [450000, 300000], attempts

                restart_args = []
                vlm_server.stop_managed_llama_server = lambda: None
                vlm_server.start_managed_llama_server = lambda **kwargs: (
                    restart_args.append(kwargs) or "http://127.0.0.1:8080/v1"
                )
                vlm_server.recover_managed_llama_server(force_cpu=True)
                assert restart_args[0]["gpu_layers"] == 0
                assert restart_args[0]["reuse_existing"] is False
                print("[PASS] Vulkan ErrorDeviceLost detection and CPU-only multimodal recovery work")
            finally:
                vlm_server._MANAGED_LLAMA_PROC = orig_proc
                vlm_server._MANAGED_LLAMA_PORT = orig_port
                vlm_server._MANAGED_LLAMA_URL = orig_url
                vlm_server._CONFIGURED_VL_SERVER_URL = orig_cfg_url
                vlm_server._is_llama_server_ready = orig_ready_fn
                vlm_server._MANAGED_LLAMA_LOG_PATH = orig_log_path
                vlm_server.start_managed_llama_server = orig_start_fn
                vlm_server.stop_managed_llama_server = orig_stop_fn
                pdf_extractor._predict_with_grouped_text = orig_pred_fn
                pdf_extractor.recover_managed_llama_server = orig_rec_fn

            # 9. Image input (.png / .jpg): /inspect, corrupt image quarantine, and /extract
            from PIL import Image as _PILImage

            class _DummyImagePipe:
                def predict(self, input, **kwargs):
                    return [{
                        "res": {
                            "parsing_res_list": [
                                {"block_label": "text", "block_bbox": [20, 20, 380, 70], "block_content": "Handwritten Note: Order #8841 approved."},
                                {"block_label": "table", "block_bbox": [20, 90, 380, 220], "block_content": "<table><tr><th>Item</th><th>Qty</th></tr><tr><td>Sensor</td><td>4</td></tr></table>"},
                            ]
                        }
                    }]

            sample_png = tmp_dir / "note_scan.png"
            _PILImage.new("RGBA", (420, 260), (255, 255, 255, 255)).save(str(sample_png), "PNG")

            insp_img = api.inspect_pdf_upload(file=_make_upload("note_scan.png", sample_png.read_bytes()))
            assert insp_img["page_count"] == 1 and insp_img["password_protected"] is False
            assert insp_img["file_type"] == "image"

            insp_img_bad = api.inspect_pdf_upload(file=_make_upload("broken.png", b"not-a-png"))
            assert insp_img_bad.status_code == 400 and "image" in json.loads(insp_img_bad.body)["detail"].lower()

            r_img_bad = api.extract_pdf(
                request=_fake_request("req-img-bad"),
                file=_make_upload("broken.jpg", b"not-a-jpg"),
                password=None,
            )
            assert r_img_bad.status_code == 400
            assert (tmp_dir / "failed_jobs" / "req-img-bad" / "broken.jpg").is_file()

            orig_shots = api.save_browser_screenshots
            orig_pipe_state = api.app.state.ocr_pipeline
            try:
                api.save_browser_screenshots = lambda pairs: [dst.write_bytes(b"PNG") for _, dst in pairs if not dst.is_file()]
                api.app.state.ocr_pipeline = _DummyImagePipe()
                r_img = api.extract_pdf(
                    request=_fake_request("req-img-ok"),
                    file=_make_upload("note_scan.png", sample_png.read_bytes()),
                    password=None,
                    progress_token="tok-img-ok",
                    enable_handwriting_table_assist=False,
                )
                assert r_img.status_code == 200, r_img.body
                img_body = json.loads(r_img.body)
                assert img_body["status"] == "success"
                assert img_body["document"]["input_type"] == "image"
                assert img_body["summary"]["page_count"] == 1
                assert img_body["summary"]["table_count"] == 1
                img_kinds = {d["kind"] for d in img_body["downloads"]}
                assert {"Word", "PDF", "Text", "JSON", "Excel", "HTML gallery", "Image"} <= img_kinds, img_kinds
                assert img_body["llm_correction_enabled"] is False
                assert "Order #8841" in img_body["document"]["pages"][0]["regions"][0]["content"]
                print("[PASS] Image input (.png/.jpg) works end-to-end across /inspect, /extract, and exports")
            finally:
                api.save_browser_screenshots = orig_shots
                api.app.state.ocr_pipeline = orig_pipe_state

            # 10. Optional LLM OCR post-correction (guardrails, table skip, digital-PDF skip, fallback & API wiring)
            orig_post = llm_corrector.requests.post
            llm_calls: list[dict] = []
            try:
                class _FakeResp:
                    def __init__(self, content: str):
                        self._content = content

                    def raise_for_status(self):
                        return None

                    def json(self):
                        return {"choices": [{"message": {"content": self._content}}]}

                # a) Short text (<10 chars) skips LLM completely
                def _fail_if_called(*args, **kwargs):
                    raise AssertionError("LLM should not be called for short text")

                llm_corrector.requests.post = _fail_if_called
                assert llm_corrector.correct_ocr_text("Hi 123") == "Hi 123"

                # b) Valid correction uses temperature=0.0 and applies fix; extreme length ratio rejected
                def _mock_post(url, json=None, timeout=None):
                    llm_calls.append({"url": url, "json": json, "timeout": timeout})
                    user_msg = json["messages"][1]["content"]
                    if "Titie" in user_msg:
                        return _FakeResp("Title: Approved Purchase Order")
                    if "Handwr1tten" in user_msg:
                        return _FakeResp("Handwritten Note: Order #8841 approved.")
                    if "to ipralistic" in user_msg.lower():
                        return _FakeResp("To idealistic handwritten note.")
                    if "GARBLED_HALLUCINATION" in user_msg:
                        return _FakeResp("Too short")
                    return _FakeResp("Invoice total is due on 2026-12-09.")

                llm_corrector.requests.post = _mock_post
                fixed = llm_corrector.correct_ocr_text("lnvoice totai is due on 2026-12-09.")
                assert fixed == "Invoice total is due on 2026-12-09."
                assert llm_calls[-1]["json"]["temperature"] == 0.0
                assert llm_calls[-1]["json"]["model"] == "qwen2.5:1.5b"

                # Boilerplate headers and math formulas skip LLM completely
                llm_calls_before_skip = len(llm_calls)
                assert llm_corrector.correct_ocr_text("PAGE No.\nDATE / /") == "PAGE No.\nDATE / /"
                assert llm_corrector.correct_ocr_text("$ f_{0} $") == "$ f_{0} $"
                assert llm_corrector.correct_ocr_text("π customer-name [σ branch-city = \"Pune\" ∧ (Branch)]") == "π customer-name [σ branch-city = \"Pune\" ∧ (Branch)]"
                assert len(llm_calls) == llm_calls_before_skip

                # Heading prefix & bullet marker preserved if model omits them; ALL-CAPS normalized cleanly
                assert llm_corrector._restore_leading_marker("• TO IDEALISTIC TEXT", "TOO IDEALISTIC TEXT") == "• TOO IDEALISTIC TEXT"
                assert llm_corrector._restore_leading_marker("## WEAKNESSES", "WEAKNESSES") == "## WEAKNESSES"
                assert llm_corrector.correct_ocr_text("TO IPRALISTIC HANDWRITTEN NOTE.") == "TO IDEALISTIC HANDWRITTEN NOTE."

                rejected = llm_corrector.correct_ocr_text("GARBLED_HALLUCINATION original long text block here")
                assert rejected == "GARBLED_HALLUCINATION original long text block here"

                # c) Block-level helper skips table/figure blocks and tracks stats cleanly
                mixed_blocks = [
                    {"region_id": 0, "type": "title", "content": "Titie: Approved Purchasc 0rder"},
                    {"region_id": 1, "type": "table", "content": "<table><tr><td>lnvoice 01</td></tr></table>", "table_data": [["lnvoice 01"]], "table_html": "<table><tr><td>lnvoice 01</td></tr></table>"},
                    {"region_id": 2, "type": "figure", "content": "[IMAGE_ARTIFACT_TEXT]"},
                    {"region_id": 3, "type": "text", "content": "Handwr1tten Note: 0rder #8841 appr0ved."},
                    {"region_id": 4, "type": "text", "content": "GARBLED_HALLUCINATION original long text block here"},
                ]
                block_stats = llm_corrector.new_llm_stats()
                corrected_blocks = llm_corrector.correct_ocr_blocks(mixed_blocks, stats=block_stats)
                assert corrected_blocks[0]["content"] == "Title: Approved Purchase Order"
                assert corrected_blocks[1]["content"] == "<table><tr><td>lnvoice 01</td></tr></table>"
                assert corrected_blocks[1]["table_data"] == [["lnvoice 01"]]
                assert corrected_blocks[2]["content"] == "[IMAGE_ARTIFACT_TEXT]"
                assert corrected_blocks[3]["content"] == "Handwritten Note: Order #8841 approved."
                assert corrected_blocks[4]["content"] == "GARBLED_HALLUCINATION original long text block here"
                assert block_stats["model"] == "qwen2.5:1.5b"
                assert block_stats["eligible_blocks"] == 3
                assert block_stats["attempted_blocks"] == 3
                assert block_stats["modified_blocks"] == 2
                assert block_stats["rejected_ratio_blocks"] == 1
                assert block_stats["skipped_blocks"] == 2

                # d) Connection failure degrades gracefully without crashing
                def _conn_down(*args, **kwargs):
                    raise llm_corrector.requests.exceptions.ConnectionError("Server offline")

                llm_corrector.requests.post = _conn_down
                assert llm_corrector.correct_ocr_text("Raw OCR text that stays untouched.") == "Raw OCR text that stays untouched."

                # e) API integration: digital PyMuPDF page skips LLM, while OCR image runs LLM & preserves table
                llm_calls.clear()
                llm_corrector.requests.post = _mock_post
                r_dig_llm = api.extract_pdf(
                    request=_fake_request("req-dig-llm"),
                    file=_make_upload("sample_ok.pdf", pdf_ok.read_bytes()),
                    password=None,
                    enable_llm_correction=True,
                )
                assert r_dig_llm.status_code == 200
                dig_body = json.loads(r_dig_llm.body)
                assert dig_body["llm_correction_enabled"] is True
                assert len(llm_calls) == 0, f"Expected digital PyMuPDF bypass to skip LLM, got {llm_calls}"

                class _GarbledImagePipe:
                    def predict(self, input, **kwargs):
                        return [{
                            "res": {
                                "parsing_res_list": [
                                    {"block_label": "text", "block_bbox": [20, 20, 380, 70], "block_content": "lnvoice totai is due on 2026-12-09."},
                                    {"block_label": "table", "block_bbox": [20, 90, 380, 220], "block_content": "<table><tr><th>Item</th><th>Qty</th></tr><tr><td>Sens0r</td><td>4</td></tr></table>"},
                                ]
                            }
                        }]

                orig_shots2 = api.save_browser_screenshots
                orig_pipe2 = api.app.state.ocr_pipeline
                try:
                    api.save_browser_screenshots = lambda pairs: [dst.write_bytes(b"PNG") for _, dst in pairs if not dst.is_file()]
                    api.app.state.ocr_pipeline = _GarbledImagePipe()
                    r_img_llm = api.extract_pdf(
                        request=_fake_request("req-img-llm"),
                        file=_make_upload("garbled.png", sample_png.read_bytes()),
                        password=None,
                        enable_llm_correction=True,
                        enable_handwriting_table_assist=False,
                    )
                    assert r_img_llm.status_code == 200
                    img_llm_body = json.loads(r_img_llm.body)
                    assert img_llm_body["llm_correction_enabled"] is True
                    assert len(llm_calls) == 1
                    llm_diag = img_llm_body["diagnostics"].get("llm_correction")
                    assert isinstance(llm_diag, dict)
                    assert llm_diag["modified_blocks"] == 1
                    assert llm_diag["rejected_ratio_blocks"] == 0
                    diag_events = api.get_diagnostics_logs(limit=20, level=None)["recent_events"]
                    latest_ev = [e for e in diag_events if e.get("request_id") == "req-img-llm"][-1]
                    assert latest_ev["llm_correction"]["modified_blocks"] == 1
                    regs = img_llm_body["document"]["pages"][0]["regions"]
                    assert regs[0]["content"] == "Invoice total is due on 2026-12-09."
                    assert regs[1]["table_data"][1][0] == "Sens0r"  # table cell left untouched!
                    assert "Invoice total is due on 2026-12-09." in Path(img_llm_body["outputs"]["extracted_text"]).read_text(encoding="utf-8")
                finally:
                    api.save_browser_screenshots = orig_shots2
                    api.app.state.ocr_pipeline = orig_pipe2

                print("[PASS] LLM OCR post-correction guardrails, table skip, digital-PDF bypass & API wiring work")
            finally:
                llm_corrector.requests.post = orig_post

            # 11. Page-chrome / date-time filtering, paragraph reflow, and LLM neighbor context
            raw_regions = [
                {"region_id": 0, "order": 0, "type": "header", "column": 1, "bbox": [20, 15, 220, 45], "content": "PAGE No.\nDATE / /"},
                {"region_id": 1, "order": 1, "type": "header", "column": 1, "bbox": [20, 50, 220, 75], "content": "Tutorial No: 2"},
                {"region_id": 2, "order": 2, "type": "text", "column": 1, "bbox": [20, 80, 400, 120], "content": "10/12/2026 12:23 PM"},
                {"region_id": 3, "order": 3, "type": "text", "column": 1, "bbox": [20, 130, 550, 190], "content": "A database can only be accessed\nusing a language that defines\n"},
                {"region_id": 4, "order": 4, "type": "text", "column": 1, "bbox": [20, 195, 550, 240], "content": "data manipulation operations reliably.\n\n• Supports relational views."},
                {"region_id": 5, "order": 5, "type": "number", "column": 1, "bbox": [520, 780, 560, 800], "content": "1"},
                {"region_id": 6, "order": 6, "type": "text", "column": 1, "bbox": [20, 260, 550, 300], "content": "Invoice due date is 2026-12-09 for services rendered."},
                {"region_id": 7, "order": 7, "type": "text", "column": 1, "bbox": [20, 310, 140, 330], "content": "6/7/2000"},
                {"region_id": 8, "order": 8, "type": "text", "column": 1, "bbox": [20, 340, 140, 360], "content": "18/8/2000"},
                {"region_id": 9, "order": 9, "type": "text", "column": 1, "bbox": [20, 370, 140, 390], "content": "10/11/2000"},
                {"region_id": 10, "order": 10, "type": "header", "column": 1, "bbox": [20, 12, 160, 38], "content": "10/12/26"},
                {"region_id": 11, "order": 11, "type": "header", "column": 1, "bbox": [180, 12, 300, 38], "content": "Date: 11/12/2026"},
                {"region_id": 12, "order": 12, "type": "header", "column": 1, "bbox": [310, 12, 400, 38], "content": "12640"},
                {"region_id": 13, "order": 13, "type": "text", "column": 1, "bbox": [20, 400, 180, 420], "content": "6/7/2000 3 PM"},
                {"region_id": 14, "order": 14, "type": "footer", "column": 1, "bbox": [20, 770, 260, 800], "content": "Printed on: 10/12/2026"},
            ]
            cleaned_regions = layout_sort.clean_and_reflow_regions(raw_regions, page_width=600, page_height=820)
            cleaned_texts = [r["content"] for r in cleaned_regions]
            assert "PAGE No." not in "\n".join(cleaned_texts)
            assert "DATE / /" not in "\n".join(cleaned_texts)
            assert "10/12/2026 12:23 PM" not in "\n".join(cleaned_texts)
            assert "Printed on: 10/12/2026" not in "\n".join(cleaned_texts)
            assert "1" not in cleaned_texts
            assert "Tutorial No: 2" in cleaned_texts
            assert "Invoice due date is 2026-12-09 for services rendered." in cleaned_texts
            for keep_date in ("6/7/2000", "18/8/2000", "10/11/2000", "10/12/26", "Date: 11/12/2026", "12640", "6/7/2000 3 PM"):
                assert keep_date in cleaned_texts, f"Expected date/id {keep_date!r} preserved, got {cleaned_texts}"
            # Wrapped mid-sentence lines across region 3 + region 4 merged smoothly, while keeping bullet separate
            assert any("using a language that defines data manipulation operations reliably.\n\n• Supports relational views." in t for t in cleaned_texts), cleaned_texts

            # Row-band anchor check: small Y jitter or tall spanning box must not scramble L->R order
            band_regions = [
                {"type": "text", "bbox": [40, 100, 160, 140], "content": "LeftTop"},
                {"type": "text", "bbox": [650, 100, 820, 140], "content": "RightTop"},
                {"type": "text", "bbox": [180, 934, 620, 974], "content": "SpanMid"},
                {"type": "text", "bbox": [700, 932, 860, 972], "content": "RightMid"},
                {"type": "text", "bbox": [180, 1074, 720, 1306], "content": "TallSpan"},
                {"type": "text", "bbox": [410, 1084, 560, 1115], "content": "InsideBand"},
            ]
            band_order, _ = layout_sort.sort_reading_order(band_regions, 900, 1400)
            band_contents = [r["content"] for r in band_order]
            assert band_contents.index("SpanMid") < band_contents.index("RightMid"), band_contents
            assert band_contents.index("TallSpan") < band_contents.index("InsideBand"), band_contents

            # Physical grid tables must never be demoted even when 2-column marker + prose
            phys_grid_regs = layout_sort.build_regions({
                "parsing_res_list": [
                    {
                        "block_id": 0,
                        "block_label": "table",
                        "has_physical_grid": True,
                        "block_content": "<table><tr><td>(1)</td><td>Physical grid cell prose value</td></tr><tr><td>(2)</td><td>Second bordered cell value</td></tr></table>",
                    }
                ]
            })
            assert phys_grid_regs[0]["type"] == "table" and phys_grid_regs[0]["has_physical_grid"] is True

            column_regions = [
                {"type": "text", "bbox": [40, 100, 430, 130], "content": "Left column starts here."},
                {"type": "text", "bbox": [40, 150, 430, 180], "content": "Left column continues here."},
                {"type": "text", "bbox": [570, 100, 960, 130], "content": "Right column starts here."},
                {"type": "text", "bbox": [570, 150, 960, 180], "content": "Right column continues here."},
            ]
            column_order, column_layout = layout_sort.sort_reading_order(column_regions, 1000, 1000)
            assert column_layout["column_count"] == 2, column_layout
            assert [r["content"] for r in column_order] == [
                "Left column starts here.",
                "Left column continues here.",
                "Right column starts here.",
                "Right column continues here.",
            ], column_order
            assert [r["column"] for r in column_order] == [1, 1, 2, 2], column_order

            title_region = layout_sort.clean_and_reflow_regions(
                [
                    {
                        "type": "title",
                        "column": 1,
                        "bbox": [40, 40, 430, 90],
                        "content": "पहिला विभाग\nमहत्त्वाचे मुद्दे",
                    }
                ],
                page_width=1000,
                page_height=1000,
            )
            assert title_region[0]["content"] == "पहिला विभाग\nमहत्त्वाचे मुद्दे"
            assert layout_sort.reflow_text_lines("पहिले वाक्य आहे।\nदुसरे वाक्य आहे।") == (
                "पहिले वाक्य आहे।\nदुसरे वाक्य आहे।"
            )

            continuation_regions = layout_sort.clean_and_reflow_regions(
                [
                    {"type": "text", "column": 1, "bbox": [40, 100, 430, 120], "content": "वाक्य पुढे चालू"},
                    {"type": "text", "column": 1, "bbox": [40, 128, 430, 148], "content": "राहते."},
                ],
                page_width=1000,
                page_height=1000,
            )
            assert len(continuation_regions) == 1
            assert continuation_regions[0]["content"] == "वाक्य पुढे चालू राहते."

            separate_paragraphs = layout_sort.clean_and_reflow_regions(
                [
                    {"type": "text", "column": 1, "bbox": [40, 100, 430, 120], "content": "This thought continues"},
                    {"type": "text", "column": 1, "bbox": [40, 170, 430, 190], "content": "new paragraph starts here."},
                ],
                page_width=1000,
                page_height=1000,
            )
            assert len(separate_paragraphs) == 2, separate_paragraphs

            close_boxes = [
                {"label": "text", "coordinate": [40, 100, 430, 130]},
                {"label": "text", "coordinate": [45, 138, 430, 168]},
            ]
            assert len(layout_sort.group_adjacent_text_boxes(close_boxes, 1000, 1000)) == 1
            mixed_label_boxes = [
                {"label": "text", "coordinate": [40, 100, 430, 130]},
                {"label": "paragraph", "coordinate": [45, 138, 430, 168]},
            ]
            assert len(layout_sort.group_adjacent_text_boxes(mixed_label_boxes, 1000, 1000)) == 2

            # Ruled-notebook numbered list misclassified as HTML table must demote to plain text points
            sample4_fake_table = (
                "<table border=1>"
                "<tr><td></td><td>API (Paid)</td></tr>"
                "<tr><td>(1)</td><td>Google Gemini API (Gemini 2.5/2.0 Flash)</td></tr>"
                "<tr><td>(2)</td><td>OpenAI ALI (GPT-4o/GPT-4o-mini)</td></tr>"
                "<tr><td>(3)</td><td>Azure AI Document Intelligence</td></tr>"
                "<tr><td>(4)</td><td>AWS Textract</td></tr>"
                "<tr><td></td><td>(free)</td></tr>"
                "<tr><td>(5)</td><td>PaddleOCR-VL</td></tr>"
                "<tr><td>(6)</td><td>TROCR (Transformer OCR by Microsoft)</td></tr>"
                "<tr><td>(7)</td><td>Microsoft ASI2 olmOCR or GLM-OCR</td></tr>"
                "<tr><td></td><td></td></tr>"
                "</table>"
            )
            demoted_regs = layout_sort.build_regions({
                "parsing_res_list": [
                    {"block_id": 0, "block_label": "table", "block_bbox": [61, 51, 940, 1299], "block_content": sample4_fake_table}
                ]
            })
            assert len(demoted_regs) == 1 and demoted_regs[0]["type"] == "text", demoted_regs
            assert "table_html" not in demoted_regs[0] and "table_data" not in demoted_regs[0]
            reflowed_list = layout_sort.clean_and_reflow_regions(demoted_regs, page_width=1000, page_height=1400)
            list_lines = [ln for ln in reflowed_list[0]["content"].splitlines() if ln.strip()]
            assert list_lines == [
                "API (Paid)",
                "(1) Google Gemini API (Gemini 2.5/2.0 Flash)",
                "(2) OpenAI ALI (GPT-4o/GPT-4o-mini)",
                "(3) Azure AI Document Intelligence",
                "(4) AWS Textract",
                "(free)",
                "(5) PaddleOCR-VL",
                "(6) TROCR (Transformer OCR by Microsoft)",
                "(7) Microsoft ASI2 olmOCR or GLM-OCR",
            ], list_lines

            # Real tables (headers, 3+ cols, numeric 2-col, colspan/rowspan) must stay type="table"
            real_tables = [
                "<table><thead><tr><th>No.</th><th>Service</th></tr></thead><tr><td>(1)</td><td>Google Gemini API</td></tr><tr><td>(2)</td><td>AWS Textract</td></tr></table>",
                "<table><tr><td>(1)</td><td>1200</td></tr><tr><td>(2)</td><td>2500</td></tr></table>",
                "<table><tr><td>1</td><td>Google Gemini API</td></tr><tr><td>2</td><td>AWS Textract</td></tr></table>",
                "<table><tr><td rowspan='2'>(1)</td><td>Google Gemini API</td></tr><tr><td>Follow-up note</td></tr></table>",
                "<table><tr><td>(1)</td><td>Gemini</td><td>Paid</td></tr><tr><td>(2)</td><td>PaddleOCR</td><td>Free</td></tr></table>",
            ]
            for tbl_html in real_tables:
                kept = layout_sort.build_regions({
                    "parsing_res_list": [{"block_id": 0, "block_label": "table", "block_content": tbl_html}]
                })
                assert kept[0]["type"] == "table", tbl_html

            # 1-column non-numeric stacked prose lines also demote cleanly
            one_col_fake = "<table><tr><td>First point about notes</td></tr><tr><td>Second point about OCR</td></tr><tr><td>Third point about layout</td></tr></table>"
            one_col_regs = layout_sort.build_regions({
                "parsing_res_list": [{"block_id": 0, "block_label": "table", "block_content": one_col_fake}]
            })
            assert one_col_regs[0]["type"] == "text", one_col_regs
            assert "First point about notes" in one_col_regs[0]["content"]
            assert "Third point about layout" in one_col_regs[0]["content"]

            # HTML wrapper stripping on figure_title/prose (never touching <table>/<img> or math `<`)
            div_regs = layout_sort.build_regions({
                "parsing_res_list": [
                    {
                        "block_id": 0,
                        "block_label": "figure_title",
                        "block_content": '<div style="text-align: center;">Table-31: Main &amp; marginal workers</div>',
                        "block_bbox": [10, 10, 500, 40],
                    },
                    {
                        "block_id": 1,
                        "block_label": "figure",
                        "block_content": '<div style="text-align: center;"><img src="fig1.png" /></div>',
                        "block_bbox": [10, 50, 300, 200],
                    },
                    {
                        "block_id": 2,
                        "block_label": "text",
                        "block_content": "Keep inequality a < b intact.",
                        "block_bbox": [10, 210, 300, 240],
                    },
                ]
            })
            assert div_regs[0]["type"] == "title"
            assert div_regs[0]["content"] == "Table-31: Main & marginal workers", div_regs[0]
            assert "<img" in div_regs[1]["content"], div_regs[1]
            assert div_regs[2]["content"] == "Keep inequality a < b intact.", div_regs[2]

            # IndicOCR parser shares the same fake list-table demotion
            import indic_ocr
            indic_regs = indic_ocr.parse_indic_markdown_to_regions(sample4_fake_table)
            assert len(indic_regs) == 1 and indic_regs[0]["type"] == "text", indic_regs

            # 1-to-1 pagination: every input page maps to its own output PDF and DOCX page
            import exporters

            dense_lines = "\n\n".join(
                f"Dense paragraph {idx}: structured extraction verification line for single-page fitting."
                for idx in range(1, 55)
            )
            paginated_doc = {
                "filename": "four_pages.pdf",
                "page_count": 4,
                "pages": [
                    {"page_number": 1, "regions": [{"type": "title", "content": "Intro"}, {"type": "text", "content": "First page content."}]},
                    {"page_number": 2, "regions": []},
                    {"page_number": 3, "regions": [{"type": "table", "table_data": [["Item", "Value"], ["A", "10"], ["B", "20"]]}]},
                    {"page_number": 4, "regions": [{"type": "text", "content": dense_lines}]},
                ],
            }
            out_pdf_4 = tmp_dir / "four_pages_out.pdf"
            out_docx_4 = tmp_dir / "four_pages_out.docx"
            exporters.export_document_to_pdf_report(paginated_doc, out_pdf_4)
            exporters.export_document_to_docx(paginated_doc, out_docx_4)
            with fitz.open(str(out_pdf_4)) as pdf_chk:
                assert len(pdf_chk) >= 4, f"Expected >= 4 PDF pages, got {len(pdf_chk)}"
                all_pdf_text = "\n".join(pg.get_text() for pg in pdf_chk)
                assert "First page content." in pdf_chk[0].get_text()
                assert "No content extracted" in pdf_chk[1].get_text()
                assert "Item" in pdf_chk[2].get_text()
                assert "Dense paragraph 54" in all_pdf_text
                pdf_sizes = {
                    round(span["size"], 1)
                    for pg in pdf_chk
                    for blk in pg.get_text("dict")["blocks"]
                    for ln in blk.get("lines", [])
                    for span in ln.get("spans", [])
                    if span.get("text", "").strip()
                }
                assert pdf_sizes <= {10.0, 12.0}, f"Unexpected PDF font sizes: {sorted(pdf_sizes)}"
            with zipfile.ZipFile(out_docx_4) as dz:
                doc_xml = dz.read("word/document.xml").decode("utf-8", errors="ignore")
                assert doc_xml.count('w:type="page"') == 3, f"Expected 3 DOCX page breaks, got {doc_xml.count('w:type=\"page\"')}"
                docx_sz = {int(v) for v in re.findall(r'<w:sz w:val="(\d+)"', doc_xml)}
                assert docx_sz <= {20, 24}, f"Unexpected DOCX font sizes (half-pt): {sorted(docx_sz)}"

            # Merged-cell DOCX (colspan + rowspan + col_widths + <br/>), PDF <colgroup>, and aligned TXT empty cells
            merged_html = (
                "<table>"
                "<tr><th colspan='3'>Proceedings Summary</th></tr>"
                "<tr><td rowspan='2'>25/8/2000</td><td>Case LRC/GOA/BAR/3/2000</td><td>6/7/2000<br/>3 PM</td></tr>"
                "<tr><td></td><td>18/8/2000</td></tr>"
                "</table>"
            )
            merged_doc = {
                "filename": "merged_case.pdf",
                "page_count": 1,
                "pages": [{
                    "page_number": 1,
                    "regions": [{
                        "region_id": 0,
                        "type": "table",
                        "table_html": merged_html,
                        "table_data": [
                            ["Proceedings Summary", "", ""],
                            ["25/8/2000", "Case LRC/GOA/BAR/3/2000", "6/7/2000\n3 PM"],
                            ["", "", "18/8/2000"],
                        ],
                        "col_widths": [0.18, 0.57, 0.25],
                    }],
                }],
            }
            merged_docx = tmp_dir / "merged_case.docx"
            merged_pdf = tmp_dir / "merged_case.pdf"
            exporters.export_document_to_docx(merged_doc, merged_docx)
            exporters.export_document_to_pdf_report(merged_doc, merged_pdf)
            with zipfile.ZipFile(merged_docx) as mdz:
                md_xml = mdz.read("word/document.xml").decode("utf-8", errors="ignore")
                assert 'w:gridSpan w:val="3"' in md_xml, "Expected colspan=3 gridSpan in DOCX"
                assert "w:vMerge" in md_xml, "Expected rowspan vMerge in DOCX"
                assert 'w:tblLayout w:type="fixed"' in md_xml
                grid_cols = [int(w) for w in re.findall(r'<w:gridCol w:w="(\d+)"', md_xml)]
                assert len(grid_cols) == 3 and grid_cols[1] > grid_cols[2] > grid_cols[0], grid_cols
            from docx import Document as _DocxCheck
            mw = _DocxCheck(str(merged_docx))
            assert mw.tables[0].cell(0, 0).text == "Proceedings Summary"
            assert mw.tables[0].cell(1, 2).text == "6/7/2000\n3 PM"
            with fitz.open(str(merged_pdf)) as mpdf:
                assert len(mpdf) == 1
                mp_text = mpdf[0].get_text()
                assert "Proceedings Summary" in mp_text and "6/7/2000" in mp_text and "18/8/2000" in mp_text
            pdf_html_chk = exporters._page_sections_html(merged_doc["pages"][0], 1)
            assert "<colgroup>" in pdf_html_chk and "18.00%" in pdf_html_chk and "57.00%" in pdf_html_chk
            txt_tbl = layout_sort.regions_to_text(merged_doc["pages"][0]["regions"])
            assert " |  | 18/8/2000" in txt_tbl and "25/8/2000 | Case LRC/GOA/BAR/3/2000 | 6/7/2000" in txt_tbl
            assert " |  | 3 PM" in txt_tbl, txt_tbl

            # Scanned pages keep independent column order and suppress only repeated edge chrome.
            scanned_pdf = tmp_dir / "scanned_columns.pdf"
            scanned_doc = fitz.open()
            scanned_doc.new_page(width=595, height=842)
            scanned_doc.new_page(width=595, height=842)
            scanned_doc.save(str(scanned_pdf))
            scanned_doc.close()
            scan_payload = {
                "parsing_res_list": [
                    {"block_label": "header", "block_bbox": [40, 10, 300, 35], "block_content": "Study Notes"},
                    {"block_label": "text", "block_bbox": [40, 45, 300, 70], "block_content": "Course Workbook"},
                    {"block_label": "text", "block_bbox": [40, 100, 430, 130], "block_content": "Left column starts here."},
                    {"block_label": "text", "block_bbox": [40, 150, 430, 180], "block_content": "Left column continues here."},
                    {"block_label": "text", "block_bbox": [570, 100, 960, 130], "block_content": "Right column starts here."},
                    {"block_label": "text", "block_bbox": [570, 150, 960, 180], "block_content": "Right column continues here."},
                ]
            }
            orig_prepare_page = pdf_extractor._prepare_pdf_page_for_ocr
            orig_predict_batch = pdf_extractor._predict_batch_with_recovery
            try:
                def _mock_prepare_page(_page, target_png):
                    target_png.write_bytes(b"mock image")
                    return 1000, 1000

                def _mock_predict_batch(current_pipeline, batch_paths, **_kwargs):
                    predictions = [
                        SimpleNamespace(json=lambda: scan_payload)
                        for _path in batch_paths
                    ]
                    return predictions, current_pipeline

                pdf_extractor._prepare_pdf_page_for_ocr = _mock_prepare_page
                pdf_extractor._predict_batch_with_recovery = _mock_predict_batch
                scanned_result = pdf_extractor.process_pdf(
                    scanned_pdf,
                    _DummyPipeline(),
                    tmp_dir,
                    interactive=False,
                )
            finally:
                pdf_extractor._prepare_pdf_page_for_ocr = orig_prepare_page
                pdf_extractor._predict_batch_with_recovery = orig_predict_batch

            scanned_pages = scanned_result["pages"]
            assert [page["layout"]["column_count"] for page in scanned_pages] == [2, 2]
            assert [r["content"] for r in scanned_pages[0]["regions"] if r["type"] == "header"] == ["Study Notes"]
            assert any(r["content"] == "Course Workbook" for r in scanned_pages[0]["regions"])
            assert not any(r["type"] == "header" for r in scanned_pages[1]["regions"])
            assert not any(r["content"] == "Course Workbook" for r in scanned_pages[1]["regions"])
            assert [
                r["content"] for r in scanned_pages[1]["regions"] if r["type"] == "text"
            ] == [
                "Left column starts here.",
                "Left column continues here.",
                "Right column starts here.",
                "Right column continues here.",
            ]

            # Verify digital PDF PyMuPDF paragraph gap vs wrapped line unwrapping
            para_pdf = tmp_dir / "reflow_digital.pdf"
            rdoc = fitz.open()
            rp = rdoc.new_page()
            rp.insert_text((50, 60), "This is a long sentence that wraps across")
            rp.insert_text((50, 74), "two lines cleanly without breaking.")
            rp.insert_text((50, 110), "This is a second paragraph below a gap.")
            rdoc.save(str(para_pdf))
            rdoc.close()
            extracted_reflow = pdf_extractor.process_pdf(para_pdf, _DummyPipeline(), tmp_dir, interactive=False)
            reflow_regs = extracted_reflow["pages"][0]["regions"]
            joined_para = "\n\n".join(r["content"] for r in reflow_regs)
            assert "This is a long sentence that wraps across two lines cleanly without breaking." in reflow_regs[0]["content"], repr(reflow_regs)
            assert "\n\nThis is a second paragraph below a gap." in joined_para, repr(joined_para)

            # Verify LLM context stays within adjacent same-type regions, not headings.
            ctx_calls = []
            orig_post2 = llm_corrector.requests.post
            try:
                def _ctx_mock(url, json=None, timeout=None):
                    ctx_calls.append(json["messages"])
                    user_in = json["messages"][1]["content"]
                    return SimpleNamespace(
                        raise_for_status=lambda: None,
                        json=lambda: {"choices": [{"message": {"content": user_in.replace("desuiption", "description")}}]},
                    )

                llm_corrector.requests.post = _ctx_mock
                out_ctx = llm_corrector.correct_ocr_blocks(
                    [
                        {"region_id": 0, "type": "title", "content": "Rule 4: Active Online Catalog Rule"},
                        {"region_id": 1, "type": "text", "content": "the structure desuiption of the entire database must be"},
                        {"region_id": 2, "type": "text", "content": "stored cleanly and queried by authorized users."},
                    ],
                    prev_page_tail="Previous page ended cleanly.",
                    batch_blocks=False,
                )
                assert out_ctx[1]["content"] == "the structure description of the entire database must be"
                sys_msg_mid = ctx_calls[1][0]["content"]
                assert "Previous:" not in sys_msg_mid
                assert "Rule 4: Active Online Catalog Rule" not in sys_msg_mid
                assert "Next:" in sys_msg_mid and "stored cleanly" in sys_msg_mid
                assert "Previous:" not in ctx_calls[0][0]["content"]
                assert llm_corrector._strip_echoed_prefix(
                    "having linear syntax operations.",
                    "can only be accessed using a language having linear syntax operations.",
                    "A database can only be accessed using a language.",
                ) == "having linear syntax operations."
            finally:
                llm_corrector.requests.post = orig_post2
            print("[PASS] Page-chrome/date-time filtering, paragraph reflow, and LLM neighbor context work")

            # 12. Phase 1 temp-file & upload hardening checks
            assert pipeline.resolve_safe_temp_path is pdf_extractor.resolve_safe_temp_path
            assert pipeline.sanitize_upload_filename is pdf_extractor.sanitize_upload_filename
            assert pipeline.managed_temp_workspace is pdf_extractor.managed_temp_workspace
            assert pdf_extractor.sanitize_upload_filename("../../etc/evil:doc?.PDF") == "evil_doc_.PDF"
            assert pdf_extractor.sanitize_upload_filename("..\\..\\Windows\\CON.pdf") == "_CON.pdf"
            assert pdf_extractor.sanitize_upload_filename("..", default="uploaded.pdf") == "uploaded.pdf"
            assert pdf_extractor.validate_upload_extension("scan.TIFF") == (True, ".tiff")
            assert pdf_extractor.validate_upload_extension("script.exe")[0] is False

            orig_temp_env = os.environ.get("PADDLEOCR_TEMP_DIR")
            orig_keep_env = os.environ.get("DEBUG_KEEP_TEMP")
            sandbox_temp = tmp_dir / "isolated_temp_uploads"
            os.environ["PADDLEOCR_TEMP_DIR"] = str(sandbox_temp)
            try:
                try:
                    pdf_extractor.resolve_safe_temp_path(sandbox_temp, ".exe")
                    raise AssertionError("Expected ValueError for disallowed .exe extension")
                except ValueError:
                    pass

                # Default DEBUG_KEEP_TEMP=false: UUID filename on disk, sanitized filename in response, zero leaked temp files
                os.environ.pop("DEBUG_KEEP_TEMP", None)
                seen_disk_paths = []
                prev_proc = api.process_pdf

                def _spy_process(p, pipe, out_d, **kw):
                    seen_disk_paths.append(Path(p))
                    assert re.fullmatch(r"[0-9a-f]{32}\.pdf", Path(p).name), Path(p).name
                    Path(p).relative_to(sandbox_temp.resolve())
                    return prev_proc(p, pipe, out_d, **kw)

                api.process_pdf = _spy_process
                try:
                    trav_name = "../../evil:folder/report final?.pdf"
                    insp_trav = api.inspect_pdf_upload(file=_make_upload(trav_name, pdf_ok.read_bytes()))
                    assert insp_trav["filename"] == "report final_.pdf"
                    assert list(sandbox_temp.iterdir()) == []

                    r_sec = api.extract_pdf(
                        request=_fake_request("req-sec-008"),
                        file=_make_upload(trav_name, pdf_ok.read_bytes()),
                        password=None,
                    )
                    assert r_sec.status_code == 200
                    sec_body = json.loads(r_sec.body)
                    assert sec_body["filename"] == "report final_.pdf"
                    assert len(seen_disk_paths) == 1 and not seen_disk_paths[0].exists()
                    assert list(sandbox_temp.iterdir()) == []

                    # On mid-extraction error, quarantine succeeds and temp upload is still deleted in finally
                    def _boom_proc(p, pipe, out_d, **kw):
                        raise RuntimeError("Simulated mid-pipeline boom")

                    api.process_pdf = _boom_proc
                    r_boom = api.extract_pdf(
                        request=_fake_request("req-sec-fail"),
                        file=_make_upload("..\\..\\secret:bad.pdf", pdf_ok.read_bytes()),
                        password=None,
                    )
                    assert r_boom.status_code == 500
                    assert list(sandbox_temp.iterdir()) == []

                    # DEBUG_KEEP_TEMP=true preserves temp session & UUID upload for debugging
                    os.environ["DEBUG_KEEP_TEMP"] = "true"
                    api.process_pdf = _spy_process
                    r_keep = api.extract_pdf(
                        request=_fake_request("req-sec-keep"),
                        file=_make_upload("keep_me.pdf", pdf_ok.read_bytes()),
                        password=None,
                    )
                    assert r_keep.status_code == 200
                    assert len(seen_disk_paths) == 2 and seen_disk_paths[1].is_file()

                    # Test cleanup_stale_temp_workspaces respects DEBUG_KEEP_TEMP and cleans orphan sessions
                    assert pipeline.cleanup_stale_temp_workspaces is pdf_extractor.cleanup_stale_temp_workspaces
                    (sandbox_temp / "custom_keep_dir").mkdir(exist_ok=True)
                    assert pdf_extractor.cleanup_stale_temp_workspaces() == 0  # DEBUG_KEEP_TEMP=true preserves all
                    os.environ.pop("DEBUG_KEEP_TEMP", None)
                    removed_stale = pdf_extractor.cleanup_stale_temp_workspaces()
                    assert removed_stale >= 1
                    assert not any(p.name.startswith("upload_") for p in sandbox_temp.iterdir())
                    assert (sandbox_temp / "custom_keep_dir").is_dir()

                    # Queued /extract exits immediately (<1.5s) when Stop is requested while ocr_lock is held
                    held_lock = api.app.state.ocr_lock
                    assert held_lock.acquire(timeout=1.0)
                    queued_results = []
                    queued_tok = "tok-queued-cancel-12"
                    try:
                        def _run_queued():
                            queued_results.append(
                                api.extract_pdf(
                                    request=_fake_request("req-q-cancel"),
                                    file=_make_upload("queued.pdf", pdf_ok.read_bytes()),
                                    password=None,
                                    progress_token=queued_tok,
                                )
                            )

                        qt = Thread(target=_run_queued, daemon=True)
                        t_q0 = time.perf_counter()
                        qt.start()
                        time.sleep(0.15)
                        api.stop_extract_progress(queued_tok)
                        qt.join(timeout=3.0)
                        q_elapsed = time.perf_counter() - t_q0
                        assert not qt.is_alive(), "Queued thread stayed blocked after Stop request"
                        assert q_elapsed < 2.0, f"Queued stop took too long: {q_elapsed:.2f}s"
                        assert len(queued_results) == 1 and queued_results[0].status_code == 200
                        assert json.loads(queued_results[0].body)["status"] == "stopped"
                    finally:
                        held_lock.release()
                finally:
                    api.process_pdf = prev_proc
            finally:
                if orig_temp_env is None:
                    os.environ.pop("PADDLEOCR_TEMP_DIR", None)
                else:
                    os.environ["PADDLEOCR_TEMP_DIR"] = orig_temp_env
                if orig_keep_env is None:
                    os.environ.pop("DEBUG_KEEP_TEMP", None)
                else:
                    os.environ["DEBUG_KEEP_TEMP"] = orig_keep_env
            print("[PASS] Temp upload UUID naming, queued stop cancel, stale cleanup & DEBUG_KEEP_TEMP work")

            # Active-job reconnect (/progress/active) and force-stop (?force=true kills llama-server & queued jobs)
            api._PROGRESS_STATE.clear()
            api._set_progress(
                "tok-active-1", "extracting", 2, 10,
                filename="big.pdf", ocr_engine="vl", request_id="req-act", active=True,
            )
            api._set_progress(
                "tok-queued-2", "waiting", 0, 5,
                filename="next.pdf", ocr_engine="vl", request_id="req-q2", active=True,
            )
            active_snap = api.get_active_extract_progress()
            assert active_snap["active"] is True
            assert active_snap["token"] == "tok-active-1"
            assert active_snap["filename"] == "big.pdf"
            assert active_snap["total_pages"] == 10
            assert isinstance(active_snap["elapsed_seconds"], float)

            killed_calls = []
            orig_stop_llama = api.stop_managed_llama_server
            api.stop_managed_llama_server = lambda: killed_calls.append(True)
            try:
                stop_resp = api.stop_extract_progress("tok-active-1", force=True)
                assert stop_resp["force"] is True
                assert set(stop_resp["stopped_tokens"]) >= {"tok-active-1", "tok-queued-2"}
                assert api._is_stop_requested("tok-active-1") is True
                assert api._is_stop_requested("tok-queued-2") is True
                deadline = time.time() + 1.5
                while not killed_calls and time.time() < deadline:
                    time.sleep(0.02)
                assert killed_calls, "force=true must terminate managed llama-server"
            finally:
                api.stop_managed_llama_server = orig_stop_llama

            api._finish_progress("tok-active-1", "stopped")
            api._finish_progress("tok-queued-2", "stopped")
            assert api.get_active_extract_progress() == {"active": False}

            # Verify HTTP route order: /progress/active must NOT be shadowed by /progress/{token}
            route_paths = [getattr(r, "path", None) for r in api.app.routes]
            assert "/progress/active" in route_paths and "/progress/{token}" in route_paths
            assert route_paths.index("/progress/active") < route_paths.index("/progress/{token}")

            # Recovery must NOT restart llama-server when cancel_check() is True
            rec_calls = []
            orig_rec = pdf_extractor.recover_managed_llama_server
            orig_pred = pdf_extractor._predict_with_grouped_text
            pdf_extractor.recover_managed_llama_server = lambda force_cpu=False: rec_calls.append(force_cpu) or {"restarted": True}
            pdf_extractor._predict_with_grouped_text = lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("killed"))
            try:
                stopped_early = False
                try:
                    pdf_extractor._predict_batch_with_recovery(
                        _DummyPipeline(), ["p1.png"], {}, cancel_check=lambda: True,
                    )
                except pdf_extractor.ExtractionStoppedError:
                    stopped_early = True
                assert stopped_early is True and rec_calls == [], (stopped_early, rec_calls)
            finally:
                pdf_extractor.recover_managed_llama_server = orig_rec
                pdf_extractor._predict_with_grouped_text = orig_pred
            print("[PASS] /progress/active reconnect, force-stop llama termination & cancel-safe recovery work")

            print("\nALL 13 OBSERVABILITY, RECOVERY, IMAGE, LLM, SECURITY & FORCE-STOP TESTS PASSED!")
        finally:
            api.OUT_DIR = orig_out
            api.LOG_PATH = orig_log
            vlm_server._LLAMA_LOG_FILE = orig_llama_log
            vlm_server._ACTIVE_VL_BACKEND = orig_backend
            api.process_pdf = orig_process_pdf


if __name__ == "__main__":
    run_tests()
