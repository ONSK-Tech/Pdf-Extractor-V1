"""Offline test suite for production observability, tracing, quarantine, health & feedback."""
from __future__ import annotations

import io
import json
import tempfile
import zipfile
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from urllib.parse import unquote

import pymupdf as fitz
from fastapi import HTTPException, Response, UploadFile
from starlette.datastructures import Headers

import api
import diagnostics
import pdf_extractor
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
                assert prog["phase"] == "finalizing" and prog["completed_pages"] == 1 and prog["total_pages"] == 1
                assert prog["fraction"] >= 0.9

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
            try:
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
                print("[PASS] Vulkan ErrorDeviceLost detection and mid-PDF GPU->CPU recovery work")
            finally:
                vlm_server._MANAGED_LLAMA_PROC = orig_proc
                vlm_server._MANAGED_LLAMA_PORT = orig_port
                vlm_server._MANAGED_LLAMA_URL = orig_url
                vlm_server._CONFIGURED_VL_SERVER_URL = orig_cfg_url
                vlm_server._is_llama_server_ready = orig_ready_fn
                vlm_server._MANAGED_LLAMA_LOG_PATH = orig_log_path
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
                )
                assert r_img.status_code == 200, r_img.body
                img_body = json.loads(r_img.body)
                assert img_body["status"] == "success"
                assert img_body["document"]["input_type"] == "image"
                assert img_body["summary"]["page_count"] == 1
                assert img_body["summary"]["table_count"] == 1
                img_kinds = {d["kind"] for d in img_body["downloads"]}
                assert {"Word", "PDF", "Text", "JSON", "Excel", "HTML gallery", "Image"} <= img_kinds, img_kinds
                assert "Order #8841" in img_body["document"]["pages"][0]["regions"][0]["content"]
                print("[PASS] Image input (.png/.jpg) works end-to-end across /inspect, /extract, and exports")
            finally:
                api.save_browser_screenshots = orig_shots
                api.app.state.ocr_pipeline = orig_pipe_state

            print("\nALL 9 OBSERVABILITY, RECOVERY & IMAGE TESTS PASSED!")
        finally:
            api.OUT_DIR = orig_out
            api.LOG_PATH = orig_log
            vlm_server._LLAMA_LOG_FILE = orig_llama_log
            vlm_server._ACTIVE_VL_BACKEND = orig_backend
            api.process_pdf = orig_process_pdf


if __name__ == "__main__":
    run_tests()
