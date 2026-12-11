"""Comprehensive offline test suite for dual CTranslate2 + Argos translation pipeline."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import openpyxl
import pymupdf as fitz
from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

# Import translator (ctranslate2) first for Windows OpenMP DLL safety
import translator
import api
import exporters
import vlm_server


class _FakeOpusRunner:
    name = "opus-mt-roa-en (CTranslate2 INT8)"

    def __init__(self, calls: list):
        self.calls = calls

    def translate_sentences(self, sentences: list[str], source_lang: str = "pt") -> list[str]:
        self.calls.append(("opus", source_lang, list(sentences)))
        mapping = {
            "Introdução": "Introduction",
            "Relatório financeiro anual da empresa para o trimestre encerrado em dezembro.": (
                "Annual financial report of the company for the quarter ended in December."
            ),
            "Produto": "Product",
            "Quantidade": "Quantity",
            "Parafuso": "Bolt",
            "Linha 1": "Line 1",
            "Linha 2": "Line 2",
        }
        return [mapping.get(s, f"EN[{s}]") for s in sentences]


class _FakeArgosRunner:
    def __init__(self, src: str, tgt: str, calls: list):
        self.src = src
        self.tgt = tgt
        self.name = f"argos ({src}->{tgt})"
        self.calls = calls

    def translate_sentences(self, sentences: list[str], source_lang: str = "") -> list[str]:
        self.calls.append(("argos", self.src, self.tgt, list(sentences)))
        return [f"{self.tgt.upper()}[{s}]" for s in sentences]


def _fake_request(request_id: str | None = "trans-test-001") -> SimpleNamespace:
    headers = {"X-Request-ID": request_id} if request_id else {}
    return SimpleNamespace(headers=headers, state=SimpleNamespace(request_id=request_id))


def _make_upload(filename: str, payload: bytes) -> UploadFile:
    return UploadFile(
        file=io.BytesIO(payload),
        filename=filename,
        headers=Headers({"content-type": "application/pdf"}),
    )


def _make_portuguese_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (60, 60),
        "Relatorio financeiro anual da empresa para o trimestre encerrado em dezembro.",
        fontsize=12,
    )
    rows = [["Produto", "Quantidade", "Total"], ["Parafuso", "10", "50.00"]]
    x0, y0, col_w, row_h = 60, 100, 140, 28
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            rect = fitz.Rect(x0 + c_idx * col_w, y0 + r_idx * row_h, x0 + (c_idx + 1) * col_w, y0 + (r_idx + 1) * row_h)
            page.draw_rect(rect)
            page.insert_text((rect.x0 + 8, rect.y0 + 18), val, fontsize=11)
    doc.save(str(path))
    doc.close()


def run_tests() -> None:
    print("=" * 60)
    print("RUNNING OFFLINE TRANSLATION TEST SUITE")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        opus_dir = tmp_dir / "models" / "opus"
        opus_dir.mkdir(parents=True)
        for fn in ("model.bin", "source.spm", "target.spm"):
            (opus_dir / fn).write_bytes(b"stub")

        argos_dir = tmp_dir / "models" / "argos"
        for src, tgt, from_name, to_name in [
            ("pt", "en", "Portuguese", "English"),
            ("en", "pt", "English", "Portuguese"),
            ("en", "hi", "English", "Hindi"),
            ("de", "en", "German", "English"),
        ]:
            pdir = argos_dir / f"translate-{src}_{tgt}"
            (pdir / "model").mkdir(parents=True)
            (pdir / "model" / "model.bin").write_bytes(b"stub")
            (pdir / "sentencepiece.model").write_bytes(b"stub")
            (pdir / "metadata.json").write_text(json.dumps({
                "from_code": src,
                "to_code": tgt,
                "from_name": from_name,
                "to_name": to_name,
                "package_version": "1.9",
            }), encoding="utf-8")

        orig_env_opus = os.environ.get("PADDLEOCR_OPUS_ROA_EN_DIR")
        orig_env_argos = os.environ.get("ARGOS_PACKAGES_DIR")
        orig_get_opus = translator._get_opus_runner
        orig_get_argos = translator._get_argos_runner
        orig_out = api.OUT_DIR
        orig_log = api.LOG_PATH
        orig_backend = vlm_server._ACTIVE_VL_BACKEND
        orig_shots = api.save_browser_screenshots

        calls: list = []

        try:
            os.environ["PADDLEOCR_OPUS_ROA_EN_DIR"] = str(opus_dir)
            os.environ["ARGOS_PACKAGES_DIR"] = str(argos_dir)
            translator.clear_translation_cache()
            translator._get_opus_runner = lambda: _FakeOpusRunner(calls)
            translator._get_argos_runner = lambda info: _FakeArgosRunner(info.from_code, info.to_code, calls)

            # 1. Capabilities + language detection
            caps = translator.get_translation_capabilities()
            assert caps["ready"] is True
            assert caps["opus_roa_en_ready"] is True
            tgt_codes = {item["code"] for item in caps["target_languages"]}
            assert {"en", "pt", "hi"} <= tgt_codes
            det_pt = translator.detect_language(
                "Relatório financeiro anual da empresa para o terceiro trimestre de vendas no Brasil."
            )
            assert det_pt == "pt", f"Expected pt, got {det_pt}"
            assert translator.detect_language("12345 99.00") is None
            print("[PASS] Translation capabilities & py3langid language detection")

            # 2. Dual routing verification: pt->en uses Opus CTranslate2; en->hi / pt->hi uses Argos & pivot
            calls.clear()
            r1 = translator.translate_text(
                "Relatório financeiro anual da empresa para o trimestre encerrado em dezembro.",
                target_language="en",
                source_language="pt",
            )
            assert "opus-mt-roa-en" in r1["engine"]
            assert r1["translated_text"].startswith("Annual financial report")
            assert calls[0][0] == "opus"

            calls.clear()
            r2 = translator.translate_text("Annual report summary for customers", target_language="hi", source_language="en")
            assert r2["engine"] == "argos (en->hi)"
            assert r2["translated_text"].startswith("HI[")
            assert calls[0][0] == "argos"

            calls.clear()
            r3 = translator.translate_text("Introdução", target_language="hi", source_language="pt")
            assert "opus-mt-roa-en" in r3["engine"] and "argos (en->hi)" in r3["engine"]
            assert r3["translated_text"] == "HI[Introduction]"
            print("[PASS] Dual router sends pt->en to Opus CTranslate2, en->hi to Argos, and pt->hi via English pivot")

            # 3. Structure-safe document translation (headings + HTML colspan/rowspan tables + numbers)
            table_html = (
                '<table class="ocr-table"><tbody>'
                '<tr><th colspan="2">Produto</th><th>Quantidade</th></tr>'
                '<tr><td rowspan="2">Linha 1<br/>Linha 2</td><td>Parafuso</td><td>100.50</td></tr>'
                '<tr><td>Porca</td><td>200</td></tr>'
                '</tbody></table>'
            )
            sample_doc = {
                "filename": "relatorio_pt.pdf",
                "page_count": 1,
                "timings": {"processing_seconds": 0.5},
                "pages": [{
                    "page_number": 1,
                    "extraction_method": "pymupdf",
                    "timings": {},
                    "regions": [
                        {"region_id": 0, "type": "title", "content": "## Introdução"},
                        {"region_id": 1, "type": "text", "content": "https://example.com/doc\n12345.67"},
                        {"region_id": 2, "type": "figure", "content": '<div style="text-align: center;"><img src="imgs/img.jpg" alt="Image" width="30%" /></div>'},
                        {
                            "region_id": 3,
                            "type": "table",
                            "content": table_html,
                            "table_html": table_html,
                            "table_data": [["Produto", "Produto", "Quantidade"], ["Linha 1 Linha 2", "Parafuso", "100.50"], ["Linha 1 Linha 2", "Porca", "200"]],
                        },
                    ],
                }],
            }
            trans_doc = translator.translate_document(sample_doc, target_language="en", source_language="pt")
            regs = trans_doc["pages"][0]["regions"]
            assert regs[0]["content"] == "## Introduction", regs[0]["content"]
            assert regs[0]["original_content"] == "## Introdução"
            assert regs[1]["content"] == "https://example.com/doc\n12345.67"
            assert regs[2]["content"] == '<div style="text-align: center;"><img src="imgs/img.jpg" alt="Image" width="30%" /></div>'
            assert 'colspan="2"' in regs[3]["table_html"]
            assert 'rowspan="2"' in regs[3]["table_html"]
            assert "<br/>" in regs[3]["table_html"] or "<br>" in regs[3]["table_html"]
            assert "Product" in regs[3]["table_html"]
            assert regs[3]["table_data"][0][0] == "Product"
            assert regs[3]["table_data"][1][1] == "Bolt"
            assert regs[3]["table_data"][1][2] == "100.50"

            excel_files = exporters.export_documents_tables_to_excel([trans_doc], tmp_dir / "excel_check")
            assert len(excel_files) == 1 and excel_files[0].is_file()
            wb = openpyxl.load_workbook(excel_files[0])
            ws = wb.active
            assert len(ws.merged_cells.ranges) >= 2
            print("[PASS] Document translation preserves # headings, URLs/numbers, HTML colspan/rowspan & Excel merges")

            # 4. Non-Latin Unicode PDF + PNG rendering (Hindi Devanagari)
            hindi_doc = {
                "filename": "hindi_check.pdf",
                "page_count": 1,
                "pages": [{
                    "page_number": 1,
                    "regions": [
                        {"region_id": 0, "type": "text", "content": "कुल राशि: ₹500 — नमस्ते भारत"},
                        {"region_id": 1, "type": "table", "table_data": [["मद", "राशि"], ["कंप्यूटर", "₹500"]], "table_html": "<table><tr><th>मद</th><th>राशि</th></tr><tr><td>कंप्यूटर</td><td>₹500</td></tr></table>"},
                    ],
                }],
            }
            pdf_out = exporters.export_document_to_pdf_report(hindi_doc, tmp_dir / "unicode_report.pdf")
            png_ok = exporters.render_table_to_png([["मद", "राशि"], ["कंप्यूटर", "₹500"]], tmp_dir / "unicode_table.png", title="तालिका")
            assert pdf_out.is_file() and pdf_out.stat().st_size > 1000
            assert png_ok and (tmp_dir / "unicode_table.png").is_file()
            print("[PASS] PDF & PNG exporters render non-Latin Devanagari Unicode text cleanly")

            # 5. FastAPI GET /languages, POST /extract + target_language, POST /translate without re-OCR
            api.OUT_DIR = tmp_dir / "api_out"
            api.LOG_PATH = api.OUT_DIR / "ocr_errors.log"
            vlm_server._ACTIVE_VL_BACKEND = "native"
            api.app.state.ocr_pipeline = SimpleNamespace()
            api.app.state.vl_backend = "native"
            api.app.state.ocr_lock = Lock()
            api.save_browser_screenshots = lambda pairs: [dst.write_bytes(b"PNG") for _, dst in pairs if not dst.is_file()]

            langs_resp = api.list_languages()
            assert langs_resp["ready"] is True

            # Unsupported target fails fast before OCR
            pdf_pt = tmp_dir / "relatorio_pt.pdf"
            _make_portuguese_pdf(pdf_pt)
            bad_resp = api.extract_pdf(
                request=_fake_request("req-bad-lang"),
                file=_make_upload("relatorio_pt.pdf", pdf_pt.read_bytes()),
                target_language="zz",
            )
            assert bad_resp.status_code == 400

            # Extract WITHOUT translation first (default 0 overhead)
            ext_resp = api.extract_pdf(
                request=_fake_request("req-orig-001"),
                file=_make_upload("relatorio_pt.pdf", pdf_pt.read_bytes()),
            )
            assert ext_resp.status_code == 200
            ext_data = json.loads(ext_resp.body)
            assert ext_data["translation"] is None
            ext_id = ext_data["diagnostics"]["extraction_id"]
            assert ext_id == "extraction_001"

            # Post-OCR translation via POST /translate without re-running OCR
            api.app.state.ocr_pipeline = None  # Proves OCR pipeline is NOT touched!
            tr_resp = api.translate_existing_extraction(
                api.TranslateRequest(extraction_id=ext_id, target_language="en", source_language="pt"),
                request=_fake_request("req-trans-001"),
            )
            assert tr_resp.status_code == 200
            tr_data = json.loads(tr_resp.body)
            assert tr_data["translation"]["target_language"] == "en"
            trans_folder = api.OUT_DIR / ext_id / "translations" / "en"
            assert (trans_folder / "extracted_text.txt").is_file()
            assert (trans_folder / "structured_output.json").is_file()
            assert (trans_folder / "relatorio_pt_extracted.docx").is_file()
            assert (trans_folder / "relatorio_pt_extracted.pdf").is_file()
            assert (trans_folder / "excel" / "relatorio_pt_tables.xlsx").is_file()
            # Original cached structured_output.json remains untouched in source language
            orig_cached = json.loads((api.OUT_DIR / ext_id / "structured_output.json").read_text(encoding="utf-8"))
            assert orig_cached["documents"][0].get("translation") is None

            # Direct extract WITH target_language="en"
            api.app.state.ocr_pipeline = SimpleNamespace()
            ext_tr_resp = api.extract_pdf(
                request=_fake_request("req-ext-trans-002"),
                file=_make_upload("relatorio_pt.pdf", pdf_pt.read_bytes()),
                target_language="en",
                source_language="pt",
            )
            assert ext_tr_resp.status_code == 200
            ext_tr_data = json.loads(ext_tr_resp.body)
            assert ext_tr_data["translation"]["target_language"] == "en"
            assert "original_downloads" in ext_tr_data
            assert "/translations/en/" in ext_tr_data["downloads"][0]["path"]

            # Path traversal rejected
            try:
                api.translate_existing_extraction(
                    api.TranslateRequest(extraction_id="../logs", target_language="en"),
                    request=_fake_request("req-bad-id"),
                )
                raise AssertionError("Expected HTTPException for traversal extraction_id")
            except HTTPException as exc:
                assert exc.status_code == 400

            # GET /extractions and GET /extractions/{id}
            listed = api.list_extractions(limit=10)
            listed_ids = {item["extraction_id"] for item in listed["extractions"]}
            assert ext_id in listed_ids
            loaded_resp = api.load_saved_extraction(ext_id, request=_fake_request("req-load-001"))
            assert loaded_resp.status_code == 200
            loaded_data = json.loads(loaded_resp.body)
            assert loaded_data["extraction_id"] == ext_id
            assert loaded_data["filename"] == "relatorio_pt.pdf"
            print("[PASS] FastAPI /languages, /extract?target_language, and /translate pass all checks")

        finally:
            if orig_env_opus is None:
                os.environ.pop("PADDLEOCR_OPUS_ROA_EN_DIR", None)
            else:
                os.environ["PADDLEOCR_OPUS_ROA_EN_DIR"] = orig_env_opus
            if orig_env_argos is None:
                os.environ.pop("ARGOS_PACKAGES_DIR", None)
            else:
                os.environ["ARGOS_PACKAGES_DIR"] = orig_env_argos
            translator._get_opus_runner = orig_get_opus
            translator._get_argos_runner = orig_get_argos
            translator.clear_translation_cache()
            api.OUT_DIR = orig_out
            api.LOG_PATH = orig_log
            vlm_server._ACTIVE_VL_BACKEND = orig_backend
            api.save_browser_screenshots = orig_shots

    # 6. Optional real-model integration test (runs if real models are already downloaded)
    real_caps = translator.get_translation_capabilities()
    if real_caps.get("opus_roa_en_ready"):
        pt_sample = "Este documento apresenta os resultados financeiros anuais e a lista de produtos entregues."
        real_res = translator.translate_text(pt_sample, target_language="en", source_language="auto")
        print(f"[INFO] Real pt->en sample output: {real_res['translated_text']} (engine={real_res['engine']})")
        assert real_res["source_language"] == "pt"
        assert "document" in real_res["translated_text"].lower() or "financial" in real_res["translated_text"].lower()
        caps_heading = translator.translate_text("## O SIGNIFICADO DOS MILAGRES", target_language="en", source_language="pt")
        print(f"[INFO] Real ALL-CAPS heading output: {caps_heading['translated_text']}")
        assert "MIRACLES" in caps_heading["translated_text"].upper()
        print("[PASS] Real Opus-MT CTranslate2 INT8 pt->en integration test passed")
    else:
        print("[SKIP] Real Opus-MT CTranslate2 model not yet downloaded under backend/models/translation/")

    print("\nALL OFFLINE TRANSLATION TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
