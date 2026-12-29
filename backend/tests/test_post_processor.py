"""Unit and integration verification suite for `post_processor.py`, table safety, fidelity checks, and exports."""
from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import openpyxl
import pymupdf as fitz

# Load translator before paddle for Windows OpenMP DLL safety
import translator
import exporters
import llm_corrector
import pipeline
import post_processor


def run_tests() -> None:
    print("=" * 60)
    print("RUNNING OCR POST-PROCESSOR & FIDELITY TEST SUITE")
    print("=" * 60)

    # 1. Deterministic regex cleanup (`preprocess_ocr_text`)
    noisy_input = (
        "## Scientific phenomena -na Overview\n\n"
        "A phenome-\nna in the world Science , where stray symbols | ~ ^ appear .\n"
        "* First noisy point !\n"
        "- Second point with space ?\n"
        "See formula $^{2}$ and https://example.com/~user/a|b cleanly."
    )
    cleaned = post_processor.preprocess_ocr_text(noisy_input)
    assert "phenomena Overview" in cleaned, cleaned
    assert "phenomena -na" not in cleaned, cleaned
    assert "A phenomena in" in cleaned, cleaned
    assert "world Science, where" in cleaned, cleaned
    assert "appear." in cleaned, cleaned
    assert "• First noisy point!" in cleaned, cleaned
    assert "• Second point with space?" in cleaned, cleaned
    assert "$^{2}$" in cleaned, cleaned
    assert "https://example.com/~user/a|b" in cleaned, cleaned
    assert " | " not in cleaned, cleaned
    assert post_processor.preprocess_ocr_text("well-\nknown") == "well-\nknown"
    assert post_processor.preprocess_ocr_text("state-\nof-the-art") == "state-\nof-the-art"
    assert post_processor.preprocess_ocr_text("real-\nworld") == "real-\nworld"
    latex_bullets = post_processor.preprocess_ocr_text(
        "$\\blacktriangleright$ DC had shortcomings\n"
        "$\\triangleright$ 4000 V AC line\n"
        "Input $\\rightarrow$ Output\n"
        "Keep real math $^{2}$ and $x^2 + 1$"
    )
    assert "blacktriangleright" not in latex_bullets, latex_bullets
    assert "▸ DC had shortcomings" in latex_bullets, latex_bullets
    assert "▷ 4000 V AC line" in latex_bullets, latex_bullets
    assert "Input → Output" in latex_bullets, latex_bullets
    assert "$^{2}$" in latex_bullets and "$x^2 + 1$" in latex_bullets, latex_bullets
    print("[PASS] Deterministic regex OCR cleanup preserves formulas/URLs and strips noise")

    # 2. Fidelity validator tests (length ratio bounds + numeric/date/currency preservation)
    orig_num_text = "Invoice #8841 due on 2026-12-15 for $1,250.50 covering 15% tax."
    ok_clean, _ = post_processor.validate_fidelity(
        orig_num_text,
        "Invoice #8841 due on 2026-12-15 for $1,250.50 covering 15% tax.",
    )
    assert ok_clean is True

    bad_sum, r_sum = post_processor.validate_fidelity(orig_num_text, "Short summary.")
    assert bad_sum is False and "ratio" in r_sum

    bad_num, r_num = post_processor.validate_fidelity(
        orig_num_text,
        "Invoice #8841 due on 2026-12-15 for $9,999.00 covering 15% tax.",
    )
    assert bad_num is False and "numeric token" in r_num

    # Letter-digit OCR confusions inside words (e.g. Handwr1tten / 0rder) must still pass while #8841 is checked
    ok_word_typo, _ = post_processor.validate_fidelity(
        "Handwr1tten Note: 0rder #8841 appr0ved.",
        "Handwritten Note: Order #8841 approved.",
    )
    assert ok_word_typo is True
    print("[PASS] Fidelity validator enforces 0.70..1.35 ratio and numeric/date/currency preservation")

    # 3. Context-aware LLM repair + table protection + Hindi offline translation + fallback
    orig_post = llm_corrector.requests.post
    orig_discover = translator.discover_argos_packages
    orig_argos_runner = translator._get_argos_runner
    translator.clear_translation_cache()
    llm_calls: list[dict] = []

    try:
        def _mock_llm_post(url, json=None, timeout=None, headers=None):
            llm_calls.append({"url": url, "json": json, "timeout": timeout})
            user_txt = json["messages"][1]["content"]
            if "bad_summary_trigger" in user_txt:
                return SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: {"choices": [{"message": {"content": "Tiny summary."}}]},
                )
            if "1,500" in user_txt:
                # Subtle numeric drift (1,500 -> 9,999) inside length bounds -> must be rejected!
                return SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: {"choices": [{"message": {"content": user_txt.replace("1,500", "9,999")}}]},
                )
            repaired = (
                user_txt
                .replace("world Science", "word Science")
                .replace("look meat", "look neat")
                .replace("skill than can", "skill that can")
                .replace("cross-isolate", "passionate")
                .replace("Arm model", "AR model")
                .replace("intermediate logs", "intermediate lags")
                .replace("notes or letters. I can", "notes or letters, I can")
            )
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"choices": [{"message": {"content": repaired}}]},
            )

        llm_corrector.requests.post = _mock_llm_post

        # Stub Argos en->hi translator locally so offline Hindi flow needs zero network/heavy weights
        fake_pkg_info = translator.ArgosPackageInfo(
            from_code="en",
            to_code="hi",
            from_name="English",
            to_name="Hindi",
            package_path=Path("fake"),
        )
        translator.discover_argos_packages = lambda: {("en", "hi"): fake_pkg_info}

        class _StubHiRunner:
            name = "argos (en->hi)"

            def translate_sentences(self, sentences: list[str], source_lang: str = "en") -> list[str]:
                return [
                    s.replace("word Science", "शब्द विज्ञान")
                     .replace("look neat", "साफ़ दिखें")
                     .replace("phenomena", "घटनाएँ")
                     .replace("Revenue", "राजस्व")
                     .replace("Quarter", "तिमाही")
                    for s in sentences
                ]

        translator._get_argos_runner = lambda info: _StubHiRunner()

        md_table_content = "| Quarter | Revenue | Units |\n| --- | --- | --- |\n| Q1 | $1,500 | 12 |\n| Q2 | $2,300 | 19 |"
        html_table_content = "<table><tr><th>Quarter</th><th>Revenue</th></tr><tr><td>Q1</td><td>$1,500</td></tr></table>"
        blocks = [
            {
                "region_id": 0,
                "type": "text",
                "content": (
                    "The world Science phenome-\nna -na makes handwritten notes or letters. I can look meat , "
                    "a cross-isolate skill than can shine | ~ ^"
                ),
            },
            {
                "region_id": 1,
                "type": "text",
                "content": md_table_content,  # Markdown table inside generic text block must stay untouched!
            },
            {
                "region_id": 2,
                "type": "table",
                "content": html_table_content,
                "table_html": html_table_content,
                "table_data": [["Quarter", "Revenue"], ["Q1", "$1,500"]],
            },
            {
                "region_id": 3,
                "type": "text",
                "content": "Total budget is 1,500 dollars for phenome-\nna research , confirmed .",
            },
            {
                "region_id": 4,
                "type": "text",
                "content": "This bad_summary_trigger block tests phenome-\nna fallback on summary drift .",
            },
        ]

        progress_updates: list[tuple[int, int]] = []
        stats = llm_corrector.new_llm_stats()
        out_en = post_processor.repair_and_translate_blocks(
            blocks,
            target_lang=None,
            use_llm=True,
            source_lang="en",
            stats=stats,
            progress_callback=lambda done, tot: progress_updates.append((done, tot)),
        )

        # Verify LLM ran at temperature 0.0, accepted genuine word-level OCR typo fixes,
        # and blocked unrelated word rewrites (`cross-isolate -> passionate`) & sentence merging (`. -> ,`).
        assert llm_calls and llm_calls[0]["json"]["temperature"] == 0.0
        assert progress_updates and progress_updates[-1][0] <= progress_updates[-1][1]
        p0 = out_en[0]["content"]
        assert "word Science phenomena" in p0, p0
        assert "look neat," in p0, p0
        assert "skill that can shine" in p0, p0
        assert "cross-isolate" in p0 and "passionate" not in p0, p0
        assert "notes or letters. I can" in p0 and "notes or letters, I can" not in p0, p0

        domain_result = post_processor.repair_and_translate_blocks(
            [{
                "region_id": 0,
                "type": "text",
                "content": (
                    "ACF and PACF help identify an Arm model and compare MA models using intermediate logs "
                    "across 12 monthly periods in 2026."
                ),
            }],
            target_lang=None,
            use_llm=True,
            source_lang="en",
        )
        domain_text = domain_result[0]["content"]
        assert domain_text == (
            "ACF and PACF help identify an AR model and compare MA models using intermediate lags "
            "across 12 monthly periods in 2026."
        ), domain_text
        domain_prompt = llm_calls[-1]["json"]["messages"][0]["content"]
        assert "time-series text" in domain_prompt
        assert "ACF, PACF" in domain_prompt and "AR/MA models" in domain_prompt
        assert "12" in domain_text and "2026" in domain_text

        # Verify Markdown & HTML tables were NEVER sent to LLM or flattened
        assert out_en[1]["content"] == md_table_content
        assert out_en[2]["table_data"] == [["Quarter", "Revenue"], ["Q1", "$1,500"]]

        # Verify fidelity rejections still keep deterministic regex cleanup (`phenomena`, trimmed punctuation)
        assert out_en[3]["content"] == "Total budget is 1,500 dollars for phenomena research, confirmed."
        assert "1,500" in out_en[3]["content"] and "9,999" not in out_en[3]["content"]
        assert out_en[4]["content"] == "This bad_summary_trigger block tests phenomena fallback on summary drift."
        assert stats["rejected_ratio_blocks"] == 2
        assert stats["modified_blocks"] == 1
        assert stats["skipped_blocks"] == 2

        # Verify English cleanup + Hindi translation keeps tables aligned and converts prose cleanly
        out_hi = post_processor.repair_and_translate_blocks(
            [blocks[0], blocks[2]],
            target_lang="hi",
            use_llm=True,
            source_lang="en",
        )
        assert "शब्द विज्ञान" in out_hi[0]["content"], out_hi[0]["content"]
        assert "घटनाएँ" in out_hi[0]["content"], out_hi[0]["content"]
        assert "साफ़ दिखें" in out_hi[0]["content"], out_hi[0]["content"]
        assert len(out_hi[1]["table_data"]) == 2 and len(out_hi[1]["table_data"][0]) == 2
        assert out_hi[1]["table_data"][0] == ["तिमाही", "राजस्व"]
        assert out_hi[1]["table_data"][1][1] == "$1,500"
        print("[PASS] Context repair, Markdown/HTML table protection & Hindi translation work")

        # 4. Simulated offline/timeout server fallback (must never crash, keeps regex cleanup)
        def _timeout_post(*args, **kwargs):
            raise llm_corrector.requests.exceptions.Timeout("Simulated llama.cpp/Ollama timeout")

        llm_corrector.requests.post = _timeout_post
        timeout_stats = llm_corrector.new_llm_stats()
        out_offline = post_processor.repair_and_translate_blocks(
            [
                {"region_id": 0, "type": "text", "content": "Offline phenome-\nna -na check , ok ."},
                {"region_id": 1, "type": "text", "content": "Second block phenome-\nna fallback , test !"},
            ],
            target_lang=None,
            use_llm=True,
            stats=timeout_stats,
        )
        assert out_offline[0]["content"] == "Offline phenomena check, ok."
        assert out_offline[1]["content"] == "Second block phenomena fallback, test!"
        assert timeout_stats["attempted_blocks"] == 1  # Aborted cleanly on first transport timeout
        assert timeout_stats["error_blocks"] == 1
        print("[PASS] LLM timeout/offline falls back cleanly to regex cleanup on all blocks")

        # 5. End-to-end DOCX, XLSX & PDF export with Devanagari Hindi text
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            export_doc = {
                "filename": "hindi_post_test.pdf",
                "page_count": 1,
                "pages": [
                    {
                        "page_number": 1,
                        "regions": [
                            {"region_id": 0, "type": "title", "content": "## वैज्ञानिक रिपोर्ट 2026"},
                            {"region_id": 1, "type": "text", "content": out_hi[0]["content"]},
                            {
                                "region_id": 2,
                                "type": "table",
                                "content": out_hi[1]["table_html"],
                                "table_html": out_hi[1]["table_html"],
                                "table_data": out_hi[1]["table_data"],
                            },
                        ],
                    }
                ],
                "translation": {
                    "source_language": "en",
                    "source_language_name": "English",
                    "target_language": "hi",
                    "target_language_name": "Hindi",
                    "engine": "argos (en->hi)",
                },
            }

            docx_path = exporters.export_document_to_docx(export_doc, tmp_dir / "hindi_out.docx")
            assert docx_path.is_file() and docx_path.stat().st_size > 1000
            with zipfile.ZipFile(docx_path) as dz:
                styles_xml = dz.read("word/styles.xml").decode("utf-8", errors="ignore")
                doc_xml = dz.read("word/document.xml").decode("utf-8", errors="ignore")
                assert "Nirmala UI" in styles_xml
                assert "वैज्ञानिक रिपोर्ट" in doc_xml

            excel_files = exporters.export_documents_tables_to_excel([export_doc], tmp_dir)
            assert len(excel_files) == 1 and excel_files[0].is_file()
            wb = openpyxl.load_workbook(excel_files[0], data_only=True)
            ws = wb[wb.sheetnames[0]]
            assert ws.max_row == 2 and ws.max_column == 2
            assert ws.cell(1, 1).value == "तिमाही"

            pdf_path = exporters.export_document_to_pdf_report(export_doc, tmp_dir / "hindi_out.pdf")
            assert pdf_path.is_file() and pdf_path.stat().st_size > 1000
            pdf_doc = fitz.open(str(pdf_path))
            assert len(pdf_doc) >= 1
            pdf_text = "\n".join(pg.get_text() for pg in pdf_doc)
            pdf_doc.close()
            assert "तिमाही" in pdf_text and "राजस्व" in pdf_text and "रिपोर्ट" in pdf_text

            # Verify pipeline facade exports cleanly
            assert pipeline.preprocess_ocr_text is post_processor.preprocess_ocr_text
            assert pipeline.repair_and_translate_blocks is post_processor.repair_and_translate_blocks
            assert pipeline.validate_fidelity is post_processor.validate_fidelity
            print("[PASS] End-to-end DOCX (Nirmala UI w:cs), XLSX & PDF Devanagari exports succeed")

        # 6. Page-level LLM batching (1 call/page), non-Latin script skip & scanned pixel cap
        batch_calls: list[dict] = []

        def _mock_batch_post(url, json=None, timeout=None, headers=None):
            batch_calls.append({"url": url, "json": json, "timeout": timeout})
            user_txt = json["messages"][1]["content"]
            if url.endswith("/api/chat"):
                return SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: {"message": {"content": "एक धामा सुखाचा, शंभर धागे दुःखाचे."}},
                )
            repaired = (
                user_txt
                .replace("lnvoice totai", "Invoice total")
                .replace("1,500", "9,999")
                .replace("look meat", "look neat")
            )
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"choices": [{"message": {"content": repaired}}]},
            )

        llm_corrector.requests.post = _mock_batch_post
        batch_stats = llm_corrector.new_llm_stats()
        mixed_script_blocks = [
            {"region_id": 0, "type": "text", "content": "lnvoice totai approved for Q1 , confirmed ."},
            {"region_id": 1, "type": "text", "content": "Budget is 1,500 dollars across divisions."},
            {"region_id": 2, "type": "text", "content": "Notes look meat after review ."},
            {"region_id": 3, "type": "table", "content": "<table><tr><td>1</td></tr></table>", "table_html": "<table><tr><td>1</td></tr></table>"},
            {"region_id": 4, "type": "text", "content": "एक धामा सुखाचा, शंभर | धागे दुःखाचे."},
            {"region_id": 5, "type": "text", "content": "আজকের আবহাওয়া সুন্দর ও পরিষ্কার ।"},
        ]
        batched_out = post_processor.repair_and_translate_blocks(
            mixed_script_blocks,
            target_lang=None,
            use_llm=True,
            stats=batch_stats,
        )
        assert len(batch_calls) == 2, f"Expected Latin batch plus Indic correction, got {len(batch_calls)}"
        assert "<<<BLOCK 0>>>" in batch_calls[0]["json"]["messages"][1]["content"]
        assert batch_calls[1]["url"].endswith("/api/chat")
        assert batch_calls[1]["json"]["model"].startswith("qwen3.5")
        assert batched_out[0]["content"] == "Invoice total approved for Q1, confirmed."
        assert batched_out[1]["content"] == "Budget is 1,500 dollars across divisions."  # 9,999 rejected per-block
        assert batched_out[2]["content"] == "Notes look neat after review."
        assert batched_out[4]["content"] == "एक धामा सुखाचा, शंभर धागे दुःखाचे."
        assert batch_stats["eligible_blocks"] == 4
        assert batch_stats["attempted_blocks"] == 4
        assert batch_stats["modified_blocks"] == 2
        assert batch_stats["rejected_ratio_blocks"] == 1
        assert batch_stats["skipped_blocks"] == 2  # 1 table + 1 unsupported Bengali block

        # Verify image scaling preserves OCR limits after adding the white safety border.
        import pdf_extractor
        from PIL import Image as _PILImage

        with tempfile.TemporaryDirectory() as cap_tmp:
            cap_dir = Path(cap_tmp)
            big_img = cap_dir / "big_scan.png"
            small_img = cap_dir / "small_scan.png"
            _PILImage.new("RGB", (3200, 2400), color=(255, 255, 255)).save(big_img)
            _PILImage.new("RGB", (400, 240), color=(255, 255, 255)).save(small_img)
            bw, bh = pdf_extractor._prepare_image_for_ocr(big_img, cap_dir / "big_out.png")
            sw, sh = pdf_extractor._prepare_image_for_ocr(small_img, cap_dir / "small_out.png")
            assert max(bw, bh) <= pdf_extractor.DEFAULT_MAX_PAGE_DIM
            assert (bw * bh) <= pdf_extractor.DEFAULT_MAX_PAGE_PIXELS
            assert sw > 400 and sh > 240
            assert max(sw, sh) <= pdf_extractor.DEFAULT_MAX_PAGE_DIM
            assert (sw * sh) <= pdf_extractor.DEFAULT_MAX_PAGE_PIXELS
            with _PILImage.open(cap_dir / "small_out.png") as small_prepared:
                assert small_prepared.size == (sw, sh)
            assert pdf_extractor._compute_downscale_factor(1440 * 2.0, 1920 * 2.0) < 0.45
        print("[PASS] Layout-aware LLM batching, Indic routing & scanned pixel capping work")

        print("\nALL POST-PROCESSOR, FIDELITY & EXPORT TESTS PASSED!")
    finally:
        llm_corrector.requests.post = orig_post
        translator.discover_argos_packages = orig_discover
        translator._get_argos_runner = orig_argos_runner
        translator.clear_translation_cache()


if __name__ == "__main__":
    run_tests()
