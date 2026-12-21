from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import llm_corrector


class _FakeResponse:
    def __init__(self, content: str):
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return {"message": {"content": self.content}}


class IndicCorrectionTests(unittest.TestCase):
    def test_devanagari_uses_local_multilingual_model_and_marathi_prompt(self):
        original = "महाराष्ट्रातिल शिक्षणाच्या क्षेत्रात नवीण उपक्रम राबवले जात आहेत."
        corrected = "महाराष्ट्रातील शिक्षणाच्या क्षेत्रात नवीन उपक्रम राबवले जात आहेत."
        calls = []

        def fake_post(url, **kwargs):
            calls.append((url, kwargs["json"]))
            return _FakeResponse(corrected)

        with patch.dict(
            os.environ,
            {"LLM_CORRECTOR_MODEL": "", "LLM_CORRECTOR_INDIC_MODEL": "", "LLM_CORRECTOR_URL": ""},
        ), patch.object(llm_corrector.requests, "post", side_effect=fake_post):
            stats = llm_corrector.new_llm_stats()
            result = llm_corrector.correct_ocr_blocks(
                [{"type": "text", "content": original}],
                stats=stats,
                batch_blocks=False,
            )

        self.assertEqual(result[0]["content"], corrected)
        self.assertEqual(calls[0][0], "http://localhost:11434/api/chat")
        self.assertEqual(calls[0][1]["model"], "qwen3.5:4b")
        self.assertIs(calls[0][1]["think"], False)
        self.assertIn("मराठी OCR", calls[0][1]["messages"][0]["content"])
        self.assertEqual(stats["model"], "qwen3.5:4b")
        self.assertEqual(stats["models_used"], ["qwen3.5:4b"])

    def test_batch_correction_uses_indic_model_for_devanagari_group(self):
        originals = (
            "महाराष्ट्रातिल शिक्षणाच्या क्षेत्रात नवीन उपक्रम राबवले जात आहेत.",
            "अहवालात नविन माहिती समाविष्ट केली आहे.",
        )
        corrected = (
            "महाराष्ट्रातील शिक्षणाच्या क्षेत्रात नवीन उपक्रम राबवले जात आहेत.",
            "अहवालात नवीन माहिती समाविष्ट केली आहे.",
        )
        calls = []

        def fake_post(url, **kwargs):
            payload = kwargs["json"]
            calls.append((url, payload))
            return _FakeResponse(
                f"<<<BLOCK 0>>>\n{corrected[0]}\n\n<<<BLOCK 1>>>\n{corrected[1]}"
            )

        with patch.dict(
            os.environ,
            {"LLM_CORRECTOR_MODEL": "", "LLM_CORRECTOR_INDIC_MODEL": "", "LLM_CORRECTOR_URL": ""},
        ), patch.object(llm_corrector.requests, "post", side_effect=fake_post):
            stats = llm_corrector.new_llm_stats()
            result = llm_corrector.correct_ocr_blocks(
                [{"type": "text", "content": text} for text in originals],
                stats=stats,
            )

        self.assertEqual([block["content"] for block in result], list(corrected))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]["model"], "qwen3.5:4b")
        self.assertIn("मराठी OCR", calls[0][1]["messages"][0]["content"])
        self.assertEqual(stats["modified_blocks"], 2)

    def test_non_devanagari_scripts_remain_skipped(self):
        text = "বাংলা ভাষার জন্য এটি একটি দীর্ঘ পরীক্ষা বাক্য।"
        with patch.object(llm_corrector.requests, "post") as post:
            self.assertEqual(llm_corrector.correct_ocr_text(text), text)
        post.assert_not_called()

    def test_devanagari_guard_rejects_number_punctuation_and_line_changes(self):
        original = "महाराष्ट्रातील अहवाल 2026-12-18.\nअहवाल जतन केला."
        candidates = (
            "महाराष्ट्रातील अहवाल 2026-12-19.\nअहवाल जतन केला.",
            "महाराष्ट्रातील अहवाल 2026-12-18\nअहवाल जतन केला.",
            "महाराष्ट्रातील अहवाल 2026-12-18. अहवाल जतन केला.",
        )

        for candidate in candidates:
            outcome = {"rejected_ratio": False}
            result = llm_corrector._validate_candidate(
                original,
                candidate,
                _outcome=outcome,
            )
            self.assertEqual(result, original)
            self.assertTrue(outcome["rejected_ratio"])

    def test_devanagari_guard_rejects_script_or_language_drift(self):
        marathi = "महाराष्ट्रातील शिक्षणाच्या क्षेत्रात अनेक नवीन उपक्रम राबवले जात आहेत."
        accepted, reason = llm_corrector._validate_devanagari_structure(
            marathi,
            "अ अ अ अ अ अ अ अ",
        )
        self.assertFalse(accepted)
        self.assertIn("char ratio", reason)

        latin = "Maharashtra education supports regional language learning across villages today."
        accepted, reason = llm_corrector._validate_devanagari_structure(marathi, latin)
        self.assertFalse(accepted)
        self.assertIn("script ratio", reason)

        hindi = "शिक्षा क्षेत्र में नवीन योजनाओं का कार्यान्वयन प्रदेशभर लगातार जारी है."
        accepted, reason = llm_corrector._validate_devanagari_structure(marathi, hindi)
        self.assertFalse(accepted)
        self.assertIn("language changed", reason)

    def test_batches_do_not_mix_devanagari_and_latin(self):
        blocks = [
            (0, "This is a sufficiently long English OCR region."),
            (1, "महाराष्ट्रातील शिक्षणाच्या क्षेत्रात अनेक उपक्रम राबवले जात आहेत."),
            (2, "Another sufficiently long English OCR region follows."),
        ]

        batches = llm_corrector._group_eligible_batches(
            blocks,
            separate_devanagari=True,
        )

        self.assertEqual([[index for index, _ in batch] for batch in batches], [[0], [1], [2]])

    def test_batches_respect_region_type_and_column_boundaries(self):
        blocks = [
            (0, "A distinct title region."),
            (1, "First body paragraph in the left column."),
            (2, "Second body paragraph in the left column."),
            (3, "First body paragraph in the right column."),
            (4, "Second body paragraph in the right column."),
        ]
        layout_keys = {
            0: ("title", 1),
            1: ("prose", 1),
            2: ("prose", 1),
            3: ("prose", 2),
            4: ("prose", 2),
        }

        batches = llm_corrector._group_eligible_batches(
            blocks,
            layout_keys=layout_keys,
        )

        self.assertEqual(
            [[index for index, _ in batch] for batch in batches],
            [[0], [1, 2], [3, 4]],
        )

    def test_correction_context_does_not_cross_layout_boundaries(self):
        blocks = [
            {"type": "title", "column": 1, "content": "A distinct heading region."},
            {"type": "text", "column": 1, "content": "Left column paragraph begins here."},
            {"type": "text", "column": 1, "content": "Left column paragraph continues here."},
            {"type": "text", "column": 2, "content": "Right column paragraph begins here."},
        ]
        contexts = []

        def capture_context(text: str, **kwargs):
            contexts.append((text, kwargs.get("context_before"), kwargs.get("context_after")))
            return text

        with patch.object(llm_corrector, "correct_ocr_text", side_effect=capture_context):
            llm_corrector.correct_ocr_blocks(
                blocks,
                prev_page_tail="Previous page text must not cross columns.",
                batch_blocks=False,
            )

        self.assertEqual(len(contexts), 4)
        self.assertIsNone(contexts[0][1])
        self.assertIsNone(contexts[0][2])
        self.assertIsNone(contexts[1][1])
        self.assertEqual(contexts[1][2], blocks[2]["content"])
        self.assertEqual(contexts[2][1], blocks[1]["content"])
        self.assertIsNone(contexts[2][2])
        self.assertIsNone(contexts[3][1])
        self.assertIsNone(contexts[3][2])


class WordOnlyGuardrailTests(unittest.TestCase):
    def test_rejects_whole_sentence_rewrite_at_similar_length(self):
        original = (
            "I regret to inform you that I will not be able to join you "
            "if the celebration is due to some very urgent work."
        )
        rewritten = (
            "Unfortunately, I cannot attend the celebration because "
            "I have a very urgent commitment scheduled for that day."
        )
        outcome = {"rejected_ratio": False}
        result = llm_corrector._validate_candidate(original, rewritten, _outcome=outcome)
        self.assertEqual(result, original)
        self.assertTrue(outcome["rejected_ratio"])

    def test_keeps_only_genuine_word_typos_and_reverts_insertions_deletions_punct(self):
        original = (
            "I had seen the rocketbook note system before. "
            "Formatting was a bit hit and miss for clancy."
        )
        candidate = (
            "I had previously seen the rocketbook note system before, "
            "Formatting was a bit hit and miss for clarity."
        )
        outcome = {"rejected_ratio": False}
        result = llm_corrector._validate_candidate(original, candidate, _outcome=outcome)
        self.assertEqual(
            result,
            "I had seen the rocketbook note system before. "
            "Formatting was a bit hit and miss for clarity.",
        )
        self.assertFalse(outcome["rejected_ratio"])

    def test_accepts_single_word_ocr_typos_and_word_split_merge(self):
        cases = (
            ("Please share the desuiption of the closet friend.", "Please share the description of the closest friend."),
            ("2. INFORMAL REPLICES", "2. INFORMAL REPLIES"),
            ("More in formation about hand writing notes.", "More information about handwriting notes."),
            ("Handwr1tten 0rder note ready.", "Handwritten Order note ready."),
            ("The Arm model uses intermediate logs.", "The AR model uses intermediate lags."),
        )
        for original, candidate in cases:
            outcome = {"rejected_ratio": False}
            result = llm_corrector._validate_candidate(original, candidate, _outcome=outcome)
            self.assertEqual(result, candidate)
            self.assertFalse(outcome["rejected_ratio"])

    def test_blocks_short_stopword_swaps_and_digit_changes(self):
        cases = (
            ("I will join you in the hall.", "I will join you if the hall."),
            ("Party starts at 5pm sharp.", "Party starts at 6pm sharp."),
            ("I argued few points today.", "I argued for points today."),
        )
        for original, candidate in cases:
            outcome = {"rejected_ratio": False}
            result = llm_corrector._validate_candidate(original, candidate, _outcome=outcome)
            self.assertEqual(result, original)
            self.assertTrue(outcome["rejected_ratio"])

    def test_blocks_devanagari_sentence_rewrite_even_with_same_punctuation(self):
        original = "महाराष्ट्रातील शिक्षणाच्या क्षेत्रात अनेक नवीन उपक्रम राबवले जात आहेत."
        rewritten = "राज्यामध्ये शैक्षणिक विकासासाठी विविध आधुनिक योजना सुरू केल्या आहेत."
        outcome = {"rejected_ratio": False}
        result = llm_corrector._validate_candidate(original, rewritten, _outcome=outcome)
        self.assertEqual(result, original)
        self.assertTrue(outcome["rejected_ratio"])

    def test_same_language_false_bypasses_word_only_guardrail_for_translation(self):
        original = "The report is ready for review."
        translated = "अहवाल पुनरावलोकनासाठी तयार आहे."
        outcome = {"rejected_ratio": False}
        result = llm_corrector._validate_candidate(
            original,
            translated,
            same_language=False,
            _outcome=outcome,
        )
        self.assertEqual(result, translated)
        self.assertFalse(outcome["rejected_ratio"])


if __name__ == "__main__":
    unittest.main()
