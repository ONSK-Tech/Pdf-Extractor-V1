from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from table_ocr_assist import align_table_candidate, apply_table_ocr_candidate


def test_aligns_candidate_with_existing_number_column():
    original = [
        ["", "garbled heading", "Ethereum"],
        ["①", "old left 1", "old right 1"],
        ["②", "old left 2", "old right 2"],
    ]
    candidate = [
        ["Bitcoin", "Ethereum"],
        ["(i) improved left 1", "improved right 1"],
        ["(ii) improved left 2", "improved right 2"],
    ]

    aligned = align_table_candidate(original, candidate)

    assert aligned == [
        ["", "Bitcoin", "Ethereum"],
        ["①", "improved left 1", "improved right 1"],
        ["②", "improved left 2", "improved right 2"],
    ]


def test_rejects_candidate_with_misaligned_row_labels():
    original = [
        ["", "heading"],
        ["①", "first"],
        ["②", "second"],
    ]
    candidate = [
        ["", "heading"],
        ["②", "first"],
        ["①", "second"],
    ]

    assert align_table_candidate(original, candidate) is None


def test_preserves_original_row_label_style_when_candidate_grid_matches():
    original = [
        ["", "heading", "other"],
        ["①", "first", "old"],
        ["②", "second", "old"],
    ]
    candidate = [
        ["", "heading", "other"],
        ["(i)", "improved first", "new"],
        ["(ii)", "improved second", "new"],
    ]

    assert align_table_candidate(original, candidate) == [
        ["", "heading", "other"],
        ["①", "improved first", "new"],
        ["②", "improved second", "new"],
    ]


def test_applies_candidate_and_keeps_original_values_for_review():
    region = {
        "type": "table",
        "bbox": [10, 20, 300, 400],
        "table_data": [["Title", "Value"], ["old", "10"]],
        "table_html": "<table><tr><td>Title</td><td>Value</td></tr><tr><td>old</td><td>10</td></tr></table>",
    }

    status = apply_table_ocr_candidate(region, [["Title", "Value"], ["new", "10"]])

    assert status == "applied"
    assert region["bbox"] == [10, 20, 300, 400]
    assert region["table_data"] == [["Title", "Value"], ["new", "10"]]
    assert region["ocr_original_table_data"] == [["Title", "Value"], ["old", "10"]]
    assert region["ocr_review_cells"] == [
        {"row": 1, "column": 0, "original": "old", "candidate": "new"}
    ]


def test_merged_table_skipped_before_indic_inference(tmp_path):
    from PIL import Image
    import pdf_extractor

    img_path = tmp_path / "merged.png"
    Image.new("RGB", (400, 300), (255, 255, 255)).save(img_path)

    orig_predict = pdf_extractor.predict_indic_batch
    try:
        def _fail_if_called(*args, **kwargs):
            raise AssertionError("IndicOCR must NOT run on rowspan/colspan tables that apply_table_ocr_candidate rejects")
        pdf_extractor.predict_indic_batch = _fail_if_called

        region = {
            "type": "table",
            "bbox": [10, 20, 390, 280],
            "table_html": '<table><tr><td rowspan="2">Sr.</td><td>Val</td></tr></table>',
            "table_data": [["Sr.", "Val"]],
        }
        stats = pdf_extractor._assist_handwritten_tables([region], img_path, tmp_path, page_number=1)
        assert stats["tables_attempted"] == 0
        assert stats["tables_skipped"] == 1
        assert region["ocr_assist_status"] == "merged_cells_not_assisted"
    finally:
        pdf_extractor.predict_indic_batch = orig_predict


def test_table_max_new_tokens_only_expands_when_table_present():
    import pdf_extractor

    assert pdf_extractor._get_table_max_new_tokens("PADDLEOCR_VL_TABLE_MAX_NEW_TOKENS", 4096) == 4096
    assert pdf_extractor._layout_has_table_box([{"boxes": [{"label": "text"}]}]) is False
    assert pdf_extractor._layout_has_table_box([{"boxes": [{"label": "text"}, {"label": "table"}]}]) is True
