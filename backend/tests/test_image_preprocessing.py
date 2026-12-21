import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from pdf_extractor import (
    OCR_MIN_LONGEST_IMAGE_PX,
    OCR_RENDER_ZOOM,
    _filter_seal_boxes,
    _prepare_image_for_ocr,
)
from layout_sort import build_regions
from pdf_to_images import (
    DEVANAGARI_RESOLUTION_SCALES,
    build_resolution_variants,
    preprocess,
    preprocess_adaptive,
    remove_colored_stamps,
)


def test_preprocess_preserves_grayscale_shape_and_is_blank_safe():
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    processed, info = preprocess(img, binarize=False)

    assert processed.shape == (660, 860)
    assert processed.dtype == np.uint8
    assert info["skew_deg"] == 0.0
    assert np.all(processed[:30, :] == 255)
    assert np.all(processed[-30:, :] == 255)
    assert np.all(processed[:, :30] == 255)
    assert np.all(processed[:, -30:] == 255)


def test_background_normalization_flattens_a_gradient():
    height, width = 300, 500
    img = np.tile(np.linspace(180, 245, width, dtype=np.uint8), (height, 1))
    cv2.putText(img, "Text", (80, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 50, 3)

    processed, _ = preprocess(img)

    paper_row = processed[80, 60:-60]
    assert int(paper_row.min()) >= 245
    assert float(paper_row.std()) <= 5.0


def test_preprocess_returns_mildly_enhanced_non_binarized_image():
    img = np.full((300, 400, 3), 220, dtype=np.uint8)
    cv2.putText(img, "Indic", (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)

    processed, info = preprocess(img, binarize=True)

    assert processed.shape == (360, 460)
    assert int(processed.max()) <= 255
    assert int(processed.min()) >= 0
    assert len(np.unique(processed)) > 2
    assert abs(info["skew_deg"]) < 0.3


def test_preprocess_trims_dark_frame_but_preserves_content_and_white_margin():
    img = np.full((500, 700), 255, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (699, 499), 0, thickness=20)
    cv2.rectangle(img, (100, 100), (300, 220), 30, thickness=-1)

    processed, _ = preprocess(img)

    assert processed.shape[0] < img.shape[0]
    assert processed.shape[1] < img.shape[1]
    assert np.all(processed[:30, :] == 255)
    assert np.all(processed[-30:, :] == 255)
    assert np.any(processed[30:-30, 30:-30] < 100)


def test_estimate_skew_uses_near_horizontal_lines():
    img = np.full((500, 700), 255, dtype=np.uint8)
    for y in (80, 170, 260, 350, 440):
        cv2.line(img, (60, y), (640, y), 0, thickness=2)
    rotation = cv2.getRotationMatrix2D((350, 250), -4.0, 1.0)
    tilted = cv2.warpAffine(img, rotation, (700, 500), borderValue=255)

    _, info = preprocess(tilted)

    assert info["skew_deg"] >= 3.0


def test_estimate_skew_is_capped_for_devanagari_safety():
    img = np.full((500, 700), 255, dtype=np.uint8)
    for y in (80, 170, 260, 350, 440):
        cv2.line(img, (60, y), (640, y), 0, thickness=2)
    rotation = cv2.getRotationMatrix2D((350, 250), -8.0, 1.0)
    tilted = cv2.warpAffine(img, rotation, (700, 500), borderValue=255)

    _, info = preprocess(tilted, max_skew=10.0)

    assert abs(info["skew_deg"]) <= 5.0


def test_low_resolution_image_is_upscaled_before_ocr(tmp_path):
    source = tmp_path / "low-res.jpg"
    target = tmp_path / "prepared.png"
    Image.new("RGB", (500, 400), (255, 255, 255)).save(source)

    width, height = _prepare_image_for_ocr(source, target)

    assert OCR_MIN_LONGEST_IMAGE_PX == 2000
    assert OCR_RENDER_ZOOM == 3.0
    assert width > 500 and height > 400
    assert width * height <= 1450000
    assert target.is_file()

    prepared = cv2.imread(str(target), cv2.IMREAD_GRAYSCALE)
    assert prepared is not None
    assert prepared.shape == (height, width)
    assert width * height <= 1450000


def test_devanagari_resolution_variants_are_conservative_and_available():
    img = np.full((400, 600), 255, dtype=np.uint8)
    cv2.putText(img, "मराठी", (30, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 20, 2)

    variants = build_resolution_variants(img)

    assert DEVANAGARI_RESOLUTION_SCALES == (1.5, 2.0, 3.0)
    assert [scale for scale, _ in variants] == [1.5, 2.0, 3.0]
    assert variants[0][1].shape == (600, 900)
    assert variants[1][1].shape == (800, 1200)
    assert variants[2][1].shape == (1200, 1800)


def test_remove_colored_stamps_strips_ink_but_keeps_overlapping_black_text():
    img = np.full((300, 500, 3), 255, dtype=np.uint8)
    # Red, blue, green, and purple stamp marks (BGR)
    cv2.rectangle(img, (40, 40), (140, 140), (45, 45, 215), thickness=6)
    cv2.circle(img, (260, 120), 55, (215, 85, 40), thickness=6)
    cv2.rectangle(img, (350, 60), (450, 160), (65, 185, 65), thickness=6)
    cv2.line(img, (50, 220), (220, 240), (170, 50, 150), thickness=5)
    # Black text drawn across the red & blue stamp strokes
    cv2.putText(img, "INVOICE 2026", (60, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 3)

    # Simulate slight colored tint over dark text pixels (multiply blend)
    tinted_overlap = (img[100:115, 80:110].astype(np.float32) * np.array([0.85, 0.70, 0.98]))
    img[100:115, 80:110] = np.clip(tinted_overlap, 0, 255).astype(np.uint8)

    cleaned, info = remove_colored_stamps(img)

    assert info["stamp_removal_applied"] is True
    assert info["stamps_removed_pixels"] > 1000
    # Red stamp top border, blue circle edge, and green stamp edge are wiped near white
    assert int(cleaned[40, 90].min()) >= 245
    assert int(cleaned[65, 260].min()) >= 245
    assert int(cleaned[60, 400].min()) >= 245
    # Black text pixels stay dark and readable
    black_region = img[:, :, 0] < 35
    black_region &= (img[:, :, 1] < 35) & (img[:, :, 2] < 35)
    assert np.any(black_region)
    assert int(cleaned[black_region].max()) <= 40

    # Grayscale input is safely returned untouched
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_out, gray_info = remove_colored_stamps(gray)
    assert gray_info["stamp_removal_applied"] is False
    assert np.array_equal(gray_out, gray)


def test_preprocess_adaptive_remove_stamps_keeps_clean_color_and_strips_stamp():
    img = np.full((360, 520, 3), 255, dtype=np.uint8)
    cv2.putText(img, "Approved Report", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 3)
    cv2.circle(img, (380, 170), 65, (40, 40, 210), thickness=6)

    out, info = preprocess_adaptive(img, preserve_color=True, remove_stamps=True)

    assert info["stamp_removal_applied"] is True
    assert info["stamps_removed_pixels"] > 500
    assert out.ndim == 3
    assert info["strategy"] == "clean_color"
    # Stamp region pixels no longer stay bright red
    red_pixels = (out[:, :, 2].astype(np.int16) - out[:, :, 0].astype(np.int16)) > 80
    assert int(red_pixels.sum()) == 0


def test_seal_stamp_signature_boxes_are_filtered_only_when_enabled():
    boxes = [
        {"label": "text", "coordinate": [10, 10, 200, 50]},
        {"label": "seal", "coordinate": [250, 200, 400, 350]},
        {"label": "stamp", "coordinate": [10, 200, 150, 300]},
        {"label": "signature", "coordinate": [300, 400, 500, 460]},
    ]
    assert len(_filter_seal_boxes(boxes)) == 1
    assert _filter_seal_boxes(boxes)[0]["label"] == "text"

    payload = {
        "parsing_res_list": [
            {"block_id": 0, "block_label": "text", "block_content": "Body paragraph."},
            {"block_id": 1, "block_label": "seal", "block_content": "STAMP NOISE"},
            {"block_id": 2, "block_label": "signature", "block_content": "squiggle"},
        ]
    }
    kept_default = build_regions(payload)
    kept_filtered = build_regions(payload, exclude_seal_regions=True)
    assert len(kept_default) == 3
    assert len(kept_filtered) == 1
    assert kept_filtered[0]["content"] == "Body paragraph."
