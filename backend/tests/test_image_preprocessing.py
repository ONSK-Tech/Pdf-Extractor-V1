import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from pdf_extractor import OCR_MIN_LONGEST_IMAGE_PX, OCR_RENDER_ZOOM, _prepare_image_for_ocr
from pdf_to_images import (
    DEVANAGARI_RESOLUTION_SCALES,
    build_resolution_variants,
    preprocess,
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
