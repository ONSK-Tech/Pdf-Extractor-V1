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
    detect_degraded_archival_form,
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
    assert info["stamp_scope"] == "seals_only"
    assert out.ndim == 3
    assert info["strategy"] == "clean_color"
    # Stamp region pixels no longer stay bright red
    red_pixels = (out[:, :, 2].astype(np.int16) - out[:, :, 0].astype(np.int16)) > 80
    assert int(red_pixels.sum()) == 0


def test_seals_only_default_protects_blue_pen_handwriting_page():
    # Simulated blue-pen handwritten document page (must NOT be erased by default preprocess_adaptive)
    img = np.full((700, 540, 3), 248, dtype=np.uint8)
    for y in range(80, 560, 48):
        cv2.putText(img, "Quarterly Operating Review text", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (165, 95, 70), 2)
    cv2.line(img, (210, 460), (210, 620), (160, 95, 75), 2)
    cv2.line(img, (40, 500), (500, 500), (160, 95, 75), 2)

    out, info = preprocess_adaptive(img, preserve_color=True, remove_stamps=True)
    assert info["stamp_scope"] == "seals_only"
    assert info["stamps_removed_pixels"] == 0, f"Blue-pen handwriting was erased: {info}"
    # Verify body text and table lines stayed dark & readable (not wiped to white paper)
    gray_out = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    assert int((gray_out < 140).sum()) > 5000


def test_full_scope_removes_rectangular_stamp_and_handwritten_numbers_inside_it():
    img = np.full((600, 500, 3), 255, dtype=np.uint8)
    # Rectangular purple inward stamp with BOTH blue & dark-neutral handwritten text inside it
    cv2.rectangle(img, (120, 20), (320, 100), (165, 85, 160), thickness=2)
    cv2.putText(img, "Inward No:", (135, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (165, 85, 160), 2)
    cv2.putText(img, "12640", (225, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2)
    cv2.putText(img, "10/12/26", (155, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (190, 80, 45), 2)
    # Black body text outside stamp (must remain sharp & untouched)
    cv2.putText(img, "PROCEEDINGS SHEET", (100, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)

    cleaned, info = remove_colored_stamps(img, scope="full")

    assert info["stamp_scope"] == "full"
    assert info["stamps_removed_pixels"] > 10000
    # Stamp interior (including dark neutral '12640' written inside the stamp) is wiped pure white
    stamp_roi = cleaned[25:95, 125:315]
    assert int((stamp_roi.min(axis=2) < 180).sum()) == 0
    # Black body text outside the stamp remains crisp and dark
    body_roi = cleaned[190:235, 95:420]
    assert int((body_roi.max(axis=2) < 60).sum()) > 500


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


def test_seals_only_keeps_blue_pen_notes_and_rectangular_inward_stamp():
    img = np.full((600, 450, 3), 255, dtype=np.uint8)
    # Circular blue rubber seal (should be removed)
    cv2.circle(img, (80, 320), 55, (215, 95, 50), thickness=6)
    cv2.circle(img, (80, 320), 32, (215, 95, 50), thickness=5)
    cv2.circle(img, (80, 320), 14, (215, 95, 50), thickness=-1)
    # Small blue-pen routing note (must be preserved)
    cv2.putText(img, "Dir/Admin", (300, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (210, 80, 40), 2)
    # Thin rectangular purple inward stamp with blue handwritten number (must be preserved)
    cv2.rectangle(img, (150, 20), (310, 85), (175, 85, 165), thickness=1)
    cv2.putText(img, "12640", (190, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (205, 85, 45), 2)

    cleaned, info = remove_colored_stamps(img, scope="seals_only")

    assert info["stamp_scope"] == "seals_only"
    assert info["stamps_removed_pixels"] > 800
    # Circular seal center & ring removed
    assert int(cleaned[320, 80].min()) >= 245
    assert int(cleaned[265, 80].min()) >= 245
    # Blue-pen note & inward stamp number remain untouched
    dir_roi = cleaned[50:82, 295:420]
    inward_roi = cleaned[42:68, 185:265]
    assert int((dir_roi[:, :, 0].astype(np.int16) - dir_roi[:, :, 2].astype(np.int16) > 80).sum()) > 100
    assert int((inward_roi[:, :, 0].astype(np.int16) - inward_roi[:, :, 2].astype(np.int16) > 80).sum()) > 100


def test_archival_form_triggers_only_on_degraded_lined_or_taped_pages():
    # Clean handwritten-like page (no column lines, no tape) must NOT trigger archival_form
    clean_page = np.full((700, 500, 3), 255, dtype=np.uint8)
    cv2.putText(clean_page, "Handwritten notes", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)
    cv2.putText(clean_page, "English & Marathi", (40, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)
    is_arch_clean, _ = detect_degraded_archival_form(cv2.cvtColor(clean_page, cv2.COLOR_BGR2GRAY))
    assert is_arch_clean is False
    _, clean_info = preprocess_adaptive(clean_page, preserve_color=True, remove_stamps=True)
    assert clean_info["strategy"] == "clean_color"

    # Degraded lined form with sticky-tape patch & faint pencil note MUST trigger archival_form
    form_page = np.full((800, 520, 3), 252, dtype=np.uint8)
    for x in (85, 160, 385):
        cv2.line(form_page, (x, 120), (x, 760), (45, 45, 45), 2)
    for y in (120, 180, 400, 620):
        cv2.line(form_page, (20, y), (500, y), (55, 55, 55), 2)
    # Gray tape blob on left margin with dark stroke crossing it
    cv2.rectangle(form_page, (86, 200), (158, 520), (155, 155, 155), thickness=-1)
    cv2.putText(form_page, "EX", (95, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    # Faint top-right pencil note
    cv2.putText(form_page, "197/0", (360, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (205, 205, 205), 2)

    from pdf_to_images import _outer_edge_crop_bounds, to_gray

    y0, _y1, x0, _x1 = _outer_edge_crop_bounds(to_gray(form_page))
    out, info = preprocess_adaptive(form_page, preserve_color=True, remove_stamps=True)
    assert info["strategy"] == "archival_form"
    assert info["tape_removed_pixels"] == 0
    assert info["tape_flattened_non_destructive"] is True
    # Tape patch whitened cleanly by local background division while dark ink 'EX' stayed dark (even faint text inside stays intact!)
    assert int(out[260 - y0 + 30, 120 - x0 + 30]) >= 240
    ex_roi = out[315 - y0 + 30 : 345 - y0 + 30, 92 - x0 + 30 : 135 - x0 + 30]
    assert int(ex_roi.min()) <= 60
    # Faint pencil note became significantly darker and clearer than original 205
    pencil_crop = out[45 - y0 + 30 : 85 - y0 + 30, 355 - x0 + 30 : 450 - x0 + 30]
    assert int(pencil_crop.min()) < 190

    # Even faint handwriting sitting DIRECTLY on top of a crisp mid-gray patch must NOT be erased white.
    faint_on_tape = form_page.copy()
    cv2.putText(faint_on_tape, "abc", (96, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (118, 118, 118), 2)
    fot_out, fot_info = preprocess_adaptive(faint_on_tape, preserve_color=True, remove_stamps=True)
    assert fot_info["strategy"] == "archival_form"
    assert int(fot_out[435 - y0 + 30 : 470 - y0 + 30, 92 - x0 + 30 : 145 - x0 + 30].min()) <= 175

    # Re-processing an already normalized flat-white archival output (including upscaled)
    # must NOT re-enter archival_form and double-apply gamma darkening.
    re_out_bgr = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    up_h = 1440
    up_w = int(round(re_out_bgr.shape[1] * (up_h / re_out_bgr.shape[0])))
    re_up = cv2.resize(re_out_bgr, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
    _, re_info = preprocess_adaptive(re_up, preserve_color=True, remove_stamps=True)
    assert re_info["strategy"] != "archival_form", re_info


def test_archival_form_does_not_erase_shadowed_ruled_notebook_handwriting():
    # Reproduces Screenshot 2026-12-10 103556.png: a ruled notebook with a left margin line,
    # a dark right book edge, and a smooth mid-gray lighting shadow across the right half.
    nb = np.full((900, 620), 245, dtype=np.uint8)
    for x in range(360, 620):
        # Smooth lighting ramp down to 165 (inside mid-gray [110..205] range).
        nb[:, x] = int(245 - (x - 360) / 260.0 * 80)
    cv2.line(nb, (68, 20), (68, 880), 75, 2)
    cv2.rectangle(nb, (592, 0), (620, 900), 65, -1)
    for y in range(70, 840, 38):
        cv2.line(nb, (20, y), (585, y), 145, 1)
        cv2.putText(nb, "Rule 11: Distribution sample notes", (75, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.58, 90, 1)

    nb_bgr = cv2.cvtColor(nb, cv2.COLOR_GRAY2BGR)
    out, info = preprocess_adaptive(nb_bgr, preserve_color=True, remove_stamps=True)
    assert info.get("form_tape_blobs", 0) == 0, info
    assert info.get("tape_removed_pixels", 0) == 0, info
    # Handwriting on the shadowed right half must remain dark & intact (not replaced with pure white).
    out_gray = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    right_roi = out_gray[120:760, 410:560]
    assert int((right_roi < 180).sum()) > 1500, f"Right-half handwriting was erased: {info}"


def test_preprocess_adaptive_handles_dark_mode_bgra_and_faint_ruled_notebook():
    # 1. Dark-mode screenshot (white text on dark background) auto-inverts to dark-on-light.
    dark = np.full((320, 520, 3), 24, dtype=np.uint8)
    cv2.putText(dark, "Dark Mode Report", (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 240, 240), 2)
    dark_out, dark_info = preprocess_adaptive(dark, preserve_color=True, remove_stamps=True)
    assert dark_info["inverted_dark_background"] is True
    assert float(np.median(dark_out)) >= 200.0
    assert int(dark_out.min()) <= 60

    # 2. 4-channel BGRA input is safely converted without crashing.
    bgra = np.full((240, 360, 4), 255, dtype=np.uint8)
    cv2.putText(bgra, "BGRA OK", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20, 255), 2)
    bgra_out, bgra_info = preprocess_adaptive(bgra, preserve_color=True, remove_stamps=True)
    assert bgra_out.ndim == 3 and bgra_out.shape[2] == 3
    assert bgra_info["inverted_dark_background"] is False

    # 3. Faint-ink ruled notebook beside a dark right spine stays out of archival_form (enhanced_gray only).
    faint_nb = np.full((800, 560, 3), 242, dtype=np.uint8)
    cv2.line(faint_nb, (64, 20), (64, 780), (110, 110, 110), 2)
    cv2.rectangle(faint_nb, (534, 0), (560, 800), (75, 75, 75), -1)
    for y in range(70, 760, 38):
        cv2.line(faint_nb, (20, y), (528, y), (150, 150, 150), 1)
        cv2.putText(faint_nb, "Notes line text", (72, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (115, 115, 115), 1)
    faint_out, faint_info = preprocess_adaptive(faint_nb, preserve_color=True, remove_stamps=True)
    assert faint_info["strategy"] == "enhanced_gray", faint_info
    assert faint_info["inverted_dark_background"] is False
    assert faint_out.ndim == 2
    assert int((faint_out[100:-100, 90:-90] < 160).sum()) > 1000

    # 4. Very faint low-contrast scan still receives conditional CLAHE boost.
    low_c = np.full((320, 480), 210, dtype=np.uint8)
    cv2.putText(low_c, "Faint pencil", (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 175, 2)
    low_out, low_info = preprocess_adaptive(low_c, preserve_color=True, remove_stamps=True)
    assert low_info["strategy"] == "enhanced_gray"
    assert int(low_out.min()) < 100


def test_color_illumination_normalization_flattens_shadows_and_keeps_uniform_look():
    # Reproduces Page 2 of media_1798436317896_4aed047a.jpg: a clean blue-pen page with a
    # greenish-gray corner shadow (tile_range > 18, bg_cast > 8).
    page = np.full((700, 520, 3), (242, 248, 240), dtype=np.uint8)
    for y in range(420, 700):
        drop = int((y - 420) / 280.0 * 55)
        page[y, :, 0] = np.clip(page[y, :, 0].astype(np.int16) - drop, 0, 255).astype(np.uint8)
        page[y, :, 1] = np.clip(page[y, :, 1].astype(np.int16) - int(drop * 0.85), 0, 255).astype(np.uint8)
        page[y, :, 2] = np.clip(page[y, :, 2].astype(np.int16) - drop, 0, 255).astype(np.uint8)
    # Dark blue-pen handwriting across bright top & shadowed bottom
    for y in range(80, 660, 48):
        cv2.putText(page, "Marathi / English line", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (95, 55, 35), 2)

    out, info = preprocess_adaptive(page, preserve_color=True, remove_stamps=True)
    assert info["strategy"] == "clean_color", info
    assert info["illumination_normalized"] is True, info
    assert out.ndim == 3 and out.shape[2] == 3
    # Corner shadow flattened smoothly to near-white paper while ink stayed dark & crisp.
    inner = out[45:-45, 45:-45]
    inner_g = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    top_bg = float(np.percentile(inner_g[:140, :], 90))
    bot_bg = float(np.percentile(inner_g[-140:, :], 90))
    assert abs(top_bg - bot_bg) <= 10.0, (top_bg, bot_bg)
    assert int(inner_g[-140:, :].min()) <= 105

    # Already-flat bright page skips illumination normalization completely (0ms overhead).
    flat = np.full((400, 320, 3), 255, dtype=np.uint8)
    cv2.putText(flat, "Clean text", (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    _, flat_info = preprocess_adaptive(flat, preserve_color=True, remove_stamps=True)
    assert flat_info["strategy"] == "clean_color"
    assert flat_info["illumination_normalized"] is False
