"""
pdf_to_images.py  --  Step 1 of the preprocessing stage

Converts every page of one or more PDFs into images at 200 DPI and saves, for each page:
    <name>_p01_before.png   the raw page, exactly as rendered
    <name>_p01_after.png    the preprocessed page (grayscale, normalized, deskewed, padded)

Usage:
    python pdf_to_images.py sample.pdf
    python pdf_to_images.py first.pdf second.pdf
    python pdf_to_images.py sample.pdf --dpi 200 --out outputs/preprocess --binarize

Needs only packages that are already in your venv: pymupdf, opencv, numpy.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from app_paths import DATA_DIR

DEFAULT_DPI = 200
DEFAULT_OUT = DATA_DIR / "outputs" / "preprocess"
OUTER_CROP_THRESHOLD = 245
DARK_BORDER_THRESHOLD = 80
DARK_BORDER_SCAN_FRACTION = 0.08
CONTENT_SAFETY_MARGIN = 15
OUTPUT_WHITE_MARGIN = 30
CONTRAST_LOW_PERCENTILE = 1.0
CONTRAST_HIGH_PERCENTILE = 92.0
CONTRAST_GAMMA = 0.9
DEVANAGARI_SAFE_MAX_SKEW = 5.0
DEVANAGARI_RESOLUTION_SCALES = (1.5, 2.0, 3.0)


# ---------------------------------------------------------------------------
# Image I/O (imencode/imdecode so paths with non-English characters also work on Windows)
# ---------------------------------------------------------------------------
def save_png(path, img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Could not encode image for {path}")
    Path(path).write_bytes(buf.tobytes())


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_page(page, dpi):
    """Render one PyMuPDF page to a BGR (or gray) numpy image."""
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 1:
        return img[:, :, 0].copy()
    if pix.n == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if pix.n == 4:  # CMYK or RGBA, should not happen with alpha=False, but be safe
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    raise RuntimeError(f"Unexpected number of colour channels: {pix.n}")


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def to_gray(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def build_resolution_variants(img, scales=DEVANAGARI_RESOLUTION_SCALES):
    """Create Devanagari-safe OCR test images at 1.5x, 2x, and 3x resolution."""
    gray = to_gray(img)
    variants = []
    for scale in scales:
        scale = float(scale)
        if scale <= 1.001:
            resized = gray
        else:
            width = max(1, int(round(gray.shape[1] * scale)))
            height = max(1, int(round(gray.shape[0] * scale)))
            resized = cv2.resize(gray, (width, height), interpolation=cv2.INTER_CUBIC)
        variants.append((scale, resized))
    return variants


def _outer_edge_crop_bounds(gray):
    """Compute (y0, y1, x0, x1) bounds removing thick dark scanner frames and excess white margin."""
    h, w = gray.shape
    dark = gray < DARK_BORDER_THRESHOLD
    row_dark = dark.mean(axis=1) > 0.5
    col_dark = dark.mean(axis=0) > 0.5
    row_limit = max(1, int(h * DARK_BORDER_SCAN_FRACTION))
    col_limit = max(1, int(w * DARK_BORDER_SCAN_FRACTION))

    def edge_run(mask, limit, reverse=False):
        indices = range(len(mask) - 1, max(-1, len(mask) - limit - 1), -1) if reverse else range(min(limit, len(mask)))
        count = 0
        for index in indices:
            if not mask[index]:
                break
            count += 1
        return count

    top = edge_run(row_dark, row_limit)
    bottom = edge_run(row_dark, row_limit, reverse=True)
    left = edge_run(col_dark, col_limit)
    right = edge_run(col_dark, col_limit, reverse=True)

    # Avoid collapsing very small pages when opposite edges are both dark.
    top, bottom = min(top, h - 1), min(bottom, h - 1)
    left, right = min(left, w - 1), min(right, w - 1)
    if top + bottom >= h:
        top, bottom = 0, 0
    if left + right >= w:
        left, right = 0, 0

    y_start = top
    y_end = h - bottom if bottom else h
    x_start = left
    x_end = w - right if right else w

    cropped = gray[y_start:y_end, x_start:x_end]
    ch, cw = cropped.shape
    content_y, content_x = np.where(cropped < OUTER_CROP_THRESHOLD)
    if content_x.size:
        x0 = max(0, int(content_x.min()) - CONTENT_SAFETY_MARGIN)
        x1 = min(cw, int(content_x.max()) + 1 + CONTENT_SAFETY_MARGIN)
        y0 = max(0, int(content_y.min()) - CONTENT_SAFETY_MARGIN)
        y1 = min(ch, int(content_y.max()) + 1 + CONTENT_SAFETY_MARGIN)
        return y_start + y0, y_start + y1, x_start + x0, x_start + x1
    return y_start, y_end, x_start, x_end


def _trim_outer_edges(gray):
    """Remove thick dark scanner frames, then excess white margin without clipping content."""
    y0, y1, x0, x1 = _outer_edge_crop_bounds(gray)
    return gray[y0:y1, x0:x1]


def estimate_skew(gray, max_angle=10.0, step=0.25):
    """Estimate small rotation from the median angle of near-horizontal Hough lines."""
    del step  # Retained for compatibility with callers of the earlier estimator.
    h, w = gray.shape
    # Devanagari scripts are sensitive to even mild extra rotation; cap at 5 degrees.
    angle_limit = min(
        DEVANAGARI_SAFE_MAX_SKEW,
        10.0,
        max(0.0, abs(float(max_angle))),
    )
    if min(h, w) < 2 or angle_limit == 0:
        return 0.0

    # Cap Hough analysis resolution to keep CPU cost bounded on large scans.
    scale = min(1.0, 1200.0 / max(h, w))
    if scale < 1.0:
        analysis = cv2.resize(
            gray,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        analysis = gray
    ah, aw = analysis.shape
    edges = cv2.Canny(analysis, 50, 150, apertureSize=3)
    min_line_length = max(30, int(aw * 0.12))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 1800,
        threshold=max(15, min_line_length // 2),
        minLineLength=min_line_length,
        maxLineGap=max(5, int(min(h, w) * 0.02)),
    )
    if lines is None:
        return 0.0

    angles = []
    for line in lines.reshape(-1, 4):
        x1, y1, x2, y2 = (int(value) for value in line)
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle > 90.0:
            angle -= 180.0
        elif angle < -90.0:
            angle += 180.0
        if abs(angle) <= angle_limit:
            angles.append(angle)
    # A single character stroke is not sufficient evidence of page rotation.
    if len(angles) < 3:
        return 0.0
    return float(np.clip(np.median(angles), -angle_limit, angle_limit))


def rotate_keep_size(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=255,
    )


def preprocess(img, binarize=False, max_skew=10.0):
    """
    Preprocess one page. Returns (processed_image, info_dict).
    Steps: grayscale -> crop -> background normalization -> deskew -> contrast -> white margin.
    `binarize` remains accepted for compatibility; output is always grayscale.
    """
    info = {}
    gray = to_gray(img)
    gray = _trim_outer_edges(gray)

    # Divide by a large-scale background estimate to flatten shadows and grey casts.
    h, w = gray.shape
    kernel = max(51, (w // 20) | 1)
    background = cv2.GaussianBlur(gray, (kernel, kernel), 0)
    background = np.maximum(background, 1)
    gray = cv2.divide(gray, background, scale=255)

    # Use long near-horizontal edges for page skew; preserve the estimator's public arguments.
    angle = estimate_skew(gray, max_angle=max_skew)
    info["skew_deg"] = angle
    if abs(angle) >= 0.3:
        gray = rotate_keep_size(gray, angle)

    # Stretch ink/paper percentiles; inverse gamma (<1) darkens midtones without thresholding.
    low, high = np.percentile(
        gray, (CONTRAST_LOW_PERCENTILE, CONTRAST_HIGH_PERCENTILE)
    )
    if high > low:
        stretched = np.clip(
            (gray.astype(np.float32) - low) * (255.0 / (high - low)),
            0,
            255,
        ).astype(np.uint8)
        normalized = stretched.astype(np.float32) / 255.0
        gray = np.clip(
            np.power(normalized, 1.0 / CONTRAST_GAMMA) * 255.0,
            0,
            255,
        ).astype(np.uint8)

    # Keep OCR content away from the image boundary with a clean white safety margin.
    gray = cv2.copyMakeBorder(
        gray,
        OUTPUT_WHITE_MARGIN,
        OUTPUT_WHITE_MARGIN,
        OUTPUT_WHITE_MARGIN,
        OUTPUT_WHITE_MARGIN,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    return gray, info


def analyze_page_contrast(gray):
    """Estimate background brightness, ink darkness, contrast spread, and shadow unevenness."""
    h, w = gray.shape
    ink_p02, bg_p90 = np.percentile(gray, (2.0, 90.0))
    spread = float(bg_p90 - ink_p02)

    grid_rows, grid_cols = min(6, max(1, h // 64)), min(6, max(1, w // 64))
    tile_bgs = []
    if grid_rows >= 2 and grid_cols >= 2:
        rh, cw = h // grid_rows, w // grid_cols
        for r in range(grid_rows):
            for c in range(grid_cols):
                tile = gray[r * rh : (r + 1) * rh, c * cw : (c + 1) * cw]
                if tile.size:
                    tile_bgs.append(float(np.percentile(tile, 90.0)))
    bg_std = float(np.std(tile_bgs)) if len(tile_bgs) >= 4 else 0.0
    bg_tile_range = float(max(tile_bgs) - min(tile_bgs)) if len(tile_bgs) >= 4 else 0.0
    is_clean = bool(bg_p90 >= 195.0 and ink_p02 <= 95.0 and spread >= 120.0 and bg_std <= 18.0)
    return {
        "ink_p02": round(float(ink_p02), 1),
        "bg_p90": round(float(bg_p90), 1),
        "contrast_spread": round(spread, 1),
        "bg_std": round(bg_std, 1),
        "bg_tile_range": round(bg_tile_range, 1),
        "is_clean": is_clean,
    }


def _estimate_bg_color_cast(bgr, gray):
    """Return channel spread (max-min) of the median bright paper background pixels."""
    if bgr is None or bgr.ndim != 3 or gray is None or gray.size == 0:
        return 0.0
    thresh = np.percentile(gray, 85.0)
    bg_mask = gray >= thresh
    if int(bg_mask.sum()) < 64:
        return 0.0
    bg_bgr = np.median(bgr[bg_mask], axis=0)
    return float(bg_bgr.max() - bg_bgr.min())


def _normalize_color_illumination(bgr, *, remove_cast: bool = False):
    """Gently flatten uneven shadows in LAB luminance without eroding thin strokes or ink color.

    Zero p92 clipping and zero thresholding: preserves anti-aliased Devanagari matras and
    blue-pen strokes while turning corner shadows and tinted casts into clean white paper.
    """
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    kernel = max(51, (w // 20) | 1)
    bg_l = cv2.GaussianBlur(l_ch, (kernel, kernel), 0)
    l_norm = np.clip(
        (l_ch.astype(np.float32) * 255.0) / np.maximum(bg_l.astype(np.float32), 1.0),
        0,
        255,
    ).astype(np.uint8)

    if remove_cast:
        paper_mask = l_norm >= 235
        if int(paper_mask.sum()) >= 100:
            a_shift = 128.0 - float(np.median(a_ch[paper_mask]))
            b_shift = 128.0 - float(np.median(b_ch[paper_mask]))
            # Limit shift conservatively so heavily colored graphic pages keep natural hues.
            a_shift = float(np.clip(a_shift, -24.0, 24.0))
            b_shift = float(np.clip(b_shift, -24.0, 24.0))
            a_ch = np.clip(a_ch.astype(np.float32) + a_shift, 0, 255).astype(np.uint8)
            b_ch = np.clip(b_ch.astype(np.float32) + b_shift, 0, 255).astype(np.uint8)

    return cv2.cvtColor(cv2.merge((l_norm, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def remove_colored_stamps(img, scope="all"):
    """Remove saturated colored stamps/seals/ink signatures while preserving neutral black/gray text.

    - `scope="all"`: removes all chromatic ink regions (red, blue, green, purple, orange)
      while keeping dark neutral printed/handwritten black text overlapping a stamp.
    - `scope="full"`: removes chromatic stamp/pen ink (including blue/purple handwritten ink
      inside stamps and routing notes) AND blanks out the interiors of confirmed closed
      rectangular/circular stamp boxes so even dark/neutral handwritten inward numbers &
      dates inside stamps are completely neglected, while preserving neutral black body text
      outside stamps.
    - `scope="seals_only"`: removes only dense circular/compact rubber seals so blue-pen
      notes and thin rectangular inward stamps remain intact.
    Grayscale inputs are returned unchanged.
    """
    if img is None or getattr(img, "ndim", 0) != 3 or img.shape[2] < 3:
        return img, {"stamp_removal_applied": False, "stamps_removed_pixels": 0, "stamp_scope": scope}

    h, w = img.shape[:2]
    bgr = img[:, :, :3]
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    c_max = np.maximum(np.maximum(r, g), b)
    c_min = np.minimum(np.minimum(r, g), b)
    c_diff = c_max - c_min

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    a_diff = lab[:, :, 1].astype(np.float32) - 128.0
    b_diff = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a_diff, b_diff)

    if scope == "full":
        # Catch purple/blue/red/green stamps and dark blue-pen ink while leaving aged/yellowed
        # paper (typically c_diff 8..14) and neutral black body text/grid rules (cdiff <= 9) intact.
        strong_color = (sat >= 36) & (c_diff >= 18.0) & (val >= 45)
        subtle_tint = (chroma >= 11.0) & (c_diff >= 16.0) & (val >= 85)
        color_mask = strong_color | subtle_tint
        # Protect only genuinely neutral black/gray body text (measured p90 cdiff=6..7 on scanned forms).
        dark_text_core = (c_max <= 95.0) & (c_diff <= 9.0)
    else:
        # Strong colored ink (red/blue/green/purple/orange) plus lighter anti-aliased stamp halos.
        strong_color = (sat >= 52) & (c_diff >= 30.0) & (val >= 60)
        subtle_tint = (chroma >= 14.0) & (c_diff >= 22.0) & (val >= 140)
        color_mask = strong_color | subtle_tint
        # Protect dark neutral or slightly ink-tinted printed black/gray text overlapping a stamp.
        dark_text_core = (c_max <= 95.0) & (c_diff <= 65.0)

    mask = color_mask & (~dark_text_core)
    raw_hits = int(mask.sum())
    if raw_hits < 40:
        return bgr, {"stamp_removal_applied": True, "stamps_removed_pixels": 0, "stamp_scope": scope}

    interior_mask = np.zeros((h, w), dtype=bool)
    if scope == "full":
        raw_mask_u8 = mask.astype(np.uint8) * 255
        # Close tiny breaks in thin rectangular inward stamp borders and circular seals.
        close_k = max(9, (min(h, w) // 40) | 1)
        closed = cv2.morphologyEx(
            raw_mask_u8,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k)),
        )
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(350.0, w * h * 0.005)
        max_area = w * h * 0.14
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            outer_area = float(cv2.contourArea(cnt))
            if outer_area < min_area or outer_area > max_area:
                continue
            aspect = bw / max(1.0, float(bh))
            outer_fill = outer_area / max(1.0, float(bw * bh))
            # Match either circular/compact rubber seals OR rectangular inward/office stamp frames.
            is_seal = (0.60 <= aspect <= 1.55) and (outer_fill >= 0.42)
            is_rect_stamp = (0.22 <= aspect <= 4.50) and (outer_fill >= 0.55)
            if not (is_seal or is_rect_stamp):
                continue
            comp_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(comp_u8, [cnt], -1, 255, thickness=-1)
            raw_in_blob = int((raw_mask_u8[comp_u8 > 0] > 0).sum())
            ink_density = raw_in_blob / max(1.0, float(bw * bh))
            if ink_density >= 0.035:
                # For rectangular stamps, expand slightly over border edges to wipe stamp labels & handwritten entries.
                if is_rect_stamp:
                    pad = max(3, min(8, int(round(min(bw, bh) * 0.06))))
                    rx0, ry0 = max(0, bx - pad), max(0, by - pad)
                    rx1, ry1 = min(w, bx + bw + pad), min(h, by + bh + pad)
                    interior_mask[ry0:ry1, rx0:rx1] = True
                else:
                    interior_mask |= comp_u8 > 0

    if scope == "seals_only":
        raw_mask_u8 = mask.astype(np.uint8) * 255
        close_k = max(11, (min(h, w) // 32) | 1)
        closed = cv2.morphologyEx(
            raw_mask_u8,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)),
        )
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        scoped_mask = np.zeros((h, w), dtype=bool)
        min_area = max(400.0, w * h * 0.008)
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            outer_area = float(cv2.contourArea(cnt))
            if outer_area < min_area:
                continue
            aspect = bw / max(1.0, float(bh))
            outer_fill = outer_area / max(1.0, float(bw * bh))
            if not (0.65 <= aspect <= 1.50 and outer_fill >= 0.48):
                continue
            comp_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(comp_u8, [cnt], -1, 255, thickness=-1)
            raw_in_blob = int((raw_mask_u8[comp_u8 > 0] > 0).sum())
            ink_density = raw_in_blob / max(1.0, float(bw * bh))
            # Match circular/compact official seals (hollow or solid); preserve thin rectangular inward stamps & pen notes.
            if ink_density >= 0.09:
                scoped_mask |= (comp_u8 > 0) & mask
        if int(scoped_mask.sum()) < 40:
            return bgr, {"stamp_removal_applied": True, "stamps_removed_pixels": 0, "stamp_scope": scope}
        mask = scoped_mask

    # Dilate 1px to remove thin colored fringes around stamps without clipping black strokes.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_u8 = cv2.dilate((mask.astype(np.uint8) * 255), kernel, iterations=1)
    if scope == "full":
        final_mask = ((mask_u8 > 0) & (~dark_text_core)) | interior_mask
    else:
        final_mask = (mask_u8 > 0) & (~dark_text_core)

    paper_mask = (~final_mask) & (c_max >= 170.0) & (sat <= 35)
    if int(paper_mask.sum()) >= 100:
        fill_bgr = np.median(bgr[paper_mask], axis=0).astype(np.uint8)
    else:
        fill_bgr = np.array([255, 255, 255], dtype=np.uint8)

    cleaned = bgr.copy()
    cleaned[final_mask] = fill_bgr
    return cleaned, {
        "stamp_removal_applied": True,
        "stamps_removed_pixels": int(final_mask.sum()),
        "stamp_scope": scope,
    }


def detect_degraded_archival_form(gray, contrast_stats=None):
    """Detect degraded lined/taped archival forms without affecting clean handwritten pages."""
    if gray is None or gray.ndim != 2 or min(gray.shape[:2]) < 120:
        return False, {"inner_v": [], "inner_h_count": 0, "tape_blobs": []}

    h, w = gray.shape
    stats = contrast_stats or analyze_page_contrast(gray)
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)

    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 18)))
    v_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_kernel)
    v_cols = np.where((v_lines > 0).sum(axis=0) > h * 0.30)[0]
    v_groups = []
    for x in v_cols:
        if not v_groups or x > v_groups[-1][-1] + max(8, w // 50):
            v_groups.append([int(x)])
        else:
            v_groups[-1].append(int(x))
    inner_v = [int(np.mean(g)) for g in v_groups if w * 0.04 < np.mean(g) < w * 0.96]

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 12), 1))
    h_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel)
    h_rows = np.where((h_lines > 0).sum(axis=1) > w * 0.35)[0]
    h_groups = []
    for y in h_rows:
        if not h_groups or y > h_groups[-1][-1] + max(4, h // 120):
            h_groups.append([int(y)])
        else:
            h_groups[-1].append(int(y))
    inner_h = [int(np.mean(g)) for g in h_groups if h * 0.03 < np.mean(g) < h * 0.97]

    # Large uniform mid-gray sticky-tape patches (exclude smooth lighting shadows & 1-margin notebooks).
    mid_gray = ((gray >= 110) & (gray <= 205)).astype(np.uint8) * 255
    mid_open = cv2.morphologyEx(mid_gray, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    num_labels, labels, comp_stats, _ = cv2.connectedComponentsWithStats(mid_open)
    tape_blobs = []
    ring_out_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    ring_in_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    edge_er_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edge_dl_k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    for idx in range(1, num_labels):
        area = int(comp_stats[idx, cv2.CC_STAT_AREA])
        if area < (w * h * 0.015) or area > (w * h * 0.25):
            continue
        blob_mask = labels == idx
        vals = gray[blob_mask]
        if not vals.size or float(np.std(vals)) > 32.0:
            continue
        # Real sticky tape has a crisp brightness step against surrounding paper; smooth
        # phone/scanner shadows transition gradually and must NEVER be wiped white as tape.
        # Ignore dark printed border lines (<100) right next to the tape edge when sampling paper.
        m_u8 = blob_mask.astype(np.uint8) * 255
        ring = (cv2.dilate(m_u8, ring_out_k) > 0) & (~(cv2.dilate(m_u8, ring_in_k) > 0))
        in_edge = gray[blob_mask & (~(cv2.erode(m_u8, edge_er_k) > 0))]
        out_edge = gray[(cv2.dilate(m_u8, edge_dl_k) > 0) & (~blob_mask) & (gray >= 100)]
        ring_vals = gray[ring & (gray >= 100)]
        if not (ring_vals.size and in_edge.size and out_edge.size):
            continue
        contrast_jump = float(np.median(ring_vals)) - float(np.median(vals))
        edge_step = float(np.median(out_edge)) - float(np.median(in_edge))
        if contrast_jump < 25.0 or edge_step < 8.0:
            continue
        tape_blobs.append({
            "bbox": (
                int(comp_stats[idx, cv2.CC_STAT_LEFT]),
                int(comp_stats[idx, cv2.CC_STAT_TOP]),
                int(comp_stats[idx, cv2.CC_STAT_WIDTH]),
                int(comp_stats[idx, cv2.CC_STAT_HEIGHT]),
            ),
            "area": area,
            "label_id": idx,
        })

    # Guard against double-enhancing an already flattened pure-white normalized output
    # (for example, re-uploading a preprocessed PNG after bicubic upscaling lifts ink_p02 slightly).
    already_normalized = bool(
        stats.get("is_clean")
        and stats.get("bg_p90", 0.0) >= 254.0
        and stats.get("bg_std", 99.0) <= 2.0
        and not tape_blobs
    )
    # Crisp uniform white-background tables/documents (no tape, no uneven shadows/bleed-through)
    # must NOT enter archival_form, because local Gaussian division + power(2.2) erodes thin
    # Devanagari matras and small printed text into speckled artifacts.
    uniform_white_bg = bool(
        stats.get("bg_p90", 0.0) >= 245.0
        and stats.get("bg_std", 99.0) <= 3.0
        and stats.get("bg_tile_range", 99.0) <= 10.0
        and not tape_blobs
    )
    # Require >= 2 inner column lines with crisp sticky tape, or >= 3 column lines for
    # non-taped faint archival forms, so ruled notebooks beside a dark spine stay in enhanced_gray.
    is_archival = (not already_normalized) and (not uniform_white_bg) and (
        (len(tape_blobs) >= 1 and len(inner_v) >= 2)
        or (len(inner_v) >= 3 and len(inner_h) >= 3 and stats.get("ink_p02", 0.0) >= 70.0)
    )
    return is_archival, {
        "inner_v": inner_v,
        "inner_h_count": len(inner_h),
        "tape_blobs": tape_blobs,
    }


def _enhance_degraded_archival_form(gray, form_info):
    """Flatten uniform tape/bleed-through via local background division and lift faint pencil notes.

    Never punches binary white rectangular cutouts (`tape_mask = fill_val`), because even sharp-edged
    shadows or mid-gray stains on ruled notebooks can overlap faint handwriting. Local Gaussian
    division turns uniform gray tape straight to white (~252-255) while preserving every stroke.
    """
    del form_info
    out_gray = gray.copy()
    _h, w = out_gray.shape[:2]

    # Local illumination flattening removes tape casts and back-side bleed-through while keeping ink & faint pencil.
    kernel = max(41, (w // 12) | 1)
    bg = cv2.GaussianBlur(out_gray, (kernel, kernel), 0)
    bg = np.maximum(bg, 1)
    norm = cv2.divide(out_gray, bg, scale=255).astype(np.float32)

    paper_clean = norm >= 246.0
    norm[paper_clean] = 255.0
    stroke_mask = ~paper_clean
    if np.any(stroke_mask):
        scaled = np.clip((norm[stroke_mask] - 10.0) / (246.0 - 10.0), 0.0, 1.0)
        norm[stroke_mask] = np.power(scaled, 2.2) * 255.0
    enhanced = np.clip(norm, 0, 255).astype(np.uint8)
    return enhanced, {"tape_removed_pixels": 0, "tape_flattened_non_destructive": True}


def _is_dark_background_document(gray):
    """Detect inverted/dark-mode document screenshots (bright text on a predominantly dark canvas)."""
    if gray is None or gray.ndim != 2 or gray.size == 0:
        return False
    p50, p99 = np.percentile(gray, (50.0, 99.0))
    dark_frac = float((gray <= 100).mean())
    return bool(p50 <= 90.0 and p99 >= 150.0 and dark_frac >= 0.65)


def preprocess_adaptive(img, max_skew=10.0, preserve_color=True, remove_stamps=False, stamp_scope="seals_only"):
    """Contrast-aware preprocessing suitable for clean, shadowed, faint, dark-mode, and archival images.

    - Handles 2D grayscale, 3-channel BGR, and 4-channel BGRA images cleanly.
    - Detects inverted/dark-mode screenshots (bright text on dark canvas) and flips them to
      dark-text-on-light-background before contrast analysis.
    - Optional `remove_stamps=True` (default ON across API/CLI) uses `stamp_scope="seals_only"`
      by default to strip dense circular/compact rubber seals while protecting blue-pen
      handwriting (e.g. ballpoint notes/tables) and neutral black text. `scope="full"` and
      `scope="all"` remain available programmatically for black-ink-only scans.
    - Clean, evenly lit pages keep original color/sharpness (deskew + white margin only),
      avoiding the thin-matra erosion caused by aggressive 92nd-percentile clipping.
    - Degraded multi-column/taped archival forms receive targeted crisp-edge tape suppression,
      bleed-through flattening, and faint-pencil enhancement without affecting normal English/
      Marathi pages or shadowed ruled notebooks.
    - Faint, low-contrast, or unevenly shadowed pages receive gentle illumination
      normalization, deskew, soft percentile stretch (1..97), and conditional mild CLAHE
      (only when post-stretch contrast is still low, avoiding paper-grain amplification).
    """
    if getattr(img, "ndim", 0) == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    inverted_dark_bg = _is_dark_background_document(to_gray(img))
    if inverted_dark_bg:
        img = cv2.bitwise_not(img)

    stamp_info = {"stamp_removal_applied": False, "stamps_removed_pixels": 0, "stamp_scope": stamp_scope}
    if remove_stamps:
        img, stamp_info = remove_colored_stamps(img, scope=stamp_scope)

    gray_full = to_gray(img)
    y0, y1, x0, x1 = _outer_edge_crop_bounds(gray_full)
    cropped_gray = gray_full[y0:y1, x0:x1]
    stats = analyze_page_contrast(cropped_gray)
    info = dict(stats)
    info.update(stamp_info)
    info["inverted_dark_background"] = inverted_dark_bg

    cropped_bgr = img[y0:y1, x0:x1] if (preserve_color and img.ndim == 3) else None
    bg_cast = _estimate_bg_color_cast(cropped_bgr, cropped_gray) if cropped_bgr is not None else 0.0
    info["bg_color_cast"] = round(bg_cast, 1)
    info["illumination_normalized"] = False

    is_archival, form_info = detect_degraded_archival_form(cropped_gray, contrast_stats=stats)
    if is_archival:
        info["strategy"] = "archival_form"
        info["form_vertical_lines"] = form_info["inner_v"]
        info["form_tape_blobs"] = len(form_info["tape_blobs"])
        norm, archival_info = _enhance_degraded_archival_form(cropped_gray, form_info)
        info.update(archival_info)
        angle = estimate_skew(norm, max_angle=max_skew)
        info["skew_deg"] = angle
        if abs(angle) >= 0.3:
            norm = rotate_keep_size(norm, angle)
        norm = cv2.copyMakeBorder(
            norm,
            OUTPUT_WHITE_MARGIN,
            OUTPUT_WHITE_MARGIN,
            OUTPUT_WHITE_MARGIN,
            OUTPUT_WHITE_MARGIN,
            cv2.BORDER_CONSTANT,
            value=255,
        )
        return norm, info

    # Consistent color-preserving path for both clean pages and well-inked shadowed photos:
    # avoids jarring color-vs-grayscale jumps across pages of the same document while flattening
    # uneven shadows and greenish/yellow camera casts without eroding thin Devanagari matras.
    well_inked_shadowed_color = bool(
        cropped_bgr is not None
        and stats["bg_p90"] >= 175.0
        and stats["ink_p02"] <= 95.0
        and stats["contrast_spread"] >= 100.0
    )
    # Sparse pure-white tables/pages can have ink_p02 above 95 simply because thin text strokes
    # cover < 2% of pixels. Preserve them untouched instead of running destructive division/CLAHE.
    uniform_white_bg_clean_text = bool(
        stats["bg_p90"] >= 245.0
        and stats["bg_std"] <= 3.0
        and stats["bg_tile_range"] <= 10.0
        and bg_cast <= 8.0
        and stats["ink_p02"] <= 160.0
        and stats["contrast_spread"] >= 85.0
    )
    if stats["is_clean"] or well_inked_shadowed_color or uniform_white_bg_clean_text:
        info["strategy"] = "clean_color" if (preserve_color and img.ndim == 3) else "clean_gray"
        out = cropped_bgr.copy() if (preserve_color and img.ndim == 3) else cropped_gray.copy()
        needs_norm = (
            (not uniform_white_bg_clean_text)
            and ((stats["bg_tile_range"] > 18.0) or (bg_cast > 8.0) or (not stats["is_clean"]))
        )
        if out.ndim == 3 and needs_norm:
            out = _normalize_color_illumination(out, remove_cast=(bg_cast > 8.0))
            info["illumination_normalized"] = True
            skew_src = to_gray(out)
        else:
            skew_src = cropped_gray
        angle = estimate_skew(skew_src, max_angle=max_skew)
        info["skew_deg"] = angle
        if abs(angle) >= 0.4:
            h, w = out.shape[:2]
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            border_val = (255, 255, 255) if out.ndim == 3 else 255
            out = cv2.warpAffine(
                out, m, (w, h), flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT, borderValue=border_val,
            )
        border_val = (255, 255, 255) if out.ndim == 3 else 255
        out = cv2.copyMakeBorder(
            out,
            OUTPUT_WHITE_MARGIN,
            OUTPUT_WHITE_MARGIN,
            OUTPUT_WHITE_MARGIN,
            OUTPUT_WHITE_MARGIN,
            cv2.BORDER_CONSTANT,
            value=border_val,
        )
        return out, info

    info["strategy"] = "enhanced_gray"
    h, w = cropped_gray.shape
    kernel = max(51, (w // 20) | 1)
    background = cv2.GaussianBlur(cropped_gray, (kernel, kernel), 0)
    background = np.maximum(background, 1)
    norm = cv2.divide(cropped_gray, background, scale=255)

    angle = estimate_skew(norm, max_angle=max_skew)
    info["skew_deg"] = angle
    if abs(angle) >= 0.3:
        norm = rotate_keep_size(norm, angle)

    low, high = np.percentile(norm, (1.0, 97.0))
    if high <= low:
        # Sparse faint pencil/notes can cover < 1% of the page; fall back to min..p97
        # when real ink contrast exists (>= 12 gray levels) while keeping blank pages clean.
        cand_low = float(norm.min())
        if (high - cand_low) >= 12.0:
            low = cand_low
    if high > low:
        norm = np.clip((norm.astype(np.float32) - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    post_p02, post_p90 = np.percentile(norm, (2.0, 90.0))
    apply_clahe = float(post_p90 - post_p02) < 150.0
    info["clahe_applied"] = apply_clahe
    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        norm = clahe.apply(norm)
    norm = cv2.copyMakeBorder(
        norm,
        OUTPUT_WHITE_MARGIN,
        OUTPUT_WHITE_MARGIN,
        OUTPUT_WHITE_MARGIN,
        OUTPUT_WHITE_MARGIN,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    return norm, info


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------
def pdf_to_images(pdf_path, out_dir=DEFAULT_OUT, dpi=DEFAULT_DPI, binarize=False, max_skew=10.0):
    """
    Convert every page of `pdf_path` to before/after PNGs in `out_dir`.
    Returns a list of dicts: {"page", "before", "after", "skew_deg", "seconds"}.
    """
    try:
         import pymupdf as fitz # PyMuPDF
    except ImportError:
        sys.exit("PyMuPDF is not installed in this environment.  Run:  pip install pymupdf")

    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    if doc.needs_pass:
        raise RuntimeError(f"{pdf_path.name} is password protected.")
    n_pages = len(doc)
    if n_pages == 0:
        raise RuntimeError(f"{pdf_path.name} has no pages.")

    results = []
    width = max(2, len(str(n_pages)))  # p01, p02, ... or p001 for 100+ pages
    for i in range(n_pages):
        t0 = time.time()
        page_no = i + 1
        raw = render_page(doc[i], dpi)
        after, info = preprocess(raw, binarize=binarize, max_skew=max_skew)

        before_path = out_dir / f"{pdf_path.stem}_p{page_no:0{width}d}_before.png"
        after_path = out_dir / f"{pdf_path.stem}_p{page_no:0{width}d}_after.png"
        save_png(before_path, raw)
        save_png(after_path, after)

        secs = time.time() - t0
        print(
            f"  page {page_no}/{n_pages}: {raw.shape[1]}x{raw.shape[0]} px, "
            f"skew {info['skew_deg']:+.2f} deg, {secs:.1f}s -> {before_path.name}, {after_path.name}"
        )
        results.append(
            {
                "page": page_no,
                "before": str(before_path),
                "after": str(after_path),
                "skew_deg": info["skew_deg"],
                "seconds": round(secs, 2),
            }
        )
    doc.close()
    return results


def main():
    ap = argparse.ArgumentParser(description="Convert PDF pages to before/after images (200 DPI).")
    ap.add_argument("pdfs", nargs="+", help="one or more PDF files")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"output folder (default: {DEFAULT_OUT})")
    ap.add_argument("--dpi", type=int, default=DEFAULT_DPI, help=f"render resolution (default: {DEFAULT_DPI})")
    ap.add_argument("--binarize", action="store_true", help="deprecated; retained for compatibility (output stays grayscale)")
    ap.add_argument("--max-skew", type=float, default=10.0, help="largest tilt to correct, clamped to 10 degrees")
    args = ap.parse_args()

    total_pages = 0
    for pdf in args.pdfs:
        print(f"\n{pdf}")
        res = pdf_to_images(pdf, args.out, args.dpi, args.binarize, args.max_skew)
        total_pages += len(res)

    print(f"\nDone. {total_pages} page(s) from {len(args.pdfs)} PDF(s) saved in {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()