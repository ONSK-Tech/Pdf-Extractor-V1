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

DEFAULT_DPI = 200
DEFAULT_OUT = Path("outputs") / "preprocess"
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
    is_clean = bool(bg_p90 >= 195.0 and ink_p02 <= 95.0 and spread >= 120.0 and bg_std <= 18.0)
    return {
        "ink_p02": round(float(ink_p02), 1),
        "bg_p90": round(float(bg_p90), 1),
        "contrast_spread": round(spread, 1),
        "bg_std": round(bg_std, 1),
        "is_clean": is_clean,
    }


def remove_colored_stamps(img):
    """Remove saturated colored stamps/seals/ink signatures while preserving black/gray text.

    Works best on red, blue, green, purple, and orange ink stamps over black printed text.
    Grayscale inputs are returned unchanged. Pixels blended very dark by overlapping black
    ink remain protected so underlying characters stay readable.
    """
    if img is None or getattr(img, "ndim", 0) != 3 or img.shape[2] < 3:
        return img, {"stamp_removal_applied": False, "stamps_removed_pixels": 0}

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

    # Strong colored ink (red/blue/green/purple/orange) plus lighter anti-aliased stamp halos.
    strong_color = (sat >= 52) & (c_diff >= 30.0) & (val >= 60)
    subtle_tint = (chroma >= 14.0) & (c_diff >= 22.0) & (val >= 140)
    color_mask = strong_color | subtle_tint

    # Protect dark neutral or slightly ink-tinted printed black/gray text overlapping a stamp.
    dark_text_core = (c_max <= 95.0) & (c_diff <= 65.0)
    mask = color_mask & (~dark_text_core)
    raw_hits = int(mask.sum())
    if raw_hits < 40:
        return bgr, {"stamp_removal_applied": True, "stamps_removed_pixels": 0}

    # Dilate 1px to remove thin colored fringes around stamps without clipping black strokes.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_u8 = cv2.dilate((mask.astype(np.uint8) * 255), kernel, iterations=1)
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
    }


def preprocess_adaptive(img, max_skew=10.0, preserve_color=True, remove_stamps=False):
    """Contrast-aware preprocessing that protects crisp Devanagari/English strokes.

    - Optional `remove_stamps=True` strips colored ink stamps/seals/signatures before
      crop and contrast analysis so stamps do not darken into gray OCR noise.
    - Clean, evenly lit pages keep original color/sharpness (deskew + white margin only),
      avoiding the thin-matra erosion caused by aggressive 92nd-percentile clipping.
    - Faint, low-contrast, or unevenly shadowed pages receive gentle illumination
      normalization, deskew, soft percentile stretch (1..97), and mild CLAHE.
    """
    stamp_info = {"stamp_removal_applied": False, "stamps_removed_pixels": 0}
    if remove_stamps:
        img, stamp_info = remove_colored_stamps(img)

    gray_full = to_gray(img)
    y0, y1, x0, x1 = _outer_edge_crop_bounds(gray_full)
    cropped_gray = gray_full[y0:y1, x0:x1]
    stats = analyze_page_contrast(cropped_gray)
    info = dict(stats)
    info.update(stamp_info)

    if stats["is_clean"]:
        info["strategy"] = "clean_color" if (preserve_color and img.ndim == 3) else "clean_gray"
        out = img[y0:y1, x0:x1].copy() if (preserve_color and img.ndim == 3) else cropped_gray.copy()
        angle = estimate_skew(cropped_gray, max_angle=max_skew)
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
    if high > low:
        norm = np.clip((norm.astype(np.float32) - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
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