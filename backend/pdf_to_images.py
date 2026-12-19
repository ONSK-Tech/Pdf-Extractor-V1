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


def _trim_outer_edges(gray):
    """Remove thick dark scanner frames, then excess white margin without clipping content."""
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
    gray = gray[top:h - bottom if bottom else h, left:w - right if right else w]
    h, w = gray.shape

    # Keep a small buffer around the first non-white pixel, including edge punctuation.
    content_y, content_x = np.where(gray < OUTER_CROP_THRESHOLD)
    if content_x.size:
        x0 = max(0, int(content_x.min()) - CONTENT_SAFETY_MARGIN)
        x1 = min(w, int(content_x.max()) + 1 + CONTENT_SAFETY_MARGIN)
        y0 = max(0, int(content_y.min()) - CONTENT_SAFETY_MARGIN)
        y1 = min(h, int(content_y.max()) + 1 + CONTENT_SAFETY_MARGIN)
        gray = gray[y0:y1, x0:x1]
    return gray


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