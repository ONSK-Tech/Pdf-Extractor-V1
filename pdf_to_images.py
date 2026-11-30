"""
pdf_to_images.py  --  Step 1 of the preprocessing stage

Converts every page of one or more PDFs into images at 200 DPI and saves, for each page:
    <name>_p01_before.png   the raw page, exactly as rendered
    <name>_p01_after.png    the preprocessed page (grayscale, denoised, contrast-boosted, deskewed)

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


def estimate_skew(gray, max_angle=5.0, step=0.25):
    """
    Estimate how many degrees the page must be rotated to make text lines horizontal.
    Method: on a small copy, try many small rotations and keep the one where the rows of
    ink are most sharply separated (text lines line up -> large variance of row sums).
    """
    h, w = gray.shape
    scale = 700.0 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    # ink = white pixels on black background
    _, ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    if cv2.countNonZero(ink) < 50:  # blank page
        return 0.0

    sh, sw = ink.shape
    center = (sw / 2, sh / 2)
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + step / 2, step):
        m = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(ink, m, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        profile = rotated.sum(axis=1).astype(np.float64)
        score = np.sum(np.diff(profile) ** 2)
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def rotate_keep_size(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = 255 if img.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def preprocess(img, binarize=False, max_skew=5.0):
    """
    Preprocess one page. Returns (processed_image, info_dict).
    Steps: grayscale -> denoise -> contrast (CLAHE) -> deskew -> (optional) binarize.
    """
    info = {}
    gray = to_gray(img)

    # 1) light denoising that keeps thin strokes
    gray = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)

    # 2) local contrast boost
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # 3) straighten a slightly tilted page (ignore tiny angles, they only blur the image)
    angle = estimate_skew(gray, max_angle=max_skew)
    info["skew_deg"] = angle
    if abs(angle) >= 0.25:
        gray = rotate_keep_size(gray, angle)

    # 4) optional black-and-white; off by default because it can erase faint or thin handwriting
    if binarize:
        gray = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize=31, C=15
        )
    return gray, info


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------
def pdf_to_images(pdf_path, out_dir=DEFAULT_OUT, dpi=DEFAULT_DPI, binarize=False, max_skew=5.0):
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
    ap.add_argument("--binarize", action="store_true", help="also convert 'after' images to pure black and white")
    ap.add_argument("--max-skew", type=float, default=5.0, help="largest tilt to correct, in degrees (default: 5)")
    args = ap.parse_args()

    total_pages = 0
    for pdf in args.pdfs:
        print(f"\n{pdf}")
        res = pdf_to_images(pdf, args.out, args.dpi, args.binarize, args.max_skew)
        total_pages += len(res)

    print(f"\nDone. {total_pages} page(s) from {len(args.pdfs)} PDF(s) saved in {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()