from pathlib import Path
from datetime import datetime
from html.parser import HTMLParser
import time
import warnings

from paddleocr import PaddleOCRVL
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

warnings.filterwarnings("ignore")

# ======================= SETTINGS =======================
TARGET_FILE = "sample5.pdf"          # Input PDF, PNG, or JPG
OUTPUT_DIR = Path("./output_results")
MERGE_ACROSS_PAGES = True            # Join sentences split across pages
SAVE_DEBUG_FILES = False             # Save raw JSON/Markdown files per page
# ========================================================

# Check if target input exists
if not Path(TARGET_FILE).exists():
    available_pdfs = [p.name for p in Path(".").glob("*.pdf")]
    raise FileNotFoundError(
        f"Input file '{TARGET_FILE}' not found! Available PDFs: {available_pdfs}"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Use a unique filename each run so you do not open an older document.
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
FINAL_PATH = OUTPUT_DIR / f"Final_Document_{stamp}.docx"


# ---------------- Helpers ----------------
class TableParser(HTMLParser):
    """Parse an HTML <table> string into rows of cell text."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self._row = []
        self._cell = []
        self._in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._in_cell = True
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self._row.append("".join(self._cell).strip())
            self._in_cell = False
        elif tag == "tr":
            self.rows.append(self._row)

    def handle_data(self, data):
        if self._in_cell:
            self._cell.append(data)


def get_blocks(result):
    """Return a list of (label, text) pairs for one page result."""
    blocks = []

    # Path 1: JSON result
    try:
        data = result.json
        data = data.get("res", data)
        for block in data.get("parsing_res_list", []):
            blocks.append((
                block.get("block_label", ""),
                block.get("block_content", "")
            ))
    except Exception as error:
        print(f"  (JSON path failed: {error})")

    # Path 2: block objects
    if not blocks:
        try:
            for block in result["parsing_res_list"]:
                label = (
                    getattr(block, "label", None)
                    or getattr(block, "block_label", "")
                )
                content = (
                    getattr(block, "content", None)
                    or getattr(block, "block_content", "")
                )
                blocks.append((label, content))
        except Exception as error:
            print(f"  (object path failed: {error})")

    # Path 3: Markdown fallback
    if not blocks:
        try:
            markdown = result.markdown.get("markdown_texts", "")
            for line in markdown.split("\n"):
                if line.strip():
                    blocks.append(("text", line.strip()))
            if blocks:
                print("  (using Markdown fallback)")
        except Exception as error:
            print(f"  (Markdown fallback failed: {error})")

    # Clean up and drop empty blocks
    cleaned = []
    for label, content in blocks:
        content = str(content or "").strip()
        if content:
            cleaned.append((str(label or "").lower(), content))

    return cleaned


def ends_sentence(text):
    return text.rstrip().endswith(
        (".", "!", "?", ":", ";", '"', "”", ")", "।")
    )


def add_table(doc, html):
    parser = TableParser()
    parser.feed(html)
    rows = [row for row in parser.rows if row]

    if not rows:
        doc.add_paragraph(html)
        return

    column_count = max(len(row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=column_count)
    table.style = "Table Grid"

    for row_index, row in enumerate(rows):
        for column_index, cell_text in enumerate(row):
            table.cell(row_index, column_index).text = cell_text


def add_text_paragraph(doc, text):
    paragraph = doc.add_paragraph(text)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return paragraph


# ---------------- Run OCR ----------------
print("Initializing PaddleOCR-VL-1.5 pipeline...")
initialization_start = time.perf_counter()
pipeline = PaddleOCRVL(pipeline_version="v1.5")
initialization_seconds = time.perf_counter() - initialization_start
print(f"Model initialization: {initialization_seconds:.1f} seconds")

print(f"Running inference on: {TARGET_FILE}")
ocr_start = time.perf_counter()
output = list(pipeline.predict(TARGET_FILE))
ocr_seconds = time.perf_counter() - ocr_start
print(f"OCR processing: {ocr_seconds:.1f} seconds")
print(f"Pipeline returned {len(output)} page(s).")


# ---------------- Collect blocks from all pages ----------------
all_blocks = []  # (label, text, page_index)

for page_index, result in enumerate(output):
    print(f"Reading page {page_index + 1}...")
    blocks = get_blocks(result)
    print(f"  found {len(blocks)} blocks")

    for label, content in blocks:
        all_blocks.append((label, content, page_index))

    if SAVE_DEBUG_FILES:
        try:
            result.save_to_json(save_path=str(OUTPUT_DIR))
            result.save_to_markdown(save_path=str(OUTPUT_DIR))
        except Exception as error:
            print(f"  (could not save debug files: {error})")


# ---------------- Merge sentences split across pages ----------------
if MERGE_ACROSS_PAGES:
    merged = []

    for label, content, page_index in all_blocks:
        is_plain = "table" not in label and "title" not in label

        if (
            merged
            and is_plain
            and page_index != merged[-1][2]  # Block is on a new page
            and merged[-1][3]                # Previous block is plain text
            and not ends_sentence(merged[-1][1])
        ):
            previous_label, previous_text, _, _ = merged[-1]
            merged[-1] = (
                previous_label,
                previous_text + " " + content,
                page_index,
                True
            )
        else:
            merged.append((label, content, page_index, is_plain))

    all_blocks = [
        (label, content, page_index)
        for label, content, page_index, _ in merged
    ]


# ---------------- Build one continuous Word document ----------------
doc = Document()
total_blocks = 0

for label, content, _ in all_blocks:
    if "table" in label and "<table" in content.lower():
        add_table(doc, content)
    elif "title" in label and "doc" in label:
        doc.add_heading(content, level=1)
    elif "title" in label:
        doc.add_heading(content, level=2)
    else:
        add_text_paragraph(doc, content)

    total_blocks += 1


# ---------------- Save Word document ----------------
save_start = time.perf_counter()

try:
    doc.save(FINAL_PATH)
except PermissionError:
    FINAL_PATH = OUTPUT_DIR / f"Output_File_{stamp}_new.docx"
    doc.save(FINAL_PATH)

save_seconds = time.perf_counter() - save_start

print(f"\nDone. {total_blocks} blocks written.")
print(f"Word saving: {save_seconds:.1f} seconds")
print(f"Word file: {FINAL_PATH.resolve()}")

if total_blocks == 0:
    print("WARNING: nothing extracted. Check the PDF and OCR result.")