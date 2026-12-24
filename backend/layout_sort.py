"""Region normalization, table parsing, text-box grouping, and column-aware reading-order sorting."""
from __future__ import annotations

import html
import math
import re
import unicodedata
from html.parser import HTMLParser
from importlib.metadata import PackageNotFoundError, version

try:
    from table_export import parse_html_tables
    _TABLE_EXPORT_AVAILABLE = True
except ImportError:
    _TABLE_EXPORT_AVAILABLE = False


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def plain_text(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(plain_text(x) for x in value)
    return str(value).strip()


def to_builtin(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return to_builtin(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return to_builtin(value.item())
        except Exception:
            pass
    return str(value)


class TableHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None
        self.in_cell = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
            self.in_cell = True

    def handle_data(self, data):
        if self.in_cell and self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("td", "th") and self.in_cell:
            self.row.append("".join(self.cell).strip())
            self.cell = None
            self.in_cell = False
        elif tag == "tr" and self.row is not None:
            if self.row:
                self.rows.append(self.row)
            self.row = None


def markdown_table_to_rows(content):
    rows = []
    for line in content.splitlines():
        line = line.strip()
        if not line.startswith("|") or "|" not in line[1:]:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in cells):
            continue
        rows.append(cells)
    return rows


def rows_to_html(rows):
    if not rows:
        return ""
    out = ['<table class="ocr-table"><tbody>']
    for ridx, row in enumerate(rows):
        out.append("<tr>")
        for cell in row:
            tag = "th" if ridx == 0 else "td"
            out.append(f"<{tag}>{html.escape(str(cell))}</{tag}>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


_DOT_OR_EMPTY_CELL_RE = re.compile(r"^[\s._\-…]*$")


def collapse_runaway_table_rows(rows: list, *, min_run: int = 3) -> list:
    """Collapse runaway consecutive blank or dot-only OCR loop rows while preserving real rows.

    Only collapses runs of >= `min_run` consecutive rows where EVERY cell is empty or pure
    dots/dashes/underscores (e.g. 123x dotted lines or 163x blank rows from VLM loops).
    Real data rows and short 1-2 blank row gaps stay untouched.
    """
    if not isinstance(rows, list) or len(rows) < min_run:
        return rows

    def _is_empty_or_dots(row) -> bool:
        if not isinstance(row, (list, tuple)):
            return False
        return all(_DOT_OR_EMPTY_CELL_RE.match(str(c or "")) for c in row)

    out: list = []
    idx = 0
    n = len(rows)
    while idx < n:
        if not _is_empty_or_dots(rows[idx]):
            out.append(rows[idx])
            idx += 1
            continue
        end = idx
        while end < n and _is_empty_or_dots(rows[end]):
            end += 1
        if (end - idx) >= min_run:
            out.append(rows[idx])
        else:
            out.extend(rows[idx:end])
        idx = end
    return out


def table_representation(content):
    content = plain_text(content)
    if not content:
        return "", []

    if re.search(r"<table\b", content, flags=re.I):
        if _TABLE_EXPORT_AVAILABLE:
            try:
                extracted = parse_html_tables(content)
                if extracted and extracted[0].grid:
                    grid = extracted[0].grid
                    collapsed = collapse_runaway_table_rows(grid)
                    if len(collapsed) < len(grid) and not _HTML_SPAN_ATTR_RE.search(content):
                        return rows_to_html(collapsed), collapsed
                    return content, grid
            except Exception:
                pass
        parser = TableHTMLParser()
        try:
            parser.feed(content)
        except Exception:
            pass
        rows = parser.rows
        if rows:
            collapsed = collapse_runaway_table_rows(rows)
            if len(collapsed) < len(rows) and not _HTML_SPAN_ATTR_RE.search(content):
                return rows_to_html(collapsed), collapsed
            return content, rows

    rows = markdown_table_to_rows(content)
    if rows:
        rows = collapse_runaway_table_rows(rows)
        return rows_to_html(rows), rows

    rows = [[content]]
    return rows_to_html(rows), rows


_HTML_WRAPPER_TAG_RE = re.compile(r"</?(?:div|p|center|span)\b[^>]*>", re.IGNORECASE)
_HTML_BR_TAG_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_PROTECTED_HTML_BLOCK_RE = re.compile(r"<(?:table|img)\b", re.IGNORECASE)


def _strip_html_wrapper_tags(text: str) -> str:
    """Remove PaddleOCR-VL HTML layout wrappers (e.g. <div style='text-align: center;'>) from prose/titles."""
    if not text or "<" not in text or _PROTECTED_HTML_BLOCK_RE.search(text):
        return text
    if not _HTML_WRAPPER_TAG_RE.search(text) and not _HTML_BR_TAG_RE.search(text):
        return text
    cleaned = _HTML_BR_TAG_RE.sub("\n", text)
    cleaned = _HTML_WRAPPER_TAG_RE.sub("", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = "\n".join(line.strip() for line in cleaned.splitlines())
    return cleaned.strip()


def normalize_label(label):
    raw = str(label or "text").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in {"doc_title", "title", "paragraph_title", "section_title", "heading", "figure_title", "table_title"}:
        return "title"
    if raw in {"table", "table_body", "table_caption"}:
        return "table"
    if raw in {"image", "figure", "chart", "illustration", "graph"}:
        return "figure"
    if raw in {"header", "page_header", "running_header"}:
        return "header"
    if raw in {"footer", "page_footer", "running_footer", "vision_footnote"}:
        return "footer"
    if raw in {"text", "paragraph", "list", "list_item", "caption", "footnote"}:
        return "text"
    return raw or "text"


def get_result_payload(result):
    data = None
    try:
        data = result.json
        if callable(data):
            data = data()
    except Exception:
        pass
    if not isinstance(data, dict):
        try:
            data = dict(result)
        except Exception:
            data = {}
    if isinstance(data, dict) and isinstance(data.get("res"), dict):
        data = data["res"]
    return data if isinstance(data, dict) else {}


_LIST_MARKER_CELL_RE = re.compile(
    r"^(?:[•·▪◦●►\-*]|[①-⑳]|\([0-9a-zA-Z\u0966-\u096F]{1,3}\)|[0-9a-zA-Z\u0966-\u096F]{1,3}[.)])$"
)
_NUMERIC_LIKE_CELL_RE = re.compile(r"^[\s$€£₹¥+\-.,:/%\d]+$")
_HTML_SPAN_ATTR_RE = re.compile(r"\b(?:colspan|rowspan)\s*=", re.IGNORECASE)
_HTML_THEAD_RE = re.compile(r"<thead\b", re.IGNORECASE)
_HTML_FIRST_ROW_TH_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_HTML_TH_CELL_RE = re.compile(r"<th\b[^>]*>(.*?)</th>", re.IGNORECASE | re.DOTALL)


def _has_explicit_table_header(table_html: str) -> bool:
    if not table_html:
        return False
    if _HTML_THEAD_RE.search(table_html):
        return True
    first_tr = _HTML_FIRST_ROW_TH_RE.search(table_html)
    if not first_tr:
        return False
    th_cells = [
        re.sub(r"<[^>]+>", "", raw).strip()
        for raw in _HTML_TH_CELL_RE.findall(first_tr.group(1))
    ]
    return sum(1 for cell in th_cells if cell) >= 2


def table_to_list_text(table_html: str, table_data, has_physical_grid: bool = False) -> str | None:
    """Convert ruled-paper/list misclassifications back into plain bulleted/numbered text.

    Only demotes tables when `has_physical_grid` is False, there are no merged cells
    (`colspan`/`rowspan`), no explicit `<thead>`/`<th>` multi-column header, and the
    extracted grid is clearly either:
    - A 2-column marker + prose list (col 0 has only markers like `(1)`, `1.`, `•`, `①`), or
    - A 1-column stack of >= 3 non-numeric text lines.
    """
    if has_physical_grid:
        return None
    if not isinstance(table_data, (list, tuple)) or not table_data:
        return None
    html_str = str(table_html or "")
    if _HTML_SPAN_ATTR_RE.search(html_str) or _has_explicit_table_header(html_str):
        return None

    non_empty_rows = []
    max_used_col = -1
    for row in table_data:
        if not isinstance(row, (list, tuple)):
            continue
        cleaned_row = [str(cell or "").strip() for cell in row]
        row_used = [idx for idx, cell in enumerate(cleaned_row) if cell]
        if not row_used:
            continue
        non_empty_rows.append(cleaned_row)
        if row_used[-1] > max_used_col:
            max_used_col = row_used[-1]

    if len(non_empty_rows) < 2 or max_used_col < 0:
        return None

    num_cols = max_used_col + 1
    if num_cols > 2:
        return None

    norm_rows = [
        row[:num_cols] + [""] * max(0, num_cols - len(row))
        for row in non_empty_rows
    ]

    if num_cols == 1:
        cells = [r[0] for r in norm_rows if r[0]]
        if len(cells) < 3:
            return None
        numeric_count = sum(1 for c in cells if _NUMERIC_LIKE_CELL_RE.match(c))
        if (numeric_count / len(cells)) >= 0.50:
            return None
        lines: list[str] = []
        for idx, cell in enumerate(cells):
            if idx > 0 and not _LIST_MARKER_CELL_RE.match(cell.split()[0]):
                lines.append("")
            lines.append(cell)
        return "\n".join(lines).strip()

    # num_cols == 2: ruled-notebook marker + prose list (`["(1)", "Google Gemini API..."]`)
    col0_nonempty = [r[0] for r in norm_rows if r[0]]
    col1_nonempty = [r[1] for r in norm_rows if r[1]]
    if len(col0_nonempty) < 2 or len(col1_nonempty) < 2:
        return None
    if not all(_LIST_MARKER_CELL_RE.match(c) for c in col0_nonempty):
        return None
    # Keep real numeric/currency 2-column tables untouched.
    numeric_col1 = sum(1 for c in col1_nonempty if _NUMERIC_LIKE_CELL_RE.match(c))
    if (numeric_col1 / len(col1_nonempty)) >= 0.50:
        return None
    if max(len(c) for c in col1_nonempty) < 8:
        return None

    # Require most marker rows to actually carry item text on the same row.
    paired_markers = sum(1 for c0, c1 in norm_rows if c0 and c1)
    if paired_markers < max(2, len(col0_nonempty) - 1):
        return None

    out_lines: list[str] = []
    prev_had_marker = False
    for c0, c1 in norm_rows:
        if c0 and c1:
            out_lines.append(f"{c0} {c1}")
            prev_had_marker = True
        else:
            solo = c0 or c1
            # Put a blank line before an un-numbered section label (e.g. `(free)`) after list items
            # so paragraph reflow keeps it separate from the previous bullet.
            if out_lines and not c0 and prev_had_marker:
                out_lines.append("")
            out_lines.append(solo)
            prev_had_marker = bool(c0)
    return "\n".join(out_lines).strip()


_SEAL_LIKE_LABELS = frozenset({"seal", "stamp", "signature"})


def build_regions(payload, exclude_seal_regions: bool = False):
    regions = []
    parsing = payload.get("parsing_res_list") or []
    for idx, block in enumerate(parsing):
        if not isinstance(block, dict):
            continue
        raw_label = str(block.get("block_label") or block.get("label") or "").strip().lower().replace("-", "_").replace(" ", "_")
        label = normalize_label(raw_label)
        if exclude_seal_regions and (raw_label in _SEAL_LIKE_LABELS or label in _SEAL_LIKE_LABELS):
            continue
        content = plain_text(block.get("block_content") or block.get("content"))
        if label != "table":
            content = _strip_html_wrapper_tags(content)
        bbox = to_builtin(block.get("block_bbox") or block.get("bbox"))
        region = {
            "region_id": block.get("block_id", idx),
            "order": block.get("block_order", idx),
            "type": label,
            "bbox": bbox,
            "content": content,
        }
        if label == "table":
            has_physical_grid = bool(block.get("has_physical_grid"))
            if has_physical_grid:
                region["has_physical_grid"] = True
            table_html, table_data = table_representation(content)
            list_text = table_to_list_text(
                table_html,
                table_data,
                has_physical_grid=has_physical_grid,
            )
            if list_text:
                region["type"] = "text"
                region["content"] = list_text
            else:
                region["table_html"] = table_html
                region["table_data"] = table_data
        regions.append(region)

    if not regions:
        layout = payload.get("layout_det_res") or {}
        boxes = layout.get("boxes") or []
        for idx, box in enumerate(boxes):
            if not isinstance(box, dict):
                continue
            raw_box_label = str(box.get("label") or "").strip().lower().replace("-", "_").replace(" ", "_")
            box_label = normalize_label(raw_box_label)
            if exclude_seal_regions and (raw_box_label in _SEAL_LIKE_LABELS or box_label in _SEAL_LIKE_LABELS):
                continue
            regions.append({
                "region_id": idx,
                "order": idx,
                "type": box_label,
                "bbox": to_builtin(box.get("coordinate") or box.get("bbox")),
                "content": "",
            })
    return regions


def bbox_to_xyxy(bbox):
    """Convert common PaddleOCR bbox formats into (x1, y1, x2, y2)."""
    if isinstance(bbox, dict):
        key_sets = (
            ("x1", "y1", "x2", "y2"),
            ("left", "top", "right", "bottom"),
        )
        for keys in key_sets:
            if all(k in bbox for k in keys):
                try:
                    values = tuple(float(bbox[k]) for k in keys)
                    return values if values[2] >= values[0] and values[3] >= values[1] else None
                except (TypeError, ValueError):
                    return None
        bbox = bbox.get("coordinate") or bbox.get("bbox")

    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None
    try:
        values = [float(v) for v in bbox[:4]]
    except (TypeError, ValueError):
        return None

    x1, y1, x2, y2 = values
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def detect_columns(regions, page_width, page_height=None):
    """Infer 1-3 text columns from region bounding-box x-centres."""
    if not page_width or page_width <= 0:
        return {"column_count": 1, "column_centers": [], "column_boundaries": []}

    candidates = []
    widths = []
    excluded_types = {"figure", "table", "header", "footer"}
    for region in regions:
        box = bbox_to_xyxy(region.get("bbox"))
        if not box:
            continue
        x1, y1, x2, y2 = box
        width = x2 - x1
        if region.get("type") in excluded_types:
            continue
        if width >= page_width * 0.90:
            continue
        candidates.append((x1 + x2) / 2.0)
        widths.append(width)

    if len(candidates) < 2:
        return {"column_count": 1, "column_centers": candidates, "column_boundaries": []}

    sorted_centers = sorted(candidates)
    median_width = sorted(widths)[len(widths) // 2]
    gap_threshold = max(page_width * 0.085, median_width * 0.38)

    clusters = [[sorted_centers[0]]]
    for center in sorted_centers[1:]:
        if center - clusters[-1][-1] > gap_threshold:
            clusters.append([center])
        else:
            clusters[-1].append(center)

    while len(clusters) > 3:
        gaps = [clusters[i + 1][0] - clusters[i][-1] for i in range(len(clusters) - 1)]
        merge_at = min(range(len(gaps)), key=gaps.__getitem__)
        clusters[merge_at].extend(clusters.pop(merge_at + 1))

    if len(clusters) < 2:
        return {"column_count": 1, "column_centers": [sum(sorted_centers) / len(sorted_centers)], "column_boundaries": []}

    centers = [sum(group) / len(group) for group in clusters]
    boundaries = [(centers[i] + centers[i + 1]) / 2.0 for i in range(len(centers) - 1)]
    return {
        "column_count": len(centers),
        "column_centers": centers,
        "column_boundaries": boundaries,
    }


def assign_columns(regions, page_width, layout):
    """Add a 1-based column to each region; column 0 means full-width/spanning."""
    centers = layout.get("column_centers") or []
    column_count = layout.get("column_count", 1)

    for region in regions:
        box = bbox_to_xyxy(region.get("bbox"))
        region["column"] = 1
        region["_bbox_xyxy"] = box
        if not box:
            continue

        x1, y1, x2, y2 = box
        width = x2 - x1
        is_spanning = width >= page_width * 0.90 if page_width else False

        if centers and column_count > 1 and not is_spanning:
            crossed = sum(1 for boundary in layout.get("column_boundaries", []) if x1 < boundary < x2)
            if crossed:
                is_spanning = True

        if is_spanning:
            region["column"] = 0
        elif centers:
            x_center = (x1 + x2) / 2.0
            nearest = min(range(len(centers)), key=lambda i: abs(x_center - centers[i]))
            region["column"] = nearest + 1
        else:
            region["column"] = 1

    return regions


def sort_reading_order(regions, page_width, page_height=None):
    """Sort regions column-wise, while keeping spanning blocks as section anchors."""
    layout = detect_columns(regions, page_width, page_height)
    assign_columns(regions, page_width, layout)

    anchors = []
    for index, region in enumerate(regions):
        box = region.get("_bbox_xyxy")
        if region.get("column") == 0 and box:
            anchors.append((box[1], box[3], index, box[0]))
    anchors.sort(key=lambda item: (item[0], item[1], item[3], item[2]))

    def sort_key(item):
        region, original_index = item
        box = region.get("_bbox_xyxy")
        if box:
            x1, y1, x2, y2 = box
        else:
            x1 = y1 = x2 = y2 = 0.0

        if region.get("column") == 0 and box:
            anchor_position = next(
                (i for i, anchor in enumerate(anchors) if anchor[2] == original_index),
                len(anchors),
            )
            return (anchor_position, 1, x1, y1, original_index)

        # Keep non-spanning blocks that sit vertically inside a spanning anchor's row band
        # ordered left-to-right alongside that anchor instead of jumping ahead/behind due
        # to small Y jitter or tall multi-line cells.
        if box and anchors:
            block_h = max(1.0, y2 - y1)
            best_anchor = None
            best_overlap = 0.0
            for pos, (anchor_y, anchor_bottom, _idx, _ax1) in enumerate(anchors):
                overlap = min(y2, anchor_bottom) - max(y1, anchor_y)
                if overlap >= 0.5 * block_h and overlap > best_overlap:
                    best_overlap = overlap
                    best_anchor = pos
            if best_anchor is not None:
                return (best_anchor, 1, x1, y1, original_index)

        section = sum(1 for anchor_y, _anchor_bottom, _idx, _ax1 in anchors if anchor_y < y1)
        column = int(region.get("column", 1) or 1)
        if layout["column_count"] <= 1:
            return (section, 0, 1, y1, x1, original_index)
        return (section, 0, column, y1, x1, original_index)

    indexed = list(enumerate(regions))
    indexed.sort(key=lambda pair: sort_key((pair[1], pair[0])))
    ordered = [region for _index, region in indexed]

    for index, region in enumerate(ordered, start=1):
        region["reading_order"] = index
        region.pop("_bbox_xyxy", None)

    layout.pop("column_centers", None)
    return ordered, layout


def regions_to_text(regions):
    """Render region content as plain text for exports and order comparison."""
    lines = []
    for region in regions:
        content = region.get("content") or ""
        if region.get("type") == "table":
            lines.append("[TABLE]")
            rows = [r for r in (region.get("table_data") or []) if isinstance(r, (list, tuple))]
            max_cols = max((len(r) for r in rows), default=0)
            for row in rows:
                padded = [str(c if c is not None else "").replace("\r\n", "\n").replace("\r", "\n") for c in row]
                if len(padded) < max_cols:
                    padded.extend([""] * (max_cols - len(padded)))
                cell_lines = [cell.split("\n") for cell in padded]
                row_line_count = max((len(cl) for cl in cell_lines), default=1)
                for sub_idx in range(row_line_count):
                    lines.append(" | ".join(cl[sub_idx] if sub_idx < len(cl) else "" for cl in cell_lines))
        elif content:
            lines.append(f"[{region.get('type', 'TEXT').upper()}] {content}")
    return "\n".join(lines)


def deduplicate_repeated_page_chrome(pages, page_dimensions):
    """Keep the first exact header/footer identified by label or page-edge position."""
    margin_fraction = 0.12
    occurrences = {}
    candidates_by_page = {}

    for page in pages:
        page_no = page.get("page_number")
        dimensions = page_dimensions.get(page_no)
        if not dimensions:
            continue
        page_height = float(dimensions[1])
        if page_height <= 0:
            continue

        page_candidates = []
        for region in page.get("regions", []):
            region_type = str(region.get("type") or "").strip().lower()
            if region_type not in {"header", "footer", "text"}:
                continue
            box = bbox_to_xyxy(region.get("bbox"))
            if not box:
                continue

            if region_type in {"header", "text"} and box[3] <= page_height * margin_fraction:
                edge = "header"
            elif region_type in {"footer", "text"} and box[1] >= page_height * (1.0 - margin_fraction):
                edge = "footer"
            else:
                continue

            content = unicodedata.normalize("NFKC", str(region.get("content") or ""))
            normalized = re.sub(r"\s+", " ", content).strip().casefold()
            if not normalized:
                continue

            key = (edge, normalized)
            page_candidates.append((region, key))
            occurrences.setdefault(key, set()).add(page_no)
        candidates_by_page[page_no] = page_candidates

    repeated = {
        key: min(page_numbers)
        for key, page_numbers in occurrences.items()
        if len(page_numbers) > 1
    }
    removed_count = 0
    for page in pages:
        page_no = page.get("page_number")
        remove_ids = {
            id(region)
            for region, key in candidates_by_page.get(page_no, [])
            if key in repeated and page_no != repeated[key]
        }
        if not remove_ids:
            continue

        page["regions"] = [
            region for region in page.get("regions", [])
            if id(region) not in remove_ids
        ]
        removed_count += len(remove_ids)
        comparison = page.get("_comparison")
        if isinstance(comparison, dict):
            comparison["after"] = regions_to_text(page["regions"])

    return removed_count


_DATE_TIME_PATTERNS = (
    # ISO / numeric dates: 2026-12-10, 10/12/2026, 10-12-26
    re.compile(r"\b\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b"),
    # Month-name dates: 10 Dec 2026, Dec 10, 2026, 10 December 2026
    re.compile(
        r"\b(?:\d{1,2}\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r"(?:\s+\d{1,2})?(?:,?\s*\d{2,4})?\b",
        re.IGNORECASE,
    ),
    # Weekday names when attached to standalone date stamps
    re.compile(r"\b(?:mon|tue(?:s)?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?\b", re.IGNORECASE),
    # Time stamps: 12:23, 12:23:45 PM, 9:05 am
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm)?\b", re.IGNORECASE),
    # Notebook / screenshot / page chrome labels
    re.compile(r"\b(?:page\s*(?:no\.?|#)?|place\s*(?:no\.?)?|date|time|dated|timestamp|printed\s+on|created\s+on|scanned\s+(?:by|on|with)|no\.?|am|pm|of)\b", re.IGNORECASE),
    re.compile(r"\b\d{1,4}\b"),
)

_EMPTY_CHROME_RE = re.compile(
    r"^(?:page\s*no\.?\s*[:/\-_\d]*|place\s*no\.?\s*(?:date)?\s*[:/\-_\d]*|date\s*[:/\-_\s]*|time\s*[:/\-_\s]*|page\s+\d+(?:\s*(?:of|/)\s*\d+)?)$",
    re.IGNORECASE,
)
_STANDALONE_LIST_OR_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+|[•\-\*\u2460-\u2473]|\(?[a-zA-Z0-9\u0966-\u096F]{1,3}[.)]\s+|rule\s+\d+\b|tutorial\s+no\b|que(?:stion)?\.?\s*\d*\b)",
    re.IGNORECASE,
)
_STANDALONE_DATE_OR_CODE_RE = re.compile(
    r"^(?:(?:date|dated|inward\s*no\.?|sr\.?\s*no\.?|no\.?)\s*[:/\-]?\s*)?"
    r"(?:\d{1,4}[/\-\.]\d{1,2}(?:[/\-\.]\d{1,4})?|\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm)?)"
    r"(?:\s+\d{1,2}(?::\d{2})?\s*(?:am|pm))?\.?$",
    re.IGNORECASE,
)


def _is_standalone_date_or_code_line(line: str) -> bool:
    s = line.strip()
    return bool(s and _STANDALONE_DATE_OR_CODE_RE.match(s))
_MATH_LINE_CHARS = set("πσ∧∨∑∫≈≠≤≥∞√⊂⊃∈∉∪∩→←⇒⇔")
_SENTENCE_ENDING_CHARS = (".", "?", "!", ":", ";", "।", "॥")
_REFLOWABLE_REGION_TYPES = frozenset({"text", "paragraph", "content", "caption", "footnote"})


_NUMERIC_DATE_RE = re.compile(
    r"\b(?:\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2}|\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\b"
)
_MONTH_DATE_RE = re.compile(
    r"\b(?:\d{1,2}\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"(?:\s+\d{1,2})?(?:,?\s*\d{2,4})?\b",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm)?\b", re.IGNORECASE)
_META_PREFIX_RE = re.compile(
    r"\b(?:timestamp|printed\s+on|created\s+on|scanned\s+(?:by|on|with))\s*[:/\-]?",
    re.IGNORECASE,
)


def _is_standalone_chrome_or_datetime_line(line: str, region_type: str = "text", in_margin: bool = False) -> bool:
    """Return True if a single line is empty page chrome, a page number, or an explicit date+time/metadata stamp.

    Standalone document/form/stamp dates (e.g. ``6/7/2000``, ``18/8/2000``, ``10/12/26``, ``Date: 10/12/26``)
    and bare header identifiers (e.g. inward numbers ``12640``/``5990``) are always preserved.
    """
    del in_margin  # Kept in signature for compatibility; margin dates/inward IDs are valid content.
    s = line.strip()
    if not s:
        return True
    if _EMPTY_CHROME_RE.match(s):
        return True
    if region_type == "number" and re.fullmatch(r"(?:page\s*)?\d{1,4}", s, re.IGNORECASE):
        return True

    has_date = bool(_NUMERIC_DATE_RE.search(s) or _MONTH_DATE_RE.search(s))
    has_time = bool(_TIME_RE.search(s))
    has_meta_prefix = bool(_META_PREFIX_RE.search(s))
    if not ((has_date and has_time) or has_meta_prefix):
        return False

    remainder = s
    for pat in _DATE_TIME_PATTERNS:
        remainder = pat.sub(" ", remainder)
    remainder = re.sub(r"[\s/\-:\.,|_#\[\]()]+", "", remainder)
    return not remainder


def _looks_like_heading_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 75:
        return False
    if s.startswith("#"):
        return True
    if s.endswith((".", "?", "!", ";", ",")):
        return False
    if re.match(r"^(?:rule\s+\d+|tutorial\s+no|chapter\s+\d+|section\s+\d+|question\s+\d+|application\s*:)", s, re.IGNORECASE):
        return True
    words = s.split()
    if 1 <= len(words) <= 8 and sum(1 for w in words if w[:1].isupper()) >= max(1, len(words) - 2):
        return True
    return False


def _is_math_or_formula_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if s.startswith("$") or s.endswith("$"):
        return True
    if any(ch in _MATH_LINE_CHARS for ch in s):
        return True
    if s.count("(") >= 2 and s.count(",") >= 2 and not s.endswith("."):
        return True
    return False


def reflow_text_lines(text: str) -> str:
    """Join accidental mid-sentence wrapped lines while preserving paragraphs, headings, lists & formulas."""
    if not text or not isinstance(text, str):
        return text

    blocks = re.split(r"\n{2,}", text.strip())
    rebuilt_blocks: list[str] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) <= 1:
            if lines:
                rebuilt_blocks.append(lines[0])
            continue

        merged_lines: list[str] = [lines[0]]
        for curr in lines[1:]:
            prev = merged_lines[-1]
            # Keep formulas, headings, standalone dates/codes, and list/bullet lines strictly on separate lines
            if (
                _is_math_or_formula_line(prev)
                or _is_math_or_formula_line(curr)
                or _is_standalone_date_or_code_line(prev)
                or _is_standalone_date_or_code_line(curr)
                or _STANDALONE_LIST_OR_HEADING_RE.match(curr)
                or _looks_like_heading_line(prev)
            ):
                merged_lines.append(curr)
                continue

            # Unwrap if previous line ended mid-sentence (or hyphenated wrap)
            if prev.endswith("-") and len(prev) > 2 and curr[:1].islower():
                merged_lines[-1] = f"{prev[:-1]}{curr}"
            elif not prev.endswith(_SENTENCE_ENDING_CHARS):
                merged_lines[-1] = f"{prev} {curr}"
            elif curr[:1].islower():
                merged_lines[-1] = f"{prev} {curr}"
            else:
                merged_lines.append(curr)

        rebuilt_blocks.append("\n".join(merged_lines))

    return "\n\n".join(rebuilt_blocks)


def clean_and_reflow_regions(regions: list[dict], page_width: float | None = None, page_height: float | None = None) -> list[dict]:
    """Remove standalone date/time/page-number chrome, reflow wrapped lines, and join split paragraphs."""
    if not regions:
        return regions

    cleaned: list[dict] = []
    for region in regions:
        if not isinstance(region, dict):
            continue
        reg = dict(region)
        rtype = str(reg.get("type") or "text").strip().lower()
        if rtype in {"table", "figure"}:
            cleaned.append(reg)
            continue

        content = reg.get("content") or ""
        if not isinstance(content, str) or not content.strip():
            continue

        box = bbox_to_xyxy(reg.get("bbox"))
        in_margin = False
        if box and page_height and page_height > 0:
            in_margin = box[3] <= (page_height * 0.16) or box[1] >= (page_height * 0.84)

        raw_lines = content.splitlines()
        kept_lines = [
            ln for ln in raw_lines
            if ln.strip() and not _is_standalone_chrome_or_datetime_line(ln, region_type=rtype, in_margin=in_margin)
        ]
        if not kept_lines:
            continue

        # Reassemble paragraphs cleanly while keeping double-newline gaps where multiple lines were dropped
        joined_content = "\n".join(kept_lines) if len(kept_lines) != len([l for l in raw_lines if l.strip()]) else content
        if rtype in _REFLOWABLE_REGION_TYPES:
            joined_content = reflow_text_lines(joined_content)
        else:
            joined_content = "\n".join(ln.strip() for ln in kept_lines)

        reg["content"] = joined_content.strip()
        if reg["content"]:
            cleaned.append(reg)

    # Cross-region paragraph continuation merge (same column, vertical proximity, mid-sentence break)
    merged: list[dict] = []
    for reg in cleaned:
        if (
            merged
            and reg.get("type") == "text"
            and merged[-1].get("type") == "text"
            and reg.get("column") == merged[-1].get("column")
            and reg.get("column") not in (None, 0)
        ):
            prev_reg = merged[-1]
            prev_text = str(prev_reg.get("content") or "").strip()
            curr_text = str(reg.get("content") or "").strip()

            prev_box = bbox_to_xyxy(prev_reg.get("bbox"))
            curr_box = bbox_to_xyxy(reg.get("bbox"))
            vertically_close = False
            aligned_left = False
            if prev_box and curr_box:
                prev_height = prev_box[3] - prev_box[1]
                curr_height = curr_box[3] - curr_box[1]
                v_gap = curr_box[1] - prev_box[3]
                max_gap = max(
                    8.0,
                    min(
                        40.0,
                        float(page_height or 1000.0) * 0.025,
                        min(prev_height, curr_height) * 0.75,
                    ),
                )
                x_tolerance = max(8.0, float(page_width or 0.0) * 0.015)
                vertically_close = -2.0 <= v_gap <= max_gap
                aligned_left = abs(prev_box[0] - curr_box[0]) <= x_tolerance

            prev_last_line = prev_text.splitlines()[-1].strip() if prev_text else ""
            curr_first_line = curr_text.splitlines()[0].strip() if curr_text else ""
            should_merge = (
                vertically_close
                and aligned_left
                and bool(prev_last_line)
                and bool(curr_first_line)
                and not _STANDALONE_LIST_OR_HEADING_RE.match(curr_first_line)
                and not _is_standalone_date_or_code_line(prev_last_line)
                and not _is_standalone_date_or_code_line(curr_first_line)
                and not _looks_like_heading_line(prev_last_line)
                and not _looks_like_heading_line(curr_first_line)
                and not _is_math_or_formula_line(prev_last_line)
                and not _is_math_or_formula_line(curr_first_line)
                and not prev_last_line.endswith(_SENTENCE_ENDING_CHARS)
            )
            if should_merge:
                if prev_text.endswith("-") and len(prev_text) > 2 and curr_text[:1].islower():
                    prev_reg["content"] = f"{prev_text[:-1]}{curr_text}"
                else:
                    prev_reg["content"] = f"{prev_text} {curr_text}"
                if prev_box and curr_box:
                    prev_reg["bbox"] = [
                        round(min(prev_box[0], curr_box[0]), 2),
                        round(min(prev_box[1], curr_box[1]), 2),
                        round(max(prev_box[2], curr_box[2]), 2),
                        round(max(prev_box[3], curr_box[3]), 2),
                    ]
                continue
        merged.append(reg)

    for idx, reg in enumerate(merged, start=1):
        reg["reading_order"] = idx
    return merged


_GROUPABLE_TEXT_LABELS = frozenset({"text", "paragraph", "content"})


def _boxes_intersect(a_xyxy, b_xyxy, pad: float = 2.0) -> bool:
    """Return True if two (x1, y1, x2, y2) boxes overlap (within optional padding)."""
    return (
        min(a_xyxy[2], b_xyxy[2] + pad) > max(a_xyxy[0], b_xyxy[0] - pad)
        and min(a_xyxy[3], b_xyxy[3] + pad) > max(a_xyxy[1], b_xyxy[1] - pad)
    )


def _can_merge_text_pair(
    a_box: dict,
    b_box: dict,
    all_items: list[tuple[int, dict, tuple[float, float, float, float]]],
    skip_ids: set[int],
    page_width: float,
    page_height: float,
    max_group_pixels: int,
) -> tuple[bool, tuple[float, float, float, float] | None]:
    """Check whether text box B directly below A can be safely merged into one VLM crop."""
    a_xyxy = bbox_to_xyxy(a_box.get("coordinate") or a_box.get("bbox"))
    b_xyxy = bbox_to_xyxy(b_box.get("coordinate") or b_box.get("bbox"))
    if not a_xyxy or not b_xyxy:
        return False, None

    ax1, ay1, ax2, ay2 = a_xyxy
    bx1, by1, bx2, by2 = b_xyxy
    a_label = str(a_box.get("label") or "").strip().lower()
    b_label = str(b_box.get("label") or "").strip().lower()
    if a_label != b_label or by1 < ay1:
        return False, None

    if page_width and max(ax2 - ax1, bx2 - bx1) >= page_width * 0.82:
        return False, None

    x_overlap = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    min_w = max(1.0, min(ax2 - ax1, bx2 - bx1))
    if (x_overlap / min_w) < 0.50:
        return False, None

    x_tol = max(page_width * 0.08, 60.0) if page_width else 60.0
    a_center = (ax1 + ax2) * 0.5
    b_center = (bx1 + bx2) * 0.5
    if abs(ax1 - bx1) > x_tol and abs(a_center - b_center) > x_tol:
        return False, None

    v_gap = by1 - ay2
    line_height = min(ay2 - ay1, by2 - by1)
    max_v_gap = max(
        8.0,
        min(
            40.0,
            (page_height * 0.025) if page_height else 40.0,
            line_height * 0.75,
        ),
    )
    if v_gap < -2.0 or v_gap > max_v_gap:
        return False, None

    ux1, uy1 = min(ax1, bx1), min(ay1, by1)
    ux2, uy2 = max(ax2, bx2), max(ay2, by2)
    uw, uh = ux2 - ux1, uy2 - uy1
    if uw * uh > max_group_pixels or (uh / max(1.0, uw)) > 2.5:
        return False, None

    union_xyxy = (ux1, uy1, ux2, uy2)
    for item_id, other_box, other_xyxy in all_items:
        if item_id in skip_ids:
            continue
        other_label = str(other_box.get("label", "")).strip().lower()
        if other_label in _GROUPABLE_TEXT_LABELS:
            if other_xyxy[1] >= by2 - 15.0 or other_xyxy[3] <= ay1 + 15.0:
                continue
            pad = -1.0
        else:
            pad = 2.0
        if _boxes_intersect(union_xyxy, other_xyxy, pad=pad):
            return False, None

    return True, union_xyxy


def group_adjacent_text_boxes(
    boxes: list[dict],
    page_width: float,
    page_height: float,
    max_group_pixels: int = 850000,
) -> list[dict]:
    """Group vertically adjacent same-column body-text boxes to reduce VLM calls."""
    if not boxes or len(boxes) < 2:
        return list(boxes)

    working = [dict(b) for b in boxes]
    removed_indices: set[int] = set()

    changed = True
    while changed:
        changed = False
        active = []
        for idx, box in enumerate(working):
            if idx in removed_indices:
                continue
            xyxy = bbox_to_xyxy(box.get("coordinate") or box.get("bbox"))
            if xyxy:
                active.append((idx, box, xyxy))

        text_candidates = [
            item for item in active
            if str(item[1].get("label", "")).strip().lower() in _GROUPABLE_TEXT_LABELS
        ]
        text_candidates.sort(key=lambda it: (it[2][1], it[2][0]))

        for pos, (idx_a, box_a, _xyxy_a) in enumerate(text_candidates):
            if idx_a in removed_indices:
                continue
            for idx_b, box_b, _xyxy_b in text_candidates[pos + 1 :]:
                if idx_b in removed_indices:
                    continue
                ok, union_xyxy = _can_merge_text_pair(
                    box_a,
                    box_b,
                    active,
                    {idx_a, idx_b},
                    page_width,
                    page_height,
                    max_group_pixels,
                )
                if not ok or union_xyxy is None:
                    continue

                ux1, uy1, ux2, uy2 = [round(v, 2) for v in union_xyxy]
                merged = dict(box_a)
                merged["coordinate"] = [ux1, uy1, ux2, uy2]
                if "polygon_points" in merged and merged["polygon_points"] is not None:
                    merged["polygon_points"] = [
                        [ux1, uy1],
                        [ux2, uy1],
                        [ux2, uy2],
                        [ux1, uy2],
                    ]
                if "score" in box_a and "score" in box_b:
                    try:
                        merged["score"] = min(float(box_a["score"]), float(box_b["score"]))
                    except (TypeError, ValueError):
                        pass

                working[idx_a] = merged
                removed_indices.add(idx_b)
                changed = True
                break
            if changed:
                break

    return [box for idx, box in enumerate(working) if idx not in removed_indices]
