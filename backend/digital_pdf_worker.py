"""Lightweight digital-PDF extraction helpers and Windows-safe multiprocessing worker.

Kept separate from `pdf_extractor.py` so spawned worker processes only import
`pymupdf` and `layout_sort` (avoiding OCR/VLM/OpenCV import overhead unless a
page actually hits the vector grid-table fallback).
"""
from __future__ import annotations

import html
import multiprocessing
import os
import queue
import re
import time
from pathlib import Path

from layout_sort import table_representation

DEFAULT_DIGITAL_PARALLEL_MIN_PAGES = 10
DEFAULT_DIGITAL_MAX_AUTO_WORKERS = 1


class DigitalExtractionCancelled(Exception):
    """Raised when `cancel_check` interrupts parallel digital-PDF extraction."""


def get_digital_worker_count() -> int:
    """Return configured PyMuPDF worker count (default 1; opt-in via PDF_DIGITAL_WORKERS)."""
    cpu_cap = max(1, os.cpu_count() or 2)
    auto_default = min(DEFAULT_DIGITAL_MAX_AUTO_WORKERS, max(1, cpu_cap - 1))
    raw = os.environ.get("PDF_DIGITAL_WORKERS", "").strip()
    if not raw:
        return auto_default
    try:
        parsed = int(raw)
    except ValueError:
        return auto_default
    return max(1, min(parsed, cpu_cap))


def get_digital_parallel_min_pages() -> int:
    """Return minimum digital page count required before spawning worker processes."""
    raw = os.environ.get("PDF_DIGITAL_PARALLEL_MIN_PAGES", "").strip()
    if not raw:
        return DEFAULT_DIGITAL_PARALLEL_MIN_PAGES
    try:
        parsed = int(raw)
    except ValueError:
        return DEFAULT_DIGITAL_PARALLEL_MIN_PAGES
    return max(1, parsed)


def _rect_overlap_ratio(inner_xyxy, outer_xyxy) -> float:
    """Return fraction of `inner_xyxy` area covered by `outer_xyxy`."""
    ix1, iy1, ix2, iy2 = inner_xyxy
    ox1, oy1, ox2, oy2 = outer_xyxy
    area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if area <= 0.0:
        return 0.0
    inter_w = max(0.0, min(ix2, ox2) - max(ix1, ox1))
    inter_h = max(0.0, min(iy2, oy2) - max(iy1, oy1))
    return (inter_w * inter_h) / area


def _collect_cell_text_from_words(page_words: list, rect) -> str:
    """Return reading-order cell text from pre-extracted page words without re-parsing the page."""
    rx0, ry0, rx1, ry1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    hits = [
        wd for wd in page_words
        if rx0 <= (float(wd[0]) + float(wd[2])) * 0.5 <= rx1
        and ry0 <= (float(wd[1]) + float(wd[3])) * 0.5 <= ry1
    ]
    if not hits:
        return ""
    hits.sort(key=lambda wd: ((float(wd[1]) + float(wd[3])) * 0.5, float(wd[0])))
    lines: list[list] = []
    line_anchors: list[tuple[float, float]] = []
    for wd in hits:
        cy = (float(wd[1]) + float(wd[3])) * 0.5
        wh = max(1.0, float(wd[3]) - float(wd[1]))
        if lines and abs(cy - line_anchors[-1][0]) <= max(2.5, 0.45 * min(wh, line_anchors[-1][1])):
            lines[-1].append(wd)
        else:
            lines.append([wd])
            line_anchors.append((cy, wh))
    ordered_words = []
    for line in lines:
        line.sort(key=lambda wd: float(wd[0]))
        ordered_words.extend(str(wd[4]) for wd in line)
    return " ".join(" ".join(ordered_words).split())


def _pymupdf_table_to_html(fitz_page, table_obj, page_words: list | None = None) -> tuple[str, list[list[str]]]:
    """Build HTML <table> (preserving spans) and 2D rows from a PyMuPDF Table."""
    rows_obj = getattr(table_obj, "rows", None) or []
    if not rows_obj:
        return "", []

    grid_rects = [list(r.cells) for r in rows_obj]
    n_rows = len(grid_rects)
    n_cols = max((len(r) for r in grid_rects), default=0)
    if n_rows < 2 or n_cols < 2:
        return "", []

    for r in grid_rects:
        while len(r) < n_cols:
            r.append(None)

    seen_rects: dict[tuple[float, float, float, float], tuple[int, int]] = {}
    span_bounds: dict[tuple[int, int], list[int]] = {}
    cell_texts: dict[tuple[int, int], str] = {}

    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            rect = grid_rects[r_idx][c_idx]
            if rect is None:
                continue
            key = tuple(round(float(v), 2) for v in rect)
            if key in seen_rects:
                orig_pos = seen_rects[key]
                bounds = span_bounds[orig_pos]
                bounds[0] = max(bounds[0], r_idx)
                bounds[1] = max(bounds[1], c_idx)
            else:
                seen_rects[key] = (r_idx, c_idx)
                span_bounds[(r_idx, c_idx)] = [r_idx, c_idx]
                try:
                    if page_words is not None:
                        cell_texts[(r_idx, c_idx)] = _collect_cell_text_from_words(page_words, rect)
                    else:
                        import pymupdf as fitz
                        raw_text = fitz_page.get_text("text", clip=fitz.Rect(rect))
                        cell_texts[(r_idx, c_idx)] = " ".join(str(raw_text or "").split())
                except Exception:
                    cell_texts[(r_idx, c_idx)] = ""

    non_empty_cells = sum(1 for v in cell_texts.values() if v)
    if non_empty_cells < 2:
        return "", []

    keep_cols: list[int] = []
    for c_idx in range(n_cols):
        col_widths = [
            float(grid_rects[r_idx][c_idx][2]) - float(grid_rects[r_idx][c_idx][0])
            for r_idx in range(n_rows)
            if grid_rects[r_idx][c_idx] is not None
        ]
        max_w = max(col_widths, default=0.0)
        has_content_or_span = any(
            cell_texts.get((r_idx, c_idx), "")
            or any(
                orig_r <= r_idx <= bounds[0] and orig_c <= c_idx <= bounds[1]
                for (orig_r, orig_c), bounds in span_bounds.items()
                if (orig_r, orig_c) != (r_idx, c_idx) and bounds[1] > orig_c
            )
            for r_idx in range(n_rows)
        )
        if has_content_or_span or max_w > 12.0:
            keep_cols.append(c_idx)

    if len(keep_cols) < 2:
        return "", []

    col_remap = {old_c: new_c for new_c, old_c in enumerate(keep_cols)}
    remap_span_bounds = {
        (r, col_remap[c]): [max_r, col_remap[max_c]]
        for (r, c), (max_r, max_c) in span_bounds.items()
        if c in col_remap and max_c in col_remap
    }
    remap_texts = {
        (r, col_remap[c]): txt
        for (r, c), txt in cell_texts.items()
        if c in col_remap
    }
    n_cols = len(keep_cols)

    covered: set[tuple[int, int]] = set()
    html_parts = ['<table class="ocr-table"><tbody>']
    for r_idx in range(n_rows):
        html_parts.append("<tr>")
        tag = "th" if r_idx == 0 else "td"
        for c_idx in range(n_cols):
            if (r_idx, c_idx) in covered:
                continue
            if (r_idx, c_idx) in remap_span_bounds:
                max_r, max_c = remap_span_bounds[(r_idx, c_idx)]
                rowspan = max_r - r_idx + 1
                colspan = max_c - c_idx + 1
                for dr in range(rowspan):
                    for dc in range(colspan):
                        if dr != 0 or dc != 0:
                            covered.add((r_idx + dr, c_idx + dc))
                attrs = []
                if colspan > 1:
                    attrs.append(f'colspan="{colspan}"')
                if rowspan > 1:
                    attrs.append(f'rowspan="{rowspan}"')
                attr_str = (" " + " ".join(attrs)) if attrs else ""
                text = remap_texts.get((r_idx, c_idx), "")
                html_parts.append(f"<{tag}{attr_str}>{html.escape(text)}</{tag}>")
            else:
                html_parts.append(f"<{tag}></{tag}>")
        html_parts.append("</tr>")
    html_parts.append("</tbody></table>")
    table_html = "\n".join(html_parts)
    _, table_data = table_representation(table_html)
    return table_html, table_data


def _extract_page_via_pymupdf(
    fitz_page,
    page_no: int,
    prep_start: float,
    cancel_check=None,
    cancelled_exc_type=DigitalExtractionCancelled,
) -> dict:
    """Fast digital-PDF extraction using PyMuPDF — no VLM needed."""
    del page_no
    if cancel_check is not None and cancel_check():
        raise cancelled_exc_type("Extraction stopped by user.")
    table_regions = []
    table_bboxes: list[tuple[float, float, float, float]] = []
    if hasattr(fitz_page, "find_tables"):
        try:
            found = fitz_page.find_tables()
            found_tables = getattr(found, "tables", None) or []
            page_words = None
            if found_tables:
                try:
                    page_words = fitz_page.get_text("words")
                except Exception:
                    page_words = None
            for tab in found_tables:
                tab_bbox = getattr(tab, "bbox", None)
                if not tab_bbox or len(tab_bbox) < 4:
                    continue
                table_html, table_data = _pymupdf_table_to_html(fitz_page, tab, page_words=page_words)
                if not table_html or not table_data:
                    continue
                bbox_list = [round(float(v), 2) for v in tab_bbox[:4]]
                table_bboxes.append((bbox_list[0], bbox_list[1], bbox_list[2], bbox_list[3]))
                table_regions.append({
                    "type": "table",
                    "bbox": bbox_list,
                    "content": table_html,
                    "table_html": table_html,
                    "table_data": table_data,
                })
        except Exception:
            pass

    page_dict = fitz_page.get_text("dict", flags=11)
    pw = page_dict.get("width", fitz_page.rect.width)
    ph = page_dict.get("height", fitz_page.rect.height)

    regions = []
    next_id = 0
    for block in page_dict.get("blocks", []):
        btype = block.get("type", 0)
        bbox_raw = block.get("bbox")
        if bbox_raw and len(bbox_raw) == 4:
            bbox = [round(float(v), 2) for v in bbox_raw]
        else:
            bbox = None

        if btype == 0:
            lines_info = []
            kept_boxes = []
            for line in block.get("lines", []):
                line_bbox = line.get("bbox")
                if table_bboxes and line_bbox and len(line_bbox) == 4:
                    if any(_rect_overlap_ratio(line_bbox, tb) >= 0.5 for tb in table_bboxes):
                        continue
                span_texts = [s.get("text", "") for s in line.get("spans", [])]
                line_str = "".join(span_texts).strip()
                if line_str:
                    lines_info.append((line_str, line_bbox))
                    if line_bbox and len(line_bbox) == 4:
                        kept_boxes.append(line_bbox)

            if not lines_info:
                continue

            # Geometry-aware paragraph and wrapped-line reconstruction for digital PDFs
            block_x0 = min(float(b[0]) for b in kept_boxes) if kept_boxes else 0.0
            block_x1 = max(float(b[2]) for b in kept_boxes) if kept_boxes else 0.0
            block_w = max(1.0, block_x1 - block_x0)
            heights = [float(b[3]) - float(b[1]) for _, b in lines_info if b and len(b) == 4]
            med_h = sorted(heights)[len(heights) // 2] if heights else 12.0

            parts = [lines_info[0][0]]
            for (prev_str, prev_box), (curr_str, curr_box) in zip(lines_info, lines_info[1:]):
                is_para_break = False
                is_hard_line = bool(
                    re.match(r"^(?:[•\-\*\u2460-\u2473]|\(?[a-zA-Z0-9]{1,3}[.)]\s+|#{1,6}\s+)", curr_str)
                )
                if prev_box and curr_box and len(prev_box) == 4 and len(curr_box) == 4:
                    dy = float(curr_box[1]) - float(prev_box[3])
                    line_h = max(med_h, float(prev_box[3]) - float(prev_box[1]), 6.0)
                    indented = (float(curr_box[0]) - block_x0) > (line_h * 0.9)
                    prev_short = (block_x1 - float(prev_box[2])) > (block_w * 0.20)
                    if dy > (line_h * 0.55) or (indented and prev_short):
                        is_para_break = True
                elif prev_str.endswith((".", "?", "!")) and curr_str[:1].isupper():
                    is_para_break = False

                if is_para_break:
                    parts.append("\n\n" + curr_str)
                elif is_hard_line or prev_str.endswith(":"):
                    parts.append("\n" + curr_str)
                elif prev_str.endswith("-") and len(prev_str) > 2 and curr_str[:1].islower():
                    parts[-1] = parts[-1][:-1] + curr_str
                elif not prev_str.endswith((".", "?", "!")) or not curr_str[:1].isupper():
                    parts.append(" " + curr_str)
                else:
                    parts.append(" " + curr_str)

            content = "".join(parts).strip()
            if kept_boxes and len(lines_info) < len(block.get("lines", [])):
                bbox = [
                    round(min(b[0] for b in kept_boxes), 2),
                    round(min(b[1] for b in kept_boxes), 2),
                    round(max(b[2] for b in kept_boxes), 2),
                    round(max(b[3] for b in kept_boxes), 2),
                ]
            regions.append({
                "region_id": next_id,
                "order": next_id,
                "type": "text",
                "bbox": bbox,
                "content": content,
            })
            next_id += 1
        elif btype == 1:
            if table_bboxes and bbox and any(_rect_overlap_ratio(bbox, tb) >= 0.8 for tb in table_bboxes):
                continue
            regions.append({
                "region_id": next_id,
                "order": next_id,
                "type": "figure",
                "bbox": bbox,
                "content": "[IMAGE]",
            })
            next_id += 1

    for treg in table_regions:
        regions.append({
            "region_id": next_id,
            "order": next_id,
            **treg,
        })
        next_id += 1

    # Digital grid-table fallback: only run when PyMuPDF find_tables() found no tables
    # AND the page actually contains >= 4 vector drawing items (0ms overhead on plain text PDFs).
    if not table_regions:
        if cancel_check is not None and cancel_check():
            raise cancelled_exc_type("Extraction stopped by user.")
        try:
            drawings = fitz_page.get_drawings() or []
            if len(drawings) >= 4:
                from grid_table_ocr import (
                    detect_physical_table_grid,
                    extract_digital_grid_table,
                    is_grid_table_fallback_enabled,
                    merge_grid_table_into_regions,
                )

                if is_grid_table_fallback_enabled():
                    import cv2
                    import numpy as np

                    pix = fitz_page.get_pixmap(dpi=150, alpha=False)
                    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    gray_arr = (
                        arr[:, :, 0]
                        if pix.n == 1
                        else cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY if pix.n == 3 else cv2.COLOR_RGBA2GRAY)
                    )
                    grid = detect_physical_table_grid(gray_arr)
                    if grid is not None:
                        grid_reg = extract_digital_grid_table(fitz_page, grid, region_id=next_id)
                        regions = merge_grid_table_into_regions(regions, grid_reg)
        except Exception:
            pass

    prep_time = time.perf_counter() - prep_start
    return {
        "regions": regions,
        "width": pw,
        "height": ph,
        "prep_time": prep_time,
        "extraction_method": "pymupdf",
    }


def _digital_worker_loop(pdf_path_str: str, password: str | None, task_queue, result_queue) -> None:
    """Worker process loop: opens PDF once and extracts assigned 1-indexed pages."""
    doc = None
    try:
        import pymupdf as fitz

        doc = fitz.open(pdf_path_str)
        if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
            if password is None or not doc.authenticate(password):
                raise RuntimeError("Worker failed to authenticate encrypted PDF.")

        while True:
            page_no = task_queue.get()
            if page_no is None:
                break
            try:
                prep_start = time.perf_counter()
                result = _extract_page_via_pymupdf(doc[page_no - 1], page_no, prep_start)
                result_queue.put(("ok", page_no, result))
            except Exception as exc:
                result_queue.put(("err", page_no, f"{type(exc).__name__}: {exc}"))
    except Exception as exc:
        try:
            result_queue.put(("fatal", None, f"{type(exc).__name__}: {exc}"))
        except Exception:
            pass
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def _shutdown_workers(workers, task_queue, result_queue, *, force_terminate: bool) -> None:
    if force_terminate:
        for proc in workers:
            if proc.is_alive():
                try:
                    proc.terminate()
                except Exception:
                    pass
    else:
        for _ in workers:
            try:
                task_queue.put_nowait(None)
            except Exception:
                pass

    deadline = time.monotonic() + (1.5 if force_terminate else 3.0)
    for proc in workers:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            proc.join(timeout=remaining)
        except Exception:
            pass
        if proc.is_alive():
            try:
                proc.terminate()
                proc.join(timeout=0.5)
            except Exception:
                pass

    for q in (task_queue, result_queue):
        try:
            q.cancel_join_thread()
            q.close()
        except Exception:
            pass


def extract_digital_pages_parallel(
    pdf_path: Path,
    page_nos: list[int],
    *,
    password: str | None = None,
    workers: int | None = None,
    cancel_check=None,
    on_page_done=None,
) -> dict[int, dict]:
    """Extract digital PDF pages in parallel using bounded Windows-safe spawn workers."""
    if not page_nos:
        return {}

    n_workers = max(1, min(int(workers if workers is not None else get_digital_worker_count()), len(page_nos)))
    ctx = multiprocessing.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_digital_worker_loop,
            args=(str(pdf_path), password, task_queue, result_queue),
            daemon=True,
        )
        for _ in range(n_workers)
    ]

    completed_normally = False
    try:
        for proc in procs:
            proc.start()

        # Keep a small bounded in-flight window so huge PDFs never block pipe buffers
        # and Stop cancels promptly with minimal wasted work.
        pending = list(page_nos)
        max_in_flight = n_workers * 2
        in_flight = 0
        while pending and in_flight < max_in_flight:
            task_queue.put(pending.pop(0))
            in_flight += 1

        results: dict[int, dict] = {}
        total = len(page_nos)
        while len(results) < total:
            if cancel_check is not None and cancel_check():
                raise DigitalExtractionCancelled("Extraction stopped by user.")

            try:
                status, page_no, payload = result_queue.get(timeout=0.15)
            except queue.Empty:
                if not any(proc.is_alive() for proc in procs):
                    exit_codes = [proc.exitcode for proc in procs]
                    raise RuntimeError(
                        f"All PyMuPDF worker processes exited unexpectedly (exit codes: {exit_codes})."
                    )
                continue

            if status == "fatal":
                raise RuntimeError(f"PyMuPDF worker initialization failed: {payload}")
            if status == "err":
                raise RuntimeError(f"PyMuPDF extraction failed on page {page_no}: {payload}")

            results[page_no] = payload
            in_flight -= 1
            if pending:
                task_queue.put(pending.pop(0))
                in_flight += 1
            if on_page_done is not None:
                on_page_done(page_no, payload)

        completed_normally = True
        return results
    finally:
        _shutdown_workers(procs, task_queue, result_queue, force_terminate=not completed_normally)
