"""Offline IndicOCR (`IndicBlockOCR-Q8_0.gguf`) runner via managed `llama-server`.

Built on Bodhan AI / AI4Bharat IndicOCR GGUF weights running 100% locally in
`backend/tools/llama_cpp/llama-server.exe` (Vulkan iGPU + CPU fallback, zero
PyTorch/Transformers dependency, zero outbound network traffic).

Supports:
- Marathi & Hindi handwritten/typed/calligraphy pages (~99.1% char accuracy on
  Marathi.pdf Page 1, ~86.1% on faint Page 2 in local benchmark)
- High-accuracy English scanned/handwritten prose & HTML tables (`<table>`)
"""
from __future__ import annotations

import base64
import os
import re
from pathlib import Path
from typing import Any

import requests

from layout_sort import table_representation, table_to_list_text
from vlm_server import (
    ensure_vlm_healthy,
    get_llama_media_marker,
    get_managed_llama_status,
    indic_llama_assets_available,
    recover_managed_llama_server,
)

# Official IndicOCR prompts from backend/models/indic-ocr-GGUF/idp_contract.py.
# Keep these EXACTLY as trained: IndicBlockOCR-Q8_0 is a small fine-tuned VLM and
# negative/custom instructions ("do NOT use LaTeX", "blank") push it out of distribution.
INDIC_TEXT_PROMPT = (
    "Transcribe the text in this image. Write any mathematical expressions in LaTeX, "
    "using $...$ for inline math and $$...$$ for display equations."
)
INDIC_PLAIN_TEXT_PROMPT = INDIC_TEXT_PROMPT
INDIC_TABLE_HTML_PROMPT = (
    "Convert this table image to HTML. Preserve the structure exactly, using colspan and "
    "rowspan for merged cells and <br/> for line breaks within a cell. "
    "Output only the HTML table."
)

_HTML_TABLE_BLOCK_RE = re.compile(r"(<table\b[^>]*>.*?</table>)", re.IGNORECASE | re.DOTALL)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


def _completion_endpoint(server_url: str) -> str:
    root = server_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return f"{root}/completion"


def _is_recoverable_error(exc: Exception) -> bool:
    markers = (
        "connection error",
        "connection refused",
        "errordevicelost",
        "device lost",
        "failed to process mtmd",
        "decode() failed",
        "server disconnected",
        "timed out",
    )
    msg = str(exc).lower()
    return isinstance(exc, (requests.RequestException, ConnectionError, TimeoutError)) or any(
        m in msg for m in markers
    )


def _default_indic_timeout() -> float:
    raw = os.environ.get("INDIC_OCR_TIMEOUT", "").strip()
    if raw:
        try:
            return max(30.0, float(raw))
        except ValueError:
            pass
    return 300.0


def _call_indic_completion(
    server_url: str,
    image_path: Path | str,
    prompt_text: str = INDIC_TEXT_PROMPT,
    max_tokens: int = 1600,
    timeout: float | None = None,
) -> str:
    effective_timeout = _default_indic_timeout() if timeout is None else float(timeout)
    marker = get_llama_media_marker(server_url)
    prompt_str = (
        f"<|im_start|>user\n{marker}{prompt_text}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    b64_img = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    payload = {
        "prompt": {
            "prompt_string": prompt_str,
            "multimodal_data": [b64_img],
        },
        "temperature": 0,
        "repeat_penalty": 1.05,
        "repeat_last_n": 128,
        "dry_multiplier": 0.35,
        "dry_base": 1.75,
        "dry_allowed_length": 5,
        "dry_penalty_last_n": 256,
        "n_predict": int(max_tokens),
        "cache_prompt": False,
    }
    resp = requests.post(_completion_endpoint(server_url), json=payload, timeout=effective_timeout)
    resp.raise_for_status()
    return str(resp.json().get("content") or "").strip()


def _transcribe_with_recovery(
    image_path: Path | str,
    prompt_text: str = INDIC_TEXT_PROMPT,
    max_tokens: int = 1600,
    timeout: float | None = None,
    cancel_check=None,
) -> str:
    if cancel_check is not None and cancel_check():
        raise InterruptedError("Extraction stopped by user.")
    if not indic_llama_assets_available():
        raise FileNotFoundError(
            "IndicOCR GGUF assets not found under backend/models/indic-ocr-GGUF/ "
            "(IndicBlockOCR-Q8_0.gguf + mmproj-IndicBlockOCR-Q8_0.gguf)."
        )
    status = ensure_vlm_healthy(auto_restart=True, profile="indic")
    server_url = status.get("server_url")
    if not server_url:
        raise RuntimeError("Could not start local llama-server for IndicOCR profile.")
    try:
        return _call_indic_completion(
            server_url, image_path, prompt_text=prompt_text, max_tokens=max_tokens, timeout=timeout
        )
    except Exception as first_exc:
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Extraction stopped by user.") from first_exc
        if not _is_recoverable_error(first_exc):
            raise
        cur = get_managed_llama_status()
        force_cpu = bool(cur.get("vulkan_device_lost"))
        print(
            f"\n  [Recovery] IndicOCR llama-server error ({first_exc}); "
            f"restarting ({'CPU-only' if force_cpu else 'Vulkan'}) and retrying page..."
        )
        rec = recover_managed_llama_server(force_cpu=force_cpu, profile="indic")
        if not rec.get("restarted") or not rec.get("server_url"):
            raise
        try:
            return _call_indic_completion(
                rec["server_url"], image_path, prompt_text=prompt_text, max_tokens=max_tokens, timeout=timeout
            )
        except Exception as second_exc:
            if cancel_check is not None and cancel_check():
                raise InterruptedError("Extraction stopped by user.") from second_exc
            if force_cpu or not _is_recoverable_error(second_exc):
                raise
            print(
                f"\n  [Recovery] IndicOCR GPU error persisted ({second_exc}); "
                "restarting llama-server in CPU-only mode..."
            )
            rec2 = recover_managed_llama_server(force_cpu=True, profile="indic")
            if not rec2.get("restarted") or not rec2.get("server_url"):
                raise
            return _call_indic_completion(
                rec2["server_url"], image_path, prompt_text=prompt_text, max_tokens=max_tokens, timeout=timeout
            )


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _markdown_pipe_table_chunks(prose: str) -> list[tuple[str, str]]:
    """Split prose text into alternating ('prose' | 'table_md', content) chunks."""
    lines = prose.splitlines()
    chunks: list[tuple[str, str]] = []
    buf: list[str] = []
    table_buf: list[str] = []

    def _is_pipe_row(line: str) -> bool:
        s = line.strip()
        return s.startswith("|") and s.endswith("|") and s.count("|") >= 2

    def _flush_prose() -> None:
        if buf:
            text = "\n".join(buf).strip()
            if text:
                chunks.append(("prose", text))
            buf.clear()

    def _flush_table() -> None:
        if len(table_buf) >= 2:
            chunks.append(("table_md", "\n".join(table_buf)))
        elif table_buf:
            buf.extend(table_buf)
        table_buf.clear()

    for line in lines:
        if _is_pipe_row(line):
            _flush_prose()
            table_buf.append(line)
        else:
            if table_buf:
                _flush_table()
            buf.append(line)
    if table_buf:
        _flush_table()
    _flush_prose()
    return chunks


def parse_indic_markdown_to_regions(
    raw_text: str,
    page_width: float = 1000.0,
    page_height: float = 1400.0,
) -> list[dict[str, Any]]:
    """Convert IndicBlockOCR Markdown/HTML output into structured layout_sort regions."""
    cleaned = _strip_code_fences(str(raw_text or ""))
    if not cleaned:
        return []

    raw_items: list[dict[str, Any]] = []
    html_parts = _HTML_TABLE_BLOCK_RE.split(cleaned)
    for part in html_parts:
        if not part or not part.strip():
            continue
        if _HTML_TABLE_BLOCK_RE.fullmatch(part.strip()):
            tbl_html, tbl_data = table_representation(part.strip())
            list_text = table_to_list_text(tbl_html, tbl_data)
            if list_text:
                raw_items.append({"type": "text", "content": list_text})
            else:
                raw_items.append({
                    "type": "table",
                    "content": tbl_html or part.strip(),
                    "table_html": tbl_html,
                    "table_data": tbl_data,
                })
            continue

        for kind, chunk in _markdown_pipe_table_chunks(part):
            if kind == "table_md":
                tbl_html, tbl_data = table_representation(chunk)
                list_text = table_to_list_text(tbl_html, tbl_data)
                if list_text:
                    raw_items.append({"type": "text", "content": list_text})
                else:
                    raw_items.append({
                        "type": "table",
                        "content": tbl_html or chunk,
                        "table_html": tbl_html,
                        "table_data": tbl_data,
                    })
                continue

            for para in re.split(r"\n{2,}", chunk):
                p = para.strip()
                if not p:
                    continue
                lines = p.splitlines()
                hm = _MD_HEADING_RE.match(lines[0].strip())
                if hm and len(lines) == 1:
                    raw_items.append({
                        "type": "title",
                        "content": hm.group(2).strip(),
                    })
                elif hm:
                    raw_items.append({
                        "type": "title",
                        "content": hm.group(2).strip(),
                    })
                    rest = "\n".join(lines[1:]).strip()
                    if rest:
                        raw_items.append({"type": "text", "content": rest})
                else:
                    raw_items.append({"type": "text", "content": p})

    count = len(raw_items)
    if count == 0:
        return []
    ph = max(100.0, float(page_height or 1400.0))
    pw = max(100.0, float(page_width or 1000.0))
    band = (ph - 40.0) / float(count)

    regions: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        y1 = round(20.0 + idx * band, 2)
        y2 = round(min(ph - 10.0, 20.0 + (idx + 0.9) * band), 2)
        reg: dict[str, Any] = {
            "region_id": idx,
            "order": idx,
            "type": item["type"],
            "bbox": [20.0, y1, round(pw - 20.0, 2), max(y1 + 1.0, y2)],
            "content": item["content"],
        }
        if item["type"] == "table":
            reg["table_html"] = item.get("table_html") or ""
            reg["table_data"] = item.get("table_data") or []
        regions.append(reg)
    return regions


def predict_indic_batch(
    image_paths: list[str],
    page_dims: list[tuple[float, float]] | None = None,
    max_tokens: int = 1600,
    prompt_text: str = INDIC_TEXT_PROMPT,
    cancel_check=None,
) -> list[list[dict[str, Any]]]:
    """Run offline `IndicBlockOCR-Q8_0` across `image_paths` and return per-page regions."""
    results: list[list[dict[str, Any]]] = []
    for idx, img_path in enumerate(image_paths):
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Extraction stopped by user.")
        pw, ph = page_dims[idx] if (page_dims and idx < len(page_dims)) else (1000.0, 1400.0)
        raw_text = _transcribe_with_recovery(
            img_path, prompt_text=prompt_text, max_tokens=max_tokens, cancel_check=cancel_check
        )
        results.append(parse_indic_markdown_to_regions(raw_text, page_width=pw, page_height=ph))
    return results
