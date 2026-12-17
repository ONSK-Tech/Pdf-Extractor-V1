"""Optional local OpenAI-compatible LLM post-correction for OCR text regions."""
from __future__ import annotations

import copy
import logging
import os
import re
import time
from typing import Any, Callable
from urllib.parse import urlsplit

import requests

from post_processor import (
    is_protected_table_or_media_block,
    preprocess_ocr_text,
    validate_fidelity,
)

logger = logging.getLogger(__name__)

DEFAULT_LLM_URL = "http://localhost:11434/v1/chat/completions"
DEFAULT_LLM_MODEL = "qwen2.5:1.5b"
DEFAULT_LLM_TIMEOUT = 120.0
MIN_TEXT_LENGTH = 10
MIN_LENGTH_RATIO = 0.75
MAX_LENGTH_RATIO = 1.25
MAX_CHUNK_CHARS = 550

# Normalized and common prose region labels eligible for OCR post-correction.
# Tables (`table`) and figures (`figure`) are intentionally excluded.
_CORRECTABLE_BLOCK_TYPES = frozenset({
    "text",
    "title",
    "doc_title",
    "paragraph_title",
    "section_title",
    "heading",
    "header",
    "page_header",
    "running_header",
    "footer",
    "page_footer",
    "running_footer",
    "paragraph",
    "content",
    "list",
    "list_item",
    "caption",
    "footnote",
})

_SINGLE_BLOCK_SYSTEM_PROMPT = (
    "You are a conservative OCR post-corrector. Fix:\n"
    "1. Clear OCR character typos, broken or merged words (0/O, 1/l, u/n, c/e, rn/m).\n"
    "2. Obvious context-wrong OCR word misreads in prose when the sentence makes the intended word certain "
    "(for example: 'argued few' -> 'argued for', 'walk four' -> 'work for', "
    "'closet friend' -> 'closest friend').\n"
    "3. When nearby prose clearly establishes a technical domain, correct OCR-corrupted domain terms and acronyms "
    "only when context strongly supports the canonical form. For time-series text, recognize ACF, PACF, "
    "AR/MA models, and lag/lagged values (for example, 'Arm model' -> 'AR model' and "
    "'intermediate logs' -> 'intermediate lags'). Preserve valid or unfamiliar technical wording rather than guessing.\n"
    "Strict rules:\n"
    "- Keep ALL original headings, titles, blank-line paragraph breaks, bullets, numbered list markers (1., a), d)), "
    "proper nouns/person names, numbers, dates, valid technical acronyms, and math symbols verbatim; "
    "NEVER delete a heading or merge a numbered item into its heading.\n"
    "- Do NOT rephrase, paraphrase, or invent new sentences.\n"
    "- Keep the exact input language (never translate Marathi/Devanagari into Hindi or English).\n"
    "- Output ONLY the corrected text without quotes, commentary, or markdown fences."
)

_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:page\s*no\.?|page\s*\d+(?:\s*(?:of|/)\s*\d+)?|date\s*[:/\-_\s]*)$",
    re.IGNORECASE,
)
_HEADING_PREFIX_RE = re.compile(r"^(#{1,6}\s+)")
_LEADING_MARKER_RE = re.compile(r"^([•\-\*]|\(?[a-zA-Z0-9]{1,3}[.)])\s+")
_MATH_CHARS = set("πσ∧∨∑∫≈≠≤≥∞√⊂⊃∈∉∪∩→←⇒⇔")


def _get_llm_url(url: str | None = None) -> str:
    raw = (url if url is not None else os.environ.get("LLM_CORRECTOR_URL", "")).strip()
    if not raw:
        return DEFAULT_LLM_URL
    normalized = raw.rstrip("/")
    parsed = urlsplit(normalized)
    if parsed.path in ("", "/"):
        return f"{normalized}/v1/chat/completions"
    if normalized.endswith("/v1"):
        return f"{normalized}/chat/completions"
    return raw


def _get_llm_model(model: str | None = None) -> str:
    raw = (model if model is not None else os.environ.get("LLM_CORRECTOR_MODEL", "")).strip()
    return raw or DEFAULT_LLM_MODEL


def new_llm_stats(model: str | None = None) -> dict[str, Any]:
    """Create a mutable telemetry counter dictionary for an LLM correction run."""
    return {
        "model": _get_llm_model(model),
        "eligible_blocks": 0,
        "attempted_blocks": 0,
        "modified_blocks": 0,
        "unchanged_blocks": 0,
        "rejected_ratio_blocks": 0,
        "error_blocks": 0,
        "skipped_blocks": 0,
        "correction_seconds": 0.0,
    }


def _get_llm_timeout(timeout: float | None = None) -> float:
    if timeout is not None:
        return max(1.0, float(timeout))
    raw = os.environ.get("LLM_CORRECTOR_TIMEOUT", "").strip()
    if raw:
        try:
            return max(1.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_LLM_TIMEOUT


def _warn(msg: str) -> None:
    logger.warning(msg)
    print(f"  [LLM Warning] {msg}", flush=True)


def _is_math_or_boilerplate(text: str) -> bool:
    """Return True if `text` is boilerplate page chrome, pure math/symbols, or too short."""
    stripped = text.strip()
    if len(stripped) < MIN_TEXT_LENGTH:
        return True

    non_empty_lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if non_empty_lines and all(_BOILERPLATE_LINE_RE.match(ln) for ln in non_empty_lines):
        return True

    alpha_count = sum(1 for ch in stripped if ch.isalpha())
    if alpha_count < 5:
        return True

    if stripped.startswith("$") and stripped.endswith("$") and stripped.count(" ") < 10:
        return True

    math_hits = sum(1 for ch in stripped if ch in _MATH_CHARS)
    if math_hits >= 2:
        return True

    bracket_hits = sum(1 for ch in stripped if ch in "[]{}<>^_")
    if bracket_hits >= 4 and len(stripped.split()) < 16:
        return True

    return False


def _is_valid_length_ratio(original: str, corrected: str) -> bool:
    orig_len = len(original.strip())
    corr_len = len(corrected.strip())
    if orig_len == 0 or corr_len == 0:
        return False
    ratio = corr_len / orig_len
    return MIN_LENGTH_RATIO <= ratio <= MAX_LENGTH_RATIO


def _call_chat_completion(
    system_prompt: str,
    user_text: str,
    url: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
    temperature: float = 0.0,
) -> str:
    endpoint = _get_llm_url(url)
    model_name = _get_llm_model(model)
    timeout_s = _get_llm_timeout(timeout)
    req_timeout = (min(3.0, timeout_s), timeout_s) if timeout_s > 3.0 else timeout_s

    # Bound max_tokens safely for both Latin and UTF-8 Devanagari (~1 char/token),
    # while preventing short headers from rambling.
    max_tokens = max(48, min(1536, len(user_text) + 64))
    payload: dict[str, Any] = {
        "model": model_name,
        "temperature": float(temperature),
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
    }

    api_key = os.environ.get("LLM_CORRECTOR_API_KEY", "").strip()
    post_kwargs: dict[str, Any] = {"json": payload, "timeout": req_timeout}
    if api_key:
        post_kwargs["headers"] = {"Authorization": f"Bearer {api_key}"}

    resp = requests.post(endpoint, **post_kwargs)
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ValueError("LLM response missing choices[0]")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("LLM response missing message.content")
    return content


def _preserve_outer_whitespace(original: str, candidate: str) -> str:
    leading = original[: len(original) - len(original.lstrip())]
    trailing = original[len(original.rstrip()) :]
    return f"{leading}{candidate.strip()}{trailing}"


def _restore_leading_marker(original_stripped: str, candidate_stripped: str) -> str:
    head_match = _HEADING_PREFIX_RE.match(original_stripped)
    if head_match and not _HEADING_PREFIX_RE.match(candidate_stripped):
        candidate_stripped = f"{head_match.group(1)}{candidate_stripped}"

    orig_match = _LEADING_MARKER_RE.match(original_stripped)
    if orig_match and not _LEADING_MARKER_RE.match(candidate_stripped):
        candidate_stripped = f"{orig_match.group(0)}{candidate_stripped}"
    return candidate_stripped


def _is_mostly_all_caps(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 12:
        return False
    upper = sum(1 for ch in letters if ch.isupper())
    return (upper / len(letters)) >= 0.85


def _prepare_chunk_case(stripped: str) -> tuple[str, bool]:
    """Normalize ALL-CAPS Latin OCR prose to sentence case so small LLMs recognize typos."""
    if not _is_mostly_all_caps(stripped):
        return stripped, False
    # Lowercase while capitalizing sentence starts so BPE subwords match normal words cleanly.
    lowered = stripped.lower()
    cased = re.sub(r"(^|[.!?]\s+|^[•\-\*]\s+)([a-z])", lambda m: f"{m.group(1)}{m.group(2).upper()}", lowered)
    return cased, True


def _validate_candidate(
    original: str,
    candidate: str,
    *,
    restore_upper: bool = False,
    min_ratio: float = MIN_LENGTH_RATIO,
    max_ratio: float = MAX_LENGTH_RATIO,
    enforce_numbers: bool = True,
    same_language: bool = True,
    _outcome: dict[str, bool] | None = None,
) -> str:
    orig_stripped = original.strip()
    cand_stripped = candidate.strip()
    if restore_upper:
        cand_stripped = cand_stripped.upper()
    cand_stripped = _restore_leading_marker(orig_stripped, cand_stripped)

    ok, reason = validate_fidelity(
        orig_stripped,
        cand_stripped,
        min_ratio=min_ratio,
        max_ratio=max_ratio,
        check_numbers=enforce_numbers,
        same_language=same_language,
    )
    if not ok:
        if _outcome is not None:
            _outcome["rejected_ratio"] = True
        _warn(f"LLM OCR correction rejected ({reason}); keeping cleaned OCR text.")
        return original
    return _preserve_outer_whitespace(original, cand_stripped)


def _split_paragraphs_bounded(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split oversized prose text at paragraph boundaries into chunks <= `max_chars`."""
    paragraphs = [p for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    if not paragraphs:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0
    for para in paragraphs:
        sep = 2 if current else 0
        if current and (cur_len + sep + len(para)) > max_chars:
            chunks.append("\n\n".join(current))
            current = [para]
            cur_len = len(para)
        else:
            current.append(para)
            cur_len += sep + len(para)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _clip_context_tail(text: str | None, max_chars: int = 70) -> str:
    compact = " ".join(str(text or "").split())
    if len(compact) <= max_chars:
        return compact
    return compact[-max_chars:].lstrip()


def _clip_context_head(text: str | None, max_chars: int = 70) -> str:
    compact = " ".join(str(text or "").split())
    if len(compact) <= max_chars:
        return compact
    return compact[:max_chars].rstrip()


def _strip_echoed_prefix(orig_stripped: str, cand_stripped: str, context_before: str | None) -> str:
    """Remove accidentally repeated `context_before` tail if a small LLM echoed it."""
    if not context_before or not cand_stripped:
        return cand_stripped
    prev_clean = " ".join(context_before.split()).rstrip(".?!,;: ")
    if not prev_clean:
        return cand_stripped
    # Try matching the last 3..10 words of prev_clean at the start of cand_stripped
    prev_words = prev_clean.split()
    for n in range(min(10, len(prev_words)), 2, -1):
        suffix = " ".join(prev_words[-n:])
        if len(suffix) < 12:
            continue
        if cand_stripped.lower().startswith(suffix.lower()) and not orig_stripped.lower().startswith(suffix.lower()):
            trimmed = cand_stripped[len(suffix) :].lstrip(" .,;:-")
            if trimmed:
                return trimmed
    return cand_stripped


def _build_system_prompt(
    context_before: str | None = None,
    context_after: str | None = None,
    system_prompt_override: str | None = None,
) -> str:
    base_prompt = system_prompt_override or _SINGLE_BLOCK_SYSTEM_PROMPT
    prev_snip = _clip_context_tail(context_before)
    next_snip = _clip_context_head(context_after)
    if not prev_snip and not next_snip:
        return base_prompt

    lines = [
        base_prompt,
        "\nRead-only neighboring context (DO NOT repeat in output):",
    ]
    if prev_snip:
        lines.append(f'Previous: "{prev_snip}"')
    if next_snip:
        lines.append(f'Next: "{next_snip}"')
    return "\n".join(lines)


def _select_active_context(
    stripped: str,
    context_before: str | None,
    context_after: str | None,
) -> tuple[str | None, str | None]:
    """Attach neighbor context only when `stripped` looks incomplete/continuous and >= 45 chars."""
    if len(stripped) < 45:
        return None, None
    first_nonempty = stripped.lstrip()
    last_line = stripped.splitlines()[-1].strip() if stripped else ""
    need_before = bool(first_nonempty[:1].islower() or first_nonempty[:1] in ",;)]")
    need_after = bool(last_line and not last_line.endswith((".", "?", "!", ":", ";")))
    return (
        context_before if need_before else None,
        context_after if need_after else None,
    )


def _correct_single_chunk(
    chunk: str,
    *,
    url: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
    context_before: str | None = None,
    context_after: str | None = None,
    temperature: float = 0.0,
    min_ratio: float = MIN_LENGTH_RATIO,
    max_ratio: float = MAX_LENGTH_RATIO,
    enforce_numbers: bool = True,
    same_language: bool = True,
    system_prompt_override: str | None = None,
    _abort_on_transport_error: bool = False,
    _outcome: dict[str, bool] | None = None,
) -> str:
    stripped = chunk.strip()
    if _is_math_or_boilerplate(stripped):
        return chunk

    active_before, active_after = _select_active_context(stripped, context_before, context_after)
    prepared_input, is_all_caps = _prepare_chunk_case(stripped)
    system_prompt = _build_system_prompt(
        context_before=active_before,
        context_after=active_after,
        system_prompt_override=system_prompt_override,
    )
    try:
        candidate = _call_chat_completion(
            system_prompt,
            prepared_input,
            url=url,
            model=model,
            timeout=timeout,
            temperature=temperature,
        )
    except requests.exceptions.RequestException as exc:
        if _outcome is not None:
            _outcome["error"] = True
        _warn(f"LLM OCR correction server unreachable/failed ({exc}); keeping cleaned OCR text.")
        if _abort_on_transport_error:
            raise
        return chunk
    except Exception as exc:
        if _outcome is not None:
            _outcome["error"] = True
        _warn(f"LLM OCR correction failed ({exc}); keeping cleaned OCR text.")
        return chunk

    candidate = _strip_echoed_prefix(stripped, candidate.strip(), active_before)
    return _validate_candidate(
        chunk,
        candidate,
        restore_upper=is_all_caps,
        min_ratio=min_ratio,
        max_ratio=max_ratio,
        enforce_numbers=enforce_numbers,
        same_language=same_language,
        _outcome=_outcome,
    )


def correct_ocr_text(
    text: str,
    *,
    url: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
    context_before: str | None = None,
    context_after: str | None = None,
    temperature: float = 0.0,
    min_ratio: float = MIN_LENGTH_RATIO,
    max_ratio: float = MAX_LENGTH_RATIO,
    enforce_numbers: bool = True,
    same_language: bool = True,
    system_prompt_override: str | None = None,
    skip_preprocess: bool = False,
    _abort_on_transport_error: bool = False,
    _outcome: dict[str, bool] | None = None,
) -> str:
    """Fix OCR errors in a single string via a local OpenAI-compatible LLM, or fall back safely."""
    if not isinstance(text, str):
        return text
    cleaned_input = text if skip_preprocess else preprocess_ocr_text(text)
    stripped = cleaned_input.strip()
    if _is_math_or_boilerplate(stripped):
        return cleaned_input

    if len(stripped) <= MAX_CHUNK_CHARS:
        return _correct_single_chunk(
            cleaned_input,
            url=url,
            model=model,
            timeout=timeout,
            context_before=context_before,
            context_after=context_after,
            temperature=temperature,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
            enforce_numbers=enforce_numbers,
            same_language=same_language,
            system_prompt_override=system_prompt_override,
            _abort_on_transport_error=_abort_on_transport_error,
            _outcome=_outcome,
        )

    chunks = _split_paragraphs_bounded(stripped, max_chars=MAX_CHUNK_CHARS)
    if len(chunks) <= 1:
        return _correct_single_chunk(
            cleaned_input,
            url=url,
            model=model,
            timeout=timeout,
            context_before=context_before,
            context_after=context_after,
            temperature=temperature,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
            enforce_numbers=enforce_numbers,
            same_language=same_language,
            system_prompt_override=system_prompt_override,
            _abort_on_transport_error=_abort_on_transport_error,
            _outcome=_outcome,
        )

    corrected_parts: list[str] = []
    aborted = False
    total_chunks = len(chunks)
    for c_idx, chunk in enumerate(chunks):
        if aborted:
            corrected_parts.append(chunk)
            continue
        chunk_prev = corrected_parts[-1] if corrected_parts else context_before
        chunk_next = chunks[c_idx + 1] if (c_idx + 1) < total_chunks else context_after
        try:
            corrected_parts.append(
                _correct_single_chunk(
                    chunk,
                    url=url,
                    model=model,
                    timeout=timeout,
                    context_before=chunk_prev,
                    context_after=chunk_next,
                    temperature=temperature,
                    min_ratio=min_ratio,
                    max_ratio=max_ratio,
                    enforce_numbers=enforce_numbers,
                    same_language=same_language,
                    system_prompt_override=system_prompt_override,
                    _abort_on_transport_error=True,
                    _outcome=_outcome,
                )
            )
        except requests.exceptions.RequestException:
            if _abort_on_transport_error:
                raise
            aborted = True
            corrected_parts.append(chunk)
    return _preserve_outer_whitespace(cleaned_input, "\n\n".join(corrected_parts))


def correct_ocr_blocks(
    blocks: list[dict[str, Any]],
    *,
    url: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
    prev_page_tail: str | None = None,
    stats: dict[str, Any] | None = None,
    temperature: float = 0.0,
    min_ratio: float = MIN_LENGTH_RATIO,
    max_ratio: float = MAX_LENGTH_RATIO,
    enforce_numbers: bool = True,
    same_language: bool = True,
    system_prompt_override: str | None = None,
    skip_preprocess: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Apply LLM OCR post-correction to eligible prose regions on a page.

    Matches the region dictionary structure produced by `layout_sort.py`.
    Table, figure, boilerplate header, and math/formula blocks are left untouched.
    Passes read-only neighboring context from adjacent regions/chunks so sentences
    continuing across lines or boxes are understood accurately.
    """
    if not blocks:
        return blocks

    t_start = time.perf_counter()
    updated = [copy.deepcopy(b) for b in blocks]
    eligible: list[tuple[int, str]] = []
    skipped_here = 0
    for idx, block in enumerate(updated):
        if not isinstance(block, dict):
            continue
        if is_protected_table_or_media_block(block):
            skipped_here += 1
            continue
        btype = str(block.get("type") or "").strip().lower()
        if btype not in _CORRECTABLE_BLOCK_TYPES:
            skipped_here += 1
            continue
        content = block.get("content")
        if not isinstance(content, str):
            skipped_here += 1
            continue
        if not skip_preprocess:
            content = preprocess_ocr_text(content)
            block["content"] = content
        if _is_math_or_boilerplate(content):
            skipped_here += 1
            continue
        eligible.append((idx, content))

    if stats is not None:
        stats.setdefault("model", _get_llm_model(model))
        stats["skipped_blocks"] = int(stats.get("skipped_blocks", 0)) + skipped_here
        stats["eligible_blocks"] = int(stats.get("eligible_blocks", 0)) + len(eligible)

    if not eligible:
        return updated

    changed_count = 0
    rejected_count = 0
    error_count = 0
    total_eligible = len(eligible)
    for pos, (orig_idx, orig_content) in enumerate(eligible):
        prev_ctx = updated[eligible[pos - 1][0]]["content"] if pos > 0 else prev_page_tail
        next_ctx = eligible[pos + 1][1] if (pos + 1) < total_eligible else None
        outcome: dict[str, bool] = {"rejected_ratio": False, "error": False}
        if stats is not None:
            stats["attempted_blocks"] = int(stats.get("attempted_blocks", 0)) + 1
        try:
            fixed = correct_ocr_text(
                orig_content,
                url=url,
                model=model,
                timeout=timeout,
                context_before=prev_ctx,
                context_after=next_ctx,
                temperature=temperature,
                min_ratio=min_ratio,
                max_ratio=max_ratio,
                enforce_numbers=enforce_numbers,
                same_language=same_language,
                system_prompt_override=system_prompt_override,
                skip_preprocess=True,
                _abort_on_transport_error=True,
                _outcome=outcome,
            )
        except requests.exceptions.RequestException:
            error_count += 1
            if stats is not None:
                stats["error_blocks"] = int(stats.get("error_blocks", 0)) + 1
            if progress_callback is not None:
                try:
                    progress_callback(total_eligible, total_eligible)
                except Exception:
                    pass
            break

        if outcome["rejected_ratio"]:
            rejected_count += 1
            if stats is not None:
                stats["rejected_ratio_blocks"] = int(stats.get("rejected_ratio_blocks", 0)) + 1
        if outcome["error"]:
            error_count += 1
            if stats is not None:
                stats["error_blocks"] = int(stats.get("error_blocks", 0)) + 1

        if fixed != orig_content:
            changed_count += 1
            if stats is not None:
                stats["modified_blocks"] = int(stats.get("modified_blocks", 0)) + 1
        elif not outcome["rejected_ratio"] and not outcome["error"]:
            if stats is not None:
                stats["unchanged_blocks"] = int(stats.get("unchanged_blocks", 0)) + 1

        updated[orig_idx]["content"] = fixed
        if progress_callback is not None:
            try:
                progress_callback(pos + 1, total_eligible)
            except Exception:
                pass

    elapsed = time.perf_counter() - t_start
    if stats is not None:
        stats["correction_seconds"] = round(float(stats.get("correction_seconds", 0.0)) + elapsed, 3)
    print(
        f"  [LLM] Corrected {changed_count}/{len(eligible)} prose block(s) "
        f"(rejected={rejected_count}, errors={error_count}) "
        f"in {elapsed:.2f}s (model={_get_llm_model(model)})",
        flush=True,
    )
    return updated
