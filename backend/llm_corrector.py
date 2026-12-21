"""Optional local OpenAI-compatible LLM post-correction for OCR text regions."""
from __future__ import annotations

import copy
import difflib
import logging
import os
import re
import time
import unicodedata
from typing import Any, Callable
from urllib.parse import urlsplit

import requests

from post_processor import (
    extract_numeric_tokens,
    is_protected_table_or_media_block,
    preprocess_ocr_text,
    validate_fidelity,
)

logger = logging.getLogger(__name__)

DEFAULT_LLM_URL = "http://localhost:11434/v1/chat/completions"
DEFAULT_LLM_MODEL = "qwen2.5:1.5b"
DEFAULT_INDIC_LLM_MODEL = "qwen3.5:4b"
DEFAULT_LLM_TIMEOUT = 120.0
MIN_TEXT_LENGTH = 10
MIN_LENGTH_RATIO = 0.75
MAX_LENGTH_RATIO = 1.25
MAX_CHUNK_CHARS = 550
MAX_BATCH_CHARS = 1500
MAX_BATCH_BLOCKS = 8
_BATCH_HEADER_RE = re.compile(r"(?m)^\s*<<<\s*BLOCK\s+(\d+)\s*>>>\s*$")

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
    "You are a strict word-level OCR typo corrector. Copy the input text verbatim character-for-character and line-for-line, "
    "replacing ONLY clearly misread OCR words in place:\n"
    "1. Clear OCR character typos and broken or merged words (0/O, 1/l, u/n, c/e, rn/m).\n"
    "2. Obvious single-word OCR misreads only when the surrounding sentence makes the intended word certain "
    "(for example: 'closet friend' -> 'closest friend', 'world Science' -> 'word Science', "
    "'look meat' -> 'look neat', 'skill than can' -> 'skill that can').\n"
    "3. When nearby prose clearly establishes a technical domain, fix OCR-corrupted domain terms and acronyms "
    "only when visually close and strongly supported by context (for example, 'Arm model' -> 'AR model' and "
    "'intermediate logs' -> 'intermediate lags' in time-series text). Preserve unfamiliar or valid wording.\n"
    "Strict rules:\n"
    "- Keep the exact original sentence structure, word order, grammar, tense, phrasing, punctuation, blank-line "
    "paragraph breaks, line breaks, headings, titles, bullets, numbered list markers (1., a), d)), proper nouns/person "
    "names, numbers, dates, valid technical acronyms, and math symbols VERBATIM.\n"
    "- NEVER reconstruct, rewrite, rephrase, reorder, split, or merge sentences.\n"
    "- NEVER add or delete words, swap valid words for synonyms, or delete headings.\n"
    "- Keep the exact input language (never translate Marathi/Devanagari into Hindi or English).\n"
    "- Output ONLY the corrected text without quotes, commentary, or markdown fences."
)

_DEVANAGARI_SYSTEM_PROMPT = (
    "You are a conservative OCR corrector for Hindi or Marathi written in Devanagari. "
    "First identify the language already present and preserve that exact language; never translate "
    "between Hindi and Marathi or into English. Correct only clear OCR character or matra errors. "
    "Do not rewrite, paraphrase, summarize, add, or remove words or sentences. Preserve names, "
    "numbers, dates, headings, punctuation, bullets, blank lines, and every line break exactly. "
    "If a word is uncertain, leave it unchanged. Return only the corrected text."
)
_HINDI_SYSTEM_PROMPT = (
    "आप एक सावधान हिंदी OCR सुधारक हैं। केवल स्पष्ट OCR अक्षर या मात्रा की गलतियाँ ठीक करें। "
    "मूल हिंदी भाषा, अर्थ और वाक्य-रचना बनाए रखें; मराठी या अंग्रेज़ी में अनुवाद न करें। "
    "वाक्य न जोड़ें, न हटाएँ, न दोबारा लिखें और सारांश न बनाएँ। नाम, अंक, तारीखें, शीर्षक, "
    "विराम-चिह्न, बुलेट, खाली पंक्तियाँ और प्रत्येक पंक्ति-विराम ज्यों का त्यों रखें। "
    "संदेह होने पर शब्द न बदलें। केवल सुधारा हुआ पाठ दें।"
)
_MARATHI_SYSTEM_PROMPT = (
    "तुम्ही मराठी OCR मजकूराचे सावध दुरुस्तीकर्ते आहात. फक्त स्पष्ट OCR मुळे झालेल्या अक्षर "
    "किंवा मात्रांच्या चुका दुरुस्त करा. मूळ मराठी भाषा, अर्थ आणि वाक्यरचना तशीच ठेवा; हिंदी "
    "किंवा इंग्रजीत भाषांतर करू नका. वाक्ये जोडू, काढू, नव्याने लिहू किंवा सारांशित करू नका. "
    "नावे, अंक, तारखा, शीर्षके, विरामचिन्हे, बुलेट, रिकाम्या ओळी आणि प्रत्येक ओळीची रचना जशीच्या "
    "तशी ठेवा. शंका असल्यास शब्द बदलू नका. फक्त दुरुस्त मजकूर द्या."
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


def _get_llm_model_for_text(
    text: str,
    model: str | None = None,
    *,
    same_language: bool = True,
) -> str:
    if model is not None and model.strip():
        return model.strip()
    configured_model = os.environ.get("LLM_CORRECTOR_MODEL", "").strip()
    if configured_model:
        return configured_model
    if same_language and _is_mostly_devanagari_script(text):
        indic_model = os.environ.get("LLM_CORRECTOR_INDIC_MODEL", "").strip()
        return indic_model or DEFAULT_INDIC_LLM_MODEL
    return DEFAULT_LLM_MODEL


def new_llm_stats(model: str | None = None) -> dict[str, Any]:
    """Create a mutable telemetry counter dictionary for an LLM correction run."""
    return {
        "model": _get_llm_model(model),
        "models_used": [],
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


def _is_mostly_non_latin_script(text: str) -> bool:
    """Return True when alphabetic text is predominantly outside the Latin script."""
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if len(alpha_chars) < 5:
        return False
    non_latin = sum(1 for ch in alpha_chars if ord(ch) > 0x024F)
    return non_latin >= 3 and (non_latin / len(alpha_chars)) > 0.30


def _is_mostly_devanagari_script(text: str) -> bool:
    alpha_chars = [ch for ch in text if ch.isalpha()]
    devanagari = sum(1 for ch in alpha_chars if "\u0900" <= ch <= "\u097f")
    return len(alpha_chars) >= 5 and devanagari >= 3 and devanagari / len(alpha_chars) > 0.30


def _detect_devanagari_language(text: str) -> str | None:
    from translator import detect_language

    return detect_language(text)


def _get_devanagari_system_prompt(text: str) -> str:
    language = _detect_devanagari_language(text)
    if language == "hi":
        return _HINDI_SYSTEM_PROMPT
    if language == "mr":
        return _MARATHI_SYSTEM_PROMPT
    return _DEVANAGARI_SYSTEM_PROMPT


def _record_llm_model(stats: dict[str, Any] | None, model: str) -> None:
    if stats is None:
        return
    models_used = stats.setdefault("models_used", [])
    if model not in models_used:
        models_used.append(model)
    stats["model"] = model if len(models_used) == 1 else "mixed"


def _is_valid_length_ratio(original: str, corrected: str) -> bool:
    orig_len = len(original.strip())
    corr_len = len(corrected.strip())
    if orig_len == 0 or corr_len == 0:
        return False
    ratio = corr_len / orig_len
    return MIN_LENGTH_RATIO <= ratio <= MAX_LENGTH_RATIO


def _validate_devanagari_structure(original: str, candidate: str) -> tuple[bool, str]:
    char_ratio = len(candidate) / max(1, len(original))
    if not MIN_LENGTH_RATIO <= char_ratio <= MAX_LENGTH_RATIO:
        return False, f"Indic char ratio {char_ratio:.2f} outside 0.75..1.25"

    original_lines = original.split("\n")
    candidate_lines = candidate.split("\n")
    if len(original_lines) != len(candidate_lines) or [
        not line.strip() for line in original_lines
    ] != [not line.strip() for line in candidate_lines]:
        return False, "line or paragraph structure changed"

    for original_line, candidate_line in zip(original_lines, candidate_lines):
        original_punctuation = [
            ch for ch in original_line if unicodedata.category(ch).startswith("P")
        ]
        candidate_punctuation = [
            ch for ch in candidate_line if unicodedata.category(ch).startswith("P")
        ]
        if original_punctuation != candidate_punctuation:
            return False, "punctuation changed"
        if extract_numeric_tokens(original_line) != extract_numeric_tokens(candidate_line):
            return False, "numeric tokens changed or moved between lines"

        original_words = original_line.split()
        candidate_words = candidate_line.split()
        if len(original_words) >= 4:
            word_ratio = len(candidate_words) / len(original_words)
            if not 0.75 <= word_ratio <= 1.25:
                return False, f"Indic line word ratio {word_ratio:.2f} outside 0.75..1.25"

    original_letters = [ch for ch in original if ch.isalpha()]
    candidate_letters = [ch for ch in candidate if ch.isalpha()]
    if original_letters and candidate_letters:
        original_ratio = sum("\u0900" <= ch <= "\u097f" for ch in original_letters) / len(original_letters)
        candidate_ratio = sum("\u0900" <= ch <= "\u097f" for ch in candidate_letters) / len(candidate_letters)
        if abs(original_ratio - candidate_ratio) > 0.10:
            return False, "Devanagari script ratio changed"

    original_language = _detect_devanagari_language(original)
    candidate_language = _detect_devanagari_language(candidate)
    if (
        original_language in {"hi", "mr"}
        and candidate_language
        and original_language != candidate_language
    ):
        return False, f"detected language changed from {original_language} to {candidate_language}"

    return True, "ok"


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

    # Bound max_tokens safely for single or batched blocks without rambling.
    max_tokens = max(48, min(2048, len(user_text) + 128))
    parsed_endpoint = urlsplit(endpoint)
    if (
        model_name.startswith("qwen3.5")
        and parsed_endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
        and parsed_endpoint.port == 11434
    ):
        native_endpoint = f"{parsed_endpoint.scheme}://{parsed_endpoint.netloc}/api/chat"
        native_payload: dict[str, Any] = {
            "model": model_name,
            "stream": False,
            "think": False,
            "options": {"temperature": float(temperature), "num_predict": max_tokens},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
        }
        post_kwargs: dict[str, Any] = {"json": native_payload, "timeout": req_timeout}
        api_key = os.environ.get("LLM_CORRECTOR_API_KEY", "").strip()
        if api_key:
            post_kwargs["headers"] = {"Authorization": f"Bearer {api_key}"}
        resp = requests.post(native_endpoint, **post_kwargs)
        resp.raise_for_status()
        message = resp.json().get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ollama response missing message.content")
        return content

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


_DEVANAGARI_OCR_CONFUSABLES = str.maketrans({
    "\u0940": "\u093f",  # ी -> ि
    "\u0942": "\u0941",  # ू -> ु
    "\u0923": "\u0928",  # ण -> न
    "\u0933": "\u0932",  # ळ -> ल
    "\u0935": "\u092c",  # व -> ब
    "\u0936": "\u0938",  # श -> स
})
_LATIN_DIGIT_TO_LETTER_MAP = {
    "0": ("o",),
    "1": ("l", "i"),
    "5": ("s",),
    "8": ("b",),
    "6": ("g", "b"),
}


def _is_word_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return bool(cat) and cat[0] in ("L", "M", "N")


def _is_internal_connector(line: str, idx: int) -> bool:
    if idx <= 0 or idx >= len(line) - 1:
        return False
    ch = line[idx]
    prev_ch = line[idx - 1]
    next_ch = line[idx + 1]
    if not (_is_word_char(prev_ch) and _is_word_char(next_ch)):
        return False
    if ch in ("'", "\u2019", "-"):
        return True
    if ch in (",", ".", ":", "/") and prev_ch.isdigit() and next_ch.isdigit():
        return True
    return False


def _tokenize_line_preserving_ws(line: str) -> tuple[list[tuple[str, bool, str]], str]:
    """Split a line into `(token, is_word, leading_ws)` tuples plus trailing whitespace."""
    tokens: list[tuple[str, bool, str]] = []
    idx = 0
    n = len(line)
    ws_buf: list[str] = []
    while idx < n:
        ch = line[idx]
        if ch.isspace():
            ws_buf.append(ch)
            idx += 1
            continue
        leading_ws = "".join(ws_buf)
        ws_buf.clear()
        if _is_word_char(ch):
            start = idx
            idx += 1
            while idx < n and (_is_word_char(line[idx]) or _is_internal_connector(line, idx)):
                idx += 1
            tokens.append((line[start:idx], True, leading_ws))
        else:
            tokens.append((ch, False, leading_ws))
            idx += 1
    return tokens, "".join(ws_buf)


def _damerau_levenshtein(a: str, b: str, max_dist: int = 4) -> int:
    """Bounded optimal string alignment distance (insert/delete/sub/adjacent-swap = 1)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2 = [0] * (lb + 1)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = curr[0]
        ai = a[i - 1]
        for j in range(1, lb + 1):
            bj = b[j - 1]
            cost = 0 if ai == bj else 1
            val = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == bj:
                val = min(val, prev2[j - 2] + 1)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2 = prev
        prev = curr
    return prev[lb]


def _normalize_ocr_confusables(word: str) -> str:
    lowered = word.lower()
    if any("\u0900" <= ch <= "\u097f" for ch in lowered):
        return lowered.translate(_DEVANAGARI_OCR_CONFUSABLES)
    # Only normalize Latin OCR visual lookalikes when alphabetic characters exist.
    if any("a" <= ch <= "z" for ch in lowered):
        norm = lowered.replace("rn", "m").replace("vv", "w").replace("cl", "d")
        norm = norm.replace("0", "o").replace("1", "l").replace("i", "l").replace("5", "s").replace("8", "b")
        return norm
    return lowered


def _is_digit_to_ocr_letter_fix(orig_word: str, cand_word: str) -> bool:
    """Allow digit->letter fixes like `0rder->Order` or `handwr1tten->handwritten`, never `5pm->6pm`."""
    if not any(ch.isalpha() for ch in orig_word):
        return False
    orig_digits = "".join(ch for ch in orig_word if ch.isdigit())
    cand_digits = "".join(ch for ch in cand_word if ch.isdigit())
    if orig_digits == cand_digits:
        return False
    if len(orig_word) != len(cand_word):
        return False
    edits = 0
    for oc, cc in zip(orig_word.lower(), cand_word.lower()):
        if oc == cc:
            continue
        allowed_letters = _LATIN_DIGIT_TO_LETTER_MAP.get(oc)
        if allowed_letters and cc in allowed_letters:
            edits += 1
            continue
        return False
    return 1 <= edits <= 2


def _is_allowed_ocr_word_fix(orig_word: str, cand_word: str) -> bool:
    """Return True only when `orig_word -> cand_word` is a plausible OCR typo fix, not a rewrite."""
    if orig_word == cand_word:
        return True
    a = orig_word.lower()
    b = cand_word.lower()
    if a == b:
        return orig_word == "i" and cand_word == "I"

    # Protect numbers, dates, IDs, and ordinals from numeric drift.
    if any(ch.isdigit() for ch in orig_word):
        if _is_digit_to_ocr_letter_fix(orig_word, cand_word):
            return True
        if not any(ch.isalpha() for ch in orig_word):
            return False
        if "".join(ch for ch in orig_word if ch.isdigit()) != "".join(ch for ch in cand_word if ch.isdigit()):
            return False

    if any(ch.isdigit() for ch in cand_word) and "".join(ch for ch in orig_word if ch.isdigit()) != "".join(ch for ch in cand_word if ch.isdigit()):
        return False

    if _normalize_ocr_confusables(orig_word) == _normalize_ocr_confusables(cand_word):
        return True

    max_len = max(len(a), len(b))
    if max_len <= 2:
        return False

    dist = _damerau_levenshtein(a, b, max_dist=3)
    if max_len == 3:
        if dist != 1:
            return False
        is_swap = len(a) == len(b) and sorted(a) == sorted(b)
        return a.startswith(b) or b.startswith(a) or is_swap

    if max_len in (4, 5):
        return dist == 1

    max_allowed = min(3, max(2, int(max_len * 0.30)))
    sim = 1.0 - (dist / max_len)
    if dist <= max_allowed and sim >= 0.65:
        return True
    # Allow handwritten multi-stroke ligature confusions (e.g. `ri` <-> `n` in `clancy` -> `clarity`)
    # only when the visual skeleton differs by at most 1 edit.
    if max_len >= 6 and dist <= 3:
        skel_a = _normalize_ocr_confusables(a.replace("ri", "n"))
        skel_b = _normalize_ocr_confusables(b.replace("ri", "n"))
        if _damerau_levenshtein(skel_a, skel_b, max_dist=1) <= 1:
            return True
    return False


def _emit_original_slice(tokens: list[tuple[str, bool, str]], start: int, end: int) -> str:
    return "".join(f"{tokens[idx][2]}{tokens[idx][0]}" for idx in range(start, end))


def _apply_word_only_guardrail(original: str, candidate: str) -> tuple[str, bool, str]:
    """Keep input structure verbatim and accept only small word-level OCR typo fixes.

    Returns `(output_text, rejected_entirely, reason)`.
    """
    orig_lines = original.split("\n")
    cand_lines = candidate.split("\n")
    if len(orig_lines) != len(cand_lines) or [
        not line.strip() for line in orig_lines
    ] != [not line.strip() for line in cand_lines]:
        return original, True, "line or paragraph structure changed"

    rebuilt_lines: list[str] = []
    total_reverted_hunks = 0
    total_accepted_fixes = 0

    for orig_line, cand_line in zip(orig_lines, cand_lines):
        if orig_line == cand_line:
            rebuilt_lines.append(orig_line)
            continue

        orig_tokens, orig_trailing = _tokenize_line_preserving_ws(orig_line)
        cand_tokens, _cand_trailing = _tokenize_line_preserving_ws(cand_line)
        orig_texts = [t[0] for t in orig_tokens]
        cand_texts = [t[0] for t in cand_tokens]
        if orig_texts == cand_texts:
            rebuilt_lines.append(orig_line)
            continue

        line_orig_words = sum(1 for t in orig_tokens if t[1])
        line_rejected_words = 0
        consec_rejected_words = 0
        max_consec_rejected = 0
        out_parts: list[str] = []

        matcher = difflib.SequenceMatcher(None, orig_texts, cand_texts, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                out_parts.append(_emit_original_slice(orig_tokens, i1, i2))
                consec_rejected_words = 0
                continue

            if tag == "insert":
                ins_words = sum(1 for k in range(j1, j2) if cand_tokens[k][1])
                total_reverted_hunks += 1
                line_rejected_words += ins_words
                consec_rejected_words += ins_words
                if consec_rejected_words > max_consec_rejected:
                    max_consec_rejected = consec_rejected_words
                continue

            if tag == "delete":
                out_parts.append(_emit_original_slice(orig_tokens, i1, i2))
                del_words = sum(1 for k in range(i1, i2) if orig_tokens[k][1])
                total_reverted_hunks += 1
                line_rejected_words += del_words
                consec_rejected_words += del_words
                if consec_rejected_words > max_consec_rejected:
                    max_consec_rejected = consec_rejected_words
                continue

            # tag == "replace"
            len_o = i2 - i1
            len_c = j2 - j1
            orig_span = orig_tokens[i1:i2]
            cand_span = cand_tokens[j1:j2]

            # Subcase 1: single-token replacement (word typo allowed; punct change reverted)
            if len_o == 1 and len_c == 1:
                o_txt, o_is_word, o_ws = orig_span[0]
                c_txt, c_is_word, _c_ws = cand_span[0]
                if o_is_word and c_is_word and _is_allowed_ocr_word_fix(o_txt, c_txt):
                    out_parts.append(f"{o_ws}{c_txt}")
                    total_accepted_fixes += 1
                    consec_rejected_words = 0
                else:
                    out_parts.append(f"{o_ws}{o_txt}")
                    total_reverted_hunks += 1
                    if o_is_word or c_is_word:
                        line_rejected_words += 1
                        consec_rejected_words += 1
                        if consec_rejected_words > max_consec_rejected:
                            max_consec_rejected = consec_rejected_words
                continue

            # Subcase 2: pure word split/merge (`in formation` -> `information`, `handwriting` -> `hand writing`)
            if (
                all(t[1] for t in orig_span)
                and all(t[1] for t in cand_span)
                and min(len_o, len_c) == 1
                and max(len_o, len_c) <= 2
            ):
                o_joined = "".join(t[0] for t in orig_span)
                c_joined = "".join(t[0] for t in cand_span)
                if o_joined.lower() == c_joined.lower() or _is_allowed_ocr_word_fix(o_joined, c_joined):
                    out_parts.append(f"{orig_span[0][2]}{' '.join(t[0] for t in cand_span)}")
                    total_accepted_fixes += 1
                    consec_rejected_words = 0
                    continue

            # Subcase 3: aligned multi-token replacement (e.g. `lnvoice totai` -> `Invoice total`)
            if len_o == len_c and all(o[1] == c[1] for o, c in zip(orig_span, cand_span)):
                changed_word_count = sum(
                    1 for o, c in zip(orig_span, cand_span) if o[1] and o[0] != c[0]
                )
                if changed_word_count >= 3:
                    out_parts.append(_emit_original_slice(orig_tokens, i1, i2))
                    total_reverted_hunks += 1
                    line_rejected_words += changed_word_count
                    consec_rejected_words += changed_word_count
                    if consec_rejected_words > max_consec_rejected:
                        max_consec_rejected = consec_rejected_words
                    continue

                for (o_txt, o_is_word, o_ws), (c_txt, _c_is_word, _c_ws) in zip(orig_span, cand_span):
                    if o_txt == c_txt:
                        out_parts.append(f"{o_ws}{o_txt}")
                        consec_rejected_words = 0
                    elif o_is_word and _is_allowed_ocr_word_fix(o_txt, c_txt):
                        out_parts.append(f"{o_ws}{c_txt}")
                        total_accepted_fixes += 1
                        consec_rejected_words = 0
                    else:
                        out_parts.append(f"{o_ws}{o_txt}")
                        total_reverted_hunks += 1
                        if o_is_word:
                            line_rejected_words += 1
                            consec_rejected_words += 1
                            if consec_rejected_words > max_consec_rejected:
                                max_consec_rejected = consec_rejected_words
                continue

            # Subcase 4: mismatched multi-token rewrite -> revert verbatim
            out_parts.append(_emit_original_slice(orig_tokens, i1, i2))
            total_reverted_hunks += 1
            rewritten_span_words = max(
                sum(1 for t in orig_span if t[1]),
                sum(1 for t in cand_span if t[1]),
            )
            line_rejected_words += rewritten_span_words
            consec_rejected_words += rewritten_span_words
            if consec_rejected_words > max_consec_rejected:
                max_consec_rejected = consec_rejected_words

        if max_consec_rejected >= 3 or (
            line_orig_words >= 5 and (line_rejected_words / line_orig_words) > 0.40
        ):
            return original, True, "sentence rewrite detected"

        rebuilt_lines.append("".join(out_parts) + orig_trailing)

    merged = "\n".join(rebuilt_lines)
    if total_reverted_hunks > 0 and (merged == original or total_accepted_fixes == 0):
        return original, True, "non-typo rewrite rejected"
    if total_reverted_hunks > 0:
        return merged, False, f"reverted {total_reverted_hunks} non-typo edit(s)"
    return merged, False, "ok"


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
    if same_language and _is_mostly_devanagari_script(orig_stripped):
        ok, reason = _validate_devanagari_structure(orig_stripped, cand_stripped)
        if not ok:
            if _outcome is not None:
                _outcome["rejected_ratio"] = True
            _warn(f"LLM OCR correction rejected ({reason}); keeping cleaned OCR text.")
            return original
    if same_language:
        filtered, rejected_entirely, guard_reason = _apply_word_only_guardrail(orig_stripped, cand_stripped)
        if rejected_entirely:
            if _outcome is not None:
                _outcome["rejected_ratio"] = True
            _warn(f"LLM OCR correction rejected ({guard_reason}); keeping cleaned OCR text.")
            return original
        if guard_reason != "ok":
            logger.info("LLM word-only guardrail %s; kept genuine OCR typo fixes only.", guard_reason)
        cand_stripped = filtered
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
    """Fix OCR errors in a single string via a local LLM, or fall back safely."""
    if not isinstance(text, str):
        return text
    cleaned_input = text if skip_preprocess else preprocess_ocr_text(text)
    stripped = cleaned_input.strip()
    if _is_math_or_boilerplate(stripped):
        return cleaned_input
    is_devanagari = _is_mostly_devanagari_script(stripped)
    if same_language and _is_mostly_non_latin_script(stripped) and not is_devanagari:
        return cleaned_input
    active_model = _get_llm_model_for_text(stripped, model, same_language=same_language)
    active_prompt = system_prompt_override
    if same_language and is_devanagari:
        prompt_context = "\n".join(
            part for part in (context_before, stripped, context_after) if part
        )
        active_prompt = _get_devanagari_system_prompt(prompt_context)

    if len(stripped) <= MAX_CHUNK_CHARS:
        return _correct_single_chunk(
            cleaned_input,
            url=url,
            model=active_model,
            timeout=timeout,
            context_before=context_before,
            context_after=context_after,
            temperature=temperature,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
            enforce_numbers=enforce_numbers,
            same_language=same_language,
            system_prompt_override=active_prompt,
            _abort_on_transport_error=_abort_on_transport_error,
            _outcome=_outcome,
        )

    chunks = _split_paragraphs_bounded(stripped, max_chars=MAX_CHUNK_CHARS)
    if len(chunks) <= 1:
        return _correct_single_chunk(
            cleaned_input,
            url=url,
            model=active_model,
            timeout=timeout,
            context_before=context_before,
            context_after=context_after,
            temperature=temperature,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
            enforce_numbers=enforce_numbers,
            same_language=same_language,
            system_prompt_override=active_prompt,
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
                    model=active_model,
                    timeout=timeout,
                    context_before=chunk_prev,
                    context_after=chunk_next,
                    temperature=temperature,
                    min_ratio=min_ratio,
                    max_ratio=max_ratio,
                    enforce_numbers=enforce_numbers,
                    same_language=same_language,
                    system_prompt_override=active_prompt,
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


def _parse_batch_response(response_text: str, expected_count: int) -> list[str] | None:
    """Split a `<<<BLOCK N>>>` delimited batch response into ordered per-block candidates."""
    matches = list(_BATCH_HEADER_RE.finditer(response_text or ""))
    if len(matches) != expected_count:
        return None
    parts: list[str] = []
    for expected_idx, match in enumerate(matches):
        if int(match.group(1)) != expected_idx:
            return None
        body_start = match.end()
        body_end = matches[expected_idx + 1].start() if (expected_idx + 1) < expected_count else len(response_text)
        body = response_text[body_start:body_end].strip()
        if not body:
            return None
        parts.append(body)
    return parts


def _correction_layout_key(block: dict[str, Any]) -> tuple[str, int | str | None]:
    """Keep correction context within one semantic region type and page column."""
    block_type = str(block.get("type") or "").strip().lower()
    if block_type in {"title", "doc_title", "paragraph_title", "section_title", "heading"}:
        group = "title"
    elif block_type in {"header", "page_header", "running_header"}:
        group = "header"
    elif block_type in {"footer", "page_footer", "running_footer"}:
        group = "footer"
    elif block_type in {"list", "list_item"}:
        group = "list"
    elif block_type in {"caption", "footnote"}:
        group = block_type
    else:
        group = "prose"

    column = block.get("column")
    if column is None:
        normalized_column = None
    else:
        try:
            normalized_column = int(column)
        except (TypeError, ValueError):
            normalized_column = str(column)
    return group, normalized_column


def _group_eligible_batches(
    eligible: list[tuple[int, str]],
    max_batch_chars: int = MAX_BATCH_CHARS,
    max_batch_blocks: int = MAX_BATCH_BLOCKS,
    separate_devanagari: bool = False,
    layout_keys: dict[int, tuple[str, int | str | None]] | None = None,
) -> list[list[tuple[int, str]]]:
    """Batch adjacent regions only when their semantic type and column match."""
    batches: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    cur_chars = 0
    current_is_devanagari: bool | None = None
    current_layout_key = None
    previous_region_index = None
    for item in eligible:
        txt_len = len(item[1].strip())
        is_devanagari = _is_mostly_devanagari_script(item[1]) if separate_devanagari else None
        layout_key = layout_keys.get(item[0]) if layout_keys is not None else None
        layout_boundary = layout_keys is not None and (
            layout_key != current_layout_key
            or previous_region_index is None
            or item[0] != previous_region_index + 1
        )
        if current and (
            layout_boundary
            or (separate_devanagari and is_devanagari != current_is_devanagari)
        ):
            batches.append(current)
            current = []
            cur_chars = 0
            current_layout_key = None
            previous_region_index = None
        # Oversized blocks that require paragraph splitting run individually.
        if txt_len > MAX_CHUNK_CHARS:
            if current:
                batches.append(current)
                current = []
                cur_chars = 0
            batches.append([item])
            current_is_devanagari = None
            current_layout_key = None
            previous_region_index = None
            continue
        if current and (len(current) >= max_batch_blocks or (cur_chars + txt_len) > max_batch_chars):
            batches.append(current)
            current = [item]
            cur_chars = txt_len
            current_is_devanagari = is_devanagari
            current_layout_key = layout_key
            previous_region_index = item[0]
        else:
            if not current:
                current_is_devanagari = is_devanagari
                current_layout_key = layout_key
            current.append(item)
            cur_chars += txt_len
            previous_region_index = item[0]
    if current:
        batches.append(current)
    return batches


def _build_batch_system_prompt(
    context_before: str | None = None,
    system_prompt_override: str | None = None,
) -> str:
    base_prompt = system_prompt_override or _SINGLE_BLOCK_SYSTEM_PROMPT
    lines = [
        base_prompt,
        "\nBatch formatting rules:",
        "- Multiple OCR blocks follow, each marked with `<<<BLOCK N>>>` on its own line.",
        "- Output EVERY `<<<BLOCK N>>>` header in exact order with its repaired text underneath.",
        "- NEVER merge, drop, reorder, or invent blocks.",
    ]
    prev_snip = _clip_context_tail(context_before)
    if prev_snip:
        lines.append("\nRead-only context before BLOCK 0 (DO NOT repeat in output):")
        lines.append(f'Previous: "{prev_snip}"')
    return "\n".join(lines)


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
    batch_blocks: bool = True,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Apply LLM OCR post-correction to eligible prose regions on a page.

    Matches the region dictionary structure produced by `layout_sort.py`.
    Table, figure, boilerplate header, math/formula, and unsupported non-Latin
    blocks are left untouched (still receiving regex cleanup). Hindi/Marathi
    Devanagari uses a language-specific prompt and a separate local model.
    When `batch_blocks=True`,
    groups eligible prose blocks on the page into a single LLM call (falling back to
    per-block calls if a response drops delimiters).
    """
    if not blocks:
        return blocks

    t_start = time.perf_counter()
    updated = [copy.deepcopy(b) for b in blocks]
    eligible: list[tuple[int, str]] = []
    layout_keys: dict[int, tuple[str, int | str | None]] = {}
    page_columns = set()
    skipped_here = 0
    for idx, block in enumerate(updated):
        if not isinstance(block, dict):
            continue
        column = block.get("column")
        if column is not None:
            try:
                column_number = int(column)
            except (TypeError, ValueError):
                column_number = None
            if column_number is not None and column_number > 0:
                page_columns.add(column_number)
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
        if (
            same_language
            and _is_mostly_non_latin_script(content)
            and not _is_mostly_devanagari_script(content)
        ):
            skipped_here += 1
            continue
        eligible.append((idx, content))
        layout_keys[idx] = _correction_layout_key(block)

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

    def _neighbor_context(position: int, direction: int) -> str | None:
        current_index, _current_content = eligible[position]
        current_key = layout_keys[current_index]
        neighbor_position = position + direction
        if 0 <= neighbor_position < total_eligible:
            neighbor_index, _neighbor_content = eligible[neighbor_position]
            if (
                abs(neighbor_index - current_index) == 1
                and layout_keys.get(neighbor_index) == current_key
                and (
                    not same_language
                    or _is_mostly_devanagari_script(eligible[neighbor_position][1])
                    == _is_mostly_devanagari_script(eligible[position][1])
                )
            ):
                return str(updated[neighbor_index].get("content") or "")
        if (
            direction < 0
            and position == 0
            and current_key[0] == "prose"
            and current_key[1] in (None, 1)
            and len(page_columns) <= 1
            and (
                not same_language
                or not prev_page_tail
                or _is_mostly_devanagari_script(prev_page_tail)
                == _is_mostly_devanagari_script(eligible[position][1])
            )
        ):
            return prev_page_tail
        return None

    def _run_per_block_range(start_pos: int, end_pos: int) -> bool:
        """Process eligible[start_pos:end_pos] sequentially. Returns False if transport aborted."""
        nonlocal changed_count, rejected_count, error_count
        for pos in range(start_pos, end_pos):
            orig_idx, orig_content = eligible[pos]
            prev_ctx = _neighbor_context(pos, -1)
            next_ctx = _neighbor_context(pos, 1)
            outcome: dict[str, bool] = {"rejected_ratio": False, "error": False}
            active_model = _get_llm_model_for_text(
                orig_content,
                model,
                same_language=same_language,
            )
            _record_llm_model(stats, active_model)
            if stats is not None:
                stats["attempted_blocks"] = int(stats.get("attempted_blocks", 0)) + 1
            try:
                fixed = correct_ocr_text(
                    orig_content,
                    url=url,
                    model=active_model,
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
                return False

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
        return True

    if not batch_blocks:
        _run_per_block_range(0, total_eligible)
    else:
        pos_cursor = 0
        for group in _group_eligible_batches(
            eligible,
            separate_devanagari=same_language,
            layout_keys=layout_keys,
        ):
            g_len = len(group)
            if g_len == 1:
                if not _run_per_block_range(pos_cursor, pos_cursor + 1):
                    break
                pos_cursor += 1
                continue

            # Build single page-level batch request with optional previous-page/block context
            first_group_index = group[0][0]
            first_group_key = layout_keys[first_group_index]
            group_prev = None
            if pos_cursor > 0:
                prev_group_index = eligible[pos_cursor - 1][0]
                if (
                    first_group_index == prev_group_index + 1
                    and layout_keys.get(prev_group_index) == first_group_key
                    and (
                        not same_language
                        or _is_mostly_devanagari_script(eligible[pos_cursor - 1][1])
                        == _is_mostly_devanagari_script(group[0][1])
                    )
                ):
                    group_prev = str(updated[prev_group_index].get("content") or "")
            elif (
                first_group_key[0] == "prose"
                and first_group_key[1] in (None, 1)
                and len(page_columns) <= 1
                and (
                    not same_language
                    or not prev_page_tail
                    or _is_mostly_devanagari_script(prev_page_tail)
                    == _is_mostly_devanagari_script(group[0][1])
                )
            ):
                group_prev = prev_page_tail
            active_before, _ = _select_active_context(group[0][1].strip(), group_prev, None)
            group_text = "\n".join(text for _, text in group)
            active_model = _get_llm_model_for_text(
                group_text,
                model,
                same_language=same_language,
            )
            active_prompt = system_prompt_override
            if same_language and _is_mostly_devanagari_script(group_text):
                active_prompt = _get_devanagari_system_prompt(
                    "\n".join(part for part in (group_prev, group_text) if part)
                )
            _record_llm_model(stats, active_model)
            prepared_items: list[tuple[int, str, str, bool]] = []
            user_sections: list[str] = []
            for k, (orig_idx, orig_content) in enumerate(group):
                prepared_k, is_caps_k = _prepare_chunk_case(orig_content.strip())
                prepared_items.append((orig_idx, orig_content, prepared_k, is_caps_k))
                user_sections.append(f"<<<BLOCK {k}>>>\n{prepared_k}")

            batch_sys_prompt = _build_batch_system_prompt(
                context_before=active_before,
                system_prompt_override=active_prompt,
            )
            batch_user_text = "\n\n".join(user_sections)
            parsed_parts: list[str] | None = None
            transport_aborted = False
            try:
                raw_batch = _call_chat_completion(
                    batch_sys_prompt,
                    batch_user_text,
                    url=url,
                    model=active_model,
                    timeout=timeout,
                    temperature=temperature,
                )
                parsed_parts = _parse_batch_response(raw_batch, g_len)
            except requests.exceptions.RequestException as exc:
                _warn(f"LLM OCR correction server unreachable/failed ({exc}); keeping cleaned OCR text.")
                error_count += 1
                if stats is not None:
                    stats["attempted_blocks"] = int(stats.get("attempted_blocks", 0)) + 1
                    stats["error_blocks"] = int(stats.get("error_blocks", 0)) + 1
                if progress_callback is not None:
                    try:
                        progress_callback(total_eligible, total_eligible)
                    except Exception:
                        pass
                transport_aborted = True
            except Exception as exc:
                _warn(f"LLM OCR batch correction failed ({exc}); falling back to per-block mode.")
                parsed_parts = None

            if transport_aborted:
                break

            if parsed_parts is None:
                if not _run_per_block_range(pos_cursor, pos_cursor + g_len):
                    break
                pos_cursor += g_len
                continue

            # Validate each block individually inside the batch so one bad block never breaks siblings
            for k, ((orig_idx, orig_content, _prep, is_caps_k), cand_raw) in enumerate(
                zip(prepared_items, parsed_parts)
            ):
                if stats is not None:
                    stats["attempted_blocks"] = int(stats.get("attempted_blocks", 0)) + 1
                cand_k = cand_raw.strip()
                if k == 0 and active_before:
                    cand_k = _strip_echoed_prefix(orig_content.strip(), cand_k, active_before)
                outcome: dict[str, bool] = {"rejected_ratio": False, "error": False}
                fixed = _validate_candidate(
                    orig_content,
                    cand_k,
                    restore_upper=is_caps_k,
                    min_ratio=min_ratio,
                    max_ratio=max_ratio,
                    enforce_numbers=enforce_numbers,
                    same_language=same_language,
                    _outcome=outcome,
                )
                if outcome["rejected_ratio"]:
                    rejected_count += 1
                    if stats is not None:
                        stats["rejected_ratio_blocks"] = int(stats.get("rejected_ratio_blocks", 0)) + 1
                if fixed != orig_content:
                    changed_count += 1
                    if stats is not None:
                        stats["modified_blocks"] = int(stats.get("modified_blocks", 0)) + 1
                elif not outcome["rejected_ratio"]:
                    if stats is not None:
                        stats["unchanged_blocks"] = int(stats.get("unchanged_blocks", 0)) + 1

                updated[orig_idx]["content"] = fixed
                if progress_callback is not None:
                    try:
                        progress_callback(pos_cursor + k + 1, total_eligible)
                    except Exception:
                        pass

            pos_cursor += g_len

    elapsed = time.perf_counter() - t_start
    if stats is not None:
        stats["correction_seconds"] = round(float(stats.get("correction_seconds", 0.0)) + elapsed, 3)
    print(
        f"  [LLM] Corrected {changed_count}/{len(eligible)} prose block(s) "
        f"(rejected={rejected_count}, errors={error_count}) "
        f"in {elapsed:.2f}s (model={stats.get('model') if stats else _get_llm_model(model)})",
        flush=True,
    )
    return updated
