"""Modular, fault-tolerant OCR post-processing & fidelity validation layer.

Provides:
- `preprocess_ocr_text(text)`: fast (<1ms) deterministic regex cleanup for
  broken line-wrap hyphens, trailing syllable echoes, stray symbols, false
  punctuation spaces, and inconsistent bullet markers while leaving tables,
  formulas, and code untouched.
- `validate_fidelity(original, candidate)`: deterministic validator checking
  length bounds and numeric/date/currency/ID token preservation.
- `repair_and_translate_blocks(blocks, target_lang=None, use_llm=True, ...)`:
  structure-aware chunked repair (via local Ollama / OpenAI-compatible endpoint)
  with table protection, timeout fallback, optional single-pass or offline
  `translator.py` translation, and progress callbacks.
"""
from __future__ import annotations

import copy
import re
from typing import Any, Callable, Optional

DEFAULT_FIDELITY_MIN_RATIO = 0.70
DEFAULT_FIDELITY_MAX_RATIO = 1.35

_POST_PROCESS_REPAIR_PROMPT = (
    "You are a strict word-level OCR typo corrector. Copy the input text verbatim character-for-character and line-for-line, "
    "replacing ONLY clearly misread OCR words in place:\n"
    "1. Fix character typos (0/O, 1/l, u/n, c/e, rn/m) and broken/merged OCR words.\n"
    "2. Fix obvious single-word OCR misreads only when the surrounding sentence makes the intended word certain "
    "(e.g. 'world Science' -> 'word Science', 'look meat' -> 'look neat', 'skill than can' -> 'skill that can', "
    "'closet friend' -> 'closest friend').\n"
    "3. When nearby prose clearly establishes a technical domain, fix OCR-corrupted domain terms and acronyms "
    "only when visually close and strongly supported by context. For time-series text, recognize ACF, PACF, "
    "AR/MA models, and lag/lagged values (for example, 'Arm model' -> 'AR model' and "
    "'intermediate logs' -> 'intermediate lags'). Preserve valid or unfamiliar technical wording rather than guessing.\n"
    "Strict preservation rules:\n"
    "- Keep the exact original sentence structure, word order, grammar, tense, phrasing, punctuation, line breaks, "
    "blank-line paragraphs, headings, bullets, numbered markers (1., a)), numbers, dates, currency amounts, IDs, "
    "URLs, proper nouns, valid technical acronyms, and math symbols VERBATIM.\n"
    "- NEVER reconstruct, rewrite, rephrase, reorder, split, or merge sentences.\n"
    "- NEVER add or delete words, replace valid words with synonyms, summarize, or drop headings.\n"
    "- Keep the exact input language (never translate Marathi/Devanagari into Hindi or English).\n"
    "- Output ONLY the corrected text without commentary, quotes, or markdown fences."
)

_SINGLE_PASS_CLEAN_TRANSLATE_PROMPT_TMPL = (
    "You are an expert OCR restorer and natural {target_language} translator.\n"
    "In ONE pass, silently fix corrupted OCR words/typos from the source text using context "
    "(e.g. broken syllables, misread English tokens, false sentence breaks) and translate the repaired meaning "
    "naturally and idiomatically into {target_language}.\n"
    "Rules:\n"
    "- Preserve technical/scientific terms accurately and keep proper nouns, numbers, dates, currencies, "
    "IDs, markdown `#` headings, paragraph breaks, bullets, and numbered markers intact.\n"
    "- Never translate corrupted OCR tokens literally word-for-word.\n"
    "- Output ONLY the clean translated {target_language} text without commentary or fences."
)

_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_HTML_TABLE_RE = re.compile(r"<table\b", re.IGNORECASE)
_URL_SCHEME_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_LATEX_INLINE_RE = re.compile(r"\$[^$\n]{1,120}\$")
_STANDALONE_LATEX_SYMBOLS: dict[str, str] = {
    "blacktriangleright": "▸",
    "triangleright": "▷",
    "blacktriangleleft": "◂",
    "triangleleft": "◁",
    "blacktriangle": "▴",
    "triangle": "△",
    "triangledown": "▽",
    "blacktriangledown": "▾",
    "bullet": "•",
    "cdot": "·",
    "circ": "○",
    "star": "★",
    "ast": "*",
    "diamond": "◇",
    "blacklozenge": "◆",
    "square": "□",
    "blacksquare": "■",
    "rightarrow": "→",
    "to": "→",
    "Rightarrow": "⇒",
    "longrightarrow": "→",
    "Longrightarrow": "⇒",
    "leftarrow": "←",
    "Leftarrow": "⇐",
    "leftrightarrow": "↔",
    "Leftrightarrow": "⇔",
    "checkmark": "✓",
    "times": "×",
    "div": "÷",
    "pm": "±",
    "geq": "≥",
    "ge": "≥",
    "leq": "≤",
    "le": "≤",
    "neq": "≠",
    "ne": "≠",
    "approx": "≈",
    "infty": "∞",
    "degree": "°",
}
_LATEX_SYMBOL_NAMES = "|".join(sorted(_STANDALONE_LATEX_SYMBOLS, key=len, reverse=True))
_LATEX_WRAPPED_SYMBOL_RE = re.compile(
    rf"\$\s*\\({_LATEX_SYMBOL_NAMES})\s*\$"
)
_BARE_LATEX_BULLET_RE = re.compile(
    rf"(?:(?<=\s)|^)\\({_LATEX_SYMBOL_NAMES})(?=\s|$)"
)
_BROKEN_HYPHEN_RE = re.compile(r"([A-Za-z]{2,})-\s*\r?\n+\s*([a-z]{1,})")
_COMMON_LINE_CONTINUATIONS = frozenset({
    "and", "for", "from", "into", "known", "of", "on", "or", "the", "time",
    "to", "with", "world",
})
_ECHO_SYLLABLE_RE = re.compile(r"\b([A-Za-z]{4,})\s+-([a-z]{1,4})\b")
_STRAY_PIPE_EDGE_RE = re.compile(r"(?:(?<=\s)|^)[|~^]+(?=\s|$)")
_WORD_ATTACHED_NOISE_RE = re.compile(r"(?:(?<=\s)|^)[\^~]+(?=[A-Za-z])|(?<=[A-Za-z.,!?])[\^~]+(?=\s|$)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"(?<=[A-Za-z0-9\)\]])[ \t]+([,.;!?])(?=\s|$|[A-Za-z])")
_BULLET_LINE_RE = re.compile(r"^([ \t]*)(?:[•·▪◦●►*]|\bo(?=[ \t]+[A-Z0-9])|-(?=[ \t]+[A-Za-z]))[ \t]+")
_MD_ITALIC_START_RE = re.compile(r"^[ \t]*\*[^\s*].*\*")
_NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z])\d+(?:[.,:/-]\d+)*(?![A-Za-z])")


def _looks_like_markdown_table(text: str) -> bool:
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    pipe_lines = sum(1 for ln in lines if _TABLE_LINE_RE.match(ln))
    return pipe_lines >= 2


def is_protected_table_or_media_block(block: dict[str, Any]) -> bool:
    """Return True if a block represents a table or figure that must keep structural delimiters."""
    if not isinstance(block, dict):
        return True
    btype = str(block.get("type") or "").strip().lower()
    if btype in {"table", "figure"}:
        return True
    if block.get("table_html") or block.get("table_data"):
        return True
    content = str(block.get("content") or "")
    if _HTML_TABLE_RE.search(content) or _looks_like_markdown_table(content):
        return True
    return False


def _strip_echo(match: re.Match[str]) -> str:
    word, echo = match.group(1), match.group(2)
    # Strip trailing syllable repetition (`phenomena -na` -> `phenomena`) only when tail matches word end.
    if len(echo) >= 2 and word.lower().endswith(echo.lower()):
        return word
    return match.group(0)


def _clean_single_prose_line(line: str) -> str:
    if not line.strip() or _TABLE_LINE_RE.match(line):
        return line

    # Replace standalone LaTeX symbol markers (e.g. `$\blacktriangleright$`, `$\rightarrow$`)
    # with their exact Unicode equivalents BEFORE masking real math formulas (`$^{2}$`, `$x^2$`).
    def _replace_symbol(m: re.Match[str]) -> str:
        return _STANDALONE_LATEX_SYMBOLS.get(m.group(1), m.group(0))

    work = _LATEX_WRAPPED_SYMBOL_RE.sub(_replace_symbol, line)
    work = _BARE_LATEX_BULLET_RE.sub(_replace_symbol, work)

    # Mask URLs and remaining inline LaTeX math (`$^{2}$`, `$x^2$`) so stray symbol stripping never touches them.
    protected: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        idx = len(protected)
        protected.append(m.group(0))
        return f"\x00P{idx}\x00"

    work = _URL_SCHEME_RE.sub(_stash, work)
    work = _LATEX_INLINE_RE.sub(_stash, work)

    work = _ECHO_SYLLABLE_RE.sub(_strip_echo, work)
    work = _STRAY_PIPE_EDGE_RE.sub(" ", work)
    work = _WORD_ATTACHED_NOISE_RE.sub("", work)
    work = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", work)

    if not _MD_ITALIC_START_RE.match(work) and not work.lstrip().startswith("#"):
        work = _BULLET_LINE_RE.sub(r"\1• ", work)

    work = re.sub(r"[ \t]{2,}", " ", work)
    work = re.sub(r"[ \t]+$", "", work)

    for idx, original_span in enumerate(protected):
        work = work.replace(f"\x00P{idx}\x00", original_span)
    return work


_LATIN_LIGATURES = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
    "\u200b": "",
    "\ufeff": "",
})
_DEVANAGARI_DETACHED_MARK_RE = re.compile(r"([\u0900-\u097f])[ \t]+([\u0901-\u0903\u093a-\u094f\u0951-\u0957\u0962-\u0963])")
_DEVANAGARI_PIPE_DANDA_RE = re.compile(r"([\u0900-\u097f])\|(?=\s|$)")


def preprocess_ocr_text(text: str) -> str:
    """Fast deterministic regex cleanup for noisy OCR prose (<1ms, zero external calls).

    Fixes:
    - Unicode NFC normalization, English ligatures (`ﬁ`/`ﬂ`/`ﬀ`), zero-width chars
    - Detached Devanagari vowel matras/halants and trailing `|` mistaken for danda `।`
    - Line-wrap hyphens (`phenome-\\nna` -> `phenomena`)
    - Trailing syllable echoes (`phenomena -na` -> `phenomena`)
    - Stray OCR symbols (`|`, `~`, `^`) outside formulas, URLs, and Markdown/HTML tables
    - False spaces before punctuation (`word , next` -> `word, next`)
    - Inconsistent bullet prefixes (`* item`, `· item`, `▪ item` -> `• item`)
    """
    if not isinstance(text, str) or not text:
        return text
    if _HTML_TABLE_RE.search(text) or _looks_like_markdown_table(text):
        return text

    import unicodedata

    leading = text[: len(text) - len(text.lstrip())]
    trailing = text[len(text.rstrip()) :]
    core = unicodedata.normalize("NFC", text.strip().translate(_LATIN_LIGATURES))
    if not core:
        return text
    core = _DEVANAGARI_DETACHED_MARK_RE.sub(r"\1\2", core)
    core = _DEVANAGARI_PIPE_DANDA_RE.sub(r"\1।", core)

    # 1. Rejoin likely OCR line-wrap hyphenation, but preserve common standalone
    # continuations and ordinary compound words such as "well-known".
    def _rejoin_broken_hyphen(match: re.Match[str]) -> str:
        prefix = match.group(1)
        continuation = match.group(2)
        if continuation.lower() in _COMMON_LINE_CONTINUATIONS:
            return match.group(0)
        if len(continuation) >= 5:
            return match.group(0)
        return f"{prefix}{continuation}"

    core = _BROKEN_HYPHEN_RE.sub(_rejoin_broken_hyphen, core)

    # 2. Preserve paragraph breaks (`\n\n`) while cleaning each line cleanly.
    cleaned_lines = [_clean_single_prose_line(ln) for ln in core.splitlines()]
    rebuilt = "\n".join(cleaned_lines)
    rebuilt = re.sub(r"\n{3,}", "\n\n", rebuilt).strip()
    return f"{leading}{rebuilt}{trailing}" if rebuilt else text


def extract_numeric_tokens(text: str) -> list[str]:
    """Extract normalized standalone numbers, dates, currencies, and digit IDs from text."""
    tokens: list[str] = []
    for raw in _NUMERIC_TOKEN_RE.findall(str(text or "")):
        norm = raw.replace(",", "")
        tokens.append(norm)
    return tokens


def validate_fidelity(
    original: str,
    candidate: str,
    *,
    min_ratio: float = DEFAULT_FIDELITY_MIN_RATIO,
    max_ratio: float = DEFAULT_FIDELITY_MAX_RATIO,
    check_numbers: bool = True,
    same_language: bool = True,
) -> tuple[bool, str]:
    """Deterministically verify that LLM output did not truncate, summarize, or drift numbers."""
    orig_s = str(original or "").strip()
    cand_s = str(candidate or "").strip()
    if not orig_s:
        return True, "empty"
    if not cand_s:
        return False, "empty LLM candidate"

    if same_language:
        char_ratio = len(cand_s) / max(1, len(orig_s))
        if not (min_ratio <= char_ratio <= max_ratio):
            return False, f"char length ratio {char_ratio:.2f} outside {min_ratio:.2f}..{max_ratio:.2f}"

        orig_words = orig_s.split()
        cand_words = cand_s.split()
        if len(orig_words) >= 6:
            word_ratio = len(cand_words) / len(orig_words)
            if not (0.60 <= word_ratio <= 1.50):
                return False, f"word ratio {word_ratio:.2f} outside 0.60..1.50"

    if check_numbers:
        orig_nums = extract_numeric_tokens(orig_s)
        if orig_nums:
            cand_nums = extract_numeric_tokens(cand_s)
            cand_pool = list(cand_nums)
            for tok in orig_nums:
                if tok in cand_pool:
                    cand_pool.remove(tok)
                else:
                    return False, f"numeric token '{tok}' dropped or altered"

    return True, "ok"


def _emit_progress(
    callback: Optional[Callable[[int, int], None]],
    done: int,
    total: int,
) -> None:
    if callback is not None:
        try:
            callback(done, total)
        except Exception:
            pass


def _translate_blocks_offline(
    blocks: list[dict[str, Any]],
    target_lang: str,
    source_lang: str = "auto",
) -> list[dict[str, Any]]:
    """Translate text and table blocks cleanly via offline `translator.py` without touching layout."""
    from translator import _translate_table_region, detect_language, normalize_lang_code, translate_batch

    tgt_norm = normalize_lang_code(target_lang)
    src_norm = normalize_lang_code(source_lang)
    if not tgt_norm or tgt_norm == "auto":
        return blocks

    if src_norm == "auto":
        samples = [
            str(b.get("content") or "").strip()
            for b in blocks
            if isinstance(b, dict) and not is_protected_table_or_media_block(b) and str(b.get("content") or "").strip()
        ]
        src_norm = detect_language("\n".join(samples)) or "en"

    if src_norm == tgt_norm:
        return blocks

    out = [copy.deepcopy(b) for b in blocks]
    prose_entries: list[tuple[dict[str, Any], str]] = []
    memo: dict[tuple[str, str, str], str] = {}

    for block in out:
        if not isinstance(block, dict):
            continue
        rtype = str(block.get("type") or "text").strip().lower()
        if rtype == "table" or block.get("table_html") or block.get("table_data"):
            _translate_table_region(block, src_norm, tgt_norm, cache=memo)
            continue
        if rtype == "figure":
            continue
        txt = str(block.get("content") or "")
        if txt.strip():
            block.setdefault("original_content", txt)
            prose_entries.append((block, txt))

    if prose_entries:
        translated_list, _, _ = translate_batch(
            [txt for _, txt in prose_entries],
            target_language=tgt_norm,
            source_language=src_norm,
            cache=memo,
        )
        for (block, _orig), new_txt in zip(prose_entries, translated_list):
            block["content"] = new_txt

    return out


def repair_and_translate_blocks(
    blocks: list[dict[str, Any]],
    target_lang: Optional[str] = None,
    use_llm: bool = True,
    *,
    use_llm_for_translation: bool = False,
    source_lang: str = "auto",
    url: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
    temperature: float = 0.0,
    prev_page_tail: str | None = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    stats: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run deterministic OCR regex cleanup, optional fidelity-guarded LLM repair, and optional translation.

    Protected table blocks (`type == 'table'`, HTML tables, Markdown pipe grids) and figures
    never pass through prose LLM rewriting, preventing row/column corruption.
    If the local LLM server is unreachable, times out, or fails `validate_fidelity()`, each
    block gracefully falls back to regex-cleaned text (`preprocess_ocr_text`).
    """
    if not blocks:
        return blocks

    import llm_corrector

    updated = [copy.deepcopy(b) for b in blocks]
    eligible_indices: list[int] = []
    skipped_here = 0

    for idx, block in enumerate(updated):
        if not isinstance(block, dict):
            continue
        if is_protected_table_or_media_block(block):
            skipped_here += 1
            continue
        btype = str(block.get("type") or "text").strip().lower()
        if btype not in llm_corrector._CORRECTABLE_BLOCK_TYPES:
            skipped_here += 1
            continue
        raw_content = block.get("content")
        if not isinstance(raw_content, str) or not raw_content.strip():
            skipped_here += 1
            continue

        # Always apply deterministic fast regex cleanup on eligible OCR prose blocks.
        regex_clean = preprocess_ocr_text(raw_content)
        block["content"] = regex_clean
        if llm_corrector._is_math_or_boilerplate(regex_clean):
            skipped_here += 1
            continue
        eligible_indices.append(idx)

    total_steps = max(1, len(eligible_indices) + (1 if target_lang else 0))

    if use_llm and eligible_indices:
        single_pass_lang = target_lang if (use_llm_for_translation and target_lang) else None
        system_prompt_override = (
            _SINGLE_PASS_CLEAN_TRANSLATE_PROMPT_TMPL.format(target_language=single_pass_lang)
            if single_pass_lang
            else _POST_PROCESS_REPAIR_PROMPT
        )
        updated = llm_corrector.correct_ocr_blocks(
            updated,
            url=url,
            model=model,
            timeout=timeout,
            prev_page_tail=prev_page_tail,
            stats=stats,
            temperature=temperature,
            min_ratio=DEFAULT_FIDELITY_MIN_RATIO,
            max_ratio=DEFAULT_FIDELITY_MAX_RATIO,
            enforce_numbers=True,
            same_language=single_pass_lang is None,
            system_prompt_override=system_prompt_override,
            skip_preprocess=True,
            progress_callback=(
                (lambda done, _tot: _emit_progress(progress_callback, done, total_steps))
                if progress_callback is not None
                else None
            ),
        )
        if single_pass_lang:
            llm_failed = bool(stats and stats.get("error_blocks", 0) > 0)
            if not llm_failed:
                _emit_progress(progress_callback, total_steps, total_steps)
                return updated
            # Fall back cleanly to offline translator.py if single-pass LLM server failed/timed out.
    else:
        if stats is not None:
            stats.setdefault("model", llm_corrector._get_llm_model(model))
            stats["skipped_blocks"] = int(stats.get("skipped_blocks", 0)) + skipped_here
            stats["eligible_blocks"] = int(stats.get("eligible_blocks", 0)) + len(eligible_indices)
        _emit_progress(progress_callback, len(eligible_indices), total_steps)

    if target_lang:
        try:
            updated = _translate_blocks_offline(updated, target_lang=target_lang, source_lang=source_lang)
        finally:
            _emit_progress(progress_callback, total_steps, total_steps)

    return updated
