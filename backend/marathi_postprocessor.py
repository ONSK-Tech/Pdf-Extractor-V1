"""Fast offline Marathi (Devanagari) OCR post-correction (<50ms/page).

Applies conservative, deterministic fixes with zero external network or LLM calls:
1. Unicode NFC normalization, zero-width char removal, detached matra rejoining,
   and `|` -> `।` (Devanagari danda) punctuation normalization.
2. Dictionary-guarded visual-confusion substitution using the local Marathi
   wordlist (`backend/models/marathi_dict/mr_IN.dic`, ~193k inflected words).
   Only replaces an out-of-vocabulary pure-Devanagari word when a SINGLE unique
   dictionary match exists via one visual OCR substitution (cost <= 1.0).
   Valid dictionary words, short tokens (<3 chars), numbers, proper nouns with
   no unique visual neighbor, English tokens, and table/figure blocks are untouched.
"""
from __future__ import annotations

import copy
import os
import re
import unicodedata
from pathlib import Path
from threading import Lock
from typing import Any

from app_paths import APP_DIR

_DEFAULT_DICT_PATH = APP_DIR / "models" / "marathi_dict" / "mr_IN.dic"

_DEVANAGARI_CORE_RE = re.compile(r"^[\u0900-\u0963\u0971-\u097f]+$")
_HAS_DEVANAGARI_RE = re.compile(r"[\u0904-\u0939\u0958-\u0961]")
_WORD_SPLIT_RE = re.compile(r"^([^\u0900-\u097f]*)([\u0900-\u097f]+)([^\u0900-\u097f]*)$")
_DEVANAGARI_DETACHED_MARK_RE = re.compile(
    r"([\u0905-\u0939])[ \t]+([\u093e-\u094d])(?=[\u0905-\u0939])"
)
_DEVANAGARI_PIPE_DANDA_RE = re.compile(r"([\u0900-\u097f])\|(?=\s|$)")
_ZERO_WIDTH_TRANS = str.maketrans({"\u200b": "", "\ufeff": "", "\u200c": "", "\u200d": ""})

# High-precision visually similar Devanagari OCR confusion pairs: (char, replacements, cost).
# Intentionally excludes ambiguous swaps (e.g. न<->त, स<->म, ठ<->ट) that hurt precision on real prose.
_SINGLE_CHAR_CONFUSIONS: dict[str, tuple[tuple[str, float], ...]] = {
    "म": (("भ", 0.9),),
    "भ": (("म", 0.9),),
    "ब": (("व", 0.9),),
    "व": (("ब", 0.9), ("च", 1.0)),
    "घ": (("ध", 0.9),),
    "ध": (("घ", 0.9),),
    "ल": (("ळ", 0.9),),
    "ळ": (("ल", 0.9),),
    "श": (("स", 0.9),),
    "स": (("श", 0.9),),
    "प": (("य", 0.95),),
    "य": (("प", 0.95),),
    "थ": (("य", 0.95),),
    "ु": (("ू", 0.8),),
    "ू": (("ु", 0.8),),
    "े": (("ै", 0.8),),
    "ै": (("े", 0.8),),
    "ो": (("ौ", 0.8),),
    "ौ": (("ो", 0.8),),
}

# Exact high-precision multi-char OCR cluster confusions
_CLUSTER_CONFUSIONS: tuple[tuple[str, str, float], ...] = (
    ("स्भ", "स्त्र", 0.85),
    ("स्ञ", "स्त्र", 0.85),
    ("स्र", "स्त्र", 0.85),
    ("स्रा", "स्त्रा", 0.85),
    ("स्रे", "स्त्रे", 0.85),
    ("स्हण", "म्हण", 0.8),
    ("ाा", "ा", 0.7),
    ("््", "्", 0.7),
    ("ंं", "ं", 0.7),
)

# Common valid Marathi spellings absent from older Hunspell snapshots (protect from unnecessary swaps)
_PROTECTED_MARATHI_WORDS = frozenset({
    "अति", "करीत", "पाहून", "लिहून", "करून", "असून", "म्हणून", "येऊन", "जाऊन",
    "ठेवून", "देऊन", "घेऊन", "माहिती", "मराठी", "सुलेखन", "पुस्तकात", "गीतकार",
    "संगीतकार", "गायक", "चित्रपट", "लेखक", "संदर्भ",
})

_DICT_LOCK = Lock()
_LOADED_DICT_PATH: Path | None = None
_LOADED_VOCAB: frozenset[str] | None = None


def _resolve_dict_path(dict_path: str | Path | None = None) -> Path:
    if dict_path is not None:
        return Path(dict_path)
    env_path = os.environ.get("MR_DICT_PATH", "").strip()
    return Path(env_path) if env_path else _DEFAULT_DICT_PATH


def is_marathi_dict_enabled() -> bool:
    """Return True unless explicitly disabled via PADDLEOCR_MARATHI_DICT_CORRECT=0."""
    raw = os.environ.get("PADDLEOCR_MARATHI_DICT_CORRECT", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def load_marathi_dictionary(dict_path: str | Path | None = None) -> frozenset[str]:
    """Lazily load and cache the offline Marathi Hunspell `.dic` wordlist."""
    global _LOADED_DICT_PATH, _LOADED_VOCAB
    target = _resolve_dict_path(dict_path)
    if _LOADED_VOCAB is not None and _LOADED_DICT_PATH == target:
        return _LOADED_VOCAB
    with _DICT_LOCK:
        if _LOADED_VOCAB is not None and _LOADED_DICT_PATH == target:
            return _LOADED_VOCAB
        if not target.is_file():
            _LOADED_DICT_PATH = target
            _LOADED_VOCAB = frozenset()
            return _LOADED_VOCAB
        words: set[str] = set()
        with target.open("r", encoding="utf-8", errors="ignore") as fh:
            for idx, raw_line in enumerate(fh):
                line = raw_line.strip()
                if not line:
                    continue
                if idx == 0 and line.isdigit():
                    continue
                token = line.split("/", 1)[0].strip()
                if token:
                    words.add(unicodedata.normalize("NFC", token))
        _LOADED_DICT_PATH = target
        _LOADED_VOCAB = frozenset(words | _PROTECTED_MARATHI_WORDS)
        return _LOADED_VOCAB


def normalize_devanagari_text(text: str) -> str:
    """Apply fast, safe Unicode normalization for Devanagari OCR text."""
    if not isinstance(text, str) or not text:
        return text
    out = unicodedata.normalize("NFC", text.translate(_ZERO_WIDTH_TRANS))
    out = _DEVANAGARI_DETACHED_MARK_RE.sub(r"\1\2", out)
    out = _DEVANAGARI_PIPE_DANDA_RE.sub(r"\1।", out)
    return out


def _suggest_visual_match(word: str, vocab: frozenset[str], max_cost: float = 1.0) -> str | None:
    """Return a UNIQUE dictionary match via one Devanagari visual OCR substitution."""
    if len(word) < 3 or not _DEVANAGARI_CORE_RE.match(word):
        return None
    if word in vocab:
        return None

    matches: dict[str, float] = {}

    for src_seq, dst_seq, cost in _CLUSTER_CONFUSIONS:
        if cost <= max_cost and src_seq in word:
            cand = word.replace(src_seq, dst_seq, 1)
            if cand != word and cand in vocab:
                prev = matches.get(cand)
                if prev is None or cost < prev:
                    matches[cand] = cost

    for idx, ch in enumerate(word):
        options = _SINGLE_CHAR_CONFUSIONS.get(ch)
        if not options:
            continue
        prefix = word[:idx]
        suffix = word[idx + 1 :]
        for repl, cost in options:
            if cost > max_cost:
                continue
            cand = f"{prefix}{repl}{suffix}"
            if cand in vocab:
                prev = matches.get(cand)
                if prev is None or cost < prev:
                    matches[cand] = cost

    if not matches:
        return None

    best_cost = min(matches.values())
    best_words = [w for w, c in matches.items() if abs(c - best_cost) < 1e-6]
    # Accept ONLY when there is a single unambiguous visual neighbor.
    return best_words[0] if len(best_words) == 1 else None


def correct_marathi_text(
    text: str,
    *,
    dict_path: str | Path | None = None,
    use_dictionary: bool = True,
) -> tuple[str, int]:
    """Normalize and conservatively fix single-swap visual errors in Marathi OCR text."""
    if not isinstance(text, str) or not text or not _HAS_DEVANAGARI_RE.search(text):
        return text, 0

    normalized = normalize_devanagari_text(text)
    if not use_dictionary or not is_marathi_dict_enabled():
        return normalized, 0

    vocab = load_marathi_dictionary(dict_path)
    if not vocab:
        return normalized, 0

    fixes = 0
    lines_out: list[str] = []
    for line in normalized.splitlines():
        if not _HAS_DEVANAGARI_RE.search(line):
            lines_out.append(line)
            continue
        parts = re.split(r"([ \t]+)", line)
        new_parts: list[str] = []
        for part in parts:
            if not part or part.isspace():
                new_parts.append(part)
                continue
            m = _WORD_SPLIT_RE.match(part)
            if not m:
                new_parts.append(part)
                continue
            lead, core, trail = m.groups()
            repl = _suggest_visual_match(core, vocab)
            if repl is not None and repl != core:
                new_parts.append(f"{lead}{repl}{trail}")
                fixes += 1
            else:
                new_parts.append(part)
        lines_out.append("".join(new_parts))

    rebuilt = "\n".join(lines_out)
    # Preserve trailing newline if present in normalized string
    if normalized.endswith("\n") and not rebuilt.endswith("\n"):
        rebuilt += "\n"
    return rebuilt, fixes


def correct_marathi_blocks(
    blocks: list[dict[str, Any]],
    *,
    dict_path: str | Path | None = None,
    use_dictionary: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Apply conservative Marathi OCR post-correction to prose blocks (skipping tables/figures)."""
    if not blocks:
        return blocks, 0
    total_fixes = 0
    updated: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            updated.append(block)
            continue
        btype = str(block.get("type") or "").strip().lower()
        if btype in {"table", "figure"} or block.get("table_html") or block.get("table_data"):
            updated.append(block)
            continue
        content = block.get("content")
        if not isinstance(content, str) or not _HAS_DEVANAGARI_RE.search(content):
            updated.append(block)
            continue
        fixed, n_fixes = correct_marathi_text(
            content, dict_path=dict_path, use_dictionary=use_dictionary
        )
        if fixed != content:
            copied = copy.deepcopy(block)
            copied["content"] = fixed
            updated.append(copied)
            total_fixes += n_fixes
        else:
            updated.append(block)
    return updated, total_fixes
