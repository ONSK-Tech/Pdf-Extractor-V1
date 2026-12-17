"""Offline neural machine translation engine (CTranslate2 INT8 + Opus-MT & Argos packages).

Routing architecture:
1. Language detection via lightweight `py3langid` on combined document/page prose
   when `source_language="auto"`.
2. Route A (Specialist Romance -> English): Uses local CTranslate2 INT8 conversion
   of `Helsinki-NLP/opus-mt-roa-en` (`pt`, `es`, `fr`, `it`, `ro`, `ca`, `gl`, ... -> `en`).
3. Route B (Multi-Language Direct & Pivot): Loads installed `.argosmodel` archives
   from `backend/models/argos_packages/` using `ctranslate2` + `sentencepiece` / `sacremoses`
   + `minisbd` directly on CPU (no `torch` / `stanza` required at runtime), with automatic
   1-hop pivoting through English when direct source -> target isn't installed.

Note on Windows DLL load order:
    `ctranslate2` MUST be imported before `paddle` on Windows so OpenMP DLL resolution
    (`libiomp5md.dll`) succeeds cleanly across both libraries in the same process.
"""
from __future__ import annotations

import copy
import html
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

# Pre-load CTranslate2 before any late `paddle` import on Windows to avoid OpenMP WinError 127.
try:
    import ctranslate2
except ImportError:
    ctranslate2 = None  # type: ignore[assignment]

try:
    import sentencepiece as spm
except ImportError:
    spm = None  # type: ignore[assignment]

try:
    import py3langid
except ImportError:
    py3langid = None  # type: ignore[assignment]

from bs4 import BeautifulSoup, NavigableString

from layout_sort import TableHTMLParser, rows_to_html

try:
    from table_export import parse_html_tables
    _TABLE_EXPORT_AVAILABLE = True
except ImportError:
    _TABLE_EXPORT_AVAILABLE = False


_BASE_DIR = Path(__file__).resolve().parent

LANGUAGE_NAMES: dict[str, str] = {
    "auto": "Auto-detect",
    "en": "English",
    "pt": "Portuguese",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "de": "German",
    "ro": "Romanian",
    "ca": "Catalan",
    "gl": "Galician",
    "oc": "Occitan",
    "hi": "Hindi",
    "mr": "Marathi",
    "nl": "Dutch",
    "ru": "Russian",
    "ar": "Arabic",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "pl": "Polish",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "id": "Indonesian",
}

_LANG_ALIASES: dict[str, str] = {
    "": "auto",
    "auto": "auto",
    "detect": "auto",
    "en-us": "en",
    "en-gb": "en",
    "eng": "en",
    "english": "en",
    "pt-br": "pt",
    "pt-pt": "pt",
    "pb": "pt",
    "por": "pt",
    "portuguese": "pt",
    "português": "pt",
    "portugues": "pt",
    "es-es": "es",
    "es-mx": "es",
    "es-ar": "es",
    "spa": "es",
    "spanish": "es",
    "fr-fr": "fr",
    "fr-ca": "fr",
    "fra": "fr",
    "fre": "fr",
    "french": "fr",
    "it-it": "it",
    "ita": "it",
    "italian": "it",
    "de-de": "de",
    "deu": "de",
    "ger": "de",
    "german": "de",
    "ron": "ro",
    "rum": "ro",
    "romanian": "ro",
    "cat": "ca",
    "catalan": "ca",
    "glg": "gl",
    "galician": "gl",
    "hin": "hi",
    "hindi": "hi",
    "mar": "mr",
    "marathi": "mr",
    "zh-cn": "zh",
    "zh-tw": "zt",
    "zho": "zh",
    "chi": "zh",
}

ROMANCE_TO_EN_CODES = frozenset({
    "pt", "es", "fr", "it", "ro", "ca", "gl", "oc", "co", "an", "ast", "wa",
})

_TRANSLATOR_LOCK = threading.Lock()
_TRANSLATOR_CACHE: dict[str, Any] = {}
_SBD_LOCK = threading.Lock()
_SBD_CACHE: dict[str, Any] = {}
_NORMALIZER_CACHE: dict[str, Any] = {}

_HEADING_PREFIX_RE = re.compile(r"^(\s*#{1,6}\s+)(.+)$")
_LIST_PREFIX_RE = re.compile(r"^(\s*(?:[-*•]|\d+[.)]|\([a-zA-Z0-9]{1,3}\))\s+)(.+)$")
_NUMERIC_OR_SYMBOL_RE = re.compile(
    r"^[\s0-9.,:/\\|_~`^=+*@#%&()\[\]{}<>\-\"'!?$€£¥₹%°№]+$"
)
_URL_OR_EMAIL_RE = re.compile(
    r"^(?:https?://\S+|www\.\S+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})$",
    re.IGNORECASE,
)


class TranslationUnavailableError(RuntimeError):
    """Raised when a requested language pair or offline model is not available."""


def get_opus_roa_en_dir() -> Path:
    env_dir = os.environ.get("PADDLEOCR_OPUS_ROA_EN_DIR", "").strip()
    return Path(env_dir) if env_dir else (_BASE_DIR / "models" / "translation" / "opus-mt-roa-en-ct2")


def get_argos_packages_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("ARGOS_PACKAGES_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.append(_BASE_DIR / "models" / "argos_packages")
    home_argos = Path.home() / ".local" / "share" / "argos-translate" / "packages"
    if home_argos not in dirs:
        dirs.append(home_argos)
    return dirs


def get_minisbd_cache_dir() -> Path:
    env_dir = os.environ.get("PADDLEOCR_MINISBD_DIR", "").strip()
    return Path(env_dir) if env_dir else (_BASE_DIR / "models" / "minisbd")


def normalize_lang_code(code: Optional[str]) -> str:
    raw = str(code or "").strip().lower().replace("_", "-")
    if raw in _LANG_ALIASES:
        return _LANG_ALIASES[raw]
    if "-" in raw:
        base = raw.split("-", 1)[0]
        if base in _LANG_ALIASES:
            return _LANG_ALIASES[base]
        if len(base) == 2:
            return base
    return raw


def language_display_name(code: str) -> str:
    norm = normalize_lang_code(code)
    return LANGUAGE_NAMES.get(norm, norm.upper())


def is_opus_roa_en_ready() -> bool:
    model_dir = get_opus_roa_en_dir()
    return (
        model_dir.is_dir()
        and (model_dir / "model.bin").is_file()
        and (model_dir / "source.spm").is_file()
        and (model_dir / "target.spm").is_file()
    )


@dataclass(frozen=True)
class ArgosPackageInfo:
    from_code: str
    to_code: str
    from_name: str
    to_name: str
    package_path: Path
    target_prefix: str = ""
    package_version: str = ""


def discover_argos_packages() -> dict[tuple[str, str], ArgosPackageInfo]:
    """Scan local Argos package directories cleanly without loading weights or requiring torch."""
    found: dict[tuple[str, str], ArgosPackageInfo] = {}
    for root in get_argos_packages_dirs():
        if not root.is_dir():
            continue
        for pkg_dir in sorted(root.iterdir()):
            if not pkg_dir.is_dir():
                continue
            meta_file = pkg_dir / "metadata.json"
            if not meta_file.is_file() or not (pkg_dir / "model" / "model.bin").is_file():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            from_code = normalize_lang_code(meta.get("from_code"))
            to_code = normalize_lang_code(meta.get("to_code"))
            if not from_code or not to_code or from_code == "auto" or to_code == "auto":
                continue
            key = (from_code, to_code)
            if key not in found:
                found[key] = ArgosPackageInfo(
                    from_code=from_code,
                    to_code=to_code,
                    from_name=str(meta.get("from_name") or language_display_name(from_code)),
                    to_name=str(meta.get("to_name") or language_display_name(to_code)),
                    package_path=pkg_dir,
                    target_prefix=str(meta.get("target_prefix") or ""),
                    package_version=str(meta.get("package_version") or ""),
                )
    return found


def clear_translation_cache() -> None:
    """Clear in-memory CTranslate2/SentencePiece/SBD model caches (useful for testing)."""
    with _TRANSLATOR_LOCK:
        _TRANSLATOR_CACHE.clear()
        _NORMALIZER_CACHE.clear()
    with _SBD_LOCK:
        _SBD_CACHE.clear()


def _cpu_thread_counts() -> tuple[int, int]:
    inter = max(1, int(os.environ.get("PADDLEOCR_TRANSLATE_INTER_THREADS", "1") or "1"))
    default_intra = min(4, max(1, os.cpu_count() or 2))
    intra = max(1, int(os.environ.get("PADDLEOCR_TRANSLATE_THREADS", str(default_intra)) or str(default_intra)))
    return inter, intra


def _moses_normalize(text: str, lang: str) -> str:
    if not text:
        return text
    norm_obj = _NORMALIZER_CACHE.get(lang)
    if norm_obj is False:
        return text
    if norm_obj is None:
        try:
            from sacremoses import MosesPunctNormalizer
            norm_obj = MosesPunctNormalizer(lang=lang)
            _NORMALIZER_CACHE[lang] = norm_obj
        except Exception:
            _NORMALIZER_CACHE[lang] = False
            return text
    try:
        return norm_obj.normalize(text)
    except Exception:
        return text


class _SimpleBPE:
    """Minimal subword-nmt BPE applier for legacy `.argosmodel` `bpe.model` packages."""

    def __init__(self, codes_path: Path):
        lines = codes_path.read_text(encoding="utf-8", errors="replace").splitlines()
        merges: dict[tuple[str, str], int] = {}
        start_idx = 1 if lines and lines[0].startswith("#version:") else 0
        for rank, line in enumerate(lines[start_idx:]):
            parts = line.strip().split()
            if len(parts) == 2:
                merges[(parts[0], parts[1])] = rank
        self.merges = merges

    def _encode_word(self, word: str) -> list[str]:
        if len(word) <= 1:
            return [word]
        symbols = list(word[:-1]) + [word[-1] + "</w>"]
        while len(symbols) > 1:
            pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]
            ranked = [(self.merges[p], p) for p in pairs if p in self.merges]
            if not ranked:
                break
            _, (first, second) = min(ranked, key=lambda x: x[0])
            merged: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == first and symbols[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        out = [s[:-4] if s.endswith("</w>") else f"{s}@@" for s in symbols]
        return out

    def segment_tokens(self, tokens: list[str]) -> list[str]:
        result: list[str] = []
        for tok in tokens:
            if not tok:
                continue
            result.extend(self._encode_word(tok))
        return result


class _OpusRoaEnRunner:
    """CTranslate2 INT8 inference wrapper for `Helsinki-NLP/opus-mt-roa-en`."""

    name = "opus-mt-roa-en (CTranslate2 INT8)"

    def __init__(self, model_dir: Path):
        if ctranslate2 is None or spm is None:
            raise TranslationUnavailableError("ctranslate2 and sentencepiece are required for Opus-MT translation.")
        inter, intra = _cpu_thread_counts()
        self.model_dir = model_dir
        self.translator = ctranslate2.Translator(
            str(model_dir),
            device="cpu",
            compute_type="int8",
            inter_threads=inter,
            intra_threads=intra,
        )
        self.src_sp = spm.SentencePieceProcessor(model_file=str(model_dir / "source.spm"))
        self.tgt_sp = spm.SentencePieceProcessor(model_file=str(model_dir / "target.spm"))

    def translate_sentences(self, sentences: list[str], source_lang: str = "pt") -> list[str]:
        if not sentences:
            return []
        tokenized: list[list[str]] = []
        for s in sentences:
            cleaned = _moses_normalize(s, source_lang or "pt")
            pieces = self.src_sp.encode(cleaned, out_type=str)
            # Helsinki-NLP Marian/OPUS models expect explicit </s> at end of source tokens
            if not pieces or pieces[-1] != "</s>":
                pieces = list(pieces) + ["</s>"]
            tokenized.append(pieces)

        results = self.translator.translate_batch(
            tokenized,
            beam_size=4,
            length_penalty=0.6,
            max_decoding_length=512,
            max_batch_size=32,
            batch_type="tokens",
        )
        decoded: list[str] = []
        for res in results:
            tokens = [t for t in (res.hypotheses[0] if res.hypotheses else []) if t not in ("</s>", "<pad>", "<s>")]
            text = self.tgt_sp.decode(tokens).strip()
            decoded.append(text)
        return decoded


class _ArgosPackageRunner:
    """CTranslate2 inference wrapper for standalone `.argosmodel` directories without requiring PyTorch/Stanza."""

    def __init__(self, info: ArgosPackageInfo):
        if ctranslate2 is None:
            raise TranslationUnavailableError("ctranslate2 is required for Argos offline translation.")
        self.info = info
        self.name = f"argos ({info.from_code}->{info.to_code})"
        inter, intra = _cpu_thread_counts()
        self.translator = ctranslate2.Translator(
            str(info.package_path / "model"),
            device="cpu",
            compute_type="auto",
            inter_threads=inter,
            intra_threads=intra,
        )
        spm_path = info.package_path / "sentencepiece.model"
        bpe_path = info.package_path / "bpe.model"
        if spm_path.is_file():
            if spm is None:
                raise TranslationUnavailableError("sentencepiece is required for SentencePiece Argos models.")
            self.mode = "sp"
            self.sp = spm.SentencePieceProcessor(model_file=str(spm_path))
            self.bpe = None
        elif bpe_path.is_file():
            from sacremoses.tokenize import MosesDetokenizer, MosesTokenizer
            self.mode = "bpe"
            self.sp = None
            self.bpe = _SimpleBPE(bpe_path)
            self.moses_tok = MosesTokenizer(info.from_code)
            self.moses_detok = MosesDetokenizer(info.to_code)
        else:
            raise TranslationUnavailableError(
                f"Argos package at '{info.package_path}' is missing sentencepiece.model / bpe.model."
            )

    def _encode(self, sentence: str) -> list[str]:
        if self.mode == "sp" and self.sp is not None:
            return self.sp.encode(sentence, out_type=str)
        norm = _moses_normalize(sentence, self.info.from_code)
        toks = self.moses_tok.tokenize(norm, escape=False)
        return self.bpe.segment_tokens(toks) if self.bpe is not None else toks

    def _decode(self, tokens: list[str]) -> str:
        clean_tokens = [t for t in tokens if t not in ("</s>", "<pad>", "<s>")]
        if self.mode == "sp" and self.sp is not None:
            text = self.sp.decode_pieces(clean_tokens).replace("▁", " ")
        else:
            merged_words = " ".join(clean_tokens).replace("@@ ", "").split(" ")
            text = self.moses_detok.detokenize([w for w in merged_words if w])
        prefix = self.info.target_prefix
        if prefix and text.startswith(prefix):
            text = text[len(prefix):]
        return text.strip()

    def translate_sentences(self, sentences: list[str], source_lang: str = "") -> list[str]:
        if not sentences:
            return []
        tokenized = [self._encode(s) for s in sentences]
        target_prefix = [[self.info.target_prefix]] * len(tokenized) if self.info.target_prefix else None
        results = self.translator.translate_batch(
            tokenized,
            target_prefix=target_prefix,
            replace_unknowns=True,
            max_batch_size=32,
            batch_type="tokens",
            beam_size=4,
            length_penalty=0.2,
            max_decoding_length=512,
        )
        return [self._decode(res.hypotheses[0] if res.hypotheses else []) for res in results]


def _get_opus_runner() -> _OpusRoaEnRunner:
    model_dir = get_opus_roa_en_dir()
    key = f"opus::{model_dir}"
    with _TRANSLATOR_LOCK:
        cached = _TRANSLATOR_CACHE.get(key)
        if cached is None:
            cached = _OpusRoaEnRunner(model_dir)
            _TRANSLATOR_CACHE[key] = cached
        return cached


def _get_argos_runner(info: ArgosPackageInfo) -> _ArgosPackageRunner:
    key = f"argos::{info.from_code}->{info.to_code}::{info.package_path}"
    with _TRANSLATOR_LOCK:
        cached = _TRANSLATOR_CACHE.get(key)
        if cached is None:
            cached = _ArgosPackageRunner(info)
            _TRANSLATOR_CACHE[key] = cached
        return cached


def split_sentences(text: str, lang_code: str = "en") -> list[str]:
    """Split a paragraph into clean sentences without triggering any online downloads."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= 80:
        return [cleaned]

    norm_lang = normalize_lang_code(lang_code)
    cache_dir = get_minisbd_cache_dir()
    onnx_file = cache_dir / f"{norm_lang}.onnx"
    if not onnx_file.is_file() and norm_lang == "pt":
        onnx_file = cache_dir / "pt.onnx"

    if onnx_file.is_file():
        with _SBD_LOCK:
            detector = _SBD_CACHE.get(str(onnx_file))
            if detector is None:
                try:
                    from minisbd import SBDetect, models as minisbd_models
                    minisbd_models.cache_dir = str(cache_dir)
                    detector = SBDetect(str(onnx_file), use_gpu=False)
                    _SBD_CACHE[str(onnx_file)] = detector
                except Exception:
                    _SBD_CACHE[str(onnx_file)] = False
                    detector = False
        if detector and detector is not False:
            try:
                sents = [s.strip() for s in detector.sentences(cleaned) if s and s.strip()]
                if sents:
                    return sents
            except Exception:
                pass

    # Pure offline regex sentence splitter with chunk safeguard
    parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+(?=[^\s])", cleaned) if p.strip()]
    bounded: list[str] = []
    for part in parts:
        if len(part) <= 450:
            bounded.append(part)
            continue
        words = part.split()
        cur: list[str] = []
        cur_len = 0
        for w in words:
            if cur and cur_len + len(w) + 1 > 400:
                bounded.append(" ".join(cur))
                cur = [w]
                cur_len = len(w)
            else:
                cur.append(w)
                cur_len += len(w) + (1 if cur else 0)
        if cur:
            bounded.append(" ".join(cur))
    return bounded or [cleaned]


def get_translation_capabilities() -> dict[str, Any]:
    """Inspect offline translation readiness, installed models, and reachable language pairs."""
    opus_ready = is_opus_roa_en_ready()
    argos_map = discover_argos_packages()

    installed_pairs: list[dict[str, str]] = []
    directed_edges: dict[str, set[str]] = {}

    if opus_ready:
        for src in sorted(ROMANCE_TO_EN_CODES):
            directed_edges.setdefault(src, set()).add("en")
        installed_pairs.append({
            "from_code": "pt",
            "from_name": "Portuguese (+ Romance: es/fr/it/ro/ca)",
            "to_code": "en",
            "to_name": "English",
            "engine": "opus-mt-roa-en (CTranslate2 INT8)",
        })

    for (src, tgt), info in sorted(argos_map.items()):
        directed_edges.setdefault(src, set()).add(tgt)
        installed_pairs.append({
            "from_code": src,
            "from_name": info.from_name,
            "to_code": tgt,
            "to_name": info.to_name,
            "engine": f"argos (v{info.package_version})" if info.package_version else "argos",
        })

    source_codes: set[str] = set(directed_edges.keys())
    target_codes: set[str] = set()
    for tgts in directed_edges.values():
        target_codes.update(tgts)

    source_languages = [{"code": "auto", "name": "Auto-detect"}] + [
        {"code": c, "name": language_display_name(c)}
        for c in sorted(source_codes, key=lambda code: (0 if code == "pt" else 1 if code == "en" else 2, language_display_name(code)))
    ]
    target_languages = [
        {"code": c, "name": language_display_name(c)}
        for c in sorted(target_codes, key=lambda code: (0 if code == "en" else 1 if code == "pt" else 2, language_display_name(code)))
    ]

    return {
        "ready": bool(opus_ready or argos_map),
        "ctranslate2_available": ctranslate2 is not None,
        "opus_roa_en_ready": opus_ready,
        "opus_source_languages": sorted(ROMANCE_TO_EN_CODES) if opus_ready else [],
        "installed_pairs": installed_pairs,
        "source_languages": source_languages,
        "target_languages": target_languages,
    }


def _strip_noise_for_detection(text: str) -> str:
    cleaned = re.sub(r"https?://\S+", " ", text or "")
    cleaned = re.sub(r"^\s*#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"[0-9_=<>\[\]{}|]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def detect_language(text: str) -> Optional[str]:
    """Detect ISO-639-1 language code cleanly from text using `py3langid`."""
    cleaned = _strip_noise_for_detection(text)
    alpha_chars = sum(1 for ch in cleaned if ch.isalpha())
    if alpha_chars < 12:
        return None

    # Devanagari Unicode heuristic guard alongside py3langid
    devanagari = sum(1 for ch in cleaned if "\u0900" <= ch <= "\u097f")
    if devanagari > alpha_chars * 0.4 and py3langid is None:
        return "hi"

    if py3langid is None:
        return None

    try:
        lang, _score = py3langid.classify(cleaned[:4000])
        return normalize_lang_code(lang)
    except Exception:
        return None


def _resolve_route_steps(
    source_lang: str,
    target_lang: str,
) -> list[tuple[str, str, str, Any]]:
    """Resolve direct or 1-hop English-pivot runner steps between normalized codes."""
    src = normalize_lang_code(source_lang)
    tgt = normalize_lang_code(target_lang)
    if not src or src == "auto":
        raise TranslationUnavailableError("Could not determine source language automatically.")
    if src == tgt:
        return []

    opus_ready = is_opus_roa_en_ready()
    argos_map = discover_argos_packages()

    def _direct(s: str, t: str) -> Optional[tuple[str, str, str, Any]]:
        if t == "en" and s in ROMANCE_TO_EN_CODES and opus_ready:
            return ("opus_roa_en", s, "en", _get_opus_runner())
        if (s, t) in argos_map:
            return ("argos", s, t, _get_argos_runner(argos_map[(s, t)]))
        return None

    direct = _direct(src, tgt)
    if direct is not None:
        return [direct]

    if src != "en" and tgt != "en":
        step1 = _direct(src, "en")
        step2 = _direct("en", tgt)
        if step1 is not None and step2 is not None:
            return [step1, step2]

    raise TranslationUnavailableError(
        f"Offline translation model not installed for '{src} -> {tgt}'. "
        f"Run `python setup_translation_models.py --pairs {src}-{tgt}` to install it."
    )


def _is_non_translatable(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.startswith("<") and ">" in stripped:
        visible = re.sub(r"<[^>]+>", " ", stripped).strip()
        if not visible:
            return True
        stripped = visible
    if _URL_OR_EMAIL_RE.match(stripped):
        return True
    if _NUMERIC_OR_SYMBOL_RE.match(stripped):
        return True
    alpha_count = sum(1 for ch in stripped if ch.isalpha())
    return alpha_count == 0


def _split_line_prefix(line: str) -> tuple[str, str]:
    """Preserve Markdown `#` heading or list prefixes around translated prose."""
    m = _HEADING_PREFIX_RE.match(line)
    if m:
        return m.group(1), m.group(2)
    m_list = _LIST_PREFIX_RE.match(line)
    if m_list:
        return m_list.group(1), m_list.group(2)
    return "", line


def translate_batch(
    texts: list[str],
    target_language: str,
    source_language: str = "auto",
    cache: Optional[dict[tuple[str, str, str], str]] = None,
) -> tuple[list[str], str, str]:
    """Translate a batch of strings, returning `(translated_list, resolved_source, engine_label)`."""
    if not texts:
        src_norm = normalize_lang_code(source_language)
        return [], (src_norm if src_norm != "auto" else "en"), "none"

    tgt_norm = normalize_lang_code(target_language)
    if not tgt_norm or tgt_norm == "auto":
        raise TranslationUnavailableError("A valid target_language is required.")

    src_norm = normalize_lang_code(source_language)
    if src_norm == "auto":
        combined = "\n".join(t for t in texts if not _is_non_translatable(t))
        detected = detect_language(combined)
        src_norm = detected or "en"

    if src_norm == tgt_norm:
        return list(texts), src_norm, "identity (same language)"

    steps = _resolve_route_steps(src_norm, tgt_norm)
    engine_label = " -> ".join(step[3].name for step in steps)
    memo = cache if cache is not None else {}

    # Track unique non-trivial lines (splitting on \n so headings/line breaks survive cleanly)
    unique_items: list[tuple[str, str, bool]] = []
    seen_cores: set[str] = set()
    parsed_texts: list[list[tuple[str, str, str]]] = []

    for item in texts:
        lines = str(item).split("\n")
        line_parts: list[tuple[str, str, str]] = []
        for raw_line in lines:
            leading_ws = raw_line[:len(raw_line) - len(raw_line.lstrip())]
            trailing_ws = raw_line[len(raw_line.rstrip()):]
            stripped_line = raw_line.strip()
            if not stripped_line or _is_non_translatable(stripped_line):
                line_parts.append((raw_line, "", ""))
                continue
            prefix, core = _split_line_prefix(stripped_line)
            core = core.strip()
            if not core or _is_non_translatable(core):
                line_parts.append((raw_line, "", ""))
                continue
            cache_key = (core, src_norm, tgt_norm)
            if cache_key not in memo and core not in seen_cores:
                seen_cores.add(core)
                alpha_words = [w for w in core.split() if any(ch.isalpha() for ch in w)]
                is_multiword_caps = len(alpha_words) >= 2 and core.isupper()
                prepared = core.capitalize() if is_multiword_caps else core
                unique_items.append((core, prepared, is_multiword_caps))
            line_parts.append((leading_ws + prefix, core, trailing_ws))
        parsed_texts.append(line_parts)

    if unique_items:
        # Split each unique line into sentences -> translate each hop across all sentences in batches
        flat_sentences: list[str] = []
        item_slices: list[tuple[str, int, int, bool]] = []
        for orig_core, prepared_core, is_caps in unique_items:
            sents = split_sentences(prepared_core, lang_code=src_norm)
            start = len(flat_sentences)
            flat_sentences.extend(sents)
            item_slices.append((orig_core, start, len(flat_sentences), is_caps))

        current_sentences = flat_sentences
        for _kind, step_src, _step_tgt, runner in steps:
            current_sentences = runner.translate_sentences(current_sentences, source_lang=step_src)

        for orig_core, start, end, is_caps in item_slices:
            joined = " ".join(s for s in current_sentences[start:end] if s).strip()
            if is_caps and joined:
                joined = joined.upper()
            memo[(orig_core, src_norm, tgt_norm)] = joined or orig_core

    outputs: list[str] = []
    for line_parts in parsed_texts:
        rebuilt_lines: list[str] = []
        for head, core, tail in line_parts:
            if not core:
                rebuilt_lines.append(head)
            else:
                translated_core = memo.get((core, src_norm, tgt_norm), core)
                rebuilt_lines.append(f"{head}{translated_core}{tail}")
        outputs.append("\n".join(rebuilt_lines))

    return outputs, src_norm, engine_label


def translate_text(
    text: str,
    target_language: str,
    source_language: str = "auto",
) -> dict[str, str]:
    """Translate a single string cleanly and return translated text + detected metadata."""
    translated, resolved_src, engine = translate_batch(
        [text],
        target_language=target_language,
        source_language=source_language,
    )
    return {
        "translated_text": translated[0] if translated else text,
        "source_language": resolved_src,
        "target_language": normalize_lang_code(target_language),
        "engine": engine,
    }


def _rows_from_html_safe(table_html: str) -> list[list[str]]:
    if _TABLE_EXPORT_AVAILABLE:
        try:
            parsed = parse_html_tables(table_html)
            if parsed and parsed[0].grid:
                return parsed[0].grid
        except Exception:
            pass
    parser = TableHTMLParser()
    try:
        parser.feed(table_html)
    except Exception:
        pass
    return parser.rows


def _translate_table_region(
    region: dict[str, Any],
    src_lang: str,
    tgt_lang: str,
    cache: dict[tuple[str, str, str], str],
) -> None:
    """Translate HTML table cells in place preserving colspan/rowspan structure and table_data."""
    orig_html = region.get("original_table_html")
    if orig_html is None:
        orig_html = region.get("table_html") or ""
        region["original_table_html"] = orig_html
    if "original_table_data" not in region and region.get("table_data") is not None:
        region["original_table_data"] = copy.deepcopy(region["table_data"])
    if "original_content" not in region and region.get("content") is not None:
        region["original_content"] = region["content"]

    if orig_html and re.search(r"<table\b", orig_html, flags=re.I):
        soup = BeautifulSoup(orig_html, "html.parser")
        cell_segments: list[tuple[Any, list[str]]] = []
        flat_strings: list[str] = []

        for cell in soup.find_all(["th", "td"]):
            # Collect leaf NavigableStrings inside this cell (preserves nested spans & <br/> tags cleanly)
            text_nodes = [
                node for node in cell.descendants
                if isinstance(node, NavigableString) and str(node).strip()
            ]
            if not text_nodes:
                continue
            raw_strs = [str(n) for n in text_nodes]
            cell_segments.append((text_nodes, raw_strs))
            flat_strings.extend(s.strip() for s in raw_strs)

        if flat_strings:
            translated_strings, _, _ = translate_batch(
                flat_strings,
                target_language=tgt_lang,
                source_language=src_lang,
                cache=cache,
            )
            cursor = 0
            for text_nodes, raw_strs in cell_segments:
                for node, raw in zip(text_nodes, raw_strs):
                    leading = raw[:len(raw) - len(raw.lstrip())]
                    trailing = raw[len(raw.rstrip()):]
                    node.replace_with(f"{leading}{translated_strings[cursor]}{trailing}")
                    cursor += 1

        translated_html = str(soup)
        region["table_html"] = translated_html
        region["content"] = translated_html
        synced_rows = _rows_from_html_safe(translated_html)
        if synced_rows:
            region["table_data"] = synced_rows
        return

    # Fallback: table represented only via table_data 2D list
    rows = region.get("original_table_data") or region.get("table_data") or []
    if rows:
        flat_cells = [str(cell) for row in rows for cell in row]
        translated_cells, _, _ = translate_batch(
            flat_cells,
            target_language=tgt_lang,
            source_language=src_lang,
            cache=cache,
        )
        idx = 0
        new_rows: list[list[str]] = []
        for row in rows:
            new_row: list[str] = []
            for _cell in row:
                new_row.append(translated_cells[idx])
                idx += 1
            new_rows.append(new_row)
        region["table_data"] = new_rows
        region["table_html"] = rows_to_html(new_rows)
        if region.get("content") is not None:
            region["content"] = region["table_html"]


def translate_document(
    document: dict[str, Any],
    target_language: str,
    source_language: str = "auto",
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> dict[str, Any]:
    """Deep-copy and translate an extracted document dict (text + headings + tables) offline."""
    t_start = time.perf_counter()
    tgt_norm = normalize_lang_code(target_language)
    if not tgt_norm or tgt_norm == "auto":
        raise TranslationUnavailableError("A valid target_language is required.")

    translated_doc = copy.deepcopy(document)
    pages = translated_doc.get("pages", [])

    # Detect document-wide source language from all prose regions first (accurate for short lines/tables)
    src_norm = normalize_lang_code(source_language)
    if src_norm == "auto":
        prose_samples: list[str] = []
        for page in pages:
            for region in page.get("regions", []):
                if str(region.get("type") or "").lower() == "table":
                    continue
                txt = str(region.get("original_content") or region.get("content") or "").strip()
                if txt and not _is_non_translatable(txt):
                    prose_samples.append(txt)
        # Include table cells if document has only tables
        if not prose_samples:
            for page in pages:
                for region in page.get("regions", []):
                    for row in (region.get("original_table_data") or region.get("table_data") or []):
                        for cell in row:
                            c = str(cell).strip()
                            if c and not _is_non_translatable(c):
                                prose_samples.append(c)
        detected = detect_language("\n".join(prose_samples))
        src_norm = detected or "en"

    # Pre-validate route up front (unless source == target identity)
    steps = _resolve_route_steps(src_norm, tgt_norm) if src_norm != tgt_norm else []
    engine_label = " -> ".join(step[3].name for step in steps) if steps else "identity (same language)"

    memo: dict[tuple[str, str, str], str] = {}
    total_pages = len(pages)
    engines_used: list[str] = []

    for idx, page in enumerate(pages, start=1):
        regions = page.get("regions", [])

        # Determine page source language safely (allows mixed-language PDFs when page has clear prose)
        page_src = src_norm
        if normalize_lang_code(source_language) == "auto":
            page_prose = "\n".join(
                str(r.get("original_content") or r.get("content") or "").strip()
                for r in regions
                if str(r.get("type") or "").lower() != "table"
            )
            if sum(1 for c in page_prose if c.isalpha()) >= 80:
                page_det = detect_language(page_prose)
                if page_det and page_det != page_src:
                    try:
                        if page_det == tgt_norm or _resolve_route_steps(page_det, tgt_norm):
                            page_src = page_det
                    except TranslationUnavailableError:
                        pass

        # Translate non-table regions together in one page batch
        text_regions: list[tuple[dict[str, Any], str]] = []
        for region in regions:
            rtype = str(region.get("type") or "text").lower()
            if rtype == "table":
                continue
            orig_content = region.get("original_content")
            if orig_content is None:
                orig_content = str(region.get("content") or "")
                region["original_content"] = orig_content
            else:
                orig_content = str(orig_content)
            if rtype == "figure" and _is_non_translatable(orig_content):
                continue
            if orig_content.strip():
                from post_processor import preprocess_ocr_text
                cleaned_for_trans = preprocess_ocr_text(orig_content)
                text_regions.append((region, cleaned_for_trans))

        if text_regions and page_src != tgt_norm:
            translated_blocks, _, used_eng = translate_batch(
                [t for _, t in text_regions],
                target_language=tgt_norm,
                source_language=page_src,
                cache=memo,
            )
            if used_eng not in engines_used:
                engines_used.append(used_eng)
            for (region, _orig), new_text in zip(text_regions, translated_blocks):
                region["content"] = new_text
        elif text_regions:
            for region, orig in text_regions:
                region["content"] = orig

        # Translate table regions cleanly (preserving structure)
        for region in regions:
            if str(region.get("type") or "text").lower() != "table":
                continue
            if page_src != tgt_norm:
                _translate_table_region(region, page_src, tgt_norm, cache=memo)
                if engine_label not in engines_used and steps:
                    engines_used.append(engine_label)
            else:
                if "original_table_html" in region:
                    region["table_html"] = region["original_table_html"]
                if "original_table_data" in region:
                    region["table_data"] = copy.deepcopy(region["original_table_data"])
                if "original_content" in region:
                    region["content"] = region["original_content"]

        page["source_language"] = page_src
        page["target_language"] = tgt_norm

        if progress_callback is not None:
            try:
                progress_callback(idx, total_pages)
            except Exception:
                pass

    elapsed = time.perf_counter() - t_start
    translated_doc["translation"] = {
        "source_language": src_norm,
        "source_language_name": language_display_name(src_norm),
        "target_language": tgt_norm,
        "target_language_name": language_display_name(tgt_norm),
        "engine": " | ".join(engines_used) if engines_used else engine_label,
        "translation_seconds": round(elapsed, 2),
    }
    timings = dict(translated_doc.get("timings") or {})
    timings["translation_seconds"] = round(elapsed, 2)
    translated_doc["timings"] = timings
    return translated_doc
