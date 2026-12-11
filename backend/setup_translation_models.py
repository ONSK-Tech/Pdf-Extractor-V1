"""One-time setup helper to download and prepare offline translation models.

Prepares self-contained offline assets under `backend/models/`:
1. Specialist Romance -> English model (`opus-mt-roa-en-ct2`):
   Downloads Helsinki-NLP Tatoeba-MT `roa-eng` native OPUS-MT archive (pure NumPy +
   SentencePiece, no PyTorch required) and quantizes it to CTranslate2 `int8`.
2. General Multi-Language Argos packages (`argos_packages/`):
   Downloads and extracts `.argosmodel` archives from the official Argos index.
3. Offline MiniSBD sentence-boundary models (`minisbd/`):
   Caches lightweight `.onnx` sentence splitters locally for offline execution.

Usage:
    venv\\Scripts\\python setup_translation_models.py
    venv\\Scripts\\python setup_translation_models.py --pairs pt-en en-pt en-hi hi-en de-en
    venv\\Scripts\\python setup_translation_models.py --status
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import requests
import yaml

MODELS_DIR = Path(__file__).resolve().parent / "models"
OPUS_ROA_EN_DIR = Path(
    os.environ.get("PADDLEOCR_OPUS_ROA_EN_DIR") or (MODELS_DIR / "translation" / "opus-mt-roa-en-ct2")
)
ARGOS_PACKAGES_DIR = Path(
    os.environ.get("ARGOS_PACKAGES_DIR") or (MODELS_DIR / "argos_packages")
)
MINISBD_CACHE_DIR = Path(
    os.environ.get("PADDLEOCR_MINISBD_DIR") or (MODELS_DIR / "minisbd")
)

OPUS_ROA_EN_ZIP_URL = "https://object.pouta.csc.fi/Tatoeba-MT-models/roa-eng/opus2m-2020-08-01.zip"
ARGOS_INDEX_URL = "https://raw.githubusercontent.com/argosopentech/argospm-index/main/index.json"
DEFAULT_ARGOS_PAIRS: list[tuple[str, str]] = [
    ("pt", "en"),
    ("en", "pt"),
    ("en", "hi"),
    ("hi", "en"),
]
DEFAULT_MINISBD_LANGS = ("en", "pt", "es", "fr", "it", "ro", "ca", "gl", "hi", "de")


def _download_file(url: str, dest: Path, label: str = "", max_attempts: int = 12) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    display = label or dest.name
    print(f"Downloading {display} ...", flush=True)

    # Probe range support & content length for fast parallel chunking on rate-limited mirrors
    total_size = 0
    accepts_ranges = False
    try:
        head = requests.head(url, timeout=(15, 20), allow_redirects=True)
        if head.ok:
            total_size = int(head.headers.get("content-length") or 0)
            accepts_ranges = "bytes" in str(head.headers.get("accept-ranges") or "").lower()
    except requests.RequestException:
        pass

    if accepts_ranges and total_size > 25 * 1024 * 1024:
        return _download_parallel_chunks(url, dest, part_path, total_size, display, max_attempts=max_attempts)

    return _download_single_stream(url, dest, part_path, display, max_attempts=max_attempts)


def _download_parallel_chunks(
    url: str,
    dest: Path,
    part_path: Path,
    total_size: int,
    display: str,
    max_workers: int = 10,
    chunk_bytes: int = 8 * 1024 * 1024,
    max_attempts: int = 8,
) -> Path:
    chunks_dir = part_path.parent / f"{dest.name}.chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    ranges: list[tuple[int, int, int]] = []
    idx = 0
    pos = 0
    while pos < total_size:
        end = min(total_size - 1, pos + chunk_bytes - 1)
        ranges.append((idx, pos, end))
        pos = end + 1
        idx += 1

    print(f"  {display}: fetching {total_size / (1024 * 1024):.1f} MB across {len(ranges)} chunks ({max_workers} parallel streams)...", flush=True)
    progress_lock = threading.Lock()
    done_chunks = [0]

    def _fetch_chunk(item: tuple[int, int, int]) -> Path:
        c_idx, start, end = item
        expected = end - start + 1
        c_path = chunks_dir / f"chunk_{c_idx:04d}.bin"
        if c_path.is_file() and c_path.stat().st_size == expected:
            with progress_lock:
                done_chunks[0] += 1
            return c_path

        for attempt in range(1, max_attempts + 1):
            c_part = chunks_dir / f"chunk_{c_idx:04d}.part"
            existing = c_part.stat().st_size if c_part.is_file() else 0
            if existing > expected:
                c_part.unlink(missing_ok=True)
                existing = 0
            cur_start = start + existing
            if cur_start > end and existing == expected:
                c_part.replace(c_path)
                break
            try:
                with requests.get(
                    url,
                    headers={"Range": f"bytes={cur_start}-{end}"},
                    stream=True,
                    timeout=(20, 60),
                    allow_redirects=True,
                ) as resp:
                    resp.raise_for_status()
                    mode = "ab" if (resp.status_code == 206 and existing > 0) else "wb"
                    with c_part.open(mode) as f:
                        for buf in resp.iter_content(chunk_size=1024 * 256):
                            if buf:
                                f.write(buf)
                if c_part.stat().st_size == expected:
                    c_part.replace(c_path)
                    break
                raise requests.exceptions.ChunkedEncodingError(
                    f"Chunk {c_idx} size {c_part.stat().st_size} != {expected}"
                )
            except (requests.exceptions.RequestException, OSError):
                if attempt >= max_attempts:
                    raise
                time.sleep(min(8, attempt * 1.5))

        with progress_lock:
            done_chunks[0] += 1
            if done_chunks[0] % 4 == 0 or done_chunks[0] == len(ranges):
                pct = 100.0 * done_chunks[0] / len(ranges)
                print(f"  {display}: {done_chunks[0]}/{len(ranges)} chunks complete ({pct:.0f}%)", flush=True)
        return c_path

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        chunk_paths = list(pool.map(_fetch_chunk, ranges))

    with part_path.open("wb") as out_f:
        for c_path in chunk_paths:
            with c_path.open("rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=1024 * 1024)

    if part_path.stat().st_size != total_size:
        raise RuntimeError(f"Assembled file size mismatch: {part_path.stat().st_size} != {total_size}")
    part_path.replace(dest)
    shutil.rmtree(chunks_dir, ignore_errors=True)
    print(f"Downloaded {display} ({dest.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
    return dest


def _download_single_stream(url: str, dest: Path, part_path: Path, display: str, max_attempts: int = 12) -> Path:
    last_reported_mb = -1
    for attempt in range(1, max_attempts + 1):
        existing = part_path.stat().st_size if part_path.is_file() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with requests.get(
                url,
                headers=headers,
                stream=True,
                timeout=(20, 60),
                allow_redirects=True,
            ) as resp:
                if resp.status_code == 416 and existing > 0:
                    # Already downloaded completely
                    part_path.replace(dest)
                    size_mb = dest.stat().st_size / (1024 * 1024)
                    print(f"Downloaded {display} ({size_mb:.1f} MB)", flush=True)
                    return dest
                resp.raise_for_status()

                is_resumed = resp.status_code == 206 and existing > 0
                mode = "ab" if is_resumed else "wb"
                if not is_resumed:
                    existing = 0

                content_range = resp.headers.get("Content-Range", "")
                if "/" in content_range and content_range.rsplit("/", 1)[-1].isdigit():
                    total = int(content_range.rsplit("/", 1)[-1])
                else:
                    cl = int(resp.headers.get("content-length") or 0)
                    total = (existing + cl) if (is_resumed and cl > 0) else cl

                downloaded = existing
                with part_path.open(mode) as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        mb = downloaded // (1024 * 1024)
                        if total > 0 and mb - last_reported_mb >= 20:
                            pct = min(100.0, 100.0 * downloaded / total)
                            print(f"  {display}: {mb} / {total // (1024 * 1024)} MB ({pct:.0f}%)", flush=True)
                            last_reported_mb = mb

            if total > 0 and part_path.stat().st_size < total:
                raise requests.exceptions.ChunkedEncodingError(
                    f"Short read: got {part_path.stat().st_size} of {total} bytes"
                )
            part_path.replace(dest)
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"Downloaded {display} ({size_mb:.1f} MB)", flush=True)
            return dest
        except (requests.exceptions.RequestException, OSError) as exc:
            if attempt >= max_attempts:
                raise
            wait_s = min(10, attempt * 2)
            cur_mb = (part_path.stat().st_size / (1024 * 1024)) if part_path.is_file() else 0.0
            print(
                f"  [Retry {attempt}/{max_attempts}] {display} paused at {cur_mb:.1f} MB ({type(exc).__name__}); resuming in {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)

    return dest


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    target_resolved = target_dir.resolve()
    target_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (target_resolved / member.filename).resolve()
            if member_path != target_resolved and not member_path.is_relative_to(target_resolved):
                raise RuntimeError(f"Unsafe path in zip archive: {member.filename}")
        zf.extractall(target_resolved)


def _find_spm_files(search_root: Path) -> tuple[Path | None, Path | None]:
    spm_files = sorted(search_root.rglob("*.spm"))
    src_spm = None
    tgt_spm = None
    for f in spm_files:
        name = f.name.lower()
        if "source" in name or "src" in name or name.startswith("source"):
            src_spm = f
        elif "target" in name or "tgt" in name or "trg" in name or name.startswith("target"):
            tgt_spm = f
    if (src_spm is None or tgt_spm is None) and len(spm_files) >= 2:
        src_spm = src_spm or spm_files[0]
        tgt_spm = tgt_spm or spm_files[1]
    elif src_spm is None and len(spm_files) == 1:
        src_spm = spm_files[0]
        tgt_spm = spm_files[0]
    return src_spm, tgt_spm


def setup_opus_roa_en(
    output_dir: Path = OPUS_ROA_EN_DIR,
    quantization: str = "int8",
    force: bool = False,
) -> Path:
    """Download Helsinki-NLP OPUS-MT roa-eng weights and convert to CTranslate2 INT8."""
    output_dir = Path(output_dir)
    if (
        not force
        and (output_dir / "model.bin").is_file()
        and (output_dir / "source.spm").is_file()
        and (output_dir / "target.spm").is_file()
    ):
        print(f"[OK] opus-mt-roa-en-ct2 already present at: {output_dir}")
        return output_dir

    import ctranslate2

    download_cache = MODELS_DIR / ".download_cache"
    download_cache.mkdir(parents=True, exist_ok=True)
    archive_path = download_cache / "opus2m-2020-08-01.zip"
    if force and archive_path.exists():
        archive_path.unlink(missing_ok=True)

    _download_file(OPUS_ROA_EN_ZIP_URL, archive_path, label="OPUS-MT roa-eng")

    try:
        with tempfile.TemporaryDirectory(prefix="opus_roa_en_") as tmp:
            tmp_path = Path(tmp)
            extract_dir = tmp_path / "extracted"
            print("Extracting OPUS-MT archive...", flush=True)
            _safe_extract_zip(archive_path, extract_dir)

            decoder_candidates = list(extract_dir.rglob("decoder.yml"))
            if not decoder_candidates:
                raise FileNotFoundError("Could not find decoder.yml inside downloaded OPUS-MT archive.")
            model_root = decoder_candidates[0].parent

            with (model_root / "decoder.yml").open(encoding="utf-8") as f:
                decoder_cfg = yaml.safe_load(f) or {}

            # Strip optional directory prefixes if zip paths used nested folders
            src_spm, tgt_spm = _find_spm_files(extract_dir)
            if src_spm is None or tgt_spm is None:
                raise FileNotFoundError("Could not locate SentencePiece (.spm) files inside OPUS-MT archive.")

            stage_dir = tmp_path / "ct2_staging"
            print(f"Converting OPUS-MT Marian model to CTranslate2 ({quantization})...", flush=True)
            converter = ctranslate2.converters.OpusMTConverter(str(model_root))
            converter.convert(str(stage_dir), quantization=quantization, force=True)

            shutil.copy2(src_spm, stage_dir / "source.spm")
            shutil.copy2(tgt_spm, stage_dir / "target.spm")

            info_payload = {
                "name": "opus-mt-roa-en-ct2",
                "upstream": "Helsinki-NLP/Tatoeba-MT-models roa-eng (opus2m-2020-08-01)",
                "source_languages": ["pt", "es", "fr", "it", "ro", "ca", "gl", "oc", "co", "an", "ast", "wa"],
                "target_language": "en",
                "quantization": quantization,
                "beam_size": int(decoder_cfg.get("beam-size") or 6),
            }
            (stage_dir / "model_info.json").write_text(json.dumps(info_payload, indent=2), encoding="utf-8")

            if output_dir.exists():
                shutil.rmtree(output_dir)
            output_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(stage_dir), str(output_dir))
    finally:
        # Remove raw zip archive after successful conversion (or keep .part if incomplete before replace)
        if archive_path.is_file() and (output_dir / "model.bin").is_file():
            archive_path.unlink(missing_ok=True)
        try:
            if download_cache.is_dir() and not any(download_cache.iterdir()):
                download_cache.rmdir()
        except OSError:
            pass

    print(f"[OK] Saved CTranslate2 INT8 model to: {output_dir}", flush=True)
    return output_dir


def _installed_argos_pairs(packages_dir: Path) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    if not packages_dir.is_dir():
        return found
    for meta_file in packages_dir.glob("*/metadata.json"):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        fc = str(meta.get("from_code") or "").strip().lower()
        tc = str(meta.get("to_code") or "").strip().lower()
        if fc and tc and (meta_file.parent / "model" / "model.bin").is_file():
            found.add((fc, tc))
    return found


def fetch_argos_index() -> list[dict]:
    resp = requests.get(ARGOS_INDEX_URL, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, list) else []


def _parse_version_tuple(version_str: str) -> tuple[int, ...]:
    parts = []
    for chunk in str(version_str or "0").split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def install_argos_pairs(
    pairs: list[tuple[str, str]],
    packages_dir: Path = ARGOS_PACKAGES_DIR,
    force: bool = False,
) -> list[dict]:
    """Download and extract requested `.argosmodel` archives into `packages_dir`."""
    packages_dir = Path(packages_dir)
    packages_dir.mkdir(parents=True, exist_ok=True)
    already = _installed_argos_pairs(packages_dir)

    missing = [(f, t) for (f, t) in pairs if force or (f, t) not in already]
    if not missing:
        for f, t in pairs:
            print(f"[OK] Argos package already installed: {f} -> {t}")
        return [{"from_code": f, "to_code": t, "status": "already_installed"} for f, t in pairs]

    index = fetch_argos_index()
    best_by_pair: dict[tuple[str, str], dict] = {}
    for item in index:
        fc = str(item.get("from_code") or "").strip().lower()
        tc = str(item.get("to_code") or "").strip().lower()
        if not fc or not tc:
            continue
        key = (fc, tc)
        existing = best_by_pair.get(key)
        if existing is None or _parse_version_tuple(item.get("package_version", "0")) > _parse_version_tuple(existing.get("package_version", "0")):
            best_by_pair[key] = item

    results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="argos_dl_") as tmp:
        tmp_path = Path(tmp)
        for from_code, to_code in pairs:
            if not force and (from_code, to_code) in already:
                print(f"[OK] Argos package already installed: {from_code} -> {to_code}")
                results.append({"from_code": from_code, "to_code": to_code, "status": "already_installed"})
                continue

            entry = best_by_pair.get((from_code, to_code))
            if not entry:
                print(f"[SKIP] No Argos package found in index for: {from_code} -> {to_code}")
                results.append({"from_code": from_code, "to_code": to_code, "status": "not_found"})
                continue

            links = [u for u in (entry.get("links") or []) if isinstance(u, str) and u.startswith(("http://", "https://"))]
            if not links:
                print(f"[SKIP] No HTTP download link for Argos package: {from_code} -> {to_code}")
                results.append({"from_code": from_code, "to_code": to_code, "status": "no_http_link"})
                continue

            pkg_name = f"translate-{from_code}_{to_code}"
            archive_path = tmp_path / f"{pkg_name}.argosmodel"
            _download_file(links[0], archive_path, label=f"Argos {from_code}->{to_code} v{entry.get('package_version', '?')}")

            extract_tmp = tmp_path / f"extract_{from_code}_{to_code}"
            _safe_extract_zip(archive_path, extract_tmp)

            meta_candidates = list(extract_tmp.rglob("metadata.json"))
            if not meta_candidates:
                raise RuntimeError(f"Argos archive for {from_code}->{to_code} contained no metadata.json.")
            pkg_root = meta_candidates[0].parent

            dest_dir = packages_dir / pkg_name
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            shutil.move(str(pkg_root), str(dest_dir))
            print(f"[OK] Installed Argos {from_code} -> {to_code} in: {dest_dir}")
            results.append({"from_code": from_code, "to_code": to_code, "status": "installed", "path": str(dest_dir)})

    return results


def cache_minisbd_models(langs: tuple[str, ...] | list[str] = DEFAULT_MINISBD_LANGS) -> list[str]:
    """Download lightweight MiniSBD ONNX sentence-splitting models into `backend/models/minisbd`."""
    try:
        from minisbd import models as minisbd_models
    except ImportError:
        print("[Notice] minisbd not installed; skipping sentence-boundary model cache.")
        return []

    MINISBD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    minisbd_models.cache_dir = str(MINISBD_CACHE_DIR)
    available = set(minisbd_models.list_models())
    cached: list[str] = []
    for lang in langs:
        if lang not in available:
            continue
        target = MINISBD_CACHE_DIR / minisbd_models.MODELS[lang]
        if target.is_file():
            cached.append(lang)
            continue
        try:
            minisbd_models.get_model_file(lang)
            cached.append(lang)
        except Exception as exc:
            print(f"[Warning] Could not cache MiniSBD model '{lang}': {exc}")
    print(f"[OK] MiniSBD offline models ready in {MINISBD_CACHE_DIR}: {', '.join(cached) or 'none'}")
    return cached


def _parse_pair_arg(raw: str) -> tuple[str, str]:
    cleaned = raw.strip().lower().replace("_", "-")
    if "->" in cleaned:
        parts = [p.strip() for p in cleaned.split("->", 1)]
    elif "-" in cleaned:
        parts = [p.strip() for p in cleaned.split("-", 1)]
    else:
        raise argparse.ArgumentTypeError(f"Invalid language pair '{raw}'. Expected format like 'pt-en' or 'en-hi'.")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise argparse.ArgumentTypeError(f"Invalid language pair '{raw}'. Expected format like 'pt-en'.")
    return parts[0], parts[1]


def print_status() -> None:
    opus_ready = (
        (OPUS_ROA_EN_DIR / "model.bin").is_file()
        and (OPUS_ROA_EN_DIR / "source.spm").is_file()
        and (OPUS_ROA_EN_DIR / "target.spm").is_file()
    )
    argos_pairs = sorted(_installed_argos_pairs(ARGOS_PACKAGES_DIR))
    minisbd_files = sorted(p.stem for p in MINISBD_CACHE_DIR.glob("*.onnx")) if MINISBD_CACHE_DIR.is_dir() else []

    print("=" * 58)
    print("OFFLINE TRANSLATION MODELS STATUS")
    print("=" * 58)
    print(f"Opus-MT (roa -> en CTranslate2 INT8): {'READY' if opus_ready else 'NOT INSTALLED'} ({OPUS_ROA_EN_DIR})")
    print(f"Argos packages ({ARGOS_PACKAGES_DIR}): {', '.join(f'{a}->{b}' for a, b in argos_pairs) or 'none'}")
    print(f"MiniSBD ONNX ({MINISBD_CACHE_DIR}): {', '.join(minisbd_files) or 'none'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and prepare offline translation models for Pdf-Extractor-V1.")
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="Argos pairs to install, e.g. --pairs pt-en en-pt en-hi hi-en de-en",
    )
    parser.add_argument("--only-opus", action="store_true", help="Only setup opus-mt-roa-en-ct2")
    parser.add_argument("--skip-opus", action="store_true", help="Skip opus-mt-roa-en-ct2 conversion")
    parser.add_argument("--skip-minisbd", action="store_true", help="Skip MiniSBD ONNX sentence splitter download")
    parser.add_argument("--list-available", action="store_true", help="List available Argos pairs from remote index")
    parser.add_argument("--status", action="store_true", help="Show installed offline translation models and exit")
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite existing translation models")
    args = parser.parse_args(argv)

    if args.status:
        print_status()
        return 0

    if args.list_available:
        index = fetch_argos_index()
        pairs = sorted({(str(i.get("from_code")), str(i.get("to_code"))) for i in index if i.get("from_code") and i.get("to_code")})
        print(f"Available Argos pairs ({len(pairs)}):")
        for a, b in pairs:
            print(f"  {a} -> {b}")
        return 0

    if not args.skip_minisbd:
        cache_minisbd_models()

    if not args.only_opus:
        requested = [_parse_pair_arg(p) for p in args.pairs] if args.pairs is not None else list(DEFAULT_ARGOS_PAIRS)
        if requested:
            install_argos_pairs(requested, force=args.force)

    if not args.skip_opus:
        setup_opus_roa_en(force=args.force)

    print_status()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
