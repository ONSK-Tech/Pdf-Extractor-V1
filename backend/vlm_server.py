"""VLM server lifecycle and PaddleOCR-VL 1.5 backend initialization."""
from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from app_paths import APP_DIR, DATA_DIR


def _optimal_cpu_threads() -> int:
    """Pick a physical-core-friendly CPU thread count to avoid HT contention.

    Honors the PADDLEOCR_CPU_THREADS environment variable when set to a
    positive integer; otherwise caps at 4 threads on <=8-logical-CPU systems
    (such as laptop P+E / Hyper-Threaded CPUs) and 6 on larger CPUs.
    """
    override = os.environ.get("PADDLEOCR_CPU_THREADS", "").strip()
    if override.isdigit() and int(override) >= 1:
        return int(override)
    logical = os.cpu_count() or 4
    if logical <= 4:
        return logical
    if logical <= 8:
        return 4
    return min(6, logical // 2)


_BASE_DIR = APP_DIR
_DEFAULT_LLAMA_SERVER_EXE = APP_DIR / "tools" / "llama_cpp" / "llama-server.exe"
_DEFAULT_LLAMA_MODEL = APP_DIR / "models" / "PaddleOCR-VL-1.5-GGUF" / "PaddleOCR-VL-1.5.gguf"
_DEFAULT_LLAMA_MMPROJ = APP_DIR / "models" / "PaddleOCR-VL-1.5-GGUF" / "PaddleOCR-VL-1.5-mmproj.gguf"
_DEFAULT_INDIC_MODEL = APP_DIR / "models" / "indic-ocr-GGUF" / "IndicBlockOCR-Q8_0.gguf"
_DEFAULT_INDIC_MMPROJ = APP_DIR / "models" / "indic-ocr-GGUF" / "mmproj-IndicBlockOCR-Q8_0.gguf"
_LLAMA_LOG_FILE = DATA_DIR / "outputs" / "logs" / "llama_server.log"
_MAX_LLAMA_LOG_BYTES = 5 * 1024 * 1024
_MANAGED_LLAMA_PROC: subprocess.Popen | None = None
_MANAGED_LLAMA_URL: str | None = None
_MANAGED_LLAMA_PORT: int | None = None
_MANAGED_LLAMA_CONCURRENCY: int = 2
_MANAGED_LLAMA_GPU_LAYERS: int | None = None
_MANAGED_LLAMA_LOG_PATH: Path | None = None
_ACTIVE_VL_BACKEND: str = "native"
_ACTIVE_SERVER_PROFILE: str = "vl"
_CONFIGURED_VL_SERVER_URL: str | None = None
_ATEXIT_REGISTERED: bool = False
_STOPPED_BY_USER: bool = False


def get_active_vl_backend() -> str:
    """Return the active VLM recognition backend ('llama-cpp-server' or 'native')."""
    return _ACTIVE_VL_BACKEND


def get_active_server_profile() -> str:
    """Return the llama-server model profile currently loaded ('vl' or 'indic')."""
    return _ACTIVE_SERVER_PROFILE


def _llama_assets_available() -> bool:
    return (
        _DEFAULT_LLAMA_SERVER_EXE.is_file()
        and _DEFAULT_LLAMA_MODEL.is_file()
        and _DEFAULT_LLAMA_MMPROJ.is_file()
    )


def indic_llama_assets_available() -> bool:
    """Return True when local IndicBlockOCR GGUF + mmproj weights and llama-server exist."""
    return (
        _DEFAULT_LLAMA_SERVER_EXE.is_file()
        and _DEFAULT_INDIC_MODEL.is_file()
        and _DEFAULT_INDIC_MMPROJ.is_file()
    )


def _profile_model_paths(profile: str) -> tuple[Path, Path, list[str]]:
    norm = (profile or "vl").strip().lower()
    if norm == "indic":
        return (
            _DEFAULT_INDIC_MODEL,
            _DEFAULT_INDIC_MMPROJ,
            ["--image-min-tokens", "64", "--image-max-tokens", "2025"],
        )
    return _DEFAULT_LLAMA_MODEL, _DEFAULT_LLAMA_MMPROJ, []


def get_llama_media_marker(base_url: str, timeout: float = 5.0) -> str:
    """Read llama-server's per-process multimodal media marker from GET /props."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    req = urllib.request.Request(f"{root}/props", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("media_marker") or "<__media__>")


def _is_llama_server_ready(base_url: str, timeout: float = 1.5) -> bool:
    """Return True if an OpenAI-compatible llama-server endpoint is responding."""
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    try:
        req = urllib.request.Request(f"{url}/models", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("data") or data.get("models"))
    except Exception:
        return False


def _pick_llama_port(preferred_port: int = 8080) -> int:
    for port in (preferred_port, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("Could not bind a local port for llama-server.")


def _rotate_llama_log_if_large(log_path: Path) -> None:
    """Keep persistent llama-server logs bounded without losing crash history."""
    try:
        if log_path.exists() and log_path.stat().st_size > _MAX_LLAMA_LOG_BYTES:
            backup = log_path.with_suffix(".log.1")
            if backup.exists():
                backup.unlink(missing_ok=True)
            log_path.replace(backup)
    except Exception:
        pass


def get_llama_log_tail(max_lines: int = 30) -> list[str]:
    """Return the last `max_lines` lines from the persistent llama-server log."""
    path = _MANAGED_LLAMA_LOG_PATH or _LLAMA_LOG_FILE
    try:
        if not path.is_file():
            return []
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-max_lines:]
    except Exception:
        return []


def _current_run_has_vulkan_device_lost() -> bool:
    """Return True if the active llama-server run logged a fatal Vulkan device-lost error."""
    lines = get_llama_log_tail(80)
    if not lines:
        return False
    start_idx = 0
    for idx, line in enumerate(lines):
        if "=== starting llama-server" in line:
            start_idx = idx + 1
    current_lines = lines[start_idx:]
    return any(
        "ErrorDeviceLost" in line or "device lost on Vulkan" in line
        for line in current_lines
    )


def stop_managed_llama_server(*, standby: bool = False) -> None:
    """Terminate the managed llama-server subprocess if this process started one."""
    global _MANAGED_LLAMA_PROC, _MANAGED_LLAMA_URL, _STOPPED_BY_USER
    if standby:
        _STOPPED_BY_USER = True
    proc = _MANAGED_LLAMA_PROC
    _MANAGED_LLAMA_PROC = None
    _MANAGED_LLAMA_URL = None
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1.5)
            except Exception:
                pass


def get_managed_llama_status() -> dict:
    """Inspect live health of the active VLM server and return diagnostics."""
    proc = _MANAGED_LLAMA_PROC
    target_url = _MANAGED_LLAMA_URL or _CONFIGURED_VL_SERVER_URL
    managed = proc is not None or _MANAGED_LLAMA_PORT is not None
    pid = proc.pid if proc is not None else None
    returncode = proc.poll() if proc is not None else None
    process_alive = (proc is not None and returncode is None) if proc is not None else False
    device_lost = _current_run_has_vulkan_device_lost() if managed else False
    http_ready = _is_llama_server_ready(target_url, timeout=1.0) if target_url else False
    ready = (http_ready and not device_lost) if _ACTIVE_VL_BACKEND == "llama-cpp-server" else True
    standby = bool(_STOPPED_BY_USER and not ready and not process_alive and not device_lost)
    return {
        "backend": _ACTIVE_VL_BACKEND,
        "profile": _ACTIVE_SERVER_PROFILE,
        "managed": managed,
        "server_url": target_url,
        "pid": pid,
        "process_alive": process_alive,
        "returncode": returncode,
        "vulkan_device_lost": device_lost,
        "standby": standby,
        "ready": ready,
        "log_path": str(_MANAGED_LLAMA_LOG_PATH or _LLAMA_LOG_FILE),
        "last_log_lines": get_llama_log_tail(15),
    }


def _cpu_only_device_args(gpu_layers: str) -> list[str]:
    try:
        cpu_only = int(gpu_layers) == 0
    except ValueError:
        cpu_only = False
    return ["--device", "none", "--mmproj-device", "none"] if cpu_only else []


def start_managed_llama_server(
    concurrency: int = 1,
    gpu_layers: int | None = None,
    startup_timeout: float = 180.0,
    preferred_port: int | None = None,
    reuse_existing: bool = True,
    profile: str = "vl",
) -> str:
    """Start local llama-server (Vulkan iGPU + CPU) for `'vl'` or `'indic'` profile and return /v1 URL."""
    global _MANAGED_LLAMA_PROC, _MANAGED_LLAMA_URL, _MANAGED_LLAMA_PORT
    global _MANAGED_LLAMA_CONCURRENCY, _MANAGED_LLAMA_GPU_LAYERS, _MANAGED_LLAMA_LOG_PATH
    global _ACTIVE_SERVER_PROFILE, _ATEXIT_REGISTERED

    target_profile = (profile or "vl").strip().lower()
    if target_profile not in ("vl", "indic"):
        raise ValueError(f"Unsupported llama-server profile: {profile!r}")

    if (
        reuse_existing
        and _ACTIVE_SERVER_PROFILE == target_profile
        and _MANAGED_LLAMA_PROC is not None
        and _MANAGED_LLAMA_PROC.poll() is None
        and _MANAGED_LLAMA_URL
    ):
        if _is_llama_server_ready(_MANAGED_LLAMA_URL):
            return _MANAGED_LLAMA_URL

    # Stop the previous managed profile cleanly before swapping models on the same GPU/port.
    if _MANAGED_LLAMA_PROC is not None and _MANAGED_LLAMA_PROC.poll() is None:
        stop_managed_llama_server()
        time.sleep(0.4)

    raw_port = os.environ.get("PADDLEOCR_LLAMA_PORT", "8080").strip()
    try:
        env_port = int(raw_port)
        if not 1 <= env_port <= 65535:
            raise ValueError
    except (TypeError, ValueError):
        env_port = 8080
    target_preferred_port = preferred_port or _MANAGED_LLAMA_PORT or env_port
    preferred_url = f"http://127.0.0.1:{target_preferred_port}/v1"
    if (
        reuse_existing
        and _ACTIVE_SERVER_PROFILE == target_profile
        and _is_llama_server_ready(preferred_url)
    ):
        _MANAGED_LLAMA_URL = preferred_url
        return preferred_url

    model_path, mmproj_path, extra_flags = _profile_model_paths(target_profile)
    if not (_DEFAULT_LLAMA_SERVER_EXE.is_file() and model_path.is_file() and mmproj_path.is_file()):
        raise FileNotFoundError(
            f"Local llama-server executable or '{target_profile}' GGUF/mmproj weights not found "
            f"({model_path.name}, {mmproj_path.name})."
        )

    port = _pick_llama_port(target_preferred_port)
    ngl = str(gpu_layers if gpu_layers is not None else os.environ.get("PADDLEOCR_LLAMA_NGL", "99"))
    n_slots = max(1, int(concurrency))
    raw_ctx = os.environ.get("PADDLEOCR_LLAMA_CTX_SIZE", "").strip()
    try:
        per_slot_ctx = max(4096, int(raw_ctx)) if raw_ctx else 8192
    except ValueError:
        per_slot_ctx = 8192
    ctx_size = max(per_slot_ctx, per_slot_ctx * n_slots)
    threads = _optimal_cpu_threads()

    _MANAGED_LLAMA_CONCURRENCY = n_slots
    _MANAGED_LLAMA_GPU_LAYERS = int(ngl) if ngl.lstrip("-").isdigit() else None
    _MANAGED_LLAMA_PORT = port
    _ACTIVE_SERVER_PROFILE = target_profile

    log_path = _LLAMA_LOG_FILE
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _rotate_llama_log_if_large(log_path)
    _MANAGED_LLAMA_LOG_PATH = log_path

    repeat_penalty = os.environ.get("PADDLEOCR_LLAMA_REPEAT_PENALTY", "1.05").strip() or "1.05"
    dry_multiplier = os.environ.get("PADDLEOCR_LLAMA_DRY_MULTIPLIER", "0.35").strip() or "0.35"

    cmd = [
        str(_DEFAULT_LLAMA_SERVER_EXE),
        "-m", str(model_path),
        "--mmproj", str(mmproj_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--temp", "0",
        "--repeat-penalty", repeat_penalty,
        "--repeat-last-n", "128",
        "--dry-multiplier", dry_multiplier,
        "--dry-base", "1.75",
        "--dry-allowed-length", "5",
        "--dry-penalty-last-n", "256",
        "-ngl", ngl,
        "-c", str(ctx_size),
        "-np", str(n_slots),
        "-t", str(threads),
    ]
    cmd.extend(extra_flags)
    cmd.extend(_cpu_only_device_args(ngl))
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with open(log_path, "ab") as log_file:
        banner = (
            f"\n=== starting llama-server [{target_profile}] on port {port} "
            f"({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
        ).encode("utf-8")
        log_file.write(banner)
        log_file.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )

    _MANAGED_LLAMA_PROC = proc
    server_url = f"http://127.0.0.1:{port}/v1"
    _MANAGED_LLAMA_URL = server_url
    global _STOPPED_BY_USER
    _STOPPED_BY_USER = False
    if not _ATEXIT_REGISTERED:
        atexit.register(stop_managed_llama_server)
        _ATEXIT_REGISTERED = True

    deadline = time.perf_counter() + startup_timeout
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            tail = "\n".join(get_llama_log_tail(15))
            stop_managed_llama_server()
            if proc.returncode == 3236495362 and not tail:
                tail = (
                    "Blocked by Windows Smart App Control / Code Integrity "
                    "(0xC0E90002 / STATUS_SYSTEM_INTEGRITY_POLICY_VIOLATION). "
                    "Retry once after Windows security/OneDrive finishes syncing, "
                    "or check Windows Security -> App & browser control -> Smart App Control."
                )
            raise RuntimeError(f"llama-server exited early (code {proc.returncode}):\n{tail}")
        if _is_llama_server_ready(server_url, timeout=1.0):
            return server_url
        time.sleep(0.5)

    stop_managed_llama_server()
    raise RuntimeError(f"llama-server did not become ready within {startup_timeout:.0f}s.")


def ensure_vlm_healthy(auto_restart: bool = True, profile: str | None = None) -> dict:
    """Verify VLM backend readiness; restart or swap managed llama-server profile when needed."""
    status = get_managed_llama_status()
    target_profile = (profile or _ACTIVE_SERVER_PROFILE or "vl").strip().lower()
    profile_mismatch = target_profile != _ACTIVE_SERVER_PROFILE

    if target_profile == "indic" and _CONFIGURED_VL_SERVER_URL is None:
        if auto_restart and (profile_mismatch or not status["ready"]):
            previous_port = _MANAGED_LLAMA_PORT
            restarted_url = start_managed_llama_server(
                concurrency=1,
                gpu_layers=_MANAGED_LLAMA_GPU_LAYERS,
                preferred_port=previous_port,
                reuse_existing=not profile_mismatch and bool(status["ready"]),
                profile="indic",
            )
            status = get_managed_llama_status()
            status["auto_restarted"] = True
            status["profile_switched"] = profile_mismatch
            status["port_changed"] = bool(previous_port) and restarted_url != f"http://127.0.0.1:{previous_port}/v1"
        return status

    if _ACTIVE_VL_BACKEND != "llama-cpp-server" or (status["ready"] and not profile_mismatch):
        return status

    if auto_restart and _MANAGED_LLAMA_PORT is not None and _CONFIGURED_VL_SERVER_URL is None:
        if status.get("process_alive") or status.get("vulkan_device_lost") or profile_mismatch:
            stop_managed_llama_server()
            time.sleep(0.5)
        previous_port = _MANAGED_LLAMA_PORT
        restarted_url = start_managed_llama_server(
            concurrency=_MANAGED_LLAMA_CONCURRENCY,
            gpu_layers=_MANAGED_LLAMA_GPU_LAYERS,
            preferred_port=previous_port,
            profile=target_profile,
        )
        status = get_managed_llama_status()
        status["auto_restarted"] = True
        status["profile_switched"] = profile_mismatch
        status["port_changed"] = restarted_url != f"http://127.0.0.1:{previous_port}/v1"
    return status


def recover_managed_llama_server(force_cpu: bool = False, profile: str | None = None) -> dict:
    """Force-restart the managed llama-server after a mid-extraction VLM error."""
    target_profile = (profile or _ACTIVE_SERVER_PROFILE or "vl").strip().lower()
    if target_profile != "indic" and (_ACTIVE_VL_BACKEND != "llama-cpp-server" or _CONFIGURED_VL_SERVER_URL is not None):
        return {"restarted": False, "port_changed": False, "server_url": _CONFIGURED_VL_SERVER_URL, "cpu_fallback": False}
    if _MANAGED_LLAMA_PORT is None and target_profile != "indic":
        return {"restarted": False, "port_changed": False, "server_url": None, "cpu_fallback": False}

    previous_port = _MANAGED_LLAMA_PORT
    target_ngl = 0 if force_cpu else _MANAGED_LLAMA_GPU_LAYERS
    stop_managed_llama_server()
    time.sleep(0.6)
    restarted_url = start_managed_llama_server(
        concurrency=1 if (force_cpu or target_profile == "indic") else _MANAGED_LLAMA_CONCURRENCY,
        gpu_layers=target_ngl,
        preferred_port=previous_port,
        reuse_existing=False,
        profile=target_profile,
    )
    return {
        "restarted": True,
        "port_changed": bool(previous_port) and restarted_url != f"http://127.0.0.1:{previous_port}/v1",
        "server_url": restarted_url,
        "cpu_fallback": bool(force_cpu),
    }


def create_ocr_pipeline(
    vl_backend: str | None = None,
    vl_server_url: str | None = None,
    vl_max_concurrency: int | None = None,
):
    """Initialize PaddleOCR-VL 1.5 using llama-cpp-server (Vulkan/CPU) by default."""
    global _ACTIVE_VL_BACKEND, _CONFIGURED_VL_SERVER_URL
    _CONFIGURED_VL_SERVER_URL = None
    cpu_threads = _optimal_cpu_threads()
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)

    try:
        import paddle
        if hasattr(paddle, "set_num_threads"):
            paddle.set_num_threads(cpu_threads)
    except Exception:
        pass

    backend = (vl_backend or os.environ.get("PADDLEOCR_VL_BACKEND", "llama-cpp-server")).strip().lower()
    server_url = (vl_server_url or os.environ.get("PADDLEOCR_VL_SERVER_URL", "")).strip() or None
    conc_env = os.environ.get("PADDLEOCR_VL_CONCURRENCY", "1").strip()
    concurrency = vl_max_concurrency if vl_max_concurrency is not None else (int(conc_env) if conc_env.isdigit() else 1)

    active_server_url = None
    if backend == "llama-cpp-server" or (backend == "auto" and (server_url or _llama_assets_available())):
        if server_url:
            if not _is_llama_server_ready(server_url):
                if backend == "llama-cpp-server":
                    raise RuntimeError(f"Configured llama-cpp-server is not reachable at {server_url}")
                print(f"  [Backend] Server {server_url} unreachable; falling back to native Paddle CPU.")
            else:
                active_server_url = server_url
                _CONFIGURED_VL_SERVER_URL = server_url
        else:
            try:
                active_server_url = start_managed_llama_server(concurrency=concurrency)
            except Exception as exc:
                if backend == "llama-cpp-server":
                    raise
                print(
                    f"  [WARNING] Could not start llama-server ({exc}); "
                    "falling back to slow native Paddle CPU."
                )

    from paddleocr import PaddleOCRVL
    kwargs = dict(
        pipeline_version="v1.5",
        device="cpu",
        use_layout_detection=True,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        enable_mkldnn=True,
        mkldnn_cache_capacity=200,
        cpu_threads=cpu_threads,
    )
    if active_server_url:
        _ACTIVE_VL_BACKEND = "llama-cpp-server"
        print(f"  [Backend] Using llama-cpp-server at {active_server_url} (concurrency={concurrency})")
        kwargs.update({
            "vl_rec_backend": "llama-cpp-server",
            "vl_rec_server_url": active_server_url,
            "vl_rec_max_concurrency": concurrency,
        })
    else:
        _ACTIVE_VL_BACKEND = "native"
        print("  [Backend] Using native PaddlePaddle CPU engine")

    return PaddleOCRVL(**kwargs)
