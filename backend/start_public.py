"""Launch PaddleOCR API server alongside a Cloudflare quick tunnel and print both URLs."""
from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from app_paths import APP_DIR

BASE_DIR = APP_DIR
LOCAL_HOST = "127.0.0.1"
LOCAL_PORT = int(os.environ.get("PORT", "8000"))
LOCAL_BASE = f"http://{LOCAL_HOST}:{LOCAL_PORT}"
_TUNNEL_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def find_cloudflared() -> str | None:
    found = shutil.which("cloudflared")
    if found:
        return found
    for candidate in (
        Path(r"C:\Program Files (x86)\cloudflared\cloudflared.exe"),
        Path(r"C:\Program Files\cloudflared\cloudflared.exe"),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _is_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def _terminate_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _print_banner(public_url: str, *, api_reused: bool) -> None:
    status_note = " (reusing already-running server)" if api_reused else ""
    print("", flush=True)
    print("=======================================================", flush=True)
    print(f"Frontend UI : {LOCAL_BASE}/workspace{status_note}", flush=True)
    print(f"Public URL  : {public_url}/workspace", flush=True)
    print(f"Swagger Docs: {public_url}/docs", flush=True)
    print("Health Check: " + f"{public_url}/health", flush=True)
    print("Note: Temporary link; stops when this window closes.", flush=True)
    print("=======================================================", flush=True)
    print("", flush=True)


def main() -> int:
    cloudflared_exe = find_cloudflared()
    if not cloudflared_exe:
        print(
            "[ERROR] cloudflared is not installed.\n"
            "Install it with:\n"
            "  winget install --id Cloudflare.cloudflared -e",
            flush=True,
        )
        return 1

    tunnel_url_holder: dict[str, str] = {}
    url_ready = threading.Event()
    api_ready = threading.Event()
    banner_printed = threading.Event()
    print_lock = threading.Lock()
    api_reused = _is_port_open(LOCAL_HOST, LOCAL_PORT)

    def _maybe_print_banner() -> None:
        with print_lock:
            if banner_printed.is_set():
                return
            if url_ready.is_set() and api_ready.is_set():
                banner_printed.set()
                _print_banner(tunnel_url_holder["url"], api_reused=api_reused)

    tunnel_proc: subprocess.Popen | None = None
    api_proc: subprocess.Popen | None = None

    try:
        tunnel_proc = subprocess.Popen(
            [cloudflared_exe, "tunnel", "--url", LOCAL_BASE, "--no-autoupdate"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def _watch_tunnel() -> None:
            assert tunnel_proc is not None and tunnel_proc.stdout is not None
            for line in tunnel_proc.stdout:
                match = _TUNNEL_URL_RE.search(line)
                if match and not url_ready.is_set():
                    tunnel_url_holder["url"] = match.group(0)
                    url_ready.set()
                    _maybe_print_banner()

        tunnel_thread = threading.Thread(target=_watch_tunnel, daemon=True)
        tunnel_thread.start()

        if api_reused:
            api_ready.set()
            print(f"[Public Tunnel] Server already running at {LOCAL_BASE}. Waiting for tunnel URL...", flush=True)
            _maybe_print_banner()
            while tunnel_proc.poll() is None:
                time.sleep(0.5)
            return int(tunnel_proc.returncode or 0)

        api_proc = subprocess.Popen(
            [sys.executable, "-u", str(BASE_DIR / "api.py")],
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        assert api_proc.stdout is not None
        for line in api_proc.stdout:
            print(line, end="", flush=True)
            if not api_ready.is_set() and (
                "Application startup complete" in line or "API is live" in line
            ):
                api_ready.set()
                _maybe_print_banner()
            if url_ready.is_set() and api_ready.is_set() and not banner_printed.is_set():
                _maybe_print_banner()

        return int(api_proc.wait() or 0)
    except KeyboardInterrupt:
        print("\nStopping public tunnel and API server...", flush=True)
        return 0
    finally:
        _terminate_proc(tunnel_proc)
        _terminate_proc(api_proc)


if __name__ == "__main__":
    raise SystemExit(main())
