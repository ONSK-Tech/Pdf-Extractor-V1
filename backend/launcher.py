"""PySide6 desktop launcher for the ONSK PDF Extractor Workspace."""
from __future__ import annotations

import multiprocessing
import os
import sys
import threading

# Must execute before any other heavy initialization for PyInstaller compatibility.
if __name__ == "__main__":
    multiprocessing.freeze_support()

from app_paths import APP_DIR, DATA_DIR, FROZEN, FRONTEND_DIR

APP_LOG_PATH = DATA_DIR / "logs" / "app.log"
_LOG_HANDLER = None


class _RotatingLogStream:
    """Thread-safe stdout/stderr stream adapter backed by a RotatingFileHandler."""

    encoding = "utf-8"
    errors = "replace"
    closed = False

    def __init__(self, handler, prefix: str = "") -> None:
        self._handler = handler
        self._prefix = prefix
        self._lock = threading.Lock()
        self._buf = ""

    def isatty(self) -> bool:
        return False

    def readable(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def _emit_line(self, line: str) -> None:
        import logging

        record = logging.LogRecord(
            name="onsk.app",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg=f"{self._prefix}{line}",
            args=(),
            exc_info=None,
        )
        self._handler.handle(record)

    def write(self, data) -> int:
        if data is None:
            return 0
        if isinstance(data, (bytes, bytearray)):
            text = data.decode("utf-8", errors="replace")
        else:
            text = str(data)
        if not text:
            return 0
        with self._lock:
            self._buf += text.replace("\r\n", "\n").replace("\r", "\n")
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                self._emit_line(line)
            if self._buf:
                # Keep progress/prompt lines flushed promptly even without trailing newline.
                self._handler.flush()
        return len(text)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        with self._lock:
            if self._buf:
                self._emit_line(self._buf)
                self._buf = ""
            try:
                self._handler.flush()
            except Exception:
                pass


def _install_log_redirection() -> None:
    """Redirect stdout/stderr to %LOCALAPPDATA%\\ONSK\\logs\\app.log when frozen or consoleless."""
    global _LOG_HANDLER
    if _LOG_HANDLER is not None:
        return
    if not FROZEN and sys.stdout is not None and sys.stderr is not None:
        return
    import atexit
    import logging
    from logging.handlers import RotatingFileHandler
    import time

    APP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        str(APP_LOG_PATH),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
        delay=False,
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    _LOG_HANDLER = handler

    stdout_stream = _RotatingLogStream(handler, prefix="")
    stderr_stream = _RotatingLogStream(handler, prefix="[stderr] ")
    sys.stdout = stdout_stream
    sys.stderr = stderr_stream
    # Keep sys.__stdout__/sys.__stderr__ as None when consoleless so libraries
    # like playwright._impl.transport._get_stderr_fileno() fall back to None
    # instead of calling fileno() on _RotatingLogStream (or locking app.log
    # across child processes and breaking Windows log rotation).

    def _flush_logs() -> None:
        try:
            stdout_stream.flush()
            stderr_stream.flush()
            handler.flush()
        except Exception:
            pass

    atexit.register(_flush_logs)
    print(f"=== ONSK PDF Extractor started (pid={os.getpid()}, frozen={FROZEN}, time={time.strftime('%Y-%m-%d %H:%M:%S')}) ===", flush=True)


_install_log_redirection()

import socket
import traceback
from pathlib import Path
from typing import Optional
import urllib.request

if FROZEN:
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(APP_DIR / "ms-playwright")
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(APP_DIR / "paddlex_cache")
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

HOST = "127.0.0.1"
PORT = 8000
HEALTH_URL = f"http://{HOST}:{PORT}/health"
WORKSPACE_URL = f"http://{HOST}:{PORT}/workspace"
STARTUP_TIMEOUT_SECONDS = 180.0

_DOWNLOAD_FILTERS = {
    ".docx": "Word Document (*.docx);;All Files (*.*)",
    ".pdf": "PDF Document (*.pdf);;All Files (*.*)",
    ".xlsx": "Excel Workbook (*.xlsx);;All Files (*.*)",
    ".zip": "ZIP Archive (*.zip);;All Files (*.*)",
}


def _find_window_icon() -> Optional[Path]:
    candidates = (
        FRONTEND_DIR / "assets",
        APP_DIR / "frontend" / "src" / "assets",
        APP_DIR.parent / "frontend" / "src" / "assets",
    )
    for folder in candidates:
        if not folder.is_dir():
            continue
        direct = folder / "onsk-mark.png"
        if direct.is_file():
            return direct
        matches = sorted(folder.glob("onsk-mark-*.png"))
        if matches:
            return matches[0]
    return None


def _is_port_free(host: str, port: int) -> bool:
    """Return True only if we can exclusively bind (host, port) right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def _probe_health(timeout: float = 1.5) -> tuple[bool, Optional[str]]:
    """Return (ready, status_text) from our own local /health endpoint."""
    try:
        req = urllib.request.Request(HEALTH_URL, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                import json

                data = json.loads(resp.read().decode("utf-8"))
                status = str(data.get("status") or "")
                if status in {"healthy", "standby"}:
                    return True, status
                return False, status or "starting"
            return False, f"HTTP {resp.status}"
    except Exception:
        return False, None


class _ServerController:
    """Owns the background FastAPI/Uvicorn thread started by this launcher."""

    def __init__(self) -> None:
        self._thread: Optional[threading.Thread] = None
        self._uvicorn_server = None
        self._api_module = None
        self._error: Optional[str] = None
        self._started = threading.Event()
        self._stopping = False
        self._lock = threading.Lock()

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def error(self) -> Optional[str]:
        with self._lock:
            return self._error

    def start(self) -> None:
        if self._thread is not None:
            return

        def _worker() -> None:
            try:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                os.chdir(DATA_DIR)
                import api as api_mod

                self._api_module = api_mod

                def _capture_server(srv) -> None:
                    self._uvicorn_server = srv
                    self._started.set()

                api_mod.run_server(
                    host=HOST,
                    port=PORT,
                    on_server_created=_capture_server,
                )
            except BaseException as exc:
                if isinstance(exc, SystemExit) and (exc.code in (0, None) or self._stopping):
                    return
                tb = traceback.format_exc()
                with self._lock:
                    self._error = f"{exc}\n\n{tb}"
            finally:
                self._started.set()

        self._thread = threading.Thread(target=_worker, name="onsk-fastapi-server", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._stopping:
            return
        self._stopping = True

        srv = self._uvicorn_server
        if srv is not None:
            try:
                srv.should_exit = True
                srv.force_exit = True
            except Exception:
                pass

        # Stop managed llama-server explicitly even if Uvicorn was still booting.
        api_mod = self._api_module
        if api_mod is not None and hasattr(api_mod, "stop_managed_llama_server"):
            try:
                api_mod.stop_managed_llama_server(standby=False)
            except TypeError:
                try:
                    api_mod.stop_managed_llama_server()
                except Exception:
                    pass
            except Exception:
                pass
        else:
            try:
                from vlm_server import stop_managed_llama_server

                stop_managed_llama_server()
            except Exception:
                pass

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)


def main() -> int:
    # Ensure writable runtime directory exists before importing Qt/backend.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(DATA_DIR)

    from PySide6.QtCore import Qt, QTimer, QUrl
    from PySide6.QtGui import QColor, QFont, QIcon
    from PySide6.QtWebEngineCore import (
        QWebEngineDownloadRequest,
        QWebEngineProfile,
        QWebEngineSettings,
    )
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import (
        QApplication,
        QFileDialog,
        QLabel,
        QMainWindow,
        QMessageBox,
        QProgressBar,
        QStackedWidget,
        QVBoxLayout,
        QWidget,
    )

    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "ONSK.PDFExtractor.1.0"
            )
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("ONSK PDF Extractor")
    app.setOrganizationName("ONSK")

    icon_path = _find_window_icon()
    if icon_path is not None:
        app.setWindowIcon(QIcon(str(icon_path)))

    # Never connect to an existing server this launcher did not start.
    if not _is_port_free(HOST, PORT):
        QMessageBox.critical(
            None,
            "ONSK PDF Extractor — Port Busy",
            f"Port {PORT} on {HOST} is already in use by another application.\n\n"
            "Close the existing process using port 8000 (for example, another "
            "ONSK PDF Extractor window or start_server.bat) and launch again.",
        )
        return 1

    controller = _ServerController()
    app.aboutToQuit.connect(controller.stop)

    window = QMainWindow()
    window.setWindowTitle("ONSK PDF Extractor")
    window.resize(1280, 820)
    window.setMinimumSize(900, 600)
    if icon_path is not None:
        window.setWindowIcon(QIcon(str(icon_path)))

    stack = QStackedWidget()
    window.setCentralWidget(stack)

    # Page 0: responsive loading screen shown while backend & OCR engine start.
    loading_widget = QWidget()
    loading_widget.setStyleSheet("background-color: #f8fafc;")
    loading_layout = QVBoxLayout(loading_widget)
    loading_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
    loading_layout.setSpacing(12)

    title_label = QLabel("ONSK PDF Extractor")
    title_font = QFont("Segoe UI", 22, QFont.Weight.Bold)
    title_label.setFont(title_font)
    title_label.setStyleSheet("color: #022354;")
    title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

    status_label = QLabel("Starting offline extraction engine…")
    status_font = QFont("Segoe UI", 11)
    status_label.setFont(status_font)
    status_label.setStyleSheet("color: #475569;")
    status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

    progress_bar = QProgressBar()
    progress_bar.setRange(0, 0)
    progress_bar.setFixedWidth(320)
    progress_bar.setFixedHeight(8)
    progress_bar.setTextVisible(False)
    progress_bar.setStyleSheet(
        "QProgressBar { background: #e2e8f0; border: none; border-radius: 4px; }"
        "QProgressBar::chunk { background: #025ba8; border-radius: 4px; }"
    )

    hint_label = QLabel("First launch may take 20–60 seconds while local models load.")
    hint_label.setStyleSheet("color: #64748b; font-size: 11px;")
    hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

    loading_layout.addWidget(title_label)
    loading_layout.addWidget(status_label)
    loading_layout.addWidget(progress_bar)
    loading_layout.addWidget(hint_label)
    stack.addWidget(loading_widget)

    # Page 1: Qt WebEngine workspace view.
    web_view = QWebEngineView()
    web_view.page().setBackgroundColor(QColor("#f8fafc"))

    settings = web_view.settings()
    settings.setAttribute(QWebEngineSettings.WebAttribute.FullScreenSupportEnabled, True)
    settings.setAttribute(QWebEngineSettings.WebAttribute.PluginsEnabled, True)
    settings.setAttribute(QWebEngineSettings.WebAttribute.PdfViewerEnabled, True)
    settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows, True)
    settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)

    def _on_fullscreen_requested(request) -> None:
        request.accept()
        if request.toggleOn():
            window.showFullScreen()
        else:
            window.showNormal()

    web_view.page().fullScreenRequested.connect(_on_fullscreen_requested)

    def _on_download_requested(download: QWebEngineDownloadRequest) -> None:
        suggested = download.downloadFileName() or "download"
        suffix = Path(suggested).suffix.lower()
        file_filter = _DOWNLOAD_FILTERS.get(suffix, "All Files (*.*)")
        default_dir = Path.home() / "Downloads"
        if not default_dir.is_dir():
            default_dir = Path.home()
        default_path = str(default_dir / suggested)

        save_path, _ = QFileDialog.getSaveFileName(
            window,
            "Save Export File",
            default_path,
            file_filter,
        )
        if not save_path:
            download.cancel()
            return

        target = Path(save_path)
        if suffix and not target.suffix:
            target = target.with_suffix(suffix)
        download.setDownloadDirectory(str(target.parent))
        download.setDownloadFileName(target.name)
        download.accept()

        def _on_state_changed(state) -> None:
            if state == QWebEngineDownloadRequest.DownloadState.DownloadCompleted:
                window.statusBar().showMessage(f"Saved: {target.name}", 4000)
            elif state == QWebEngineDownloadRequest.DownloadState.DownloadInterrupted:
                QMessageBox.warning(
                    window,
                    "Download Failed",
                    f"Could not save '{target.name}'.\n{download.interruptReasonString()}",
                )

        download.stateChanged.connect(_on_state_changed)

    profile: QWebEngineProfile = web_view.page().profile()
    profile.downloadRequested.connect(_on_download_requested)
    stack.addWidget(web_view)

    # Override closeEvent so closing the window always stops llama-server & exits.
    def _handle_close(event) -> None:
        poll_timer.stop()
        controller.stop()
        event.accept()

    window.closeEvent = _handle_close

    # Non-blocking background health probe keeps the Qt UI responsive during boot.
    probe_state = {"in_flight": False, "ready": False, "status": None, "elapsed": 0.0}
    import time

    boot_started = time.perf_counter()

    def _run_probe_bg() -> None:
        ok, st = _probe_health(timeout=1.5)
        probe_state["ready"] = ok
        probe_state["status"] = st
        probe_state["in_flight"] = False

    def _show_fatal(title: str, message: str) -> None:
        poll_timer.stop()
        controller.stop()
        QMessageBox.critical(window, title, message)
        window.close()
        app.exit(1)

    def _poll_startup() -> None:
        elapsed = time.perf_counter() - boot_started
        err = controller.error
        if err:
            _show_fatal(
                "ONSK PDF Extractor — Startup Error",
                "The local backend failed to start:\n\n"
                + err[:1400]
                + f"\n\nLogs: {APP_LOG_PATH}",
            )
            return

        if not controller.is_alive and elapsed > 2.0:
            _show_fatal(
                "ONSK PDF Extractor — Startup Error",
                "The local backend process stopped unexpectedly before becoming ready.\n\n"
                f"App log: {APP_LOG_PATH}\n"
                f"Engine log: {DATA_DIR / 'outputs' / 'logs' / 'llama_server.log'}",
            )
            return

        if probe_state["ready"] and controller.is_alive:
            poll_timer.stop()
            web_view.load(QUrl(WORKSPACE_URL))
            stack.setCurrentWidget(web_view)
            return

        if elapsed > STARTUP_TIMEOUT_SECONDS:
            _show_fatal(
                "ONSK PDF Extractor — Startup Timeout",
                f"The offline extraction engine did not become ready within {int(STARTUP_TIMEOUT_SECONDS)} seconds.\n\n"
                f"App log: {APP_LOG_PATH}\n"
                f"Engine log: {DATA_DIR / 'outputs' / 'logs' / 'llama_server.log'}",
            )
            return

        status_label.setText(f"Starting offline extraction engine… ({int(elapsed)}s)")
        if not probe_state["in_flight"]:
            probe_state["in_flight"] = True
            threading.Thread(target=_run_probe_bg, daemon=True).start()

    poll_timer = QTimer(window)
    poll_timer.setInterval(400)
    poll_timer.timeout.connect(_poll_startup)

    window.show()
    controller.start()
    poll_timer.start()

    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
