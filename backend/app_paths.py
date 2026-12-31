"""Central path resolution for source and PyInstaller-frozen ONSK desktop builds.

Read-only assets (models, tools, frontend) resolve under APP_DIR or FRONTEND_DIR.
Writable runtime data (outputs, logs, temp files) resolve under DATA_DIR.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

FROZEN: bool = bool(getattr(sys, "frozen", False))

if FROZEN:
    APP_DIR: Path = Path(sys.executable).resolve().parent
    _local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    DATA_DIR: Path = (
        Path(_local_app_data) / "ONSK"
        if _local_app_data
        else Path.home() / "AppData" / "Local" / "ONSK"
    )
    FRONTEND_DIR: Path = APP_DIR / "frontend" / "dist"
else:
    APP_DIR = Path(__file__).resolve().parent
    DATA_DIR = APP_DIR
    FRONTEND_DIR = APP_DIR.parent / "frontend" / "dist"
