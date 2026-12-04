# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""QApplication bootstrap: apply global QSS + app icon, open MainWindow."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

from autofork.import_bootstrap import preload_science_dependencies

preload_science_dependencies()

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtGui import QIcon  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from autofork.ui.main_window import MainWindow  # noqa: E402
from autofork.ui.theme import build_qss  # noqa: E402

APP_NAME = "AutoFork"
APP_USER_MODEL_ID = "Rotopower.AutoFork"
ICON_PATH = Path(__file__).resolve().parent / "assets" / "autofork.ico"

# How long after the window appears to send the icon a second time. The taskbar
# button exists immediately, so this only has to outlast the shell settling on
# its placeholder; measured working at 1.2 s against a 6 s startup.
TASKBAR_ICON_REFRESH_MS = 1200


def user_data_root() -> Path:
    """Return the per-user writable data directory for this app.

    Spelled out rather than taken from ``QStandardPaths``: that reads the
    application name off the ``QApplication``, so it would answer differently
    depending on whether one exists yet, and ``default_run_root`` is called
    from tests where one does not.
    """
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / APP_NAME


def default_run_root() -> Path:
    """Return the directory for generated run artifacts.

    A frozen build unpacks into an install directory the user cannot write to
    (``Program Files``, or the read-only bundle itself), so its runs go to the
    per-user data directory. Running from source keeps the repository-local
    ``runs/`` folder: that is what NFR-3 documents and where existing runs are.
    """
    if getattr(sys, "frozen", False):
        return user_data_root() / "runs"
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "runs"


def apply_app_icon(app: QApplication) -> None:
    """Put the Rotopower mark on every top-level window.

    The explicit AppUserModelID must be set before any window exists, or the
    Windows taskbar groups the app under python.exe and shows Python's icon.
    """
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    app.setWindowIcon(QIcon(str(ICON_PATH)))


def refresh_taskbar_icon(window: QWidget) -> None:
    """Send the icon again once the taskbar button exists.

    AutoFork takes seconds to start (torch, sklearn, matplotlib), and Windows
    settles the button on a generic placeholder when the first window arrives
    that late — it never re-reads the window icon on its own. A second icon
    assignment after the button exists is what replaces the placeholder.
    Reproducible with nothing but a 6 s delay before the first window.
    """
    QTimer.singleShot(
        TASKBAR_ICON_REFRESH_MS, lambda: window.setWindowIcon(QIcon(str(ICON_PATH)))
    )


def run() -> int:
    app = QApplication([])
    app.setStyleSheet(build_qss())
    apply_app_icon(app)
    window = MainWindow(default_run_root())
    window.showMaximized()
    refresh_taskbar_icon(window)
    return app.exec()
