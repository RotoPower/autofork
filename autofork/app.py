"""QApplication bootstrap: apply global QSS + app icon, open MainWindow."""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

from autofork.import_bootstrap import preload_science_dependencies

preload_science_dependencies()

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtGui import QIcon  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from autofork.ui.main_window import MainWindow  # noqa: E402
from autofork.ui.theme import build_qss  # noqa: E402

APP_USER_MODEL_ID = "Rotopower.AutoFork"
ICON_PATH = Path(__file__).resolve().parent / "assets" / "autofork.ico"

# How long after the window appears to send the icon a second time. The taskbar
# button exists immediately, so this only has to outlast the shell settling on
# its placeholder; measured working at 1.2 s against a 6 s startup.
TASKBAR_ICON_REFRESH_MS = 1200


def default_run_root() -> Path:
    """Return the repository-local directory for generated run artifacts."""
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
