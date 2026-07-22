"""QApplication bootstrap: apply global QSS, open MainWindow."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication

from autofork.ui.main_window import MainWindow
from autofork.ui.theme import build_qss


def default_run_root() -> Path:
    """Return the repository-local directory for generated run artifacts."""
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "runs"


def run() -> int:
    app = QApplication([])
    app.setStyleSheet(build_qss())
    window = MainWindow(default_run_root())
    window.show()
    return app.exec()
