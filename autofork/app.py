"""QApplication bootstrap: apply global QSS, open MainWindow."""
from __future__ import annotations

from pathlib import Path

from autofork.import_bootstrap import preload_science_dependencies

preload_science_dependencies()

from PySide6.QtWidgets import QApplication  # noqa: E402

from autofork.ui.main_window import MainWindow  # noqa: E402
from autofork.ui.theme import build_qss  # noqa: E402


def default_run_root() -> Path:
    """Return the repository-local directory for generated run artifacts."""
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "runs"


def run() -> int:
    app = QApplication([])
    app.setStyleSheet(build_qss())
    window = MainWindow(default_run_root())
    window.showMaximized()
    return app.exec()
