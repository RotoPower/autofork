"""QApplication bootstrap: apply global QSS, open MainWindow."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication

from autofork.ui.main_window import MainWindow
from autofork.ui.theme import build_qss


def run() -> int:
    app = QApplication([])
    app.setStyleSheet(build_qss())
    run_root = Path.home() / "AutoFork" / "runs"
    window = MainWindow(run_root)
    window.show()
    return app.exec()
