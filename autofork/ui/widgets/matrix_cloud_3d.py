"""3D matrix cloud (angle × load × strain channel) embedded in Qt — PRD §10/M6."""
from __future__ import annotations

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers the 3d projection
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from autofork.core.matrix import SG_COLUMNS
from autofork.ui.theme import COLORS, matplotlib_rc


class MatrixCloud3D(QWidget):
    def __init__(self) -> None:
        super().__init__()
        matplotlib.rcParams.update(matplotlib_rc())
        self._df = None
        self._rec = None
        self._target = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.channel_combo = QComboBox()
        for col in SG_COLUMNS:
            self.channel_combo.addItem(col, col)
        self.channel_combo.currentIndexChanged.connect(self._render)
        layout.addWidget(self.channel_combo)

        self._fig = Figure(figsize=(6, 4.5), tight_layout=True)
        self._canvas = FigureCanvasQTAgg(self._fig)
        layout.addWidget(self._canvas)
        self._ax = self._fig.add_subplot(111, projection="3d")

    @property
    def ax(self):
        return self._ax

    def set_matrix(self, df) -> None:
        self._df = df
        self.render_if_needed()

    def set_recommendation(self, rec, target) -> None:
        self._rec = rec
        self._target = list(target)
        self.render_if_needed()

    def render_if_needed(self) -> None:
        if self.isVisible() and self._df is not None:
            self._render()

    def clear(self) -> None:
        self._df = None
        self._rec = None
        self._target = None
        self._ax.clear()
        self._canvas.draw()

    def _render(self, *_args) -> None:
        if self._df is None:
            return
        col = self.channel_combo.currentData()
        self._ax.clear()
        x = self._df["angle"].to_numpy()
        y = self._df["load"].to_numpy()
        z = self._df[col].to_numpy()
        self._ax.scatter(x, y, z, c=z, cmap="viridis", s=24, depthshade=True)
        self._ax.set_xlabel("angle (°)")
        self._ax.set_ylabel("load (kN)")
        self._ax.set_zlabel(f"{col} (µε)")
        if self._rec is not None and self._target is not None:
            ch_idx = self.channel_combo.currentIndex()
            zr = self._target[ch_idx]
            z_floor = float(z.min())
            self._ax.plot(
                [self._rec.angle, self._rec.angle],
                [self._rec.load, self._rec.load],
                [z_floor, zr],
                color=COLORS["signal_blue"], linewidth=1.5,
            )
            self._ax.scatter(
                [self._rec.angle], [self._rec.load], [zr],
                color=COLORS["signal_blue"], s=140, marker="*",
                edgecolors="white", linewidths=1.0, depthshade=False,
            )
        self._canvas.draw()


class MatrixCloudDialog(QDialog):
    """Non-blocking window hosting the 3D matrix cloud.

    Created once by MainWindow and shown/raised on demand — data is pushed into
    `self.cloud` whenever a matrix/recommendation lands, and the deferred render
    fires on show (MatrixCloud3D only renders while visible).
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AutoFork — 3D Matrix Cloud")
        self.resize(760, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(14)

        header = QHBoxLayout()
        title = QLabel("3D MATRIX CLOUD")
        title.setObjectName("Eyebrow")
        header.addWidget(title)
        header.addStretch(1)
        badge = QLabel("PLACEHOLDER")
        badge.setStyleSheet(
            "color:#92400E; background:#FEF3C7; border:1px solid #FCD34D;"
            " border-radius:999px; padding:2px 8px; font-weight:600; font-size:10px;"
        )
        header.addWidget(badge)
        layout.addLayout(header)

        sub = QLabel("angle × load × strain channel — strain is a random stub (PRD M5)")
        sub.setObjectName("Eyebrow")
        layout.addWidget(sub)

        self.cloud = MatrixCloud3D()
        layout.addWidget(self.cloud, 1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        close_row.addWidget(close_btn)
        layout.addLayout(close_row)

    def showEvent(self, event) -> None:  # noqa: N802 — Qt override
        super().showEvent(event)
        self.cloud.render_if_needed()
