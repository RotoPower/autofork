# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""matplotlib diagnostic charts embedded in Qt (FigureCanvasQTAgg)."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from autofork.core.diagnostics import Diagnostics
from autofork.ui.theme import COLORS, matplotlib_rc


class TrainingCharts(FigureCanvasQTAgg):
    def __init__(self) -> None:
        self._fig = Figure(figsize=(7, 4.5), tight_layout=True)
        super().__init__(self._fig)
        matplotlib.rcParams.update(matplotlib_rc())

    def render(self, diagnostics: Diagnostics) -> None:
        d = diagnostics.plot_data
        self._fig.clear()
        blue = COLORS["signal_blue"]
        teal = COLORS["live_teal"]
        gray = COLORS["instrument_gray"]

        # Actual vs predicted — angle
        ax1 = self._fig.add_subplot(2, 2, 1)
        ax1.scatter(d["actual_angle"], d["predicted_angle"], color=blue, s=18)
        _add_identity(ax1, d["actual_angle"], d["predicted_angle"], gray)
        ax1.set_title("Angle: actual vs predicted")
        ax1.set_xlabel("actual"); ax1.set_ylabel("predicted")

        # Actual vs predicted — load
        ax2 = self._fig.add_subplot(2, 2, 2)
        ax2.scatter(d["actual_load"], d["predicted_load"], color=teal, s=18)
        _add_identity(ax2, d["actual_load"], d["predicted_load"], gray)
        ax2.set_title("Load: actual vs predicted")
        ax2.set_xlabel("actual"); ax2.set_ylabel("predicted")

        # Residuals — angle
        ax3 = self._fig.add_subplot(2, 2, 3)
        ax3.scatter(d["predicted_angle"], d["residual_angle"], color=blue, s=18)
        ax3.axhline(0, color=gray, linewidth=1)
        ax3.set_title("Angle residuals")
        ax3.set_xlabel("predicted"); ax3.set_ylabel("residual")

        # Residuals — load
        ax4 = self._fig.add_subplot(2, 2, 4)
        ax4.scatter(d["predicted_load"], d["residual_load"], color=teal, s=18)
        ax4.axhline(0, color=gray, linewidth=1)
        ax4.set_title("Load residuals")
        ax4.set_xlabel("predicted"); ax4.set_ylabel("residual")

        self.draw()

    def to_png_bytes(self) -> bytes:
        buf = io.BytesIO()
        self._fig.savefig(buf, format="png", dpi=110)
        return buf.getvalue()


def _add_identity(ax, actual, predicted, color) -> None:
    if not actual:
        return
    lo = min(min(actual), min(predicted))
    hi = max(max(actual), max(predicted))
    ax.plot([lo, hi], [lo, hi], color=color, linestyle="--", linewidth=1)
