"""Loss curve that grows one point per reported epoch."""
from __future__ import annotations

import math
import time

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget

from autofork.ui.theme import COLORS

# Redraws are throttled: 200 epochs of full redraws would starve the GUI thread
# without making the curve any more readable.
REDRAW_INTERVAL_S = 0.1


class LiveLossChart(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._epochs: list[int] = []
        self._train: list[float] = []
        self._val: list[float] = []
        self._last_draw = 0.0
        # Renamed per tier: an epoch loop reports epochs, a closed-form sweep
        # reports components. Both arrive through the same EpochUpdate.
        self._unit = "epoch"

        self._figure = Figure(figsize=(5, 2.6), tight_layout=True)
        self._axes = self._figure.add_subplot(111)
        self._canvas = FigureCanvasQTAgg(self._figure)
        # A floor, not a preference. Axis labels, ticks and legend cost a fixed
        # ~110px whatever the widget height, so below the figure's own 260px the
        # plot area collapses to a sliver. The canvas has no minimum of its own,
        # so without this the attempt table squeezes the curve until it is
        # unreadable. The table degrades gracefully instead -- it scrolls.
        self.setMinimumHeight(int(self._figure.get_figheight() * self._figure.dpi))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._canvas)
        self._render_empty("Pick a model and press Train to see the loss curve.")

    @property
    def point_count(self) -> int:
        return len(self._epochs)

    @property
    def progress_unit(self) -> str:
        return self._unit

    def set_progress_unit(self, word: str) -> None:
        """Name one reported step — "epoch" for an epoch loop, "component" for
        a closed-form sweep. Affects the axis label and the waiting message."""
        self._unit = word

    def start_attempt(self, n: int) -> None:
        self._epochs, self._train, self._val = [], [], []
        self._attempt = n
        self._last_draw = 0.0
        self._render_empty(f"Attempt {n} — waiting for the first {self._unit}…")

    def append(self, update) -> None:
        self._epochs.append(update.epoch)
        self._train.append(update.train_loss)
        self._val.append(
            update.train_loss if update.val_loss is None else update.val_loss
        )
        now = time.monotonic()
        if now - self._last_draw >= REDRAW_INTERVAL_S:
            self._last_draw = now
            self._redraw()

    def flush(self) -> None:
        """Force the final redraw, so the last epochs are never left off."""
        self._redraw()

    def clear(self) -> None:
        self._epochs, self._train, self._val = [], [], []
        self._render_empty("Pick a model and press Train to see the loss curve.")

    def _render_empty(self, message: str) -> None:
        self._axes.clear()
        self._axes.set_axis_off()
        self._axes.text(
            0.5, 0.5, message, ha="center", va="center", fontsize=9,
            color=COLORS["signal_blue"], transform=self._axes.transAxes,
        )
        self._canvas.draw_idle()

    def _redraw(self) -> None:
        self._axes.clear()
        if not self._epochs:
            self._canvas.draw_idle()
            return
        self._axes.set_axis_on()
        self._axes.plot(self._epochs, self._train, label="train", linewidth=1.4)
        self._axes.plot(self._epochs, self._val, label="validation", linewidth=1.4)
        self._axes.set_xlabel(self._unit, fontsize=8)
        self._axes.set_ylabel("loss", fontsize=8)
        self._axes.tick_params(labelsize=8)
        # A log scale keeps the interesting tail readable, but only when every
        # plotted value is finite and positive — a diverging run has neither.
        finite = [v for v in self._train + self._val if math.isfinite(v) and v > 0]
        if len(finite) == len(self._train) + len(self._val):
            self._axes.set_yscale("log")
        self._axes.legend(fontsize=8, frameon=False)
        self._canvas.draw_idle()
