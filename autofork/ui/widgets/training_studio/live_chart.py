# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Loss curve that grows one point per reported epoch."""
from __future__ import annotations

import math
import time

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from autofork.ui.theme import COLORS

# Redraws are throttled: 200 epochs of full redraws would starve the GUI thread
# without making the curve any more readable.
REDRAW_INTERVAL_S = 0.1

# Above this many points the series is drawn as a bare line. At or below it every
# point gets a marker, because a short series is a set of measurements rather
# than a trend -- and a *one*-point series drawn as a line is invisible, which is
# what a pinned `n_components` produces: matplotlib's default marker is 'None',
# so a single point renders as a line with no segments and the axes come up
# empty. A 200-epoch run stays a clean line; 200 markers would be a smear.
MARKER_LIMIT = 30


class LiveLossChart(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._epochs: list[int] = []
        self._train: list[float] = []
        self._val: list[float] = []
        self._last_draw = 0.0
        self._caption = ""
        self._attempt = 0
        self._viewing = None
        # Renamed per tier: an epoch loop reports epochs, a closed-form sweep
        # reports components. Both arrive through the same EpochUpdate.
        self._unit = "epoch"

        self._figure = Figure(figsize=(5, 2.6), tight_layout=True)
        self._axes = self._figure.add_subplot(111)
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # A floor, not a preference. Axis labels, ticks and legend cost a fixed
        # ~110px whatever the widget height, so below the figure's own 260px the
        # plot area collapses to a sliver. The canvas has no minimum of its own,
        # so without this the attempt table squeezes the curve until it is
        # unreadable. The table degrades gracefully instead -- it scrolls.
        self.setMinimumHeight(int(self._figure.get_figheight() * self._figure.dpi))

        # Under the plot rather than inside it: the note explains why the axes
        # hold a single dot, and text drawn on axes that are themselves nearly
        # empty reads as a failed render.
        self._caption_label = QLabel("")
        self._caption_label.setObjectName("Eyebrow")
        self._caption_label.setWordWrap(True)
        self._caption_label.setVisible(False)
        # Surplus height belongs to the plot, not to one line of text. Measured:
        # the canvas defaults to `Preferred` (it will not take surplus) and a
        # word-wrapped QLabel to `Minimum` (it will), so at 320 px the caption
        # took 54 px to draw 16 px of text and the canvas stayed at its 260 px
        # hint. `Fixed` holds the label to its wrapped height; `Expanding` gives
        # the canvas what is left.
        caption_policy = self._caption_label.sizePolicy()
        caption_policy.setVerticalPolicy(QSizePolicy.Fixed)
        self._caption_label.setSizePolicy(caption_policy)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._canvas)
        layout.addWidget(self._caption_label)
        self._render_empty("Pick a model and press Train to see the loss curve.")

    @property
    def point_count(self) -> int:
        return len(self._epochs)

    @property
    def progress_unit(self) -> str:
        return self._unit

    @property
    def caption_text(self) -> str:
        """The note under the plot, or "" when there is nothing to explain."""
        return self._caption

    def set_progress_unit(self, word: str) -> None:
        """Name one reported step — "epoch" for an epoch loop, "component" for
        a closed-form sweep. Affects the axis label and the waiting message."""
        self._unit = word

    def start_attempt(self, n: int) -> None:
        self._epochs, self._train, self._val = [], [], []
        self._attempt = n
        self._viewing = n
        self._last_draw = 0.0
        self._refresh_caption()
        self._render_empty(f"Attempt {n} — waiting for the first {self._unit}…")

    def set_viewing(self, n: int | None) -> None:
        """Name the attempt the rest of the Studio is describing.

        The curve is not replayed -- only the last run's series is kept -- so
        when the engineer selects an older attempt the plot would otherwise be
        read as that attempt's. The caption says whose it is instead.
        """
        self._viewing = n
        self._refresh_caption()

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
        """Force the final redraw, so the last epochs are never left off.

        The caption is set here rather than in `append`: only a finished run
        knows it reported one point and no more.
        """
        self._redraw()
        self._refresh_caption()

    def _refresh_caption(self) -> None:
        """Compose the caption from every note that holds, in one place.

        Two writers now share this one line and both can hold at once -- a
        one-point sweep whose attempt is not the selected one -- so neither may
        set the caption directly or it would overwrite the other.
        """
        notes = [note for note in (self._viewing_note(), self._pinned_note()) if note]
        self._set_caption(" · ".join(notes))

    def _viewing_note(self) -> str:
        """Whose curve this is, when it is not the one being described."""
        if self._viewing is None or not self._attempt:
            return ""
        if self._viewing == self._attempt:
            return ""
        return f"Showing attempt #{self._attempt} · selected attempt #{self._viewing}"

    def _pinned_note(self) -> str:
        """Why a finished sweep has a single point, when it does.

        Deliberately about what was plotted, not about why. A sweep the engineer
        **stopped** after its first candidate lands here too, and "pinned to 1"
        would be a false claim about that run.

        Keyed off `self._unit`, which `progress_unit(tier)` sets, so no epoch
        loop can reach this -- only a closed-form tier reports "component". A
        future third unit would need this revisited.
        """
        if len(self._epochs) != 1 or self._unit != "component":
            return ""
        return (
            f"One component fitted (k = {self._epochs[0]}) — no sweep to plot. "
            "Set Components to 'auto' for the full curve."
        )

    def _set_caption(self, text: str) -> None:
        self._caption = text
        self._caption_label.setText(text)
        self._caption_label.setVisible(bool(text))

    def clear(self) -> None:
        self._epochs, self._train, self._val = [], [], []
        self._attempt = 0
        self._viewing = None
        self._set_caption("")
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
        # A short series is a set of measurements, not a trend, and a one-point
        # series drawn as a bare line has no segments to draw at all.
        marker = "o" if len(self._epochs) <= MARKER_LIMIT else None
        self._axes.plot(
            self._epochs, self._train, label="train", linewidth=1.4,
            marker=marker, markersize=4,
        )
        self._axes.plot(
            self._epochs, self._val, label="validation", linewidth=1.4,
            marker=marker, markersize=4,
        )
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
