# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Convergence verdict, baseline gate, and the one action worth taking next."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from autofork.ui.theme import COLORS

# Spec section 5. Below the baseline, more tuning is the wrong advice: no
# hyperparameter recovers a signal the data does not contain.
NO_SIGNAL_HEADLINE = "No learnable signal in this matrix"
NO_SIGNAL_DETAIL = (
    "The model did not beat a mean predictor. That is a data problem, not a "
    "hyperparameter one — check the envelope and the target vector."
)

# Keys must exist in theme.COLORS; the palette is fixed by DESIGN.md and has no
# red, so both "needs another go" states share amber with the other advisories.
_TONE = {
    "converged": "success",
    "still_improving": "signal_blue",
    "plateau": "amber",
    "diverging": "amber",
}

# Verdicts where a search beats a guess. Not divergence: that has one known
# cause and one known fix, so a ladder would burn 700 epochs to rediscover it.
_TUNABLE_STATES = frozenset({"plateau"})


class VerdictBanner(QWidget):
    suggestion_accepted = Signal(object)
    tune_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._suggestion = None

        self.headline = QLabel("")
        self.headline.setStyleSheet("font-weight:600;")
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setObjectName("Eyebrow")

        self.button = QPushButton("")
        self.button.clicked.connect(self._on_clicked)
        self.button.setVisible(False)

        self.btn_tune = QPushButton("Auto-tune")
        self.btn_tune.clicked.connect(self.tune_requested.emit)
        self.btn_tune.setVisible(False)

        row = QHBoxLayout()
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(self.headline)
        text.addWidget(self.detail)
        row.addLayout(text, 1)
        row.addWidget(self.button)
        row.addWidget(self.btn_tune)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(row)

    @property
    def headline_text(self) -> str:
        return self.headline.text()

    @property
    def suggestion_visible(self) -> bool:
        # isHidden(), not isVisible(): the latter is False whenever the parent
        # window is not on screen, which says nothing about this button.
        return not self.button.isHidden()

    @property
    def tune_visible(self) -> bool:
        return not self.btn_tune.isHidden()

    def set_verdict(self, verdict, suggestion, unit: str = "epoch") -> None:
        self._suggestion = suggestion
        if not verdict.beats_baseline:
            self.headline.setText(NO_SIGNAL_HEADLINE)
            self.detail.setText(NO_SIGNAL_DETAIL)
            self.headline.setStyleSheet(
                f"font-weight:600; color:{COLORS['amber']};"
            )
            self.button.setVisible(False)
            self.btn_tune.setVisible(False)
            return

        self.headline.setText(verdict.reason)
        self.detail.setText(
            f"{verdict.state.replace('_', ' ')} · stopped at {unit} "
            f"{verdict.stopped_epoch} · beats the mean baseline"
        )
        tone = COLORS.get(
            _TONE.get(verdict.state, "signal_blue"), COLORS["signal_blue"]
        )
        self.headline.setStyleSheet(f"font-weight:600; color:{tone};")

        self.btn_tune.setVisible(verdict.state in _TUNABLE_STATES)

        if suggestion is None:
            self.button.setVisible(False)
        else:
            self.button.setText(suggestion.label)
            self.button.setVisible(True)

    def clear(self) -> None:
        self._suggestion = None
        self.headline.setText("")
        self.headline.setStyleSheet("font-weight:600;")
        self.detail.setText("")
        self.button.setVisible(False)
        self.btn_tune.setVisible(False)

    def _on_clicked(self) -> None:
        if self._suggestion is not None:
            self.suggestion_accepted.emit(self._suggestion)
