# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Attempt history — what was tried, and how it went."""
from __future__ import annotations

import math

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

COLUMNS = ("#", "Model", "Hyperparameters", "R² test", "MAE", "RMSE", "Verdict", "Used")

# Named rather than indexed: the column order has already moved once, and every
# hard-coded index is a silent mis-render waiting to happen.
NUMBER = COLUMNS.index("#")
HYPERPARAMS = COLUMNS.index("Hyperparameters")
USED = COLUMNS.index("Used")

MISSING = "—"

# The row whose model the run actually uses. Text, not a background: the theme
# already spends the row background on "being looked at" (selection), and the
# two states are independent -- the selected row is usually also the used one,
# and each must stay legible when it is not.
IN_USE = "✓ IN USE"


def _error_lines(metrics: dict, prefix: str) -> str:
    """Both targets, one labelled line each, carrying its own unit.

    Named rather than left to the reader to infer from ° versus kN: the two
    columns sit side by side and an unlabelled pair of numbers is only legible to
    someone who already knows the convention. The `label = value` form matches the
    hyperparameters cell in the same row.

    Returns MISSING for an attempt recorded before these metrics existed —
    `run_meta.json` files from earlier runs are still read back into this table.
    """
    angle = metrics.get(f"{prefix}_angle")
    load = metrics.get(f"{prefix}_load")
    if angle is None or load is None:
        return MISSING
    if not (math.isfinite(angle) and math.isfinite(load)):
        return MISSING
    return f"angle = {angle:.2f}°\nload = {load:.2f} kN"


class AttemptTable(QWidget):
    """Attempt history, and the control that picks which attempt to adopt."""

    # The attempt number, never a row index: `add` inserts at 0 and shifts every
    # existing row down, so an index means a different attempt after each Train.
    attempt_selected = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._rows_by_n: dict[int, int] = {}

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        # The table is the selector for "Use this model": whole rows, one at a
        # time. Without this the footer button could only ever mean the newest
        # attempt, and nothing on screen said which one that was.
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        # Per pixel, not Qt's default per item: the hyperparameters cell is one
        # line per parameter, so a hybrid attempt (20 of them) is a 281px row
        # against a ~190px viewport. Per-item quantises the range to whole rows,
        # which for a row taller than the viewport is a range of zero -- the
        # scrollbar exists and cannot move. Horizontal likewise: 1260px of
        # columns jumped one whole column at a time.
        self.table.setVerticalScrollMode(QTableWidget.ScrollPerPixel)
        self.table.setHorizontalScrollMode(QTableWidget.ScrollPerPixel)
        header = self.table.horizontalHeader()
        # Interactive, because the widths are ours to compute: ResizeToContents
        # alone leaves the spare width to a single stretched section, and whichever
        # section that is ends up a gaping column with its text against one edge.
        # See _fit_columns.
        for column in range(len(COLUMNS)):
            header.setSectionResizeMode(column, QHeaderView.Interactive)
        # Mops up the rounding remainder of the even split, so the last column
        # still meets the right edge exactly.
        header.setStretchLastSection(True)
        self._fitting = False
        self.table.viewport().installEventFilter(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)

    # ---- selection -------------------------------------------------------
    @property
    def selected_attempt(self) -> int | None:
        """The attempt number of the selected row, or None when none is."""
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.table.item(rows[0].row(), NUMBER)
        return None if item is None else item.data(Qt.UserRole)

    def _on_selection_changed(self) -> None:
        n = self.selected_attempt
        if n is not None:
            self.attempt_selected.emit(n)

    # ---- column widths ---------------------------------------------------
    def eventFilter(self, watched, event) -> bool:
        """Refit on viewport resize -- that is when the spare width changes."""
        if watched is self.table.viewport() and event.type() == QEvent.Resize:
            self._fit_columns()
        return super().eventFilter(watched, event)

    def _natural_widths(self) -> list[int]:
        """What each column needs for its own content and its header label."""
        header = self.table.horizontalHeader()
        return [
            max(self.table.sizeHintForColumn(column), header.sectionSizeHint(column))
            for column in range(len(COLUMNS))
        ]

    def _fit_columns(self) -> None:
        """Size every column to its content, then share the spare width evenly.

        An even share rather than one stretched column: with eight columns whose
        content spans 36px to 200px, handing the surplus to any single one makes
        it look broken next to the rest. Spread, it reads as padding.

        When the content is wider than the viewport there is no surplus, every
        column keeps its natural width, and the table scrolls.
        """
        if self._fitting:
            # Setting widths can add or drop a scrollbar, which resizes the
            # viewport, which lands back here.
            return
        self._fitting = True
        try:
            natural = self._natural_widths()
            spare = self.table.viewport().width() - sum(natural)
            share = max(0, spare // len(COLUMNS))
            for column, width in enumerate(natural):
                self.table.setColumnWidth(column, width + share)
        finally:
            self._fitting = False

    def add(self, record) -> None:
        """Insert newest-first, so the latest attempt never scrolls out of view."""
        self.table.insertRow(0)
        # Existing rows shifted down by one.
        self._rows_by_n = {n: row + 1 for n, row in self._rows_by_n.items()}
        self._rows_by_n[record.n] = 0

        pairs = [f"{key}={value}" for key, value in record.hyperparams.items()]
        values = (
            str(record.n),
            record.tier,
            "\n".join(pairs),
            f"{record.metrics.get('r2_test', float('nan')):.3f}",
            _error_lines(record.metrics, "mae"),
            _error_lines(record.metrics, "rmse"),
            record.verdict.state.replace("_", " "),
            "",
        )
        for column, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setTextAlignment(
                Qt.AlignLeft | Qt.AlignTop
                if column == HYPERPARAMS
                else Qt.AlignCenter
            )
            if column == HYPERPARAMS:
                # On a screen too narrow for the full column the lines elide;
                # the joined form keeps every value reachable on hover.
                item.setToolTip(" · ".join(pairs))
            if column == NUMBER:
                # What `selected_attempt` reads back, so no caller parses the
                # display text to learn which attempt a row is.
                item.setData(Qt.UserRole, record.n)
            self.table.setItem(0, column, item)

        # Qt does not grow a row for embedded newlines on its own. Every row, not
        # just the new one: rows shift down on insert and carry their explicit
        # heights with them, so resizing row 0 alone would break the moment
        # insertion order changes.
        self.table.resizeRowsToContents()
        # A new row can widen a column -- the first hybrid attempt after a
        # sklearn one, say -- so the split is recomputed, not just inherited.
        self._fit_columns()
        # Qt carries an existing selection down with its row on insert, which is
        # right about the model and wrong about intent: the engineer just pressed
        # Train and is looking at what it produced. Selecting row 0 is also what
        # keeps the default behaviour identical to the pre-selection one.
        self.table.selectRow(0)

    def mark_chosen(self, n: int) -> None:
        for attempt_n, row in self._rows_by_n.items():
            item = self.table.item(row, USED)
            if item is not None:
                item.setText(IN_USE if attempt_n == n else "")
        # The column was sized for an empty cell; IN_USE is far wider, and widths
        # are computed from content at insert time, not when a cell changes
        # later. Without this the marker is clipped.
        self._fit_columns()

    def clear(self) -> None:
        self.table.setRowCount(0)
        self._rows_by_n = {}
        self._fit_columns()
