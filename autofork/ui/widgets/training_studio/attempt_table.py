"""Attempt history — what was tried, and how it went."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

COLUMNS = ("#", "Model", "Hyperparameters", "R² test", "Verdict", "Used")


class AttemptTable(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._rows_by_n: dict[int, int] = {}

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        header = self.table.horizontalHeader()
        # Every column but the hyperparameters takes exactly what its text needs
        # -- at Qt's ~100px default even a short string like "sklearn-placeholder"
        # truncated. The window's spare width then pools in the stretched column,
        # where a longer parameter name from a future tier can use it.
        for column in (0, 1, 3, 4, 5):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)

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
            record.verdict.state.replace("_", " "),
            "",
        )
        for column, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setTextAlignment(
                Qt.AlignLeft | Qt.AlignTop
                if column == 2
                else Qt.AlignCenter
            )
            if column == 2:
                # On a screen too narrow for the full column the lines elide;
                # the joined form keeps every value reachable on hover.
                item.setToolTip(" · ".join(pairs))
            self.table.setItem(0, column, item)

        # Qt does not grow a row for embedded newlines on its own. Every row, not
        # just the new one: rows shift down on insert and carry their explicit
        # heights with them, so resizing row 0 alone would break the moment
        # insertion order changes.
        self.table.resizeRowsToContents()

    def mark_chosen(self, n: int) -> None:
        for attempt_n, row in self._rows_by_n.items():
            item = self.table.item(row, len(COLUMNS) - 1)
            if item is not None:
                item.setText("✓" if attempt_n == n else "")

    def clear(self) -> None:
        self.table.setRowCount(0)
        self._rows_by_n = {}
