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

        values = (
            str(record.n),
            record.tier,
            " · ".join(f"{key}={value}" for key, value in record.hyperparams.items()),
            f"{record.metrics.get('r2_test', float('nan')):.3f}",
            record.verdict.state.replace("_", " "),
            "",
        )
        for column, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setTextAlignment(
                Qt.AlignLeft | Qt.AlignVCenter
                if column == 2
                else Qt.AlignCenter
            )
            self.table.setItem(0, column, item)

    def mark_chosen(self, n: int) -> None:
        for attempt_n, row in self._rows_by_n.items():
            item = self.table.item(row, len(COLUMNS) - 1)
            if item is not None:
                item.setText("✓" if attempt_n == n else "")

    def clear(self) -> None:
        self.table.setRowCount(0)
        self._rows_by_n = {}
