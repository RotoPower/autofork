"""What one search tried, as its own window.

The report used to live in the Studio's rail. Measured on a real PCR search, it
took the rail's `tune_status` label from 16 px to 144 px and the hyperparameter
form from 514 px to 386 px -- the rail has one stretching child, so every pixel
the report took came out of the form the 2026-08-02 width work spent a whole
spec fitting. Here it has room to show every trial rather than the top three.

Renders whatever `set_result` is handed; owns no search state. That is what
makes it testable without running a search.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from autofork.core.hyperparams import is_iterative, search_unit, specs_for

# Columns that precede the hyperparameters, and the one that follows them.
RANK = "#"
TRIAL = "Trial"
RUNG = "Rung"
EPOCHS = "Epochs"
LOSS = "Loss"
BEST = "Best"

WINNER = "★"

# Where a numeric cell stashes the value it sorts on, beside the text it shows.
SORT_ROLE = Qt.UserRole


def trial_columns(tier: str) -> tuple[str, ...]:
    """Header labels for `tier`, in the order the table lays them out.

    Hyperparameters come from `specs_for` -- **schema declaration order**, not
    the key order of any one trial's dict. `suggest_config` writes a dependent
    parameter's key only on the branch that draws it, so key order genuinely
    varies between trials of a single search, and a union over rows would
    shuffle the columns.

    `Rung` and `Epochs` appear only for an iterative tier. A closed-form trial
    carries 0 in both (the ladder is one flat rung there), and a column of zeros
    invites the reader to work out what it means when the answer is "nothing".
    """
    columns = [BEST, RANK, TRIAL]
    if is_iterative(tier):
        columns += [RUNG, EPOCHS]
    columns += [spec.label for spec in specs_for(tier)]
    columns.append(LOSS)
    return tuple(columns)


def format_value(value) -> str:
    """One cell's text. `:g` keeps a log-drawn 1.09648e-04 legible."""
    if isinstance(value, bool):
        # Before the Real check: bool is an int, and "True" beats "1" here.
        return str(value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


class NumericItem(QTableWidgetItem):
    """A cell that sorts on a number while displaying formatted text.

    `setSortingEnabled` ranks rows through `QTableWidgetItem.__lt__`, which
    compares **DisplayRole** -- so a Loss column of formatted strings ranks
    "0.09" above "0.5" above "10". Measured, not assumed: setting EditRole to
    the float changes nothing, because nothing consults EditRole to sort.

    The fallback compares `text()` rather than calling `super().__lt__`.
    Delegating to the C++ base from a Python override re-enters this method
    through PySide6's binding and takes the process down with an access
    violation -- verified on PySide6 6.x, Windows.
    """

    def __lt__(self, other) -> bool:
        mine = self.data(SORT_ROLE)
        theirs = other.data(SORT_ROLE)
        if mine is None or theirs is None:
            # A parameter the search did not vary carries "—" in some rows and
            # a number in others; text order at least keeps them together.
            return self.text() < other.text()
        return mine < theirs


class SearchResultsDialog(QDialog):
    """Non-blocking window listing every trial of the most recent search.

    Created once by the Studio and shown/raised on demand.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AutoFork — Search Results")
        self.resize(900, 600)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("SEARCH RESULTS")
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

        self.space_label = QLabel("")
        self.space_label.setObjectName("Eyebrow")
        self.space_label.setWordWrap(True)
        layout.addWidget(self.space_label)

        self.summary_label = QLabel("")
        self.summary_label.setObjectName("Eyebrow")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.table = QTableWidget(0, 0)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        # ResizeToContents, not AttemptTable's computed widths: that machinery
        # exists because the attempt table is squeezed into a fixed pane beside
        # a chart. A resizable 900px window has no such constraint.
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSortingEnabled(True)
        layout.addWidget(self.table, 1)

        self.note = QLabel(
            "★ marks the configuration the form was filled with — press Train in "
            "the Studio to fit it. Losses are cross-validated on the training "
            "split, so they are not comparable with an attempt's test metrics."
        )
        self.note.setWordWrap(True)
        self.note.setObjectName("Eyebrow")
        layout.addWidget(self.note)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        close_row.addWidget(close_btn)
        layout.addLayout(close_row)

    def set_result(self, result) -> None:
        """Render one TuningResult. Replaces whatever was shown before."""
        columns = trial_columns(result.tier)
        self.space_label.setText(
            "Searched: " + (", ".join(result.search_space) or "nothing")
        )
        unit = search_unit(result.tier)
        ending = "stopped early" if result.cancelled else "done"
        self.summary_label.setText(
            f"{result.configs} configurations · {len(result.trials)} trials · "
            f"{result.units_run} {unit}s spent · {ending}"
        )

        # Off while the rows go in: Qt re-sorts on every insert otherwise, which
        # both costs time and moves rows out from under the index being filled.
        self.table.setSortingEnabled(False)
        self.table.clear()
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels(columns)

        ranked = sorted(result.trials, key=lambda record: record.score)
        winner = ranked[0] if ranked else None
        self.table.setRowCount(len(ranked))
        for row, record in enumerate(ranked):
            cells = {
                BEST: WINNER if record is winner else "",
                RANK: row + 1,
                TRIAL: record.index,
                RUNG: record.rung,
                EPOCHS: record.epochs_run,
                LOSS: record.score,
            }
            for spec in specs_for(result.tier):
                # A parameter the search did not vary has no key on the record;
                # the trial ran the form's value for it, which this window is
                # not the place to restate.
                cells[spec.label] = record.hyperparams.get(spec.name, "—")
            for column, label in enumerate(columns):
                self.table.setItem(row, column, self._cell(cells[label]))
        self.table.setSortingEnabled(True)

    @staticmethod
    def _cell(value) -> QTableWidgetItem:
        """One cell, sorting by the value's own type.

        A number carries its sort key in `SORT_ROLE`; text carries none and
        falls back to comparing the displayed string. `bool` is excluded from
        the numeric path on purpose -- it is an `int`, and a True/False column
        reads better sorted as the words it shows.
        """
        item = NumericItem()
        item.setTextAlignment(Qt.AlignCenter)
        item.setData(Qt.DisplayRole, format_value(value))
        if not isinstance(value, bool) and isinstance(value, (int, float)):
            item.setData(SORT_ROLE, float(value))
        return item
