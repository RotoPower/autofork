"""What one search tried, as its own window.

The report used to live in the Studio's rail. Measured on a real PCR search, it
took the rail's `tune_status` label from 16 px to 144 px and the hyperparameter
form from 514 px to 386 px -- the rail has one stretching child, so every pixel
the report took came out of the form the 2026-08-02 width work spent a whole
spec fitting. Here it has room to show every trial rather than the top three.

Column widths are the whole reason this module is fussier than it looks: the
table is at its widest on a full PCR search space, which is exactly the case an
engineer reaches it from. See `_widen_loss` and the header setup in `__init__`.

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

# The widest string `:g` can put in the Loss column, used to give that column a
# floor instead of letting it fit whatever this particular search produced.
# `ResizeToContents` measures the values in hand: a run whose losses are all
# 0.0012 sizes the column to 76 px, and the next run's 1.09648e-04 -- same
# column, same window -- then has 3 px of slack that any DPI scaling erases.
# Sizing to the format's own worst case makes the column stable across searches.
WIDEST_LOSS = "-1.23457e-05"

# Breathing room around that string: Qt's own cell margins plus enough that the
# number is not touching the column edge. Measured, not guessed -- the header
# label "Loss" is far narrower than the values, so the header cannot supply it.
LOSS_PADDING = 24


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

    **`Loss` comes before the hyperparameters, not after them.** It used to be
    last, which made it the one column whose position depended on how many
    parameters the engineer ticked -- on a full PCR space that put it at x=780 in
    a 584 px viewport, so the number the table is *sorted by* was the first thing
    to scroll out of sight. It is also the value every other cell exists to
    explain, so it reads better next to the rank: "1st, trial 5, loss 0.0012,
    with these settings".
    """
    columns = [BEST, RANK, TRIAL]
    if is_iterative(tier):
        columns += [RUNG, EPOCHS]
    columns.append(LOSS)
    columns += [spec.label for spec in specs_for(tier)]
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
        # Measured against the widest table this window can show: a full PCR
        # search space is 11 columns summing to 1147 px, so the old 900 px
        # default scrolled horizontally on the very case the window exists for.
        # Clamped to the screen the same way `main_window.py` does, because a
        # default wider than the display is worse than one that scrolls.
        available = self.screen().availableGeometry()
        self.resize(
            min(1200, available.width() - 40), min(600, available.height() - 60)
        )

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
        # a chart. A resizable window sized to the widest table it can show has
        # no such constraint.
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        # Stretching the last section is wrong here, and not only cosmetically:
        # when the columns sum past the viewport `stretchLastSection` *squeezes*
        # the last one rather than leaving it alone. On the full PCR space that
        # left `Polynomial` 42 px for a 68 px header, and a centred elide shows
        # a header's middle -- so the column read "yno". The engineer scrolls to
        # a column that is whole instead.
        self.table.horizontalHeader().setStretchLastSection(False)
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
        self._widen_loss(columns)
        self._widen_to_fit(columns)

    def _widen_to_fit(self, columns: tuple[str, ...]) -> None:
        """Open wide enough for this result's columns, up to the screen.

        The default 1200 px was measured against a full PCR space (11 columns,
        ~1147 px). The hybrid tier declares 20 searchable parameters, so its
        widest table is 25 columns and ~3400 px -- past any display the app runs
        on. Growing to the content and stopping at the screen clamp fits the
        spaces that can fit and leaves the rest scrolling, which is the only
        remaining option.
        """
        needed = sum(
            self.table.horizontalHeader().sectionSize(i)
            for i in range(len(columns))
        )
        chrome = self.width() - self.table.viewport().width()
        available = self.screen().availableGeometry()
        want = min(needed + chrome, available.width() - 40)
        if want > self.width():
            self.resize(want, self.height())

    def _widen_loss(self, columns: tuple[str, ...]) -> None:
        """Hold the Loss column open for the widest number `:g` can write.

        `ResizeToContents` fits the values this search happened to produce, so
        the column's width moves between searches and can land a few pixels
        above the text it holds. `Fixed` at a measured floor keeps it steady and
        legible whatever the losses turn out to be.
        """
        index = columns.index(LOSS)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(index, QHeaderView.Fixed)
        width = self.table.fontMetrics().horizontalAdvance(WIDEST_LOSS)
        header.resizeSection(index, width + LOSS_PADDING)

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
