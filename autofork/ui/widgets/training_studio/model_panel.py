# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Stages 1 and 2 — pick a model, set its hyperparameters.

The form is generated from HYPERPARAM_SCHEMA, so adding a model tier later
needs no change here.
"""
from __future__ import annotations

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    PARAMS_PER_ROW,
    HyperparamError,
    defaults_for,
    is_searchable,
    n_params,
    narrow,
    searchable_specs,
    specs_for,
    validate_hyperparams,
)
from autofork.core.tuning import (
    WARN_SECONDS,
    configs_for_space,
    enumerate_space,
    estimate_seconds,
    search_specs,
)
from autofork.ui.theme import COLORS

# Spelled out, not abbreviated-and-spelled-out. "PCR (Principal Component
# Regression)" said the same thing twice and needed 283 px inside a combo the
# fixed 280 px rail affords 258 -- so Qt clipped it to "...Component Regressi"
# and elided the dropdown entry to "Principal Co...onent Regression". The rail
# cannot grow: the attempt table beside it is already 4 px over its own budget.
# The `pcr` tier id still carries the abbreviation in the attempt table's Model
# column and in run_meta.json.
TIER_LABELS = {
    "pcr": "Principal Component Regression",
    "hybrid-mlp-cnn": "Hybrid MLP+CNN (PyTorch)",
}

# Item padding the popup needs beyond the raw text width.
_POPUP_PADDING_PX = 24

# Narrowest a range field may be squeezed to. `0.0001` and `100` both read at
# this width; below it the low bound starts eliding, which is worse than a
# slightly cramped row.
_RANGE_FIELD_MIN_PX = 60

# How far a ticked parameter's choice row sits under its tick. Enough to read as
# subordinate, small enough that `head`'s three choices stay on one line.
_SEARCH_INDENT_PX = 8


class _TierCombo(QComboBox):
    """A combo whose popup is sized when it opens, not when it is built.

    The theme's stylesheet lands after `__init__`, and it grows the font: the
    same label measures 172 px unpolished and 201 px in the running app. A width
    computed in the constructor is therefore always too small, which is how the
    dropdown ended up eliding a name it had room for. Measuring at `showPopup`
    is the only point guaranteed to see the font the user will read.
    """

    def size_popup(self) -> None:
        metrics = self.fontMetrics()
        widest = max(
            (metrics.horizontalAdvance(self.itemText(index))
             for index in range(self.count())),
            default=0,
        )
        view = self.view()
        view.setTextElideMode(Qt.ElideNone)
        # Room for the item's own left/right padding, so the last glyph is not
        # flush against the popup frame.
        view.setMinimumWidth(widest + _POPUP_PADDING_PX)

    def showPopup(self) -> None:  # noqa: N802 - Qt's casing
        self.size_popup()
        super().showPopup()


class _FlowLayout(QLayout):
    """A left-to-right layout that wraps to a new line when it runs out of width.

    `n_components` offers ten choices. On one `QHBoxLayout` line they measure
    460 px against a 252 px viewport, and the form's horizontal scrollbar is
    switched off — so components 6-10 were not merely offscreen, they could not
    be reached at all. Qt ships no wrapping layout, so this is the documented
    minimal one: `hasHeightForWidth` lets the scroll area ask how tall the row
    is *at the width it can afford*, which is what makes the tick row grow
    downward instead of running off the side.
    """

    def __init__(self, parent=None, spacing: int = 4) -> None:
        super().__init__(parent)
        self._items: list = []
        self.setSpacing(spacing)

    # QLayout is abstract; these five are the required overrides.
    def addItem(self, item) -> None:  # noqa: N802 - Qt's casing
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802 - Qt's casing
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802 - Qt's casing
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):  # noqa: N802 - Qt's casing
        return Qt.Orientations(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt's casing
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt's casing
        return self._lay_out(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect) -> None:  # noqa: N802 - Qt's casing
        super().setGeometry(rect)
        self._lay_out(rect, apply=True)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt's casing
        """One line, if the width were free.

        Distinct from `minimumSize` on purpose. Qt asks `heightForWidth` at the
        *preferred* width, so a hint equal to the minimum would have every row
        measured as though it were one item wide — which wrapped `head`'s three
        choices onto two lines inside a viewport with room for all three.
        """
        width = sum(item.sizeHint().width() for item in self._items)
        width += self.spacing() * max(0, len(self._items) - 1)
        height = max((item.sizeHint().height() for item in self._items), default=0)
        margins = self.contentsMargins()
        return QSize(width, height) + QSize(
            margins.left() + margins.right(), margins.top() + margins.bottom()
        )

    def minimumSize(self) -> QSize:  # noqa: N802 - Qt's casing
        """The *widest single item*, not the sum.

        A wrapping layout can always fit itself into one column, so reporting
        the sum would re-impose exactly the 460 px floor this class exists to
        remove.
        """
        size = QSize(0, 0)
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(
            margins.left() + margins.right(), margins.top() + margins.bottom()
        )

    def _lay_out(self, rect, apply: bool) -> int:
        """Place the items row by row; return the total height used."""
        margins = self.contentsMargins()
        left = rect.x() + margins.left()
        right = rect.right() - margins.right()
        x, y = left, rect.y() + margins.top()
        line_height = 0
        for item in self._items:
            hint = item.sizeHint()
            if x > left and x + hint.width() > right:
                x = left
                y += line_height + self.spacing()
                line_height = 0
            if apply:
                item.setGeometry(QRect(x, y, hint.width(), hint.height()))
            x += hint.width() + self.spacing()
            line_height = max(line_height, hint.height())
        return y + line_height + margins.bottom() - rect.y()


class ModelPanel(QWidget):
    tier_changed = Signal(str)
    tune_requested = Signal()
    # The form has stopped being a configuration, or started being one again.
    # Emitted on every rebuild, because a tick is what changes the answer and a
    # tick rebuilds the form.
    trainable_changed = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.editors: dict[str, QWidget] = {}
        self._rate: float | None = None
        self._rows: int | None = None
        self._armed = False

        # Qt's default elide mode is ElideMiddle, which gutted the longest name
        # into "Principal Co...onent Regression" precisely where the engineer is
        # comparing tiers. _TierCombo sizes its popup on open instead, so the
        # dropdown always renders a name in full even though the closed box is
        # bounded by the rail.
        self.tier_combo = _TierCombo()
        for tier in HYPERPARAM_SCHEMA:
            self.tier_combo.addItem(TIER_LABELS.get(tier, tier), tier)
        self.tier_combo.size_popup()
        self.tier_combo.currentIndexChanged.connect(self._on_tier_changed)

        self.form_host = QWidget()
        self.form = QFormLayout(self.form_host)
        self.form.setContentsMargins(0, 0, 0, 0)
        # A ticked parameter is two rows -- the tick, then the space beneath it --
        # and Qt's default 6 px between every pair of rows reads the pair as two
        # unrelated controls. The indent already groups them; a tighter gap says
        # the same thing in less height.
        self.form.setVerticalSpacing(3)
        # Labels above their fields would double the height. Keep them beside.
        self.form.setRowWrapPolicy(QFormLayout.DontWrapRows)
        self.form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        # A last resort, not the plan. The rows themselves are shaped to fit the
        # rail — one line per pinned parameter, a wrapping choice row, range
        # fields that shrink — so on the default tier at the default window size
        # nothing scrolls. This catches the cases that shape cannot: every
        # parameter ticked at once, or a short screen.
        self.form_scroll = QScrollArea()
        self.form_scroll.setWidget(self.form_host)
        self.form_scroll.setWidgetResizable(True)
        self.form_scroll.setFrameShape(QFrame.NoFrame)
        # Off deliberately: a form that scrolls sideways hides controls behind an
        # axis nobody thinks to drag. Every row is built to fit the width.
        self.form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(f"color:{COLORS['amber']}; font-size:11px;")
        self.error_label.setVisible(False)

        self.btn_tune = QPushButton("Run search")
        self.btn_tune.clicked.connect(self._on_tune_clicked)

        # The toggle turns the form into a search space. It replaces the old
        # "Extended search" checkbox, which was a coarse proxy for the
        # per-parameter tick this offers directly.
        self.tuning_check = QCheckBox("Tuning")
        self.tuning_check.setToolTip(
            "Search a range for each parameter instead of training one "
            "configuration."
        )
        self.tuning_check.toggled.connect(self._on_tuning_toggled)
        self.search_checks: dict[str, QCheckBox] = {}
        self._choice_boxes: dict[str, list] = {}
        # Which parameters the engineer wants searched, kept outside the widgets:
        # closing the toggle deletes the checkboxes, so they cannot remember it.
        self._ticked: dict[str, bool] = {}

        # The button that spends the budget. It shared this line with a
        # "Configs" label and an edit box until the number stopped being the
        # engineer's to type: it is derived from the ticked space now, and
        # reported by the sentence in `estimate_label` just below. The row
        # survives so `set_enabled_inputs` and `_refresh_search_controls` still
        # have one thing to freeze and hide.
        self.configs_row = QWidget()
        configs_layout = QHBoxLayout(self.configs_row)
        configs_layout.setContentsMargins(0, 0, 0, 0)
        configs_layout.setSpacing(6)
        configs_layout.addWidget(self.btn_tune, 1)
        self.estimate_label = QLabel("")
        self.estimate_label.setObjectName("Eyebrow")
        self.estimate_label.setWordWrap(True)

        # Non-blocking: a model far larger than the data can support still trains
        # (R2 small-grid precedent). The label only appears when it has something
        # to warn about.
        self.advisory_label = QLabel("")
        self.advisory_label.setObjectName("Eyebrow")
        self.advisory_label.setWordWrap(True)
        self.advisory_label.setStyleSheet(f"color:{COLORS['amber']};")
        self.advisory_label.setVisible(False)

        model_label = QLabel("MODEL")
        model_label.setObjectName("Eyebrow")
        hp_label = QLabel("HYPERPARAMETERS")
        hp_label.setObjectName("Eyebrow")

        # The toggle rides the eyebrow rather than taking a row of its own: the
        # rail is 280 px and the range rows below already cost two lines each.
        hp_header = QWidget()
        hp_header_layout = QHBoxLayout(hp_header)
        hp_header_layout.setContentsMargins(0, 0, 0, 0)
        hp_header_layout.addWidget(hp_label)
        hp_header_layout.addStretch(1)
        hp_header_layout.addWidget(self.tuning_check)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(model_label)
        layout.addWidget(self.tier_combo)
        layout.addWidget(hp_header)
        # The only stretching child: every other row in the rail is a fixed-height
        # label, field or button, so any surplus the dialog hands down should go
        # to the form -- which is what makes the scrollbar a fallback rather than
        # the normal state.
        layout.addWidget(self.form_scroll, 1)
        layout.addWidget(self.configs_row)
        layout.addWidget(self.estimate_label)
        layout.addWidget(self.advisory_label)
        layout.addWidget(self.error_label)

        self._build_form()
        self._refresh_tier_tooltip()
        self._refresh_search_controls()
        self._refresh_estimate()

    @property
    def tier(self) -> str:
        return self.tier_combo.currentData()

    @property
    def tuning(self) -> bool:
        """Whether the form is showing a search space rather than one config."""
        return self.tuning_check.isChecked()

    def set_tuning(self, on: bool) -> None:
        self.tuning_check.setChecked(bool(on))

    @property
    def configs(self) -> int:
        """The screening budget, derived from the space that will be searched.

        There is no field. The engineer had no way to choose this number —
        answering it well needed TPE's startup behaviour and how much of a space
        a given sample count covers — and the default it used to carry was scaled
        to the matrix, so ticking four more parameters did not move it.
        """
        return self._search_budget()[0]

    def _search_budget(self) -> tuple[int, bool]:
        """(configurations, whether that is every combination there is).

        Falls back rather than raising: the estimate redraws on every keystroke
        and must survive a half-typed range, which `search_space` reports as an
        error only when Run search is actually pressed.
        """
        if not is_searchable(self.tier):
            return 0, False
        try:
            space = self.search_space()
        except HyperparamError:
            space = None
        if space is None:
            # A closed toggle means the tier default, which is what the search
            # will run — so it is what the estimate must cost.
            space = search_specs(self.tier)
        budget = configs_for_space(space, self._rows, self.tier)
        cells = enumerate_space(
            space,
            budget,
            fixed=self.fixed_values(),
            tier=self.tier,
            n_train=self._rows,
        )
        if cells is None:
            return budget, False
        return len(cells), True

    @property
    def can_search(self) -> bool:
        """False when the toggle is open but there is nothing to vary.

        Either nothing is ticked, or a ticked choice parameter has every value
        unselected. A disabled button that says why beats an error dialog after
        the click — and PCR is choice-heavy, four of its seven.
        """
        if not self.tuning:
            return True
        live = [
            spec for spec in searchable_specs(self.tier)
            if self._is_searched(spec.name)
        ]
        if not live:
            return False
        for spec in live:
            if spec.kind == "choice" and not any(
                box.isChecked() for _, box in self._choice_boxes[spec.name]
            ):
                return False
        return True

    def _is_searched(self, name: str) -> bool:
        """Ticked and live — a greyed dependent tick is not a search dimension."""
        check = self.search_checks.get(name)
        return check is not None and check.isEnabled() and check.isChecked()

    @property
    def trainable(self) -> bool:
        """Whether the form describes one configuration Train could fit.

        False as soon as any parameter is ticked: that parameter's row is a
        range, so `values()` has nothing to read for it. Ticking every box off
        leaves the toggle open over an ordinary form, which is trainable — the
        question is what the rows hold, not whether the toggle is down.
        """
        return all(
            spec.name in self.editors for spec in specs_for(self.tier)
        )

    def search_space(self) -> tuple | None:
        """The ticked parameters, narrowed to their editors. Raises (NFR-4).

        `None` when the toggle is closed — the engineer has defined no space, so
        the tier's default applies, which is what `quick_tune(specs=None)` means.
        Returning an empty tuple instead would ask the ladder to vary nothing.
        """
        if not self.tuning:
            return None

        narrowed = []
        for spec in searchable_specs(self.tier):
            if not self._is_searched(spec.name):
                continue
            if spec.kind == "choice":
                chosen = tuple(
                    choice
                    for choice, box in self._choice_boxes[spec.name]
                    if box.isChecked()
                )
                narrowed.append(narrow(spec, choices=chosen))
            else:
                narrowed.append(
                    narrow(
                        spec,
                        low=self._bound(spec, "low"),
                        high=self._bound(spec, "high"),
                    )
                )
        return tuple(narrowed)

    def _refresh_dependencies(self) -> None:
        """Grey what the current head does not call for.

        Two cases, one rule: **a dependent parameter is offered whenever any
        reachable parent value calls for it.** With the parent searched, some
        configurations will call for it and some will not, so the tick stays live
        and `suggest_config` decides per trial. With the parent fixed, the panel
        resolves it against the value in the editor.
        """
        for spec in specs_for(self.tier):
            if spec.depends_on is None:
                continue
            parent, wanted = spec.depends_on
            parent_searched = (
                parent in self.search_checks
                and self.search_checks[parent].isChecked()
            )
            if parent_searched:
                live = True
            else:
                editor = self.editors.get(parent)
                live = editor is not None and editor.currentData() in wanted
            check = self.search_checks.get(spec.name)
            if check is not None:
                check.setEnabled(live)
            editor = self.editors.get(spec.name)
            if editor is not None:
                editor.setEnabled(live)

    def fixed_values(self) -> dict:
        """The parameters the engineer set but is not searching.

        Passed to `quick_tune` so a manual setting survives the search: without
        it the winner would carry the schema default for every unticked
        parameter, silently discarding a pinned head.
        """
        values: dict = {}
        for spec in specs_for(self.tier):
            editor = self.editors.get(spec.name)
            if editor is None:
                # Being searched: it has a range editor, not a value editor.
                continue
            if spec.kind == "choice":
                values[spec.name] = editor.currentData()
            else:
                try:
                    values[spec.name] = float(editor.text().strip())
                except ValueError:
                    # A half-typed field is `values()`'s error to report.
                    continue
        return values

    def _on_search_tick(self, name: str, state: bool) -> None:
        """A tick swaps that parameter's second line, so the form is rebuilt.

        The sender's name and new state are passed through because the rebuild
        deletes the checkbox that is emitting: banking the live checkboxes alone
        would read this one's *old* value back.
        """
        self._build_form(ticked=(name, state))
        self._refresh_search_controls()
        self._refresh_advisory()

    def _bound(self, spec, edge: str) -> float:
        field = f"{spec.name}_{edge}"
        try:
            return float(self.editors[field].text().strip())
        except ValueError:
            raise HyperparamError(
                field, f"{spec.label} {edge} must be a number"
            ) from None

    def _on_tuning_toggled(self) -> None:
        self._build_form()
        self._refresh_search_controls()
        self.clear_error()
        self._refresh_advisory()

    def set_tier(self, tier: str) -> None:
        index = self.tier_combo.findData(tier)
        if index >= 0:
            self.tier_combo.setCurrentIndex(index)

    def values(self) -> dict:
        """Parsed and validated hyperparameters. Raises HyperparamError (NFR-4).

        A ticked parameter carries a range rather than a value, so in tuning
        mode there is no configuration to return. The dialog disables Train for
        exactly that reason; this names the offending parameter in case some
        other caller arrives here anyway, because a bare KeyError names the
        dict, not the field NFR-4 requires.
        """
        raw: dict = {}
        for spec in specs_for(self.tier):
            editor = self.editors.get(spec.name)
            if editor is None:
                raise HyperparamError(
                    spec.name,
                    f"{spec.label} is being searched — close Tuning or untick it "
                    "to train one configuration",
                )
            if spec.kind == "choice":
                raw[spec.name] = editor.currentData()
                continue
            text = editor.text().strip()
            try:
                raw[spec.name] = float(text)
            except ValueError:
                raise HyperparamError(
                    spec.name, f"{spec.label} must be a number"
                ) from None
        return validate_hyperparams(self.tier, raw)

    def set_values(self, values: dict) -> None:
        for spec in specs_for(self.tier):
            if spec.name not in values:
                continue
            value = values[spec.name]
            editor = self.editors[spec.name]
            if spec.kind == "choice":
                index = editor.findData(
                    tuple(value) if isinstance(value, list) else value
                )
                if index >= 0:
                    editor.setCurrentIndex(index)
            else:
                editor.setText(self._format(spec, value))

    def set_error(self, field: str, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(True)
        editor = self.editors.get(field)
        if isinstance(editor, QLineEdit):
            editor.setFocus()

    def clear_error(self) -> None:
        self.error_label.setText("")
        self.error_label.setVisible(False)

    def set_enabled_inputs(self, enabled: bool) -> None:
        self.tier_combo.setEnabled(enabled)
        self.form_scroll.setEnabled(enabled)
        # The toggle rebuilds the form, so leaving it live during a run would let
        # the engineer pull the editors out from under a working worker.
        self.tuning_check.setEnabled(enabled)
        self.configs_row.setEnabled(enabled)
        self.btn_tune.setEnabled(enabled and self.can_search)

    @property
    def tune_armed(self) -> bool:
        """True when a long search is waiting for its confirming second click."""
        return self._armed

    def set_rate(self, seconds_per_epoch: float | None) -> None:
        """Record a measured seconds-per-epoch and redraw the cost estimate."""
        self._rate = seconds_per_epoch
        self._disarm()
        self._refresh_estimate()

    def set_rows(self, n_rows: int | None) -> None:
        """Record the training row count, then redraw the budget and the advisory.

        Rows scale the derived budget rather than setting it; they no longer
        write a number into a field, because there is no field.
        """
        self._rows = n_rows
        self._refresh_estimate()
        self._refresh_advisory()

    def _refresh_advisory(self) -> None:
        """Warn when the model carries far more parameters than the data supports.

        Advisory only: it never disables Train. Silent while the count is within
        the ceiling, so it earns attention when it does appear.
        """
        if not self._rows:
            self.advisory_label.setVisible(False)
            return
        try:
            params = n_params(self.tier, self._current_values(), n_train=self._rows)
        except HyperparamError:
            # A half-typed field is the form's problem to report, not ours.
            self.advisory_label.setVisible(False)
            return
        ceiling = PARAMS_PER_ROW * self._rows
        if params <= ceiling:
            self.advisory_label.setVisible(False)
            return
        ratio = params / ceiling
        self.advisory_label.setText(
            f"{params:,} params · {self._rows:,} training rows · "
            f"{ratio:.1f}× the recommended ceiling"
        )
        self.advisory_label.setVisible(True)

    def _current_values(self) -> dict:
        """Best-effort read of the form, ignoring parse errors in unrelated fields.

        Every parameter that moves the count is a choice box, which always
        parses, so a bad number elsewhere never blocks the count.
        """
        raw: dict = {}
        for spec in specs_for(self.tier):
            # A searched parameter has a range instead of a value editor, so it
            # contributes no single setting to count. n_params falls back to the
            # spec default for anything missing.
            editor = self.editors.get(spec.name)
            if editor is not None and spec.kind == "choice":
                raw[spec.name] = editor.currentData()
        return raw

    def _disarm(self) -> None:
        self._armed = False
        self.btn_tune.setText("Run search")

    def _refresh_tier_tooltip(self) -> None:
        """Hover fallback, so the name stays readable whatever the rail affords."""
        self.tier_combo.setToolTip(self.tier_combo.currentText())

    def _refresh_search_controls(self) -> None:
        """Show the search controls only where a search has a space to vary,
        and only once the engineer has opened the toggle."""
        searchable = is_searchable(self.tier)
        searching = searchable and self.tuning
        self.tuning_check.setVisible(searchable)
        self.btn_tune.setVisible(searching)
        self.configs_row.setVisible(searching)
        self.btn_tune.setEnabled(self.can_search)
        self._refresh_estimate()

    def _refresh_estimate(self) -> None:
        """A plain sentence above the button that spends it. No input to get wrong."""
        if not is_searchable(self.tier):
            return
        count, exhaustive = self._search_budget()
        trying = (
            f"Trying all {count} combinations"
            if exhaustive
            else f"Trying {count} configurations"
        )
        if self._rate is None:
            self.estimate_label.setText(f"{trying} · estimating…")
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
            return
        seconds = estimate_seconds(self._rate, count, self.tier)
        text = f"{trying} · ≈ {seconds:.0f} s"
        if seconds > WARN_SECONDS:
            # A warning that fires on a 12-second job trains engineers to
            # ignore it, so it only appears once the measured cost earns it.
            self.estimate_label.setText(f"{text} · long run, click twice")
            self.estimate_label.setStyleSheet(f"color:{COLORS['amber']};")
        else:
            self.estimate_label.setText(text)
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")

    def _on_tune_clicked(self) -> None:
        long_run = (
            self._rate is not None
            and estimate_seconds(self._rate, self.configs, self.tier) > WARN_SECONDS
        )
        if long_run and not self._armed:
            self._armed = True
            self.btn_tune.setText("Auto-tune — confirm")
            return
        self._disarm()
        self.tune_requested.emit()

    @staticmethod
    def _format(spec, value) -> str:
        """Shortest text that reads back as the same float.

        `:g` rounds to six significant digits, which is fine for a schema
        default but not for a searched value: `set_values` fills the form with
        the winner, so `0.3867228849117747` became `0.386723` and Train fitted
        a configuration the search never scored. `repr` is the shortest
        round-tripping form, and a whole number drops its `.0` so the ordinary
        defaults still read as `32`, not `32.0`.
        """
        number = float(value)
        if spec.kind == "int" or number.is_integer():
            return str(int(number))
        return repr(number)

    def _on_tier_changed(self) -> None:
        self._build_form()
        self._refresh_tier_tooltip()
        self._refresh_search_controls()
        self.clear_error()
        self._refresh_advisory()
        self.tier_changed.emit(self.tier)

    def _build_form(self, ticked: tuple[str, bool] | None = None) -> None:
        # takeRow, not takeAt: takeAt removes the item but leaves the row behind,
        # so rebuilds accumulated empty rows -- 7 to 17 to 24 to 34 over three
        # toggles -- each still billing its own vertical spacing, which is height
        # the form was losing to nothing at all.
        while self.form.rowCount():
            row = self.form.takeRow(0)
            for item in (row.labelItem, row.fieldItem):
                if item is not None and item.widget() is not None:
                    # deleteLater, not delete: a tick rebuilds the form from
                    # inside the emitting checkbox's own signal.
                    item.widget().deleteLater()
        self.editors = {}
        # Rebuilt with the form: the old checkboxes are deleteLater'd above, and
        # a stale reference to a deleted QWidget crashes on the next read. Their
        # state is banked in _ticked first, which outlives them.
        self._ticked.update(
            {name: check.isChecked() for name, check in self.search_checks.items()}
        )
        if ticked is not None:
            # The sender's own new state, bound at connect time. A tick rebuilds
            # the form, so a caller still holding an earlier checkbox — a loop
            # over `search_checks` — would have its change banked away above.
            self._ticked[ticked[0]] = ticked[1]
        self.search_checks = {}
        self._choice_boxes = {}

        searching = self.tuning and is_searchable(self.tier)
        # Keyed by name, and the *searchable* form of each spec: `search_exclude`
        # has already dropped the values a search cannot reach, so the choice
        # boxes cannot offer one that `narrow` would then reject.
        searched = (
            {spec.name: spec for spec in searchable_specs(self.tier)}
            if searching
            else {}
        )

        defaults = defaults_for(self.tier)
        for spec in specs_for(self.tier):
            if spec.name in searched:
                self._add_search_row(searched[spec.name], spec, defaults)
                continue
            self.form.addRow(spec.label, self._add_value_editor(spec, defaults))

        # Last, so every editor and checkbox this method creates already exists.
        self._refresh_dependencies()
        self.trainable_changed.emit(self.trainable)

    def _add_value_editor(self, spec, defaults: dict):
        """One editor holding one value — the form's ordinary row."""
        if spec.kind == "choice":
            editor = QComboBox()
            for choice in spec.choices:
                editor.addItem(str(choice), choice)
            editor.setCurrentIndex(list(spec.choices).index(spec.default))
            # Choice editors are the ones the parameter count reads, so any
            # of them changing invalidates the advisory.
            editor.currentIndexChanged.connect(self._refresh_advisory)
            editor.currentIndexChanged.connect(self._refresh_dependencies)
        else:
            editor = QLineEdit(self._format(spec, defaults[spec.name]))
        editor.setToolTip(spec.help)
        self.editors[spec.name] = editor
        return editor

    def _add_search_row(self, spec, full, defaults: dict) -> None:
        """A tick, and what it governs — one row when pinned, two when searched.

        Unticked, the parameter holds a single value, so the tick takes the
        label column and the value editor the field column: the ordinary row
        shape, with a checkbox where the label would be. It renders `full`, the
        schema spec, because a parameter the engineer is not searching is one
        they may still pin to any of its values, including one no search may
        reach.

        Ticked, it carries a range or a choice subset. A range still fits the
        field column, so it keeps the one-row shape. A choice subset does not —
        ten `n_components` boxes need every pixel of the rail and then wrap — so
        its tick spans a line and the boxes sit indented beneath. Either way it
        renders `spec`, the narrowed searchable form.
        """
        check = QCheckBox(spec.label)
        # spec.tier is the default: 1 is searched, 2 is opt-in. An engineer's
        # own tick survives a rebuild, so toggling off and on is not destructive.
        check.setChecked(self._ticked.get(spec.name, spec.tier <= 1))
        check.setToolTip(spec.help)
        check.toggled.connect(
            lambda state, name=spec.name: self._on_search_tick(name, state)
        )
        self.search_checks[spec.name] = check

        if not check.isChecked():
            self.form.addRow(check, self._add_value_editor(full, defaults))
            return

        if spec.kind == "choice":
            self.form.addRow(check)
            host = QWidget()
            # Wrapping, not one line: `n_components` offers ten boxes, which no
            # 258 px rail can hold side by side.
            row = _FlowLayout(host)
            row.setContentsMargins(_SEARCH_INDENT_PX, 0, 0, 0)
            # A QWidget only forwards its layout's heightForWidth when its own
            # policy advertises one, and without that the form gives a wrapped
            # row a single line's height and the rest overlaps what follows.
            policy = host.sizePolicy()
            policy.setHeightForWidth(True)
            host.setSizePolicy(policy)
            boxes = []
            for choice in spec.choices:
                box = QCheckBox(str(choice))
                box.setChecked(True)
                # Clearing the last one leaves the parameter no space at all,
                # which is can_search's business.
                box.toggled.connect(self._refresh_search_controls)
                boxes.append((choice, box))
                row.addWidget(box)
            self._choice_boxes[spec.name] = boxes
            self.form.addRow(host)
            return

        # A ticked range takes the same shape as a ticked choice: the tick spans
        # its own line and the bounds sit indented beneath it.
        #
        # Measured, on the hybrid tier's 13 default ticks in the 252 px viewport
        # the 280 px rail affords. Beside the tick the row needs 271 px — a
        # ~129 px label, two 60 px fields and their separator — so it was clipped
        # 19 px, and with the form's horizontal scrollbar deliberately off the
        # `high` bound was not merely offscreen but unreachable. Spanning the row
        # (tick included) only recovered 15 px of the original 286; the label and
        # both bounds do not fit one line at any field width that still renders
        # `0.0001` (55 px), which is the value the engineer is here to read.
        # On its own line each field gets ~117 px instead of ~50.
        #
        # Accepted cost: 13 ticked parameters cost ~13 more lines, so the form
        # scrolls further vertically. It already did (837 px of form in 313 px of
        # viewport); a vertical scrollbar is a control the engineer can see and
        # use, which is exactly what the suppressed horizontal one was not.
        self.form.addRow(check)
        host = QWidget()
        row = QHBoxLayout(host)
        # Indented under its tick, the same subordination the choice row uses.
        row.setContentsMargins(_SEARCH_INDENT_PX, 0, 0, 0)
        row.setSpacing(4)
        low = QLineEdit(self._format(spec, spec.low))
        high = QLineEdit(self._format(spec, spec.high))
        for field, editor in ((f"{spec.name}_low", low), (f"{spec.name}_high", high)):
            editor.setToolTip(spec.help)
            # A QLineEdit asks for ~124 px on its content; two of them plus the
            # separator floors the row at 280 px, wider than the rail, which is
            # what switched the horizontal scrollbar on. They shrink instead.
            editor.setMinimumWidth(_RANGE_FIELD_MIN_PX)
            editor.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            self.editors[field] = editor
        row.addWidget(low, 1)
        row.addWidget(QLabel("‥"))
        row.addWidget(high, 1)
        self.form.addRow(host)
