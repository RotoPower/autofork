"""Stages 1 and 2 — pick a model, set its hyperparameters.

The form is generated from HYPERPARAM_SCHEMA, so adding a model tier later
needs no change here.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    PARAMS_PER_ROW,
    HyperparamError,
    defaults_for,
    is_iterative,
    n_params,
    narrow,
    searchable_specs,
    specs_for,
    validate_hyperparams,
)
from autofork.core.tuning import (
    TUNE_CONFIGS,
    WARN_SECONDS,
    configs_for_rows,
    estimate_seconds,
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

# Shown where the cost estimate would be. A closed-form tier sweeps its own
# settings on every train, so a search has nothing left to allocate.
CLOSED_FORM_NOTE = "PCR sweeps all components on every train — no search needed."

# Item padding the popup needs beyond the raw text width.
_POPUP_PADDING_PX = 24

# Below this, every TPE draw is random startup (TPE_STARTUP_TRIALS = 4), so the
# search stops being a search. Above the ceiling is `tuning.MAX_CONFIGS`.
MIN_CONFIGS = 5
MAX_CONFIGS_FIELD = 80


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


class ModelPanel(QWidget):
    tier_changed = Signal(str)
    tune_requested = Signal()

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

        self.configs_edit = QLineEdit(str(TUNE_CONFIGS))
        self.configs_edit.setToolTip(
            f"Configurations to screen on the first rung "
            f"({MIN_CONFIGS}-{MAX_CONFIGS_FIELD})."
        )
        self.configs_edit.textChanged.connect(self._refresh_estimate)
        self.configs_row = QWidget()
        configs_layout = QFormLayout(self.configs_row)
        configs_layout.setContentsMargins(0, 0, 0, 0)
        configs_layout.addRow("Configs", self.configs_edit)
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
        layout.addWidget(self.form_host)
        layout.addWidget(self.configs_row)
        layout.addWidget(self.btn_tune)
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
        """The screening budget. Falls back rather than raising — the estimate
        label redraws on every keystroke and must survive a half-typed number."""
        try:
            return int(float(self.configs_edit.text().strip()))
        except ValueError:
            return TUNE_CONFIGS

    @property
    def can_search(self) -> bool:
        """False when the toggle is open but nothing is ticked.

        There is no search to run then, and a disabled button that says why
        beats an error dialog after the click.
        """
        if not self.tuning:
            return True
        return any(check.isChecked() for check in self.search_checks.values())

    def search_space(self) -> tuple | None:
        """The ticked parameters, narrowed to their editors. Raises (NFR-4).

        `None` when the toggle is closed — the engineer has defined no space, so
        the tier's default applies, which is what `quick_tune(specs=None)` means.
        Returning an empty tuple instead would ask the ladder to vary nothing.
        """
        if not self.tuning:
            return None
        text = self.configs_edit.text().strip()
        try:
            n_configs = int(float(text))
        except ValueError:
            raise HyperparamError("configs", "Configs must be a number") from None
        if not MIN_CONFIGS <= n_configs <= MAX_CONFIGS_FIELD:
            raise HyperparamError(
                "configs",
                f"Configs must be between {MIN_CONFIGS} and {MAX_CONFIGS_FIELD}",
            )

        narrowed = []
        for spec in searchable_specs(self.tier):
            if not self.search_checks[spec.name].isChecked():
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
        """Parsed and validated hyperparameters. Raises HyperparamError (NFR-4)."""
        raw: dict = {}
        for spec in specs_for(self.tier):
            editor = self.editors[spec.name]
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
        self.form_host.setEnabled(enabled)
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
        """Record the training row count, size the search budget to it, and
        redraw the parameter advisory.

        The budget default is `configs_for_rows`, which until now never reached
        the ladder: the dialog pinned it to the TUNE_CONFIGS constant and the
        worker only row-scaled when that value was falsy.
        """
        self._rows = n_rows
        if n_rows:
            self.configs_edit.setText(str(configs_for_rows(n_rows)))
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
            params = n_params(self.tier, self._current_values())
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
        """Show the search controls only where a search has a budget to spend,
        and only once the engineer has opened the toggle."""
        iterative = is_iterative(self.tier)
        searching = iterative and self.tuning
        self.tuning_check.setVisible(iterative)
        self.btn_tune.setVisible(searching)
        self.configs_row.setVisible(searching)
        self.btn_tune.setEnabled(self.can_search)
        if iterative:
            # Switching back has to repaint the estimate: the note replaced it,
            # and _refresh_estimate refuses to run on a closed-form tier.
            self._refresh_estimate()
        else:
            self._disarm()
            self.estimate_label.setText(CLOSED_FORM_NOTE)
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")

    def _refresh_estimate(self) -> None:
        if not is_iterative(self.tier):
            # The note owns this label on a closed-form tier; a rate measured
            # under another tier must not repaint a cost estimate over it.
            return
        if self._rate is None:
            self.estimate_label.setText(f"{self.configs} configs · estimating…")
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
            return
        seconds = estimate_seconds(self._rate, self.configs)
        text = f"{self.configs} configs · ≈ {seconds:.0f} s"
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
            and estimate_seconds(self._rate, self.configs) > WARN_SECONDS
        )
        if long_run and not self._armed:
            self._armed = True
            self.btn_tune.setText("Auto-tune — confirm")
            return
        self._disarm()
        self.tune_requested.emit()

    @staticmethod
    def _format(spec, value) -> str:
        return str(int(value)) if spec.kind == "int" else f"{float(value):g}"

    def _on_tier_changed(self) -> None:
        self._build_form()
        self._refresh_tier_tooltip()
        self._refresh_search_controls()
        self.clear_error()
        self._refresh_advisory()
        self.tier_changed.emit(self.tier)

    def _build_form(self) -> None:
        while self.form.count():
            item = self.form.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.editors = {}
        # Rebuilt with the form: the old checkboxes are deleteLater'd above, and
        # a stale reference to a deleted QWidget crashes on the next read. Their
        # state is banked in _ticked first, which outlives them.
        self._ticked.update(
            {name: check.isChecked() for name, check in self.search_checks.items()}
        )
        self.search_checks = {}
        self._choice_boxes = {}

        searching = self.tuning and is_iterative(self.tier)
        search_names = (
            {spec.name for spec in searchable_specs(self.tier)} if searching else set()
        )

        defaults = defaults_for(self.tier)
        for spec in specs_for(self.tier):
            if spec.name in search_names:
                self._add_range_row(spec)
                continue
            if spec.kind == "choice":
                editor = QComboBox()
                for choice in spec.choices:
                    editor.addItem(str(choice), choice)
                editor.setCurrentIndex(list(spec.choices).index(spec.default))
                # Choice editors are the ones the parameter count reads, so any
                # of them changing invalidates the advisory.
                editor.currentIndexChanged.connect(self._refresh_advisory)
            else:
                editor = QLineEdit(self._format(spec, defaults[spec.name]))
            editor.setToolTip(spec.help)
            self.editors[spec.name] = editor
            self.form.addRow(spec.label, editor)

    def _add_range_row(self, spec) -> None:
        """Two rows per searched parameter: the tick, then the range beneath it.

        Two lines rather than one because the rail affords ~258 px, and a
        checkbox plus two number fields on one line forces the label to
        abbreviate — which is the failure the tier-label fix already undid once.
        """
        check = QCheckBox(spec.label)
        # spec.tier is the default: 1 is searched, 2 is opt-in. An engineer's
        # own tick survives a rebuild, so toggling off and on is not destructive.
        check.setChecked(self._ticked.get(spec.name, spec.tier <= 1))
        check.setToolTip(spec.help)
        check.toggled.connect(self._refresh_search_controls)
        self.search_checks[spec.name] = check
        self.form.addRow(check)

        if spec.kind == "choice":
            host = QWidget()
            row = QHBoxLayout(host)
            row.setContentsMargins(16, 0, 0, 0)
            row.setSpacing(4)
            boxes = []
            for choice in spec.choices:
                box = QCheckBox(str(choice))
                box.setChecked(True)
                boxes.append((choice, box))
                row.addWidget(box)
            row.addStretch(1)
            self._choice_boxes[spec.name] = boxes
            self.form.addRow(host)
            return

        host = QWidget()
        row = QHBoxLayout(host)
        row.setContentsMargins(16, 0, 0, 0)
        row.setSpacing(4)
        low = QLineEdit(self._format(spec, spec.low))
        high = QLineEdit(self._format(spec, spec.high))
        for field, editor in ((f"{spec.name}_low", low), (f"{spec.name}_high", high)):
            editor.setToolTip(spec.help)
            self.editors[field] = editor
        row.addWidget(low)
        row.addWidget(QLabel("‥"))
        row.addWidget(high)
        self.form.addRow(host)
