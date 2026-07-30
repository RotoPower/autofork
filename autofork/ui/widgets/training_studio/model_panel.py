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
    specs_for,
    validate_hyperparams,
)
from autofork.core.tuning import TUNE_CONFIGS, WARN_SECONDS, estimate_seconds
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

        self.btn_tune = QPushButton("Auto-tune")
        self.btn_tune.clicked.connect(self._on_tune_clicked)
        self.extended_check = QCheckBox("Extended search")
        self.extended_check.setToolTip(
            "Also search secondary parameters. Costs search density — prefer it "
            "on larger grids."
        )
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

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(model_label)
        layout.addWidget(self.tier_combo)
        layout.addWidget(hp_label)
        layout.addWidget(self.form_host)
        layout.addWidget(self.btn_tune)
        layout.addWidget(self.extended_check)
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
    def extended(self) -> bool:
        """Whether Auto-tune should also vary tier-2 (secondary) parameters."""
        return self.extended_check.isChecked()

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
        self.btn_tune.setEnabled(enabled)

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
        """Record the training row count and redraw the parameter advisory."""
        self._rows = n_rows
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
            editor = self.editors[spec.name]
            if spec.kind == "choice":
                raw[spec.name] = editor.currentData()
        return raw

    def _disarm(self) -> None:
        self._armed = False
        self.btn_tune.setText("Auto-tune")

    def _refresh_tier_tooltip(self) -> None:
        """Hover fallback, so the name stays readable whatever the rail affords."""
        self.tier_combo.setToolTip(self.tier_combo.currentText())

    def _refresh_search_controls(self) -> None:
        """Show Auto-tune only where a search has something to spend a budget on."""
        iterative = is_iterative(self.tier)
        self.btn_tune.setVisible(iterative)
        self.extended_check.setVisible(iterative)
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
            self.estimate_label.setText(f"{TUNE_CONFIGS} configs · estimating…")
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
            return
        seconds = estimate_seconds(self._rate, TUNE_CONFIGS)
        text = f"{TUNE_CONFIGS} configs · ≈ {seconds:.0f} s"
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
            and estimate_seconds(self._rate, TUNE_CONFIGS) > WARN_SECONDS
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

        defaults = defaults_for(self.tier)
        for spec in specs_for(self.tier):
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
