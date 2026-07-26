"""Stages 1 and 2 — pick a model, set its hyperparameters.

The form is generated from HYPERPARAM_SCHEMA, so adding a model tier later
needs no change here.
"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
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
    HyperparamError,
    defaults_for,
    specs_for,
    validate_hyperparams,
)
from autofork.core.tuning import TUNE_CONFIGS, WARN_SECONDS, estimate_seconds
from autofork.ui.theme import COLORS

TIER_LABELS = {
    "sklearn-placeholder": "Placeholder (sklearn)",
    "hybrid-mlp-cnn": "Hybrid MLP+CNN (PyTorch)",
}


class ModelPanel(QWidget):
    tier_changed = Signal(str)
    tune_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.editors: dict[str, QWidget] = {}
        self._rate: float | None = None
        self._armed = False

        self.tier_combo = QComboBox()
        for tier in HYPERPARAM_SCHEMA:
            self.tier_combo.addItem(TIER_LABELS.get(tier, tier), tier)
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
        self.estimate_label = QLabel("")
        self.estimate_label.setObjectName("Eyebrow")
        self.estimate_label.setWordWrap(True)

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
        layout.addWidget(self.estimate_label)
        layout.addWidget(self.error_label)

        self._build_form()
        self._refresh_estimate()

    @property
    def tier(self) -> str:
        return self.tier_combo.currentData()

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

    def _disarm(self) -> None:
        self._armed = False
        self.btn_tune.setText("Auto-tune")

    def _refresh_estimate(self) -> None:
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
        self.clear_error()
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
            else:
                editor = QLineEdit(self._format(spec, defaults[spec.name]))
            editor.setToolTip(spec.help)
            self.editors[spec.name] = editor
            self.form.addRow(spec.label, editor)
