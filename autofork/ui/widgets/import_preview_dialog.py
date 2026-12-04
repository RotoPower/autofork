# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Import preview — confirm a parsed matrix file before it becomes the run.

Modal deliberately: this is a confirmation step inside the import flow, unlike
the app's non-modal analysis windows. The six envelope fields arrive pre-filled
with the derived guess and stay editable — the data is stored as-is, so a bad
increment guess (jittered levels, missing nodes) is corrected here by the
engineer rather than silently rewritten by the app.
"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from autofork.core.envelope import Envelope, EnvelopeError, parse_envelope_value
from autofork.core.matrix_import import ImportResult
from autofork.ui.theme import COLORS

ENV_FIELDS = ("angle_min", "angle_max", "angle_inc",
              "load_min", "load_max", "load_inc")


class ImportPreviewDialog(QDialog):
    def __init__(self, result: ImportResult, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import matrix")
        self.setModal(True)
        self._envelope: Envelope | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)

        self.file_label = QLabel(result.filename)
        self.file_label.setStyleSheet("font-weight:600;")
        layout.addWidget(self.file_label)

        self.summary_label = QLabel(
            f"{len(result.df)} rows · {result.n_angle_levels} angle levels × "
            f"{result.n_load_levels} load levels"
        )
        self.summary_label.setObjectName("Eyebrow")
        layout.addWidget(self.summary_label)

        env_title = QLabel("ENVELOPE — derived from the file, correct if needed")
        env_title.setObjectName("Eyebrow")
        layout.addWidget(env_title)

        grid = QGridLayout()
        grid.setSpacing(6)
        grid.addWidget(QLabel("min"), 0, 1)
        grid.addWidget(QLabel("max"), 0, 2)
        grid.addWidget(QLabel("inc"), 0, 3)
        guess = result.envelope_guess
        self.env_inputs: dict[str, QLineEdit] = {}
        for r, (key, label) in enumerate(
            (("angle", "Angle (°)"), ("load", "Load (kN)")), start=1
        ):
            grid.addWidget(QLabel(label), r, 0)
            for c, part in enumerate(("min", "max", "inc"), start=1):
                field = f"{key}_{part}"
                edit = QLineEdit(f"{getattr(guess, field):g}")
                self.env_inputs[field] = edit
                grid.addWidget(edit, r, c)
        layout.addLayout(grid)

        for issue in result.warnings:
            label = QLabel(f"⚠ {issue.message}")
            label.setWordWrap(True)
            label.setStyleSheet(f"color:{COLORS['amber']};")
            layout.addWidget(label)
        for issue in result.infos:
            label = QLabel(f"ℹ {issue.message}")
            label.setWordWrap(True)
            label.setObjectName("Eyebrow")
            layout.addWidget(label)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(
            "color:#B91C1C; background:#FEF2F2; border:1px solid #FECACA;"
            " border-radius:8px; padding:6px 8px; font-size:11px;"
        )
        self.error_label.setVisible(False)
        layout.addWidget(self.error_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        buttons.addWidget(self.btn_cancel)
        self.btn_import = QPushButton("Import")
        self.btn_import.setObjectName("Primary")
        self.btn_import.clicked.connect(self._on_import)
        buttons.addWidget(self.btn_import)
        layout.addLayout(buttons)

    def _on_import(self) -> None:
        try:
            values = {
                field: parse_envelope_value(edit.text(), field)
                for field, edit in self.env_inputs.items()
            }
            envelope = Envelope(**values)
            envelope.validate()
        except EnvelopeError as exc:
            self.error_label.setText(str(exc))
            self.error_label.setVisible(True)
            return
        self._envelope = envelope
        self.accept()

    def envelope(self) -> Envelope | None:
        """The confirmed envelope — only set once the dialog was accepted."""
        return self._envelope
