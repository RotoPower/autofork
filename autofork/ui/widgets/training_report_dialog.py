# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Training diagnostics as a separate window (opened from the main results column)."""
from __future__ import annotations

from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from autofork.ui.widgets.metric_card import MetricCard
from autofork.ui.widgets.training_charts import TrainingCharts


class TrainingReportDialog(QDialog):
    """Modal-free (non-blocking) window with the full training diagnostics.

    Created once by MainWindow and shown/raised on demand — it does not own
    training state, it only renders whatever the caller pushes into it.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AutoFork — Training Report")
        self.resize(820, 640)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(14)

        title = QLabel("TRAINING REPORT")
        title.setObjectName("Eyebrow")
        layout.addWidget(title)

        cards_row = QHBoxLayout()
        self.card_r2 = MetricCard("R\u00b2 TEST", "\u2014")
        self.card_mae_angle = MetricCard("MAE ANGLE", "\u2014", "\u00b0")
        self.card_mae_load = MetricCard("MAE LOAD", "\u2014", "kN")
        cards_row.addWidget(self.card_r2)
        cards_row.addWidget(self.card_mae_angle)
        cards_row.addWidget(self.card_mae_load)
        layout.addLayout(cards_row)

        self.charts = TrainingCharts()
        layout.addWidget(self.charts, 1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        close_row.addWidget(close_btn)
        layout.addLayout(close_row)

    def update_report(self, metrics: dict, diagnostics) -> None:
        self.card_r2.set_value(f"{metrics['r2_test']:.3f}")
        self.card_mae_angle.set_value(f"{metrics['mae_angle']:.2f}")
        self.card_mae_load.set_value(f"{metrics['mae_load']:.2f}")
        self.charts.render(diagnostics)
