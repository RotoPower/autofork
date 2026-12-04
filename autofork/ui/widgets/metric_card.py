# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Metric-first card (DESIGN.md atomic unit): eyebrow, big value, caption."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class MetricCard(QFrame):
    def __init__(self, eyebrow: str, value: str, caption: str = "") -> None:
        super().__init__()
        self.setObjectName("Panel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(4)

        self.eyebrow_label = QLabel(eyebrow.upper())
        self.eyebrow_label.setObjectName("Eyebrow")

        self.value_label = QLabel(value)
        self.value_label.setObjectName("Metric")

        self.caption_label = QLabel(caption)
        self.caption_label.setObjectName("Eyebrow")

        layout.addWidget(self.eyebrow_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.caption_label)
        layout.addStretch(1)

    def set_value(self, value: str) -> None:
        self.value_label.setText(value)
