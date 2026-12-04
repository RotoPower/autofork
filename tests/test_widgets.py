# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
import re

import numpy as np
import pandas as pd
import pytest
from autofork.core.diagnostics import Diagnostics
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.recommend import Recommendation
from autofork.ui.main_window import MainWindow
from autofork.ui.widgets.metric_card import MetricCard
from autofork.ui.widgets.training_charts import TrainingCharts
from autofork.ui.widgets.training_studio.search_results import SearchResultsDialog
from PySide6.QtWidgets import QLabel


def _demo_matrix(n=6):
    rows = [[i, 30 + i * 10, i * 20, *[float(i + k) for k in range(10)]] for i in range(n)]
    return pd.DataFrame(rows, columns=MATRIX_COLUMNS)


def test_rig_window_closed_by_default_and_opens_on_button(qtbot, tmp_path):
    w = MainWindow(tmp_path)
    qtbot.addWidget(w)
    try:
        assert w.rig_dialog.isVisible() is False
        assert w.btn_rig.isEnabled() is False  # no matrix yet
        w._pending_target = [float(k) for k in range(10)]
        w._on_matrix_ready(_demo_matrix(6))
        assert w.btn_rig.isEnabled() is True
        w.btn_rig.click()
        assert w.rig_dialog.isVisible() is True
    finally:
        w.rig_dialog.close()
        w.close()


def test_rig_receives_envelope_and_recommendation(qtbot, tmp_path):
    w = MainWindow(tmp_path)
    qtbot.addWidget(w)
    try:
        w._pending_target = [float(k) for k in range(10)]
        w._on_matrix_ready(_demo_matrix(6))
        assert w.rig._env is not None  # the envelope, not the DataFrame
        rec = Recommendation(angle=70.0, load=40.0, raw_angle=70.0, raw_load=40.0, in_envelope=True)
        w._on_predicted(rec)
        assert w.rig._rec is rec
        w._on_open_rig()
        assert w.rig_dialog.isVisible() is True
        w._on_reset()
        assert w.rig._env is None
        assert w.rig_dialog.isVisible() is False
        assert w.btn_rig.isEnabled() is False
    finally:
        w.rig_dialog.close()
        w.close()


def test_step_two_opens_the_studio(qtbot, tmp_path):
    window = MainWindow(tmp_path)
    qtbot.addWidget(window)
    try:
        assert "Studio" in window.btn_train.text()
        assert not hasattr(window, "tier_combo")
        assert not hasattr(window, "hp_row_widget")
    finally:
        window.close()


def test_studio_button_is_gated_on_a_matrix(qtbot, tmp_path):
    window = MainWindow(tmp_path)
    qtbot.addWidget(window)
    try:
        assert window.btn_train.isEnabled() is False
    finally:
        window.close()


def test_metric_card_sets_value(qtbot):
    card = MetricCard("R² TEST", "0.91", "°")
    qtbot.addWidget(card)
    card.set_value("0.95")
    assert card.value_label.text() == "0.95"


# Requirement ids and the PLACEHOLDER warnings were removed from the UI on
# 2026-08-10. One pattern over every window catches a relapse wherever it lands,
# not only in the files edited that day.
JARGON = re.compile(r"PLACEHOLDER|PRD|NFR|· F[1-4]\b")


def test_no_window_shows_spec_jargon(qtbot, tmp_path):
    window = MainWindow(tmp_path)
    qtbot.addWidget(window)
    windows = [
        window,
        window.studio,
        window.report_dialog,
        window.rig_dialog,
        SearchResultsDialog(),
    ]
    for w in windows[1:]:
        qtbot.addWidget(w)
    try:
        offenders = [
            (type(w).__name__, label.text())
            for w in windows
            for label in w.findChildren(QLabel)
            if JARGON.search(label.text())
        ]
        assert offenders == []
    finally:
        for w in reversed(windows):
            w.close()


def test_training_charts_render_and_png(qtbot):
    diag = Diagnostics(
        metrics={},
        plot_data={
            "actual_angle": [30.0, 40.0, 50.0],
            "predicted_angle": [31.0, 39.0, 52.0],
            "actual_load": [0.0, 20.0, 40.0],
            "predicted_load": [1.0, 19.0, 41.0],
            "residual_angle": [-1.0, 1.0, -2.0],
            "residual_load": [-1.0, 1.0, -1.0],
        },
    )
    charts = TrainingCharts()
    qtbot.addWidget(charts)
    charts.render(diag)
    png = charts.to_png_bytes()
    assert isinstance(png, bytes)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"  # PNG magic
