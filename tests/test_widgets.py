import numpy as np
import pytest
from autofork.core.diagnostics import Diagnostics
from autofork.ui.widgets.metric_card import MetricCard
from autofork.ui.widgets.training_charts import TrainingCharts


def test_metric_card_sets_value(qtbot):
    card = MetricCard("R² TEST", "0.91", "placeholder")
    qtbot.addWidget(card)
    card.set_value("0.95")
    assert card.value_label.text() == "0.95"


def test_metric_card_placeholder_toggle(qtbot):
    card = MetricCard("R² TEST", "0.91")
    qtbot.addWidget(card)
    card.set_placeholder(True)
    assert "PLACEHOLDER" in card.caption_label.text().upper()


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
