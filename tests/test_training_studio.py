"""Studio dialog wiring. Training runs synchronously here: the tests drive the
worker directly rather than through its thread, so there is nothing to wait on.
"""
import numpy as np
import pandas as pd
import pytest

from autofork.core.matrix import MATRIX_COLUMNS
from autofork.ui.widgets.training_studio.dialog import TrainingStudioDialog


def fake_matrix(n=80):
    rng = np.random.default_rng(0)
    sg = rng.uniform(0, 100, size=(n, 10))
    angle = sg[:, 0] * 1.5 + 10
    load = sg[:, 1] * 0.8 + 5
    return pd.DataFrame(
        np.column_stack([np.arange(n), angle, load, sg]), columns=MATRIX_COLUMNS
    )


@pytest.fixture
def studio(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    dialog.set_matrix(fake_matrix(), seed=42)
    dialog.model_panel.set_tier("hybrid-mlp-cnn")
    dialog.model_panel.set_values({"epochs": 50})
    return dialog


def train_once(dialog):
    """Run one attempt on this thread, bypassing the queued signal."""
    dialog._start_attempt(direct=True)


def test_train_is_disabled_without_a_matrix(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    assert dialog.btn_train.isEnabled() is False


def test_no_thread_runs_until_a_queued_attempt_is_dispatched(qtbot):
    """Qt aborts the process when a running QThread is destroyed, and a Studio
    that is dropped without being closed is destroyed exactly that way."""
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    assert dialog.thread.isRunning() is False


def test_shutdown_is_safe_before_any_training(studio):
    studio.shutdown()
    assert studio.thread.isRunning() is False


def test_matrix_enables_training(studio):
    assert studio.btn_train.isEnabled() is True
    assert studio.btn_use.isEnabled() is False


def test_one_attempt_fills_chart_banner_and_table(studio):
    train_once(studio)
    assert studio.attempt_count == 1
    assert studio.chart.point_count > 0
    assert studio.banner.headline_text != ""
    assert studio.attempts.table.rowCount() == 1


def test_a_second_attempt_appends_to_the_history(studio):
    train_once(studio)
    train_once(studio)
    assert studio.attempt_count == 2
    assert studio.attempts.table.rowCount() == 2


def test_training_enables_use_this_model(studio):
    train_once(studio)
    assert studio.btn_use.isEnabled() is True


def test_use_this_model_emits_the_outcome_and_marks_the_attempt(studio):
    train_once(studio)
    received = []
    studio.model_accepted.connect(received.append)
    studio.btn_use.click()
    assert len(received) == 1
    assert received[0].model is not None
    chosen = [
        studio.attempts.table.item(row, 5).text()
        for row in range(studio.attempts.table.rowCount())
    ]
    assert chosen.count("✓") == 1


def test_stage_badges_advance_with_progress(studio):
    assert studio.stage_badges[3].text() == "4"
    train_once(studio)
    assert studio.stage_badges[2].text() == "✓"
    assert studio.stage_badges[3].text() == "✓"


def test_an_invalid_hyperparameter_never_starts_training(studio):
    studio.model_panel.editors["lr"].setText("99")
    train_once(studio)
    assert studio.attempt_count == 0
    # isHidden(), not isVisible(): the dialog is never shown in these tests.
    assert not studio.model_panel.error_label.isHidden()
    assert "Learning rate" in studio.model_panel.error_label.text()


def test_accepting_a_suggestion_prefills_the_form(studio):
    from autofork.core.hyperparams import Suggestion

    studio.banner.suggestion_accepted.emit(
        Suggestion("Increase epochs", {"epochs": 120})
    )
    assert studio.model_panel.values()["epochs"] == 120


def test_reset_clears_everything(studio):
    train_once(studio)
    studio.reset()
    assert studio.attempt_count == 0
    assert studio.attempts.table.rowCount() == 0
    assert studio.chart.point_count == 0
    assert studio.banner.headline_text == ""
    assert studio.btn_use.isEnabled() is False
