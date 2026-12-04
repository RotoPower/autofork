# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Studio dialog wiring. Training runs synchronously here: the tests drive the
worker directly rather than through its thread, so there is nothing to wait on.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from autofork.core.hyperparams import HyperparamError, defaults_for
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.training import AttemptRecord, ConvergenceVerdict
from autofork.ui.theme import COLORS
from autofork.ui.widgets.training_studio.attempt_table import COLUMNS, IN_USE, USED
from autofork.ui.widgets.training_studio.dialog import STAGES, TrainingStudioDialog

# What the 280 px rail leaves the status label once margins are taken, measured
# on the running dialog. The wrap happens at this width, not at the label's own
# sizeHint, which reports the unwrapped line.
RAIL_LABEL_WIDTH = 223


def fake_matrix(n=80):
    rng = np.random.default_rng(0)
    sg = rng.uniform(0, 100, size=(n, 10))
    angle = sg[:, 0] * 1.5 + 10
    load = sg[:, 1] * 0.8 + 5
    return pd.DataFrame(
        np.column_stack([np.arange(n), angle, load, sg]), columns=MATRIX_COLUMNS
    )


def attempt(n):
    """One history row, four hyperparameter lines tall."""
    return AttemptRecord(
        n=n,
        tier="pcr",
        hyperparams=defaults_for("pcr"),
        metrics={"r2_test": 0.9},
        verdict=ConvergenceVerdict("converged", 63, True, "reason"),
        epochs_run=63,
        duration_s=2.3,
    )


@pytest.fixture
def studio(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    dialog.set_matrix(fake_matrix(), seed=42)
    dialog.model_panel.set_tier("hybrid-mlp-cnn")
    dialog.model_panel.set_values({"epochs": 50})
    return dialog


def small_space(dialog):
    """Open the toggle over `batch_size` alone: 4 cells, enumerated, 6 trials.

    The budget is derived now, so a search is shortened by ticking less rather
    than by typing a smaller number. Every other tick has to come off by name:
    the hybrid tier ticks thirteen parameters by default, which would spend
    thousands of epoch-units on a test about the count.
    """
    tick_only(dialog, "batch_size")


def tick_only(dialog, name):
    """Open the toggle over one parameter."""
    dialog.model_panel.set_tuning(True)
    for other, check in dialog.model_panel.search_checks.items():
        check.setChecked(other == name)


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


def test_default_size_is_wide_but_clamped_to_the_screen(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    avail = dialog.screen().availableGeometry()
    assert dialog.width() == min(1320, avail.width() - 40)
    assert dialog.height() == min(860, avail.height() - 60)


def test_the_loss_curve_keeps_its_height_against_a_full_table(qtbot):
    """The chart has a floor; the table is what gives way, by scrolling."""
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitExposed(dialog)
    for n in range(1, 7):
        dialog.attempts.add(attempt(n))
    assert dialog.chart.height() >= dialog.chart.minimumHeight() > 0


def test_attempt_history_gets_more_height_than_the_chart(qtbot):
    """Rows are four lines tall, so the table needs the larger share."""
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    layout = dialog.attempts.parentWidget().layout()
    stretch = {
        layout.itemAt(i).widget(): layout.stretch(i)
        for i in range(layout.count())
        if layout.itemAt(i).widget() is not None
    }
    assert stretch[dialog.attempts] > stretch[dialog.chart]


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
        studio.attempts.table.item(row, USED).text()
        for row in range(studio.attempts.table.rowCount())
    ]
    assert chosen.count(IN_USE) == 1


def test_the_use_button_names_the_attempt_it_adopts(studio):
    train_once(studio)
    text = studio.btn_use.text()
    assert "#1" in text
    assert "hybrid-mlp-cnn" in text


def test_selecting_an_older_attempt_moves_the_button_and_the_banner(studio):
    train_once(studio)
    train_once(studio)
    assert "#2" in studio.btn_use.text()
    studio.attempts.table.selectRow(1)  # bottom row is attempt 1
    assert "#1" in studio.btn_use.text()
    assert studio.selected_attempt_record.n == 1
    # The chart still shows the last run, and says so rather than implying it is
    # attempt 1's.
    assert "#2" in studio.chart.caption_text
    assert "#1" in studio.chart.caption_text


def test_adopting_uses_the_selected_attempt_not_the_newest(studio):
    train_once(studio)
    first = studio._outcomes[1]
    train_once(studio)
    studio.attempts.table.selectRow(1)
    received = []
    studio.model_accepted.connect(received.append)
    studio.btn_use.click()
    assert received[0] is first


def test_the_button_disables_once_its_attempt_is_in_use(studio):
    """A second click would append the same attempt to run_meta.json twice."""
    train_once(studio)
    studio.btn_use.click()
    assert studio.btn_use.isEnabled() is False
    assert "in use" in studio.btn_use.text()
    train_once(studio)
    assert studio.btn_use.isEnabled() is True


def test_a_below_baseline_attempt_warns_but_stays_adoptable(studio):
    train_once(studio)
    record = studio._records[1]
    studio._records[1] = replace(
        record, verdict=replace(record.verdict, beats_baseline=False)
    )
    studio._on_attempt_selected(1)
    assert studio.btn_use.isEnabled() is True
    assert "below baseline" in studio.btn_use.text()
    assert COLORS["amber"] in studio.btn_use.styleSheet()


def test_stage_badges_advance_with_progress(studio):
    last = len(STAGES) - 1
    assert studio.stage_badges[last].text() == str(len(STAGES))
    train_once(studio)
    assert studio.stage_badges[last - 1].text() == "✓"
    assert studio.stage_badges[last].text() == "✓"


def test_configuration_stage_waits_for_a_matrix(qtbot):
    """Nothing is configured-and-ready until there is data to train on."""
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    assert dialog.stage_badges[0].text() == "1"
    dialog.set_matrix(fake_matrix(), seed=42)
    assert dialog.stage_badges[0].text() == "✓"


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


def tune_once(dialog):
    """Run one search on this thread, bypassing the queued signal."""
    dialog._start_tuning(direct=True)


def small_search(dialog):
    """One real search, over the smallest space there is.

    For every test that needs *a* finished search and does not care which. A
    bare `tune_once` on this fixture searches the hybrid tier's default space
    (~70 configurations, ~8,000 epochs, about three minutes), and seventeen
    tests did exactly that: 49 of the suite's 57 minutes.
    """
    small_space(dialog)
    tune_once(dialog)


def test_a_search_prefills_the_form(studio):
    """Read the result off the dialog, not off worker.tuned: the worker's
    thread affinity queues plain-callable listeners onto a thread these tests
    deliberately never start, so such a listener would never be called."""
    small_search(studio)
    assert studio.last_tuning_result is not None
    # Compared approximately on purpose: the form renders 6 significant
    # figures, so the engineer trains exactly what the field shows rather than
    # 17 hidden digits behind it.
    assert studio.model_panel.values() == pytest.approx(
        studio.last_tuning_result.hyperparams, rel=1e-5
    )


def test_a_search_reports_its_trials(studio):
    small_search(studio)
    trials = len(studio.last_tuning_result.trials)
    assert f"{trials} trials" in studio.tune_status.text()


def test_a_search_reports_its_best_configurations(studio):
    """The skill's deliverable: metrics for every configuration, not just the
    one that won. It moved out of the rail and into its own window."""
    small_search(studio)
    studio._show_results()
    table = studio._results_window.table
    assert table.rowCount() == len(studio.last_tuning_result.trials)
    columns = [
        table.horizontalHeaderItem(c).text() for c in range(table.columnCount())
    ]
    assert "Loss" in columns
    assert "Learning rate" in columns


def test_the_search_report_leaves_the_rail_one_line(studio):
    """The regression this window exists to fix: the five-line report wrapped
    to nine in a 280 px rail and took that height out of the form.

    Asserted through `heightForWidth` at the width the rail actually gives the
    label, because that is what wraps -- `sizeHint` reports the unwrapped line
    and would pass on text three times too wide.

    The reference is taken with short text on this same label, not on the empty
    one it starts as: an empty QLabel has nothing to wrap and answers -1.
    """
    label = studio.tune_status
    label.setText("Search done")
    one_line = label.heightForWidth(RAIL_LABEL_WIDTH)
    assert one_line > 0
    small_search(studio)
    assert "\n" not in label.text()
    assert label.heightForWidth(RAIL_LABEL_WIDTH) == one_line


def test_the_results_button_appears_only_once_there_is_a_search(studio):
    assert studio.btn_results.isVisible() is False
    small_search(studio)
    assert studio.btn_results.isVisibleTo(studio) is True


def test_the_results_button_survives_training(studio):
    """The engineer re-reads the search precisely while judging the attempt
    that used it, so Train must not take the button away."""
    small_search(studio)
    train_once(studio)
    train_once(studio)
    assert studio.btn_results.isVisibleTo(studio) is True


def test_reset_takes_the_results_button_away(studio):
    small_search(studio)
    studio.reset()
    assert studio.btn_results.isVisible() is False


def test_the_results_window_is_built_once_and_reused(studio):
    small_search(studio)
    assert studio._results_window is None
    studio._show_results()
    first = studio._results_window
    studio._show_results()
    assert studio._results_window is first


def test_closing_the_studio_closes_the_results_window(studio):
    """A non-modal child outlives its parent's close unless told otherwise."""
    small_search(studio)
    studio._show_results()
    studio.close()
    assert studio._results_window.isVisible() is False


def test_a_second_search_refills_the_open_window(studio):
    """The window is not rebuilt, so it has to be refilled."""
    small_search(studio)
    studio._show_results()
    small_space(studio)
    tune_once(studio)
    assert studio._results_window.table.rowCount() == len(
        studio.last_tuning_result.trials
    )


def test_a_search_does_not_count_as_an_attempt(studio):
    """Tuning proposes; the engineer still runs stage 3 (spec section 3)."""
    small_search(studio)
    assert studio.attempt_count == 0
    assert studio.attempts.table.rowCount() == 0
    assert studio.btn_use.isEnabled() is False


def test_an_attempt_after_a_search_is_recorded_as_tuned(studio):
    small_search(studio)
    train_once(studio)
    assert studio.selected_attempt_record.source == "tuned"


def test_the_attempt_after_that_is_manual_again(studio):
    small_search(studio)
    train_once(studio)
    train_once(studio)
    assert studio.selected_attempt_record.source == "manual"


def test_an_attempt_without_tuning_is_manual(studio):
    train_once(studio)
    assert studio.selected_attempt_record.source == "manual"


def test_the_banner_entry_point_reaches_the_search(studio, monkeypatch):
    """Both entry points are one implementation (spec section 5)."""
    calls = []
    monkeypatch.setattr(studio, "_start_tuning", lambda *a, **k: calls.append("banner"))
    studio.banner.tune_requested.emit()
    assert calls == ["banner"]


def test_the_panel_entry_point_reaches_the_same_search(studio, monkeypatch):
    calls = []
    monkeypatch.setattr(studio, "_start_tuning", lambda *a, **k: calls.append("panel"))
    studio.model_panel.tune_requested.emit()
    assert calls == ["panel"]


def test_tuning_without_a_matrix_does_nothing(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    dialog._start_tuning(direct=True)
    assert dialog.last_tuning_result is None
    assert dialog.tune_status.text() == ""


def test_a_finished_attempt_updates_the_cost_estimate(studio):
    """The engineer's own last run is a better rate than any probe."""
    assert "estimating" in studio.model_panel.estimate_label.text()
    train_once(studio)
    assert "estimating" not in studio.model_panel.estimate_label.text()


def test_no_probe_runs_while_the_window_is_unshown(studio):
    """Probing on show, not on set_matrix, keeps the tests thread-free."""
    assert studio.thread.isRunning() is False


def test_reset_clears_the_tuning_status(studio):
    small_search(studio)
    studio.reset()
    assert studio.tune_status.text() == ""


def test_switching_tier_reunits_the_chart_and_clears_the_rate(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    assert dialog.chart.progress_unit == "component"
    dialog.model_panel.set_tier("hybrid-mlp-cnn")
    assert dialog.chart.progress_unit == "epoch"


def test_a_finished_search_hands_back_single_values(studio):
    """The toggle flips off so Train always reads single values, never a mode."""
    tick_only(studio, "lr")
    assert "lr_low" in studio.model_panel.editors
    tune_once(studio)
    assert studio.model_panel.tuning is False
    assert "lr" in studio.model_panel.editors
    assert "lr_low" not in studio.model_panel.editors


def test_the_search_spends_the_derived_budget_not_a_constant(studio):
    """End to end: the ladder gets the number the ticked space earns.

    Read before the search, not after: a finished search closes the toggle, and
    a closed toggle costs the tier default rather than the space just spent.
    """
    small_space(studio)
    budget = studio.model_panel.configs
    tune_once(studio)
    assert studio.last_tuning_result.configs == budget == 4


def test_the_search_covers_only_the_ticked_parameters(studio):
    tick_only(studio, "batch_size")
    tune_once(studio)
    assert set(studio.last_tuning_result.search_space) == {"batch_size"}


def test_a_bad_range_is_reported_and_no_search_starts(studio):
    studio.model_panel.set_tuning(True)
    studio.model_panel.editors["lr_high"].setText("0.9")
    tune_once(studio)
    assert not studio.model_panel.error_label.isHidden()
    assert studio.last_tuning_result is None


def test_a_rejected_range_leaves_the_dialog_idle(studio):
    """Validation runs before the training state, so a typo does not wedge it.

    Asserted on Stop and the form rather than on Train: with the toggle open
    Train is disabled for a second, correct reason — the form is a search space
    — which would mask a dialog genuinely stuck mid-run.
    """
    studio.model_panel.set_tuning(True)
    studio.model_panel.editors["lr_high"].setText("0.9")
    tune_once(studio)
    assert studio.btn_stop.isEnabled() is False
    assert studio.model_panel.tuning_check.isEnabled() is True
    assert studio.btn_train.isEnabled() is studio.model_panel.trainable


def test_a_search_started_with_the_toggle_off_opens_it_first(studio):
    """The verdict banner's plateau advice launches a search in one click. With
    the toggle off there is no space to search, so the toggle has to open.

    Asserted on what the worker is handed, like the closed-toggle test below:
    the space the toggle opens over is the tier default, ~70 configurations,
    and running it cost this test three minutes to check one argument.
    """
    assert studio.model_panel.tuning is False
    sent = []
    studio.worker.tune = lambda *args: sent.append(args)
    studio._start_tuning(direct=True, from_banner=True)
    assert studio.model_panel.tuning is True
    _matrix, _tier, _seed, _n_configs, specs, _fixed = sent[0]
    assert specs  # a real space, not the None a closed toggle sends


def test_a_closed_toggle_searches_the_tier_default(studio):
    """No space defined means the default one, not an empty one.

    Asserted on what the worker is handed rather than on a finished result: the
    hybrid tier's default space now derives ~70 configurations over a
    50/100/200 ladder, which is a real search and not something a unit test
    should sit through. `test_the_worker_tunes_the_closed_form_tier` covers the
    `specs=None` path inside the worker.
    """
    from autofork.core.tuning import configs_for_space, search_specs

    assert studio.model_panel.tuning is False
    assert studio.model_panel.search_space() is None
    sent = []
    studio.worker.tune = lambda *args: sent.append(args)
    tune_once(studio)
    _matrix, tier, _seed, n_configs, specs, _fixed = sent[0]
    assert specs is None  # the worker reads None as the tier default
    assert n_configs == configs_for_space(
        search_specs(tier), len(fake_matrix()), tier
    )


def test_a_tuned_attempt_records_the_space_it_came_from(studio):
    small_space(studio)
    tune_once(studio)
    train_once(studio)
    assert studio.selected_attempt_record.search_space
    assert studio.selected_attempt_record.configs == 4


def test_a_manual_attempt_records_no_space(studio):
    train_once(studio)
    assert studio.selected_attempt_record.search_space is None
    assert studio.selected_attempt_record.configs is None


def test_a_pinned_component_count_still_draws_a_visible_curve(qtbot):
    """The reported defect, end to end and with no search involved.

    A search arrives at a pinned `n_components` by filling the form with its
    winner, but pinning it by hand reproduces the blank chart exactly -- which
    is how we know the search was not the cause.
    """
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    dialog.set_matrix(fake_matrix(), seed=42)
    dialog.model_panel.set_values({"n_components": 4})
    dialog._start_attempt(direct=True)

    assert dialog.chart.point_count == 1
    drawn = [
        line.get_marker() not in (None, "None", "", " ")
        for line in dialog.chart._axes.get_lines()
    ]
    assert drawn == [True, True]
    assert "k = 4" in dialog.chart.caption_text
    dialog.shutdown()


def test_a_pcr_search_runs_from_the_studio(qtbot):
    """The whole path: toggle open, search, winner in the value editors."""
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    dialog.set_matrix(fake_matrix(), seed=42)
    assert dialog.model_panel.tier == "pcr"

    dialog.model_panel.set_tuning(True)
    # Ticking less, not typing less: `whiten` and `scaler` are six cells, which
    # enumerate and run whole on PCR's single flat rung. Not `poly_degree` —
    # its degree-2 cells carry 672 parameters against this fixture's 640-row
    # ceiling, so they are pruned and the count would be 2, not 6.
    for name, check in dialog.model_panel.search_checks.items():
        check.setChecked(name in ("whiten", "scaler"))
    dialog._start_tuning(direct=True)

    result = dialog.last_tuning_result
    assert result is not None
    assert result.tier == "pcr"
    assert len(result.trials) == 6
    # The toggle closes and the winner lands in ordinary value editors.
    assert dialog.model_panel.tuning is False
    assert dialog.model_panel.values() == result.hyperparams
    dialog.shutdown()


def test_the_search_summary_counts_configurations_not_epochs(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    dialog.set_matrix(fake_matrix(), seed=42)
    dialog.model_panel.set_tuning(True)
    for name, check in dialog.model_panel.search_checks.items():
        check.setChecked(name in ("whiten", "scaler"))
    dialog._start_tuning(direct=True)

    summary = dialog.tune_status.text()
    assert "6 trials" in summary
    assert "epochs" not in summary
    dialog.shutdown()


def test_a_pinned_head_survives_the_search(qtbot):
    """Set but not ticked: fixed_values must reach the winner."""
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    dialog.set_matrix(fake_matrix(), seed=42)
    dialog.model_panel.set_tuning(True)
    for name, check in dialog.model_panel.search_checks.items():
        check.setChecked(name in ("whiten", "scaler"))
    editor = dialog.model_panel.editors["head"]
    editor.setCurrentIndex(editor.findData("ridge"))
    dialog._start_tuning(direct=True)

    assert dialog.last_tuning_result.hyperparams["head"] == "ridge"
    dialog.shutdown()


def test_train_is_disabled_while_the_form_is_a_search_space(studio):
    """A ticked parameter carries a range, not a value, so there is no
    configuration for Train to fit. Run search is the button that applies."""
    assert studio.btn_train.isEnabled() is True
    studio.model_panel.set_tuning(True)
    assert studio.btn_train.isEnabled() is False
    studio.model_panel.set_tuning(False)
    assert studio.btn_train.isEnabled() is True


def test_train_re_enables_when_a_search_hands_back_values(studio):
    """_on_tuned closes the toggle, so the winner is trainable immediately."""
    small_search(studio)
    assert studio.btn_train.isEnabled() is True


def test_a_search_space_never_reaches_train_as_a_configuration(studio):
    """Belt and braces at the panel: if Train is ever reached in tuning mode it
    reports the offending field (NFR-4), not a bare KeyError."""
    studio.model_panel.set_tuning(True)
    with pytest.raises(HyperparamError) as excinfo:
        studio.model_panel.values()
    assert excinfo.value.field == "lr"
