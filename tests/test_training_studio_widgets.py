# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
import sys

import pytest

from autofork.core.hyperparams import (
    HyperparamError,
    Suggestion,
    defaults_for,
    specs_for,
)
from autofork.core.tuning import WARN_SECONDS
from autofork.core.training import AttemptRecord, ConvergenceVerdict, EpochUpdate
from autofork.ui.theme import COLORS
from autofork.ui.theme import build_qss
from autofork.ui.widgets.training_studio.attempt_table import (
    COLUMNS,
    IN_USE,
    USED,
    AttemptTable,
)
from autofork.ui.widgets.training_studio.live_chart import LiveLossChart
from autofork.ui.widgets.training_studio.model_panel import ModelPanel
from autofork.ui.widgets.training_studio.verdict_banner import VerdictBanner


def update(epoch, loss=1.0):
    return EpochUpdate(epoch=epoch, train_loss=loss, val_loss=loss * 0.9, lr=0.01)


def test_chart_starts_empty(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    assert chart.point_count == 0


def test_append_adds_one_point_per_epoch(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.start_attempt(1)
    for epoch in range(1, 6):
        chart.append(update(epoch, 1.0 / epoch))
    chart.flush()
    assert chart.point_count == 5


def test_starting_a_new_attempt_resets_the_series(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.start_attempt(1)
    chart.append(update(1))
    chart.start_attempt(2)
    chart.append(update(1))
    chart.flush()
    assert chart.point_count == 1


def test_clear_empties_the_chart(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.start_attempt(1)
    chart.append(update(1))
    chart.clear()
    assert chart.point_count == 0


def test_non_finite_losses_do_not_crash_the_redraw(qtbot):
    """A diverging run reports inf/nan; the chart must survive to show it."""
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.start_attempt(1)
    chart.append(update(1, 1.0))
    chart.append(EpochUpdate(2, float("inf"), float("nan"), 0.01))
    chart.flush()
    assert chart.point_count == 2


def test_banner_starts_blank(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    assert banner.headline_text == ""
    assert banner.suggestion_visible is False


def test_converged_and_beating_baseline_shows_no_suggestion(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("converged", 63, True, "Converged at epoch 63."), None
    )
    assert "Converged" in banner.headline_text
    assert banner.suggestion_visible is False


def test_below_baseline_says_there_is_no_signal(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("converged", 63, False, "Converged at epoch 63."), None
    )
    assert "no learnable signal" in banner.headline_text.lower()


def test_plateau_offers_its_suggestion(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    suggestion = Suggestion("Lower learning rate", {"lr": 0.003})
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, True, "Stopped improving."), suggestion
    )
    assert banner.suggestion_visible is True
    assert banner.button.text() == "Lower learning rate"


def test_clicking_the_suggestion_emits_it(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    suggestion = Suggestion("Increase epochs", {"epochs": 400})
    banner.set_verdict(
        ConvergenceVerdict("still_improving", 200, True, "Still improving."), suggestion
    )
    received = []
    banner.suggestion_accepted.connect(received.append)
    banner.button.click()
    assert received == [suggestion]


def test_clear_blanks_the_banner(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, True, "Stopped improving."),
        Suggestion("Lower learning rate", {}),
    )
    banner.clear()
    assert banner.headline_text == ""
    assert banner.suggestion_visible is False


def test_a_plateau_offers_tuning_beside_the_suggestion(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, True, "Stopped improving."),
        Suggestion("Lower learning rate", {"lr": 0.003}),
    )
    assert banner.tune_visible is True
    assert banner.suggestion_visible is True


def test_a_converged_run_does_not_offer_tuning(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("converged", 63, True, "Converged at epoch 63."), None
    )
    assert banner.tune_visible is False


def test_a_diverging_run_does_not_offer_tuning(qtbot):
    """Divergence has one known cause and one known fix - search would waste time."""
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("diverging", 40, True, "Loss increased."),
        Suggestion("Lower learning rate", {"lr": 0.001}),
    )
    assert banner.tune_visible is False


def test_below_the_baseline_tuning_is_not_offered(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, False, "Stopped improving."),
        Suggestion("Lower learning rate", {"lr": 0.003}),
    )
    assert banner.tune_visible is False


def test_clicking_banner_tuning_emits_the_request(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, True, "Stopped improving."),
        Suggestion("Lower learning rate", {"lr": 0.003}),
    )
    requested = []
    banner.tune_requested.connect(lambda: requested.append(1))
    banner.btn_tune.click()
    assert requested == [1]


def test_clear_hides_the_tuning_action_too(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, True, "Stopped improving."),
        Suggestion("Lower learning rate", {"lr": 0.003}),
    )
    banner.clear()
    assert banner.tune_visible is False


def record(
    n,
    r2=0.9,
    state="converged",
    mae_angle=8.4,
    mae_load=1.19,
    rmse_angle=12.06,
    rmse_load=1.62,
    metrics=None,
):
    return AttemptRecord(
        n=n,
        tier="hybrid-mlp-cnn",
        hyperparams={"lr": 0.01, "epochs": 200},
        metrics=metrics
        if metrics is not None
        else {
            "r2_test": r2,
            "mae_angle": mae_angle,
            "mae_load": mae_load,
            "rmse_angle": rmse_angle,
            "rmse_load": rmse_load,
        },
        verdict=ConvergenceVerdict(state, 63, True, "reason"),
        epochs_run=63,
        duration_s=2.3,
    )


def test_table_starts_empty(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    assert table.table.rowCount() == 0


def test_each_attempt_adds_a_row_newest_first(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1, r2=0.2))
    table.add(record(2, r2=0.9))
    assert table.table.rowCount() == 2
    assert table.table.item(0, 0).text() == "2"


def test_r_squared_is_shown_to_three_decimals(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1, r2=0.94237))
    assert table.table.item(0, 3).text() == "0.942"


def test_mark_chosen_flags_one_row_only(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1))
    table.add(record(2))
    table.mark_chosen(1)
    table.mark_chosen(2)
    texts = [table.table.item(row, USED).text() for row in range(2)]
    assert texts.count(IN_USE) == 1


def test_mark_chosen_leaves_the_used_column_wide_enough(qtbot):
    """The column is sized for an empty cell until the marker lands in it.

    Shown and themed, per the standing rule: an unlaid-out table reports widths
    that have nothing to do with the screen, and the theme's font is what the
    text is actually measured in.
    """
    table = AttemptTable()
    qtbot.addWidget(table)
    table.setStyleSheet(build_qss())
    table.show()
    qtbot.waitExposed(table)
    table.add(record(1))
    table.mark_chosen(1)
    needed = table.table.fontMetrics().horizontalAdvance(IN_USE)
    assert table.table.columnWidth(USED) >= needed


def test_selecting_a_row_emits_its_attempt_number(qtbot):
    """The number, not the row index -- rows shift down on every insert."""
    table = AttemptTable()
    qtbot.addWidget(table)
    received = []
    table.attempt_selected.connect(received.append)
    table.add(record(1))
    table.add(record(2))
    table.add(record(3))
    # Bottom row is attempt 1, at row index 2.
    table.table.selectRow(2)
    assert received[-1] == 1
    assert table.selected_attempt == 1


def test_a_new_attempt_takes_the_selection(qtbot):
    """The engineer just pressed Train; that is what they are looking at."""
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1))
    table.add(record(2))
    table.table.selectRow(1)
    assert table.selected_attempt == 1
    table.add(record(3))
    assert table.selected_attempt == 3


def test_clear_empties_the_table(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1))
    table.clear()
    assert table.table.rowCount() == 0


def test_hyperparameters_are_one_per_line(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1))
    assert table.table.item(0, 2).text().splitlines() == [
        "lr=0.01",
        "epochs=200",
    ]


def test_rows_are_tall_enough_for_every_hyperparameter_line(qtbot):
    """Guards the resizeRowsToContents() call: without it the lines are clipped."""
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1))
    table.add(record(2))
    line_height = table.table.fontMetrics().height()
    for row in range(table.table.rowCount()):
        assert table.table.rowHeight(row) >= 2 * line_height


def test_error_columns_show_both_targets_with_their_units(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1, mae_angle=8.4, mae_load=1.19, rmse_angle=12.06, rmse_load=1.62))
    mae = table.table.item(0, COLUMNS.index("MAE"))
    rmse = table.table.item(0, COLUMNS.index("RMSE"))
    assert mae.text().splitlines() == ["angle = 8.40°", "load = 1.19 kN"]
    assert rmse.text().splitlines() == ["angle = 12.06°", "load = 1.62 kN"]


def test_error_columns_fall_back_when_an_old_run_lacks_them(qtbot):
    """`attempts` recorded before these metrics existed must still render."""
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1, metrics={"r2_test": 0.9}))
    assert table.table.item(0, COLUMNS.index("MAE")).text() == "—"
    assert table.table.item(0, COLUMNS.index("RMSE")).text() == "—"


def test_spare_width_is_shared_evenly_instead_of_pooling_in_one_column(qtbot):
    """The hyperparameters column used to swallow every spare pixel."""
    table = AttemptTable()
    qtbot.addWidget(table)
    table.show()
    qtbot.waitExposed(table)
    table.add(record(1))
    table.resize(1400, 300)

    natural = table._natural_widths()
    padding = [
        table.table.columnWidth(column) - natural[column]
        for column in range(len(COLUMNS))
    ]
    # The last column also absorbs the rounding remainder, under one pixel per
    # column, so the spread is compared across the rest.
    assert max(padding[:-1]) - min(padding[:-1]) <= 1
    assert min(padding) > 0


def test_columns_keep_their_content_width_when_there_is_no_spare(qtbot):
    """Narrow viewport: nothing is squeezed, the table scrolls instead."""
    table = AttemptTable()
    qtbot.addWidget(table)
    table.show()
    qtbot.waitExposed(table)
    table.add(record(1))
    table.resize(320, 300)

    natural = table._natural_widths()
    column = COLUMNS.index("Hyperparameters")
    assert table.table.columnWidth(column) >= natural[column]


def test_a_row_taller_than_the_viewport_can_still_be_scrolled(qtbot):
    """Qt's default ScrollPerItem quantises the range to whole rows.

    One hybrid attempt is 20 hyperparameters on 20 lines, taller than the
    viewport the Studio gives this table -- and a range of whole rows, none of
    which fit, is a range of zero: the scrollbar is there and cannot move.

    Shown and themed, both deliberately: an unlaid-out table reports a viewport
    the row fits inside, and the assertion then passes against the unfixed
    widget.
    """
    from dataclasses import replace

    from autofork.ui.theme import build_qss

    table = AttemptTable()
    qtbot.addWidget(table)
    table.setStyleSheet(build_qss())
    table.show()
    qtbot.waitExposed(table)
    tall = replace(
        record(1),
        hyperparams={f"param_{i}": i for i in range(20)},
    )
    table.add(tall)
    table.resize(900, 180)
    qtbot.waitUntil(lambda: table.table.viewport().height() > 0)

    view = table.table
    assert view.rowHeight(0) > view.viewport().height()

    bar = view.verticalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(bar.maximum())
    bottom = view.rowViewportPosition(0) + view.rowHeight(0)
    assert bottom <= view.viewport().height()


def test_hyperparameter_tooltip_carries_the_whole_set(qtbot):
    """The narrow-screen fallback: elided lines stay reachable on hover."""
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1))
    tooltip = table.table.item(0, 2).toolTip()
    assert "lr=0.01" in tooltip
    assert "epochs=200" in tooltip
    assert "\n" not in tooltip


def test_switching_tier_rebuilds_the_form(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    assert set(panel.editors) == {
        spec.name for spec in specs_for("hybrid-mlp-cnn")
    }
    assert panel.values() == defaults_for("hybrid-mlp-cnn")


def test_switching_tier_emits_the_change(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    seen = []
    panel.tier_changed.connect(seen.append)
    panel.set_tier("hybrid-mlp-cnn")
    assert seen == ["hybrid-mlp-cnn"]


def test_set_values_prefills_the_form(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_values({"lr": 0.003, "epochs": 400, "batch_size": 32,
                      "weight_decay": 1e-5})
    assert panel.values()["lr"] == pytest.approx(0.003)
    assert panel.values()["epochs"] == 400
    assert panel.values()["batch_size"] == 32


def test_the_tuning_toggle_defaults_off(qtbot):
    """The panel opens as a plain form; searching is something you opt into."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.tuning is False


def test_an_out_of_range_entry_raises_with_its_field(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.editors["lr"].setText("99")
    with pytest.raises(HyperparamError) as excinfo:
        panel.values()
    assert excinfo.value.field == "lr"


def test_an_unparseable_entry_raises_with_its_field(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.editors["epochs"].setText("lots")
    with pytest.raises(HyperparamError) as excinfo:
        panel.values()
    assert excinfo.value.field == "epochs"


def test_a_searched_parameter_reports_its_field_not_a_key_error(qtbot):
    """`values()` reads one editor per spec, and a ticked parameter has a range
    instead. The failure has to name the parameter (NFR-4)."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.tier == "pcr"
    panel.set_tuning(True)
    with pytest.raises(HyperparamError) as excinfo:
        panel.values()
    assert excinfo.value.field == "n_components"


def test_an_unticked_parameter_still_reads_its_value_in_tuning_mode(qtbot):
    """Only the ticked ones lose their value editor, so the message must not
    fire for a parameter the engineer left pinned."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tuning(True)
    for check in list(panel.search_checks.values()):
        check.setChecked(False)
    assert panel.values() == defaults_for("pcr")


def tuning_panel(qtbot):
    """A panel on an iterative tier — the only kind with a search to cost.

    Auto-tune and its estimate do not exist on a closed-form tier, so a test
    about them has to say which tier it means rather than lean on the default.
    """
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    return panel


def short_rate(panel):
    """A seconds-per-unit rate whose estimate lands well under WARN_SECONDS.

    Derived from the panel's own budget, not pinned: the hybrid tier's space
    grew from 4 parameters to 19, so a rate that once read as a quick run now
    reads as a long one and the amber path would fire instead.
    """
    from autofork.core.tuning import ladder_units

    return WARN_SECONDS / (4 * ladder_units(panel.configs, panel.tier))


def test_the_panel_offers_tuning_with_no_estimate_yet(qtbot):
    panel = tuning_panel(qtbot)
    panel.set_tuning(True)
    assert panel.btn_tune.text() == "Run search"
    assert f"Trying {panel.configs} configurations" in panel.estimate_label.text()


def test_a_measured_rate_becomes_a_seconds_estimate(qtbot):
    from autofork.core.tuning import estimate_seconds

    panel = tuning_panel(qtbot)
    rate = short_rate(panel)
    panel.set_rate(rate)
    seconds = round(estimate_seconds(rate, panel.configs, panel.tier))
    assert f"{seconds} s" in panel.estimate_label.text()
    assert f"Trying {panel.configs} configurations" in panel.estimate_label.text()


def test_a_short_estimate_starts_tuning_on_the_first_click(qtbot):
    panel = tuning_panel(qtbot)
    panel.set_rate(short_rate(panel))
    requested = []
    panel.tune_requested.connect(lambda: requested.append(1))
    panel.btn_tune.click()
    assert requested == [1]
    assert panel.tune_armed is False


def test_a_long_estimate_needs_a_second_click(qtbot):
    """Spec section 3: no fixed 'this may take a while' - only a measured one."""
    panel = tuning_panel(qtbot)
    panel.set_rate(0.5)  # 700 epoch-units -> 350 s
    requested = []
    panel.tune_requested.connect(lambda: requested.append(1))

    panel.btn_tune.click()
    assert requested == []
    assert panel.tune_armed is True
    assert "confirm" in panel.btn_tune.text().lower()

    panel.btn_tune.click()
    assert requested == [1]
    assert panel.tune_armed is False
    assert panel.btn_tune.text() == "Run search"


def test_a_long_estimate_is_shown_in_amber(qtbot):
    panel = tuning_panel(qtbot)
    panel.set_rate(0.5)
    assert COLORS["amber"] in panel.estimate_label.styleSheet()
    panel.set_rate(short_rate(panel))
    assert COLORS["amber"] not in panel.estimate_label.styleSheet()


def test_a_new_rate_disarms_a_pending_confirmation(qtbot):
    panel = tuning_panel(qtbot)
    panel.set_rate(0.5)
    panel.btn_tune.click()
    assert panel.tune_armed is True
    panel.set_rate(short_rate(panel))
    assert panel.tune_armed is False


def test_disabling_the_inputs_disables_tuning_too(qtbot):
    panel = tuning_panel(qtbot)
    panel.set_enabled_inputs(False)
    assert panel.btn_tune.isEnabled() is False
    panel.set_enabled_inputs(True)
    assert panel.btn_tune.isEnabled() is True


def test_set_error_shows_the_message_and_clear_hides_it(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_error("lr", "Learning rate must be at most 0.1")
    # isHidden(), not isVisible(): the panel's window is never shown in tests.
    assert not panel.error_label.isHidden()
    assert "0.1" in panel.error_label.text()
    panel.clear_error()
    assert panel.error_label.isHidden()


def test_the_chart_labels_its_axis_with_the_tier_unit(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.set_progress_unit("component")
    assert chart.progress_unit == "component"
    chart.append(EpochUpdate(epoch=1, train_loss=1.0, val_loss=1.0, lr=0.0))
    chart.flush()
    # The rendered label is the point of the change, so assert it directly.
    assert chart._axes.get_xlabel() == "component"


def test_the_chart_defaults_to_epochs(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    assert chart.progress_unit == "epoch"
    chart.append(EpochUpdate(epoch=1, train_loss=1.0, val_loss=1.0, lr=0.0))
    chart.flush()
    assert chart._axes.get_xlabel() == "epoch"


def markers(chart):
    """Whether each plotted line draws a visible marker.

    Not the raw `get_marker()`: matplotlib normalises a `None` marker to the
    *string* `'None'`, so comparing against Python's None silently passes for
    the wrong reason.
    """
    return [
        line.get_marker() not in (None, "None", "", " ")
        for line in chart._axes.get_lines()
    ]


def test_a_one_point_series_is_drawn_with_visible_markers(qtbot):
    """The defect: a pinned `n_components` reports one point, and matplotlib's
    default marker of 'None' draws it as a line with no segments."""
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.set_progress_unit("component")
    chart.start_attempt(1)
    chart.append(EpochUpdate(epoch=4, train_loss=1.0, val_loss=1.0, lr=0.0))
    chart.flush()
    assert markers(chart) == [True, True]


def test_a_long_series_stays_a_bare_line(qtbot):
    """200 markers would be a smear; a 200-epoch run is a trend, not a set of
    measurements."""
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.start_attempt(1)
    for epoch in range(1, 61):
        chart.append(update(epoch, 1.0 / epoch))
    chart.flush()
    assert markers(chart) == [False, False]


def test_a_pinned_component_fit_says_why_there_is_one_point(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.set_progress_unit("component")
    chart.start_attempt(1)
    chart.append(EpochUpdate(epoch=4, train_loss=1.0, val_loss=1.0, lr=0.0))
    chart.flush()
    assert "k = 4" in chart.caption_text
    assert "auto" in chart.caption_text


def test_a_swept_component_run_gets_no_caption(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.set_progress_unit("component")
    chart.start_attempt(1)
    for k in range(1, 6):
        chart.append(EpochUpdate(epoch=k, train_loss=1.0 / k, val_loss=1.0, lr=0.0))
    chart.flush()
    assert chart.caption_text == ""


def test_a_one_epoch_run_gets_no_component_caption(qtbot):
    """The caption keys off the unit, so no epoch loop can reach it."""
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.start_attempt(1)
    chart.append(update(1))
    chart.flush()
    assert chart.caption_text == ""


def test_the_next_attempt_clears_the_caption(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.set_progress_unit("component")
    chart.start_attempt(1)
    chart.append(EpochUpdate(epoch=4, train_loss=1.0, val_loss=1.0, lr=0.0))
    chart.flush()
    chart.start_attempt(2)
    assert chart.caption_text == ""


def test_clear_removes_the_caption(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.set_progress_unit("component")
    chart.start_attempt(1)
    chart.append(EpochUpdate(epoch=4, train_loss=1.0, val_loss=1.0, lr=0.0))
    chart.flush()
    chart.clear()
    assert chart.caption_text == ""


def test_the_caption_costs_the_plot_a_fixed_strip_not_a_share(qtbot):
    """Surplus height belongs to the plot, not to one line of text.

    The canvas defaults to `Preferred` and a word-wrapped QLabel to `Minimum`,
    so before the policies were set the caption grew with the widget -- 54 px to
    draw 16 px of text at 320 px -- while the canvas sat at its 260 px hint.
    Asserted at two heights because one height cannot tell a fixed cost from a
    proportional one.
    """
    def canvas_height(points, height):
        chart = LiveLossChart()
        qtbot.addWidget(chart)
        chart.set_progress_unit("component")
        chart.show()
        qtbot.waitExposed(chart)
        chart.resize(600, height)
        for k in range(1, points + 1):
            chart.append(EpochUpdate(epoch=k, train_loss=1.0 / k, val_loss=1.0, lr=0.0))
        chart.flush()
        qtbot.wait(50)
        assert bool(chart.caption_text) == (points == 1)
        return chart._canvas.height()

    costs = [canvas_height(5, h) - canvas_height(1, h) for h in (320, 420)]
    assert costs[0] == costs[1], f"caption cost grows with height: {costs}"
    assert costs[0] < 40, f"caption takes {costs[0]} px for one line of text"


def test_the_banner_uses_the_tier_unit_in_its_detail_line(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    verdict = ConvergenceVerdict(
        "converged", 2, True, "Best fit at 2 of 10 components."
    )
    banner.set_verdict(verdict, None, "component")
    assert "stopped at component 2" in banner.detail.text()


def test_the_panel_starts_on_pcr_with_its_defaults(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.tier == "pcr"
    assert panel.values() == defaults_for("pcr")
    assert panel.values()["n_components"] == "auto"


def test_the_toggle_is_offered_on_the_default_tier(qtbot):
    """PCR gained a space, so the toggle is no longer hidden for it."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.tier == "pcr"
    assert not panel.tuning_check.isHidden()
    # Still behind the toggle, as on every tier.
    assert panel.btn_tune.isHidden()

    panel.set_tuning(True)
    assert not panel.btn_tune.isHidden()
    assert set(panel.search_checks) == {
        "n_components", "head", "alpha", "gamma",
        "scaler", "whiten", "poly_degree",
    }


def test_a_measured_rate_paints_a_cost_estimate_on_the_default_tier(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rate(0.02)
    assert "config" in panel.estimate_label.text()
    assert "s" in panel.estimate_label.text()


def test_pcr_never_trips_the_parameter_advisory(qtbot):
    """38 parameters against a 620 ceiling — the point of the tier."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rows(62)
    assert panel.advisory_label.isHidden()


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="measures text in the installed font; the app ships on Windows only and other fonts are wider",
)
def test_every_tier_label_fits_the_combo_without_clipping(qtbot):
    """The rail is a fixed 280 px and the attempt table has no spare width to
    give, so a label that overflows gets truncated rather than widening anything.

    The app's stylesheet must be applied for this to mean anything: its combo
    padding is most of the chrome, and without it the widget measures 250 px
    where the running app needs 283 -- the version of this test that skipped
    build_qss() passed while the shipped UI clipped.
    """
    from autofork.ui.theme import build_qss
    from autofork.ui.widgets.training_studio.model_panel import ModelPanel, TIER_LABELS

    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.setStyleSheet(build_qss())
    panel.ensurePolished()
    combo = panel.tier_combo
    combo.ensurePolished()
    metrics = combo.fontMetrics()
    # What the rail leaves the combo after the surrounding layout's margins.
    affordable = 280 - 2 * 11
    chrome = combo.sizeHint().width() - max(
        metrics.horizontalAdvance(label) for label in TIER_LABELS.values()
    )
    for label in TIER_LABELS.values():
        needed = metrics.horizontalAdvance(label) + chrome
        assert needed <= affordable, (
            f"{label!r} needs {needed} px, rail affords {affordable} px"
        )


def test_the_dropdown_never_elides_a_tier_name(qtbot):
    """Qt's default ElideMiddle turned a label into
    'Principal Co...onent Regression' -- unreadable exactly where the engineer
    is choosing between tiers.

    Sized under the app's stylesheet and after polish, because that is when the
    font is the one the user reads: a width computed in `__init__` measured the
    unpolished font and came out 29 px short, eliding a name the popup had room
    for. `size_popup` is what `showPopup` calls, so this covers the real path
    without putting a popup on screen.
    """
    from PySide6.QtCore import Qt

    from autofork.ui.theme import build_qss
    from autofork.ui.widgets.training_studio.model_panel import ModelPanel, TIER_LABELS

    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.setStyleSheet(build_qss())
    panel.ensurePolished()
    combo = panel.tier_combo
    combo.ensurePolished()
    combo.size_popup()

    view = combo.view()
    assert view.textElideMode() == Qt.ElideNone
    widest = max(
        combo.fontMetrics().horizontalAdvance(label)
        for label in TIER_LABELS.values()
    )
    assert view.minimumWidth() >= widest


def test_both_bounds_of_every_searched_range_are_readable_in_full(qtbot):
    """The reported defect: on the hybrid tier the range boxes were too small to
    show their own min and max, and the fix could not be to scroll sideways.

    Beside its tick a range row needed 271 px of the 252 px viewport the 280 px
    rail affords -- a ~129 px label, two 60 px fields and their separator -- so
    it was clipped 19 px. The form's horizontal scrollbar is deliberately off,
    which made the clipped `high` bound unreachable rather than merely offscreen.

    Asserted inside the real dialog, shown and themed. Standalone and unlaid-out
    the panel reports whatever width it asked for, so the assertion passes
    against the unfixed widget; the 280 px rail only exists in the dialog, and
    the theme's larger font is what pushes the label to 129 px. Both tick states
    are covered because the tier-2 parameters carry the longest labels.
    """
    from PySide6.QtWidgets import QApplication

    from autofork.ui.theme import build_qss
    from autofork.ui.widgets.training_studio.dialog import TrainingStudioDialog

    QApplication.instance().setStyleSheet(build_qss())
    for tier in ("pcr", "hybrid-mlp-cnn"):
        for tick_all in (False, True):
            dialog = TrainingStudioDialog()
            qtbot.addWidget(dialog)
            panel = dialog.model_panel
            panel.set_tier(tier)
            panel.set_tuning(True)
            if tick_all:
                for check in list(panel.search_checks.values()):
                    if check.isEnabled() and not check.isChecked():
                        check.setChecked(True)
            dialog.show()
            qtbot.waitExposed(dialog)
            qtbot.wait(80)

            where = f"{tier}, {'all ticked' if tick_all else 'default ticks'}"
            assert panel.form_scroll.horizontalScrollBar().maximum() == 0, (
                f"{where}: the form scrolls sideways behind a hidden scrollbar"
            )
            metrics = panel.form_host.fontMetrics()
            for name, editor in panel.editors.items():
                if not name.endswith(("_low", "_high")):
                    continue
                # Qt's own frame and text margins, which the text sits inside.
                needed = metrics.horizontalAdvance(editor.text()) + 14
                assert editor.width() >= needed, (
                    f"{where}: {name} shows {editor.width()} px of "
                    f"{needed} px for {editor.text()!r}"
                )
            dialog.close()


def test_the_combo_carries_the_full_tier_name_as_a_tooltip(qtbot):
    from autofork.ui.widgets.training_studio.model_panel import ModelPanel, TIER_LABELS

    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.tier_combo.toolTip() == TIER_LABELS["pcr"]
    panel.set_tier("hybrid-mlp-cnn")
    assert panel.tier_combo.toolTip() == TIER_LABELS["hybrid-mlp-cnn"]


def searching_panel(qtbot):
    """A panel on an iterative tier with the Tuning toggle open."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_tuning(True)
    return panel


def test_the_tier_one_parameters_start_ticked(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tuning(True)
    ticked = {
        name for name, check in panel.search_checks.items() if check.isChecked()
    }
    assert ticked == {"n_components", "head", "alpha"}


def test_a_dependent_row_greys_when_its_head_does_not_call_for_it(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    # Toggle off: head is a value editor, so alpha follows it directly.
    assert panel.editors["head"].currentData() == "linear"
    assert not panel.editors["alpha"].isEnabled()
    assert not panel.editors["gamma"].isEnabled()

    index = panel.editors["head"].findData("kernel-ridge")
    panel.editors["head"].setCurrentIndex(index)
    assert panel.editors["alpha"].isEnabled()
    assert panel.editors["gamma"].isEnabled()

    index = panel.editors["head"].findData("ridge")
    panel.editors["head"].setCurrentIndex(index)
    assert panel.editors["alpha"].isEnabled()
    assert not panel.editors["gamma"].isEnabled()


def test_a_dependent_tick_stays_live_while_its_parent_is_searched(qtbot):
    """Some configurations will call for it and some will not, so the search
    decides per trial -- the panel cannot."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tuning(True)
    assert panel.search_checks["head"].isChecked()
    assert panel.search_checks["alpha"].isEnabled()

    panel.search_checks["head"].setChecked(False)
    # head is now a fixed value editor holding "linear", which ignores alpha.
    assert not panel.search_checks["alpha"].isEnabled()


def test_fixed_values_carry_only_what_is_not_being_searched(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tuning(True)
    fixed = panel.fixed_values()
    assert set(fixed) == {"gamma", "scaler", "whiten", "poly_degree"}
    assert fixed["scaler"] == "standard"


def test_the_search_button_refuses_an_empty_choice_subset(qtbot):
    """A ticked parameter with nothing selected has no space. A disabled button
    that says why beats an error dialog after the click."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tuning(True)
    for _, box in panel._choice_boxes["n_components"]:
        box.setChecked(False)
    assert panel.can_search is False
    assert panel.btn_tune.isEnabled() is False


def test_the_form_scrolls_when_the_space_outgrows_the_rail(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tuning(True)
    assert panel.form_scroll.widget() is panel.form_host
    assert panel.form_scroll.widgetResizable() is True


def test_toggling_tuning_replaces_the_value_editors_with_ranges(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    assert "lr" in panel.editors
    panel.set_tuning(True)
    assert "lr_low" in panel.editors
    assert "lr_high" in panel.editors
    panel.set_tuning(False)
    assert "lr" in panel.editors
    assert "lr_low" not in panel.editors


def test_the_epoch_parameter_keeps_a_single_value_while_tuning(qtbot):
    """The ladder owns epochs, so it is never offered as a range."""
    panel = searching_panel(qtbot)
    assert "epochs" in panel.editors
    assert "epochs_low" not in panel.editors
    assert "epochs" not in panel.search_checks


def test_tier_two_parameters_start_unticked(qtbot):
    panel = searching_panel(qtbot)
    assert panel.search_checks["lr"].isChecked()
    assert not panel.search_checks["activation"].isChecked()


def only_lr(panel):
    """Untick everything but `lr`. The hybrid tier ticks 13 by default."""
    for name, check in panel.search_checks.items():
        check.setChecked(name == "lr")


def test_the_search_space_covers_only_the_ticked_parameters(qtbot):
    panel = searching_panel(qtbot)
    only_lr(panel)
    assert [spec.name for spec in panel.search_space()] == ["lr"]


def test_the_search_space_carries_the_narrowed_bounds(qtbot):
    panel = searching_panel(qtbot)
    only_lr(panel)
    panel.editors["lr_low"].setText("2e-4")
    panel.editors["lr_high"].setText("5e-4")
    spec = panel.search_space()[0]
    assert (spec.low, spec.high) == (2e-4, 5e-4)


def test_a_range_outside_the_schema_reports_against_its_own_editor(qtbot):
    panel = searching_panel(qtbot)
    panel.editors["lr_high"].setText("0.5")
    with pytest.raises(HyperparamError) as excinfo:
        panel.search_space()
    assert excinfo.value.field == "lr_high"


def test_an_unparseable_bound_reports_against_its_own_editor(qtbot):
    panel = searching_panel(qtbot)
    panel.editors["lr_low"].setText("small")
    with pytest.raises(HyperparamError) as excinfo:
        panel.search_space()
    assert excinfo.value.field == "lr_low"


def test_nothing_ticked_means_no_search_to_run(qtbot):
    """A disabled control that explains itself beats an error after the click."""
    panel = searching_panel(qtbot)
    for check in panel.search_checks.values():
        check.setChecked(False)
    assert panel.can_search is False
    assert not panel.btn_tune.isEnabled()


def test_ticking_a_parameter_re_enables_the_search(qtbot):
    panel = searching_panel(qtbot)
    for check in panel.search_checks.values():
        check.setChecked(False)
    panel.search_checks["lr"].setChecked(True)
    assert panel.can_search is True
    assert panel.btn_tune.isEnabled()


def test_the_budget_is_derived_from_the_ticked_space(qtbot):
    """The field is gone: the number follows what the engineer ticked."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rows(78)
    panel.set_tuning(True)
    assert not hasattr(panel, "configs_edit")
    assert panel.configs == 20  # PCR's default space: n_components, head, alpha


def test_ticking_another_parameter_raises_the_budget(qtbot):
    """The complaint that started this: four more ticks moved nothing."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rows(78)
    panel.set_tuning(True)
    before = panel.configs
    panel.search_checks["poly_degree"].setChecked(True)
    assert panel.configs > before


def test_a_closed_toggle_costs_the_tier_default_space(qtbot):
    """No space defined means the default one, which is what the search runs."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    from autofork.core.tuning import configs_for_space, search_specs

    panel.set_tier("hybrid-mlp-cnn")
    panel.set_rows(78)
    assert panel.configs == configs_for_space(
        search_specs("hybrid-mlp-cnn"), 78, "hybrid-mlp-cnn"
    )


def test_a_half_typed_range_never_breaks_the_budget(qtbot):
    """The estimate redraws on every keystroke, so it must not raise."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_rows(78)
    panel.set_tuning(True)
    panel.editors["lr_low"].setText("")
    assert panel.configs > 0


def test_a_small_space_is_reported_as_every_combination(qtbot):
    """"Trying 5 configurations" over a 4-cell space would read as a bug."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_rows(78)
    panel.set_tuning(True)
    for name, check in panel.search_checks.items():
        check.setChecked(name == "batch_size")  # 4 choices, 4 cells
    assert panel.configs == 4
    assert "all 4 combinations" in panel.estimate_label.text()


def test_a_running_search_freezes_the_toggle_and_the_button(qtbot):
    """The toggle rebuilds the form, so it must not move while a worker runs."""
    panel = searching_panel(qtbot)
    panel.set_enabled_inputs(False)
    assert panel.tuning_check.isEnabled() is False
    assert panel.configs_row.isEnabled() is False
    panel.set_enabled_inputs(True)
    assert panel.tuning_check.isEnabled() is True
    assert panel.configs_row.isEnabled() is True


def test_an_engineers_tick_survives_closing_and_reopening_the_toggle(qtbot):
    """Toggling off to read the values back must not silently rearm tier 2."""
    panel = searching_panel(qtbot)
    panel.search_checks["weight_decay"].setChecked(True)
    panel.set_tuning(False)
    panel.set_tuning(True)
    assert panel.search_checks["weight_decay"].isChecked()


def test_a_searched_value_survives_the_round_trip_into_the_form(qtbot):
    """`:g` rounded to six digits, so Train fitted a configuration the search
    never scored."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_values({"alpha": 0.3867228849117747})
    assert panel.values()["alpha"] == 0.3867228849117747


def test_a_whole_number_default_still_reads_without_its_decimal(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    defaults = defaults_for("hybrid-mlp-cnn")
    assert float(defaults["epochs"]).is_integer()
    assert panel.editors["epochs"].text() == str(defaults["epochs"])
    assert "." not in panel.editors["epochs"].text()
    assert panel.editors["batch_size"].currentText() == str(defaults["batch_size"])
