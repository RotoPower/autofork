import pytest

from autofork.core.hyperparams import HyperparamError, Suggestion, defaults_for
from autofork.core.training import AttemptRecord, ConvergenceVerdict, EpochUpdate
from autofork.ui.theme import COLORS
from autofork.ui.widgets.training_studio.attempt_table import COLUMNS, AttemptTable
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
    used = len(COLUMNS) - 1
    texts = [table.table.item(row, used).text() for row in range(2)]
    assert texts.count("✓") == 1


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
    assert set(panel.editors) == {"lr", "epochs", "batch_size", "weight_decay"}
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


def test_extended_checkbox_defaults_off(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.extended is False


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


def tuning_panel(qtbot):
    """A panel on an iterative tier — the only kind with a search to cost.

    Auto-tune and its estimate do not exist on a closed-form tier, so a test
    about them has to say which tier it means rather than lean on the default.
    """
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    return panel


def test_the_panel_offers_tuning_with_no_estimate_yet(qtbot):
    panel = tuning_panel(qtbot)
    assert panel.btn_tune.text() == "Auto-tune"
    assert "12 configs" in panel.estimate_label.text()


def test_a_measured_rate_becomes_a_seconds_estimate(qtbot):
    panel = tuning_panel(qtbot)
    panel.set_rate(0.02)  # 700 epoch-units -> about 14 s
    assert "14 s" in panel.estimate_label.text()
    assert "12 configs" in panel.estimate_label.text()


def test_a_short_estimate_starts_tuning_on_the_first_click(qtbot):
    panel = tuning_panel(qtbot)
    panel.set_rate(0.02)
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
    assert panel.btn_tune.text() == "Auto-tune"


def test_a_long_estimate_is_shown_in_amber(qtbot):
    panel = tuning_panel(qtbot)
    panel.set_rate(0.5)
    assert COLORS["amber"] in panel.estimate_label.styleSheet()
    panel.set_rate(0.02)
    assert COLORS["amber"] not in panel.estimate_label.styleSheet()


def test_a_new_rate_disarms_a_pending_confirmation(qtbot):
    panel = tuning_panel(qtbot)
    panel.set_rate(0.5)
    panel.btn_tune.click()
    assert panel.tune_armed is True
    panel.set_rate(0.02)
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


def test_the_panel_hides_search_controls_on_a_closed_form_tier(qtbot):
    from autofork.ui.widgets.training_studio.model_panel import CLOSED_FORM_NOTE

    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.btn_tune.isHidden()
    assert panel.extended_check.isHidden()
    assert panel.estimate_label.text() == CLOSED_FORM_NOTE

    panel.set_tier("hybrid-mlp-cnn")
    assert not panel.btn_tune.isHidden()
    assert not panel.extended_check.isHidden()
    assert panel.estimate_label.text() != CLOSED_FORM_NOTE


def test_a_measured_rate_never_overwrites_the_closed_form_note(qtbot):
    """set_rate arrives from whichever tier was probed; it must not repaint a
    cost estimate onto a tier that has none."""
    from autofork.ui.widgets.training_studio.model_panel import CLOSED_FORM_NOTE

    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rate(0.02)
    assert panel.estimate_label.text() == CLOSED_FORM_NOTE


def test_pcr_never_trips_the_parameter_advisory(qtbot):
    """38 parameters against a 620 ceiling — the point of the tier."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rows(62)
    assert panel.advisory_label.isHidden()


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


def test_the_combo_carries_the_full_tier_name_as_a_tooltip(qtbot):
    from autofork.ui.widgets.training_studio.model_panel import ModelPanel, TIER_LABELS

    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.tier_combo.toolTip() == TIER_LABELS["pcr"]
    panel.set_tier("hybrid-mlp-cnn")
    assert panel.tier_combo.toolTip() == TIER_LABELS["hybrid-mlp-cnn"]
