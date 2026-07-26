from autofork.core.hyperparams import Suggestion
from autofork.core.training import AttemptRecord, ConvergenceVerdict, EpochUpdate
from autofork.ui.widgets.training_studio.attempt_table import AttemptTable
from autofork.ui.widgets.training_studio.live_chart import LiveLossChart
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


def record(n, r2=0.9, state="converged"):
    return AttemptRecord(
        n=n,
        tier="hybrid-mlp-cnn",
        hyperparams={"lr": 0.01, "epochs": 200},
        metrics={"r2_test": r2},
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
    texts = [table.table.item(row, 5).text() for row in range(2)]
    assert texts.count("✓") == 1


def test_clear_empties_the_table(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1))
    table.clear()
    assert table.table.rowCount() == 0
