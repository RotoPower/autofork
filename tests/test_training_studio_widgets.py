from autofork.core.training import EpochUpdate
from autofork.ui.widgets.training_studio.live_chart import LiveLossChart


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
