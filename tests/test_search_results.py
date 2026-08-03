"""The search-results window, driven by hand-built TuningResults.

Nothing here runs a search: the window renders whatever `set_result` is handed,
which is exactly what makes it testable without one.
"""
from PySide6.QtCore import Qt

from autofork.core.hyperparams import specs_for
from autofork.core.tuning import TrialRecord, TuningResult
from autofork.ui.widgets.training_studio.search_results import (
    BEST,
    LOSS,
    SearchResultsDialog,
    trial_columns,
)


def trial(index, score, hyperparams, rung=1, epochs_run=25):
    return TrialRecord(
        index=index,
        rung=rung,
        hyperparams=hyperparams,
        epochs=epochs_run,
        epochs_run=epochs_run,
        score=score,
    )


def pcr_result(trials, cancelled=False):
    best = min(trials, key=lambda record: record.score)
    return TuningResult(
        tier="pcr",
        hyperparams=best.hyperparams,
        score=best.score,
        trials=trials,
        units_run=len(trials),
        cancelled=cancelled,
        search_space=("whiten", "scaler"),
        configs=len(trials),
    )


def three_pcr_trials():
    return [
        trial(1, 0.5, {"whiten": True, "scaler": "standard"}, rung=0, epochs_run=0),
        trial(2, 0.09, {"whiten": False, "scaler": "none"}, rung=0, epochs_run=0),
        trial(3, 2.0, {"whiten": True, "scaler": "none"}, rung=0, epochs_run=0),
    ]


def window(qtbot, result):
    dialog = SearchResultsDialog()
    qtbot.addWidget(dialog)
    dialog.set_result(result)
    return dialog


def column_of(dialog, label):
    table = dialog.table
    for index in range(table.columnCount()):
        if table.horizontalHeaderItem(index).text() == label:
            return index
    raise AssertionError(f"no {label!r} column")


def texts(dialog, label):
    index = column_of(dialog, label)
    return [
        dialog.table.item(row, index).text()
        for row in range(dialog.table.rowCount())
    ]


def test_every_trial_gets_a_row(qtbot):
    dialog = window(qtbot, pcr_result(three_pcr_trials()))
    assert dialog.table.rowCount() == 3


def test_rows_are_ranked_best_first(qtbot):
    dialog = window(qtbot, pcr_result(three_pcr_trials()))
    assert texts(dialog, LOSS) == ["0.09", "0.5", "2"]


def test_the_winner_is_marked_and_only_the_winner(qtbot):
    dialog = window(qtbot, pcr_result(three_pcr_trials()))
    marks = texts(dialog, BEST)
    assert marks[0] == "★"
    assert marks.count("★") == 1


def test_hyperparameter_columns_follow_schema_order(qtbot):
    """Not the key order of any one trial: `suggest_config` writes a dependent
    parameter's key only on the branch that draws it."""
    dialog = window(qtbot, pcr_result(three_pcr_trials()))
    table = dialog.table
    shown = [
        table.horizontalHeaderItem(c).text() for c in range(table.columnCount())
    ]
    schema = [spec.label for spec in specs_for("pcr")]
    positions = [shown.index(label) for label in schema]
    assert positions == sorted(positions)


def test_a_closed_form_tier_shows_no_rung_or_epoch_columns(qtbot):
    """Both carry 0 there, and a column of zeros invites the reader to work out
    what it means when the answer is "nothing"."""
    assert "Rung" not in trial_columns("pcr")
    assert "Epochs" not in trial_columns("pcr")


def test_an_iterative_tier_shows_both(qtbot):
    columns = trial_columns("hybrid-mlp-cnn")
    assert "Rung" in columns
    assert "Epochs" in columns


def test_the_loss_column_sorts_numerically(qtbot):
    """Text order would rank 0.09 above 0.5 above 10 — and `setSortingEnabled`
    compares DisplayRole, so a formatted string is what it would compare."""
    trials = three_pcr_trials() + [
        trial(4, 10.0, {"whiten": False, "scaler": "standard"}, rung=0, epochs_run=0)
    ]
    dialog = window(qtbot, pcr_result(trials))
    dialog.table.sortItems(column_of(dialog, LOSS), Qt.AscendingOrder)
    assert texts(dialog, LOSS) == ["0.09", "0.5", "2", "10"]
    dialog.table.sortItems(column_of(dialog, LOSS), Qt.DescendingOrder)
    assert texts(dialog, LOSS) == ["10", "2", "0.5", "0.09"]


def test_a_text_column_still_sorts(qtbot):
    """The numeric item falls back to comparing text, and must not take the
    process down doing it."""
    dialog = window(qtbot, pcr_result(three_pcr_trials()))
    index = column_of(dialog, "Scaler")
    dialog.table.sortItems(index, Qt.AscendingOrder)
    assert texts(dialog, "Scaler") == sorted(texts(dialog, "Scaler"))


def test_a_parameter_the_search_did_not_vary_reads_as_a_dash(qtbot):
    """The trial ran the form's value for it, which this window is not the
    place to restate."""
    dialog = window(qtbot, pcr_result(three_pcr_trials()))
    assert set(texts(dialog, "Head")) == {"—"}


def test_the_header_names_the_space_and_the_budget(qtbot):
    dialog = window(qtbot, pcr_result(three_pcr_trials()))
    assert "whiten" in dialog.space_label.text()
    assert "scaler" in dialog.space_label.text()
    summary = dialog.summary_label.text()
    assert "3 configurations" in summary
    assert "3 trials" in summary
    assert "done" in summary


def test_a_cancelled_search_says_so(qtbot):
    dialog = window(qtbot, pcr_result(three_pcr_trials(), cancelled=True))
    assert "stopped early" in dialog.summary_label.text()


def test_a_second_result_replaces_the_first(qtbot):
    dialog = window(qtbot, pcr_result(three_pcr_trials()))
    dialog.set_result(pcr_result(three_pcr_trials()[:2]))
    assert dialog.table.rowCount() == 2


def test_an_empty_search_renders_without_a_winner(qtbot):
    """Nothing produces this today, but `ranked[0]` on an empty list would be
    an IndexError in a window whose whole job is to report."""
    result = TuningResult(
        tier="pcr",
        hyperparams={},
        score=float("inf"),
        trials=[],
        units_run=0,
        cancelled=True,
        search_space=(),
        configs=0,
    )
    dialog = window(qtbot, result)
    assert dialog.table.rowCount() == 0
    assert "nothing" in dialog.space_label.text()
