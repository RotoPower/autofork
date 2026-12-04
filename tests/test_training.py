# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
import json
import math

import numpy as np
import pytest

from autofork.core.training import (
    AttemptRecord,
    ConvergenceVerdict,
    TrainingOutcome,
    EarlyStopper,
    EpochUpdate,
    assess_convergence,
    baseline_scores,
    split_validation,
)


def history(losses, start=1, step=1):
    return [
        EpochUpdate(epoch=start + i * step, train_loss=v, val_loss=v, lr=0.01)
        for i, v in enumerate(losses)
    ]


def test_epoch_update_loss_prefers_validation():
    assert EpochUpdate(1, 5.0, 2.0, 0.01).loss == 2.0


def test_epoch_update_loss_falls_back_to_train():
    assert EpochUpdate(1, 5.0, None, 0.01).loss == 5.0


def test_non_finite_loss_is_diverging():
    verdict = assess_convergence(history([1.0, math.nan]), max_epochs=100)
    assert verdict.state == "diverging"


def test_rising_loss_is_diverging():
    verdict = assess_convergence(history([1.0, 0.4, 2.0]), max_epochs=100)
    assert verdict.state == "diverging"


def test_early_stop_with_large_drop_is_converged():
    verdict = assess_convergence(history([1.0, 0.5, 0.2, 0.2]), max_epochs=100)
    assert verdict.state == "converged"
    assert verdict.stopped_epoch == 4
    assert "4" in verdict.reason


def test_early_stop_without_a_large_drop_is_plateau():
    verdict = assess_convergence(history([1.0, 0.95, 0.94, 0.94]), max_epochs=100)
    assert verdict.state == "plateau"


def test_hitting_the_limit_while_falling_is_still_improving():
    losses = [1.0 - 0.09 * i for i in range(10)]
    verdict = assess_convergence(history(losses), max_epochs=10)
    assert verdict.state == "still_improving"


def test_hitting_the_limit_while_flat_is_plateau():
    losses = [1.0, 0.6] + [0.5] * 8
    verdict = assess_convergence(history(losses), max_epochs=10)
    assert verdict.state == "plateau"


def test_limit_is_compared_on_epoch_number_not_history_length():
    """A tier may report once per chunk of epochs, so the history is shorter
    than the epoch count it covers (spec section 3)."""
    losses = [1.0 - 0.09 * i for i in range(10)]
    verdict = assess_convergence(history(losses, start=5, step=5), max_epochs=50)
    assert verdict.stopped_epoch == 50
    assert verdict.state == "still_improving"


def test_beats_baseline_is_carried_through():
    verdict = assess_convergence(
        history([1.0, 0.2]), max_epochs=100, beats_baseline=False
    )
    assert verdict.beats_baseline is False


def test_empty_history_raises():
    with pytest.raises(ValueError):
        assess_convergence([], max_epochs=10)


def test_verdict_is_frozen():
    verdict = assess_convergence(history([1.0, 0.2]), max_epochs=100)
    assert isinstance(verdict, ConvergenceVerdict)
    with pytest.raises(AttributeError):
        verdict.state = "converged"


def test_split_validation_partitions_every_row():
    train_idx, val_idx = split_validation(100, seed=1)
    assert len(train_idx) + len(val_idx) == 100
    assert set(train_idx).isdisjoint(val_idx)
    assert len(val_idx) == 15


def test_split_validation_is_seeded():
    a_train, a_val = split_validation(50, seed=3)
    b_train, b_val = split_validation(50, seed=3)
    np.testing.assert_array_equal(a_train, b_train)
    np.testing.assert_array_equal(a_val, b_val)


def test_split_validation_gives_no_validation_for_tiny_input():
    train_idx, val_idx = split_validation(4, seed=1)
    assert len(val_idx) == 0
    assert len(train_idx) == 4


def test_early_stopper_signals_after_patience():
    stopper = EarlyStopper(patience=3)
    assert stopper.update(1, 1.0) is False
    assert stopper.update(2, 1.0) is False
    assert stopper.update(3, 1.0) is False
    assert stopper.update(4, 1.0) is True


def test_early_stopper_resets_on_improvement():
    stopper = EarlyStopper(patience=2)
    stopper.update(1, 1.0)
    stopper.update(2, 1.0)
    assert stopper.update(3, 0.5) is False
    assert stopper.improved is True
    assert stopper.best == 0.5
    assert stopper.best_epoch == 3


def test_early_stopper_tracks_improvement_flag():
    stopper = EarlyStopper(patience=5)
    stopper.update(1, 1.0)
    assert stopper.improved is True
    stopper.update(2, 1.0)
    assert stopper.improved is False


def test_baseline_scores_match_a_mean_predictor():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(50, 10))
    y_train = rng.normal(size=(50, 2)) + 10.0
    X_test = rng.normal(size=(20, 10))
    y_test = rng.normal(size=(20, 2)) + 10.0
    scores = baseline_scores(X_train, y_train, X_test, y_test)
    assert set(scores) == {"r2_test", "mae_angle", "mae_load", "r2_angle", "r2_load"}
    assert scores["r2_test"] < 0.1
    expected_mae = float(np.mean(np.abs(y_test[:, 0] - y_train[:, 0].mean())))
    assert scores["mae_angle"] == pytest.approx(expected_mae, rel=1e-6)


def test_baseline_reports_each_target_separately():
    """A mean predictor scores about 0 on both targets. Reporting them apart is
    what lets the gate refuse a model that learned load and ignored angle."""
    rng = np.random.default_rng(3)
    X_train = rng.uniform(0, 10, size=(40, 10))
    y_train = rng.uniform(0, 100, size=(40, 2))
    X_test = rng.uniform(0, 10, size=(10, 10))
    y_test = rng.uniform(0, 100, size=(10, 2))
    scores = baseline_scores(X_train, y_train, X_test, y_test)
    assert scores["r2_angle"] < 0.1
    assert scores["r2_load"] < 0.1


def make_outcome(**overrides):
    defaults = dict(
        model=object(),
        metrics={"r2_test": 0.94, "mae_angle": 1.2, "mae_load": 0.3},
        diagnostics=None,
        verdict=ConvergenceVerdict("converged", 63, True, "Converged at epoch 63."),
        tier="hybrid-mlp-cnn",
        hyperparams={"lr": 0.01, "epochs": 200},
        epochs_run=63,
        duration_s=2.31,
        cancelled=False,
        baseline={"r2_test": -0.02},
    )
    defaults.update(overrides)
    return TrainingOutcome(**defaults)


def test_attempt_record_is_built_from_an_outcome():
    record = AttemptRecord.from_outcome(3, make_outcome())
    assert record.n == 3
    assert record.tier == "hybrid-mlp-cnn"
    assert record.epochs_run == 63
    assert record.source == "manual"
    assert record.chosen is False


def test_attempt_record_serialises_to_json_safe_types():
    record = AttemptRecord.from_outcome(1, make_outcome())
    data = record.to_dict()
    assert data["verdict"] == {
        "state": "converged",
        "stopped_epoch": 63,
        "beats_baseline": True,
        "reason": "Converged at epoch 63.",
    }
    assert data["metrics"]["r2_test"] == 0.94
    assert json.dumps(data)


def test_attempt_record_carries_the_model_nowhere():
    """Records are persisted; the fitted model is not part of them."""
    data = AttemptRecord.from_outcome(1, make_outcome()).to_dict()
    assert "model" not in data
    assert "diagnostics" not in data


def test_attempt_record_normalises_tuple_hyperparameters():
    """json.dumps turns tuples into lists; keep to_dict the only conversion point."""
    outcome = make_outcome(
        tier="hybrid-mlp-cnn", hyperparams={"layer_shape": (64, 32)}
    )
    data = AttemptRecord.from_outcome(1, outcome).to_dict()
    assert data["hyperparams"]["layer_shape"] == [64, 32]


def test_source_can_be_marked_as_tuned():
    record = AttemptRecord.from_outcome(2, make_outcome(), source="tuned")
    assert record.source == "tuned"


def sweep_history(losses):
    return [
        EpochUpdate(epoch=k, train_loss=v, val_loss=v, lr=0.0)
        for k, v in enumerate(losses, start=1)
    ]


def test_a_sweep_verdict_names_the_chosen_component_count():
    from autofork.core.training import assess_component_sweep

    verdict = assess_component_sweep(
        sweep_history([10.0, 3.0, 3.2, 3.4]), chosen_k=2, n_max=10
    )
    assert verdict.state == "converged"
    assert verdict.stopped_epoch == 2
    assert verdict.beats_baseline is True
    assert verdict.reason == "Best fit at 2 of 10 components."


def test_a_sweep_that_wins_at_the_ceiling_says_compression_is_not_helping():
    from autofork.core.training import assess_component_sweep

    verdict = assess_component_sweep(
        sweep_history([10.0, 8.0, 6.0, 4.0]), chosen_k=10, n_max=10
    )
    assert verdict.state == "converged"
    assert verdict.reason == (
        "Best at all 10 components — PCA compression is not helping here."
    )


def test_a_clamped_sweep_reports_the_cap():
    from autofork.core.training import assess_component_sweep

    verdict = assess_component_sweep(
        sweep_history([4.0]), chosen_k=6, n_max=6, clamped_from=10
    )
    assert verdict.state == "converged"
    assert verdict.reason == (
        "Pinned to 10 components, capped at 6 by the training rows."
    )


def test_a_sweep_below_the_baseline_carries_the_gate():
    from autofork.core.training import assess_component_sweep

    verdict = assess_component_sweep(
        sweep_history([4.0, 3.0]), chosen_k=2, n_max=10, beats_baseline=False
    )
    assert verdict.beats_baseline is False


def test_an_empty_sweep_history_raises():
    from autofork.core.training import assess_component_sweep

    with pytest.raises(ValueError):
        assess_component_sweep([], chosen_k=1, n_max=10)


def test_a_rising_sweep_tail_is_not_called_divergence():
    """assess_convergence would read this as a step size too large. A sweep
    rising past its optimum is the expected shape, not a failure."""
    from autofork.core.training import assess_component_sweep

    verdict = assess_component_sweep(
        sweep_history([10.0, 2.0, 3.0, 9.0]), chosen_k=2, n_max=10
    )
    assert verdict.state == "converged"


def test_an_attempt_records_the_space_that_produced_it():
    """NFR-2: once the engineer defines the space it is one of the inputs, so a
    tuned run is not reproducible without it."""
    record = AttemptRecord.from_outcome(
        1, make_outcome(), source="tuned",
        search_space={"lr": {"low": 1e-4, "high": 1e-3}}, configs=15,
    )
    data = record.to_dict()
    assert data["search_space"] == {"lr": {"low": 1e-4, "high": 1e-3}}
    assert data["configs"] == 15


def test_a_manual_attempt_records_no_space():
    """Only a search has a space; a hand-entered run must not invent one."""
    data = AttemptRecord.from_outcome(1, make_outcome()).to_dict()
    assert data["search_space"] is None
    assert data["configs"] is None
