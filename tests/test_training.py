import math

import pytest

from autofork.core.training import (
    ConvergenceVerdict,
    EpochUpdate,
    assess_convergence,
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
    """The sklearn tier reports once per 5-epoch chunk (spec section 3)."""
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
