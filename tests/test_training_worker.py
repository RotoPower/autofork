"""TrainingWorker exercised directly (no thread) — the slot is plain Python."""
import numpy as np
import pandas as pd
import pytest

from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.training import EpochUpdate, TrainingOutcome
from autofork.workers.training_worker import TrainingWorker


def fake_matrix(n=80):
    rng = np.random.default_rng(0)
    sg = rng.uniform(0, 100, size=(n, 10))
    angle = sg[:, 0] * 1.5 + 10
    load = sg[:, 1] * 0.8 + 5
    return pd.DataFrame(
        np.column_stack([np.arange(n), angle, load, sg]), columns=MATRIX_COLUMNS
    )


def collect(worker):
    epochs, outcomes, failures = [], [], []
    worker.epoch.connect(epochs.append)
    worker.finished.connect(outcomes.append)
    worker.failed.connect(lambda message, field: failures.append((message, field)))
    return epochs, outcomes, failures


def test_train_emits_epochs_then_an_outcome(qtbot):
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"epochs": 50})
    assert not failures
    assert epochs and all(isinstance(u, EpochUpdate) for u in epochs)
    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert isinstance(outcome, TrainingOutcome)
    assert outcome.tier == "hybrid-mlp-cnn"
    assert outcome.epochs_run == epochs[-1].epoch
    assert outcome.duration_s > 0
    assert outcome.cancelled is False
    assert "r2_test" in outcome.baseline


def test_hyperparameters_are_validated_and_defaulted(qtbot):
    worker = TrainingWorker()
    _, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"epochs": 50})
    assert not failures
    assert outcomes[0].hyperparams["batch_size"] == 64


def test_bad_hyperparameter_fails_with_its_field(qtbot):
    worker = TrainingWorker()
    _, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"lr": 99.0})
    assert not outcomes
    assert failures[0][1] == "lr"


def test_cancel_stops_training_and_marks_the_outcome(qtbot):
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.epoch.connect(lambda update: worker.cancel())
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"epochs": 200})
    assert not failures
    assert len(epochs) == 1
    assert outcomes[0].cancelled is True
    assert outcomes[0].model is not None


def test_cancel_state_does_not_leak_into_the_next_run(qtbot):
    """A cancel left over from a previous attempt must not stop this one."""
    worker = TrainingWorker()
    worker.cancel()
    epochs, outcomes, _ = collect(worker)
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"epochs": 50})
    assert outcomes[0].cancelled is False
    # More than one epoch is the point: a leaked cancel would stop after the first.
    assert len(epochs) > 1
    assert epochs[0].epoch == 1


def test_a_matrix_too_small_to_split_fails_clearly(qtbot):
    worker = TrainingWorker()
    _, outcomes, failures = collect(worker)
    worker.train(fake_matrix(4), "hybrid-mlp-cnn", 42, {"epochs": 50})
    assert not outcomes
    assert failures[0][1] == "matrix"


def test_verdict_is_attached_to_the_outcome(qtbot):
    worker = TrainingWorker()
    _, outcomes, _ = collect(worker)
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"epochs": 50})
    assert outcomes[0].verdict.state in {
        "converged", "plateau", "still_improving", "diverging"
    }
