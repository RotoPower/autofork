"""TrainingWorker exercised directly (no thread) — the slot is plain Python."""
import numpy as np
import pandas as pd
import pytest

from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.training import EpochUpdate, TrainingOutcome
from autofork.core.tuning import TuningResult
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
    assert outcomes[0].hyperparams["batch_size"] == 32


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


def collect_tuning(worker):
    trials, results, failures = [], [], []
    worker.trial.connect(lambda index, total, record: trials.append((index, total)))
    worker.tuned.connect(results.append)
    worker.failed.connect(lambda message, field: failures.append((message, field)))
    return trials, results, failures


def test_tune_streams_trials_then_a_result(qtbot):
    worker = TrainingWorker()
    trials, results, failures = collect_tuning(worker)
    worker.tune(fake_matrix(), "hybrid-mlp-cnn", 42, 2)
    assert not failures
    assert trials == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert len(results) == 1
    assert isinstance(results[0], TuningResult)
    assert results[0].cancelled is False


def test_tuning_a_matrix_too_small_to_split_fails_clearly(qtbot):
    worker = TrainingWorker()
    _, results, failures = collect_tuning(worker)
    worker.tune(fake_matrix(4), "hybrid-mlp-cnn", 42, 2)
    assert not results
    assert failures[0][1] == "matrix"


def test_cancel_stops_the_ladder(qtbot):
    worker = TrainingWorker()
    trials, results, failures = collect_tuning(worker)
    worker.trial.connect(lambda *_: worker.cancel())
    worker.tune(fake_matrix(), "hybrid-mlp-cnn", 42, 4)
    assert not failures
    assert len(results) == 1
    assert results[0].cancelled is True
    assert len(results[0].trials) == 1


def test_a_cancel_left_over_does_not_stop_the_next_search(qtbot):
    worker = TrainingWorker()
    worker.cancel()
    trials, results, _ = collect_tuning(worker)
    worker.tune(fake_matrix(), "hybrid-mlp-cnn", 42, 2)
    assert results[0].cancelled is False
    assert len(trials) == 4


def test_probe_reports_a_positive_rate(qtbot):
    worker = TrainingWorker()
    rates = []
    worker.rate.connect(rates.append)
    worker.probe_rate(fake_matrix(), "hybrid-mlp-cnn", 42)
    assert len(rates) == 1
    assert rates[0] > 0.0


def test_probe_on_a_tiny_matrix_reports_nothing_and_does_not_fail(qtbot):
    """No matrix yet is the normal state on open, not an error worth a dialog."""
    worker = TrainingWorker()
    rates, failures = [], []
    worker.rate.connect(rates.append)
    worker.failed.connect(lambda message, field: failures.append((message, field)))
    worker.probe_rate(fake_matrix(4), "hybrid-mlp-cnn", 42)
    assert rates == []
    assert failures == []


def test_verdict_is_attached_to_the_outcome(qtbot):
    worker = TrainingWorker()
    _, outcomes, _ = collect(worker)
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"epochs": 50})
    assert outcomes[0].verdict.state in {
        "converged", "plateau", "still_improving", "diverging"
    }


def test_pcr_training_produces_a_component_sweep_verdict(qtbot):
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "pcr", 42, {"n_components": "auto"})

    assert failures == []
    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert outcome.tier == "pcr"
    assert outcome.verdict.state == "converged"
    assert outcome.verdict.beats_baseline is True
    assert outcome.epochs_run == outcome.verdict.stopped_epoch
    assert set(outcome.metrics) >= {"r2_test", "r2_angle", "r2_load", "model_tier"}


def test_pcr_reports_its_sweep_as_component_numbers(qtbot):
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "pcr", 42, {"n_components": "auto"})
    assert [update.epoch for update in epochs] == list(range(1, 11))


def test_ten_independent_channels_win_at_the_ceiling(qtbot):
    """fake_matrix's gauges are independent uniforms, so no low-rank subspace
    exists to compress into and the sweep runs to the top."""
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "pcr", 42, {"n_components": "auto"})
    assert outcomes[0].verdict.reason == (
        "Best at all 10 components — PCA compression is not helping here."
    )


def test_the_probe_skips_a_closed_form_tier(qtbot):
    """There is no per-epoch rate to measure, and the estimate is hidden."""
    worker = TrainingWorker()
    rates, failures = [], []
    worker.rate.connect(rates.append)
    worker.failed.connect(lambda message, field: failures.append(message))
    worker.probe_rate(fake_matrix(), "pcr", 42)
    assert rates == []
    assert failures == []


def test_a_cancelled_pcr_run_reports_the_component_it_stopped_at(qtbot):
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.epoch.connect(lambda update: worker.cancel())
    worker.train(fake_matrix(), "pcr", 42, {"n_components": "auto"})
    assert outcomes[0].cancelled is True
    assert outcomes[0].verdict.reason.startswith("Stopped by you at component ")
