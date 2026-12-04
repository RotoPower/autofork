"""One training run, end to end: fit, score, gate, verdict.

The sequence used to live inside the Qt training worker. It is science, not
threading, so it lives here and has two callers: `TrainingWorker.train` (which
adds cancellation, signals and its own wording) and the public `autofork.train`.
A library that reimplemented it would drift from the app one fix at a time.

Imports `core/model.py`, which imports `core/training.py`; nothing in either
imports this module, so the dependency stays acyclic.
"""
from __future__ import annotations

import time

from autofork.core.diagnostics import compute_diagnostics
from autofork.core.errors import MatrixError
from autofork.core.hyperparams import is_iterative, validate_hyperparams
from autofork.core.matrix_import import MIN_TRAIN_ROWS
from autofork.core.model import make_regressor, split_matrix
from autofork.core.training import (
    EpochCallback,
    EpochUpdate,
    TrainingOutcome,
    assess_component_sweep,
    assess_convergence,
    baseline_scores,
    beats_baseline,
)

TOO_FEW_ROWS = (
    f"Need at least {MIN_TRAIN_ROWS} matrix rows to train. "
    "Widen the envelope or reduce the increment."
)


def split_for_training(df, seed: int):
    """`split_matrix`, refusing a matrix too small to split meaningfully.

    Raises:
        MatrixError: fewer than `MIN_TRAIN_ROWS` rows (or no matrix at all).
    """
    if df is None or len(df) < MIN_TRAIN_ROWS:
        raise MatrixError(TOO_FEW_ROWS)
    return split_matrix(df, seed=seed)


def fit_and_assess(
    split,
    tier: str,
    seed: int,
    hyperparams: dict,
    on_epoch: EpochCallback | None = None,
) -> TrainingOutcome:
    """Fit one model on an existing split and judge it.

    `hyperparams` must already be validated (`validate_hyperparams`): the
    caller owns reporting a bad value against its field. `on_epoch` receives
    every `EpochUpdate`; returning False stops training and keeps the best
    weights seen so far.

    The outcome is reported as not cancelled. Only the caller knows whether its
    own callback asked for the stop, so it sets `cancelled` — and rewords the
    verdict — itself.
    """
    X_train, X_test, y_train, y_test = split
    history: list[EpochUpdate] = []

    def record(update: EpochUpdate) -> bool:
        history.append(update)
        return True if on_epoch is None else on_epoch(update)

    model = make_regressor(tier, seed=seed, **hyperparams)
    started = time.perf_counter()
    model.fit(X_train, y_train, on_epoch=record)
    duration = time.perf_counter() - started

    diagnostics = compute_diagnostics(model, X_train, X_test, y_train, y_test)
    metrics = dict(diagnostics.metrics)
    metrics["model_tier"] = tier

    baseline = baseline_scores(X_train, y_train, X_test, y_test)
    beats = beats_baseline(metrics, baseline)
    if is_iterative(tier):
        max_epochs = hyperparams.get("epochs", hyperparams.get("max_iter", 0))
        verdict = assess_convergence(history, max_epochs, beats)
    else:
        verdict = assess_component_sweep(
            history,
            chosen_k=model.n_components_,
            n_max=model.n_max_,
            beats_baseline=beats,
            clamped_from=(model.n_components if model.clamped_ else None),
        )

    return TrainingOutcome(
        model=model,
        metrics=metrics,
        diagnostics=diagnostics,
        verdict=verdict,
        tier=tier,
        hyperparams=hyperparams,
        epochs_run=history[-1].epoch if history else 0,
        duration_s=duration,
        cancelled=False,
        baseline=baseline,
    )


def train_matrix(
    df,
    tier: str,
    seed: int,
    hyperparams: dict,
    on_epoch: EpochCallback | None = None,
) -> TrainingOutcome:
    """Validate, split and train: the whole run from a matrix DataFrame.

    Raises:
        HyperparamError: a hyperparameter is unknown or out of range.
        MatrixError: the matrix has too few rows.
    """
    validated = validate_hyperparams(tier, hyperparams)
    split = split_for_training(df, seed)
    return fit_and_assess(split, tier, seed, validated, on_epoch)
