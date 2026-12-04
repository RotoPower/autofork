# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Per-epoch training contract and convergence assessment.

Pure Python: no Qt, no torch, no model internals. `core/model.py` imports
`EpochUpdate` from here; nothing here imports from `core/model.py`, so the
dependency stays acyclic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Fraction of the training rows held out to monitor convergence.
VALIDATION_FRACTION = 0.15
# Epochs without improvement before training stops.
PATIENCE = 20
# Relative improvement across the trailing window below which a run is flat.
PLATEAU_TOL = 0.01
# Share of the history treated as "recent" when judging flatness.
TRAILING_WINDOW_FRAC = 0.20
# Best loss must fall to this share of the first epoch's to count as converged.
CONVERGED_DROP = 0.5
# Final loss above this multiple of the best is a divergence.
DIVERGENCE_RATIO = 1.5


@dataclass(frozen=True)
class EpochUpdate:
    """One epoch's report. `epoch` is the count of epochs completed so far."""

    epoch: int
    train_loss: float
    val_loss: float | None
    lr: float

    @property
    def loss(self) -> float:
        """The series convergence is judged on: validation when available."""
        return self.train_loss if self.val_loss is None else self.val_loss


# Returning False stops training and keeps the best weights seen so far.
EpochCallback = Callable[[EpochUpdate], bool]

VerdictState = Literal["converged", "plateau", "still_improving", "diverging"]


@dataclass(frozen=True)
class ConvergenceVerdict:
    state: VerdictState
    stopped_epoch: int
    beats_baseline: bool
    reason: str


def assess_convergence(
    history: Sequence[EpochUpdate],
    max_epochs: int,
    beats_baseline: bool = True,
) -> ConvergenceVerdict:
    """Judge a finished run from its epoch history. Pure — trains nothing."""
    if not history:
        raise ValueError("history is empty")

    losses = [update.loss for update in history]
    stopped_epoch = history[-1].epoch

    def verdict(state: VerdictState, reason: str) -> ConvergenceVerdict:
        return ConvergenceVerdict(state, stopped_epoch, beats_baseline, reason)

    if any(not math.isfinite(value) for value in losses):
        return verdict(
            "diverging", "Loss became non-finite — the step size is too large."
        )

    best = min(losses)
    if losses[-1] > DIVERGENCE_RATIO * best:
        return verdict("diverging", "Loss increased — the step size is too large.")

    if stopped_epoch < max_epochs:
        if best <= CONVERGED_DROP * losses[0]:
            return verdict("converged", f"Converged at epoch {stopped_epoch}.")
        return verdict("plateau", "Stopped improving before converging.")

    window = max(1, int(len(losses) * TRAILING_WINDOW_FRAC))
    earlier = losses[-window - 1] if len(losses) > window else losses[0]
    improvement = (earlier - losses[-1]) / abs(earlier) if earlier else 0.0
    if improvement >= PLATEAU_TOL:
        return verdict("still_improving", "Still improving at the epoch limit.")
    return verdict("plateau", "Stopped improving before converging.")


def assess_component_sweep(
    history: Sequence[EpochUpdate],
    chosen_k: int,
    n_max: int,
    beats_baseline: bool = True,
    clamped_from: int | None = None,
) -> ConvergenceVerdict:
    """Judge a finished component sweep. Pure — fits nothing.

    The state is always "converged", which is what makes `suggest_next` return
    None: the sweep already tried every setting of the one knob PCR has, so no
    retry advice exists. `assess_convergence` cannot serve here for two
    reasons — its divergence rule reads a curve rising past its optimum as a
    step size too large, and its plateau state routes to a learning rate this
    tier does not have.
    """
    if not history:
        raise ValueError("history is empty")

    if clamped_from is not None:
        reason = (
            f"Pinned to {clamped_from} components, capped at {chosen_k} by the "
            "training rows."
        )
    elif chosen_k >= n_max:
        reason = (
            f"Best at all {n_max} components — PCA compression is not helping "
            "here."
        )
    else:
        reason = f"Best fit at {chosen_k} of {n_max} components."

    return ConvergenceVerdict("converged", chosen_k, beats_baseline, reason)


def split_validation(
    n: int, seed: int, fraction: float = VALIDATION_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    """Split row indices into (train, validation). Seeded, so NFR-2 holds.

    Below 5 rows there is nothing meaningful to hold out, so validation is
    empty and callers fall back to monitoring the training loss.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_val = max(1, int(n * fraction)) if n > 4 else 0
    return order[n_val:], order[:n_val]


class EarlyStopper:
    """Patience-based early stopping, shared by both tiers.

    Owning this here rather than using sklearn's `early_stopping=True` keeps one
    definition of "stopped improving" across tiers, and survives the chunked
    warm-start loop the sklearn tier needs for live progress.
    """

    def __init__(self, patience: int = PATIENCE, min_delta: float = 1e-6) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.best_epoch = 0
        self.wait = 0

    def update(self, epoch: int, loss: float) -> bool:
        """Record `loss`; return True when the caller should stop."""
        if loss < self.best - self.min_delta:
            self.best = loss
            self.best_epoch = epoch
            self.wait = 0
            return False
        self.wait += 1
        return self.wait >= self.patience

    @property
    def improved(self) -> bool:
        """True when the last update was a new best — snapshot weights now."""
        return self.wait == 0


def baseline_scores(X_train, y_train, X_test, y_test) -> dict:
    """Score a mean predictor. A model that cannot beat this learned nothing."""
    y_train = np.asarray(y_train, dtype=float)
    y_test = np.asarray(y_test, dtype=float)
    dummy = DummyRegressor(strategy="mean")
    dummy.fit(np.asarray(X_train, dtype=float), y_train)
    predicted = np.atleast_2d(dummy.predict(np.asarray(X_test, dtype=float)))
    return {
        "r2_test": float(r2_score(y_test, predicted)),
        "r2_angle": float(r2_score(y_test[:, 0], predicted[:, 0])),
        "r2_load": float(r2_score(y_test[:, 1], predicted[:, 1])),
        "mae_angle": float(mean_absolute_error(y_test[:, 0], predicted[:, 0])),
        "mae_load": float(mean_absolute_error(y_test[:, 1], predicted[:, 1])),
    }


def beats_baseline(metrics: dict, baseline: dict) -> bool:
    """The baseline gate: the model must beat a mean predictor on BOTH targets.

    Both targets, not the aggregate. Load reaches R2 ~0.999 on this data while
    angle is the hard target, so an aggregate gate passes a model that learned
    load and nothing else.
    """
    return bool(
        metrics["r2_angle"] > baseline["r2_angle"]
        and metrics["r2_load"] > baseline["r2_load"]
    )


@dataclass
class TrainingOutcome:
    """Everything one finished training run produced.

    `model` and `diagnostics` are live objects for the UI to use; they are
    deliberately absent from the persisted AttemptRecord.
    """

    model: object
    metrics: dict
    diagnostics: object
    verdict: ConvergenceVerdict
    tier: str
    hyperparams: dict
    epochs_run: int
    duration_s: float
    cancelled: bool
    baseline: dict


@dataclass(frozen=True)
class AttemptRecord:
    """One row of the Studio's attempt history, and one entry in run_meta.json."""

    n: int
    tier: str
    hyperparams: dict
    metrics: dict
    verdict: ConvergenceVerdict
    epochs_run: int
    duration_s: float
    source: str = "manual"
    chosen: bool = False
    # Only a tuned attempt carries these. NFR-2 holds that the same envelope,
    # target and seed reproduce the model; once the engineer defines the search
    # space, the space is one of those inputs.
    search_space: dict | None = None
    configs: int | None = None

    @classmethod
    def from_outcome(
        cls,
        n: int,
        outcome: TrainingOutcome,
        source: str = "manual",
        search_space: dict | None = None,
        configs: int | None = None,
    ) -> "AttemptRecord":
        return cls(
            n=n,
            tier=outcome.tier,
            hyperparams=dict(outcome.hyperparams),
            metrics=dict(outcome.metrics),
            verdict=outcome.verdict,
            epochs_run=outcome.epochs_run,
            duration_s=outcome.duration_s,
            source=source,
            search_space=search_space,
            configs=configs,
        )

    def to_dict(self) -> dict:
        """JSON-safe form. Tuples become lists here and nowhere else."""
        return {
            "n": self.n,
            "tier": self.tier,
            "hyperparams": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in self.hyperparams.items()
            },
            "metrics": dict(self.metrics),
            "verdict": {
                "state": self.verdict.state,
                "stopped_epoch": self.verdict.stopped_epoch,
                "beats_baseline": self.verdict.beats_baseline,
                "reason": self.verdict.reason,
            },
            "epochs_run": self.epochs_run,
            "duration_s": round(self.duration_s, 3),
            "source": self.source,
            "chosen": self.chosen,
            "search_space": self.search_space,
            "configs": self.configs,
        }
