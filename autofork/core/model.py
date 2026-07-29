"""F3.4 — regressor interface (SEAM #2) + sklearn placeholder.

The Hybrid MLP+CNN (PyTorch) later implements the same Regressor protocol (PRD M6);
F3 code is untouched by the swap (ML-1).
"""
from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Protocol, runtime_checkable

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from autofork.core.matrix import SG_COLUMNS
from autofork.core.training import (
    EarlyStopper,
    EpochCallback,
    EpochUpdate,
    split_validation,
)

MODEL_TIER = "sklearn-placeholder"
MODEL_TYPE = "MLPRegressor"
# Epochs run per warm-start call. Smaller means a smoother live curve and a
# faster response to Stop, at the cost of more sklearn call overhead.
CHUNK_EPOCHS = 5


@runtime_checkable
class Regressor(Protocol):
    def fit(self, X, y, on_epoch: EpochCallback | None = None) -> None: ...
    def predict(self, X) -> np.ndarray: ...


# Held-out angle levels, minimum. Below two, y_angle is constant in the test set
# and r2_score returns 0.0 for any imperfect prediction -- a degenerate number
# that looks like a model failure but measures nothing.
MIN_TEST_LEVELS = 2


def split_matrix(df: pd.DataFrame, test_size: float = 0.2, seed: int = 0):
    """Return X_train, X_test, y_train, y_test. X = SG1..SG10, y = [angle, load].

    Whole angle levels are held out together rather than rows drawn at random.
    On a factorial grid a random split leaves a held-out point's immediate
    neighbours in training, so the test score measures reproduction of the swept
    grid rather than interpolation between its levels.

    Angle is the grouped axis, never load: with only a handful of load levels,
    grouping by load leaves y_load constant in the test set and its R2
    degenerate. Grouping by angle keeps every load level on both sides.
    """
    X = df[SG_COLUMNS].to_numpy(dtype=float)
    y = df[["angle", "load"]].to_numpy(dtype=float)
    levels = np.unique(y[:, 0])

    n_test = max(MIN_TEST_LEVELS, round(len(levels) * test_size))
    if len(levels) - n_test < MIN_TEST_LEVELS:
        # Too few distinct angles to group meaningfully -- fall back to the row
        # split rather than return a train set with nothing to learn from.
        return train_test_split(X, y, test_size=test_size, random_state=seed)

    rng = np.random.default_rng(seed)
    held_out = set(rng.choice(levels, size=n_test, replace=False).tolist())
    in_test = np.array([value in held_out for value in y[:, 0]])
    return X[~in_test], X[in_test], y[~in_test], y[in_test]


class SklearnPlaceholder:
    """Multi-output placeholder regressor: StandardScaler -> MLPRegressor.

    The epoch loop is ours: sklearn's own `early_stopping` re-splits and resets
    its patience counter on every `fit()` call, which is meaningless under the
    chunked warm-start loop that live progress needs.
    """

    def __init__(
        self,
        seed: int = 0,
        hidden_layer_sizes=(64, 32),
        learning_rate_init: float = 1e-3,
        alpha: float = 1e-4,
        max_iter: int = 1000,
        **_,
    ) -> None:
        self.tier = MODEL_TIER
        self.model_type = MODEL_TYPE
        self.seed = int(seed)
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.learning_rate_init = float(learning_rate_init)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self._scaler = StandardScaler()
        self._mlp = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            learning_rate_init=self.learning_rate_init,
            alpha=self.alpha,
            max_iter=CHUNK_EPOCHS,
            warm_start=True,
            early_stopping=False,
            random_state=self.seed,
        )

    def fit(self, X, y, on_epoch: EpochCallback | None = None) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        train_idx, val_idx = split_validation(len(X), self.seed)
        scaled = self._scaler.fit_transform(X)

        stopper = EarlyStopper()
        best_state = None
        epoch = 0
        # max_iter=CHUNK_EPOCHS is always "reached", so every chunk would warn.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            while epoch < self.max_iter:
                self._mlp.fit(scaled[train_idx], y[train_idx])
                epoch = min(epoch + CHUNK_EPOCHS, self.max_iter)

                train_loss = float(self._mlp.loss_)
                val_loss = None
                if len(val_idx):
                    residual = self._mlp.predict(scaled[val_idx]) - y[val_idx]
                    val_loss = float(np.mean(residual**2))

                monitored = train_loss if val_loss is None else val_loss
                should_stop = stopper.update(epoch, monitored)
                if stopper.improved:
                    best_state = (
                        copy.deepcopy(self._mlp.coefs_),
                        copy.deepcopy(self._mlp.intercepts_),
                    )

                update = EpochUpdate(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    lr=self.learning_rate_init,
                )
                if on_epoch is not None and on_epoch(update) is False:
                    break
                if should_stop:
                    break

        if best_state is not None:
            self._mlp.coefs_, self._mlp.intercepts_ = best_state

    def predict(self, X) -> np.ndarray:
        scaled = self._scaler.transform(np.asarray(X, dtype=float))
        return np.atleast_2d(self._mlp.predict(scaled))

    def save(self, folder) -> None:
        joblib.dump(self, Path(folder) / "model.joblib")

    @classmethod
    def load(cls, folder) -> "SklearnPlaceholder":
        return joblib.load(Path(folder) / "model.joblib")


from autofork.core.model_hybrid import HYBRID_TIER, HybridMLPCNN  # noqa: E402
from autofork.core.model_pcr import PCR_TIER, PCRRegressor  # noqa: E402

MODEL_TIERS = {
    PCR_TIER: PCRRegressor,               # "pcr" — the default tier
    MODEL_TIER: SklearnPlaceholder,       # "sklearn-placeholder"
    HYBRID_TIER: HybridMLPCNN,            # "hybrid-mlp-cnn"
}


def make_regressor(tier: str, seed: int, **hyperparams) -> Regressor:
    """Instantiate the regressor for `tier`. Unknown tier raises ValueError."""
    try:
        cls = MODEL_TIERS[tier]
    except KeyError:
        raise ValueError(f"unknown model tier: {tier!r}")
    return cls(seed=seed, **hyperparams)
