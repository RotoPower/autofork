"""F3.4 — regressor interface (SEAM #2) + sklearn placeholder.

The Hybrid MLP+CNN (PyTorch) later implements the same Regressor protocol (PRD M6);
F3 code is untouched by the swap (ML-1).
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from autofork.core.matrix import SG_COLUMNS

MODEL_TIER = "sklearn-placeholder"
MODEL_TYPE = "MLPRegressor"


@runtime_checkable
class Regressor(Protocol):
    def fit(self, X, y) -> None: ...
    def predict(self, X) -> np.ndarray: ...


def split_matrix(df: pd.DataFrame, test_size: float = 0.2, seed: int = 0):
    """Return X_train, X_test, y_train, y_test. X = SG1..SG10, y = [angle, load]."""
    X = df[SG_COLUMNS].to_numpy(dtype=float)
    y = df[["angle", "load"]].to_numpy(dtype=float)
    return train_test_split(X, y, test_size=test_size, random_state=seed)


class SklearnPlaceholder:
    """Multi-output placeholder regressor: StandardScaler -> MLPRegressor."""

    def __init__(self, seed: int = 0, **_) -> None:
        self.tier = MODEL_TIER
        self.model_type = MODEL_TYPE
        self._pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(self, X, y) -> None:
        self._pipe.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))

    def predict(self, X) -> np.ndarray:
        pred = self._pipe.predict(np.asarray(X, dtype=float))
        return np.atleast_2d(pred)

    def save(self, folder) -> None:
        joblib.dump(self, Path(folder) / "model.joblib")

    @classmethod
    def load(cls, folder) -> "SklearnPlaceholder":
        return joblib.load(Path(folder) / "model.joblib")


from autofork.core.model_hybrid import HYBRID_TIER, HybridMLPCNN  # noqa: E402

MODEL_TIERS = {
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
