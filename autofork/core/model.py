# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""F3.4 — regressor interface (SEAM #2) and the grid-aware train/test split.

The two tiers live in `model_pcr.py` and `model_hybrid.py`; this module owns the
protocol they satisfy, the split they are scored on, and the registry that maps
a tier id to a class. Swapping or adding a tier touches nothing else (ML-1).
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from autofork.core.hyperparams import HYBRID_TIER
from autofork.core.matrix import feature_columns
from autofork.core.model_pcr import PCR_TIER, PCRRegressor
from autofork.core.training import EpochCallback


@runtime_checkable
class Regressor(Protocol):
    def fit(self, X, y, on_epoch: EpochCallback | None = None) -> None: ...
    def predict(self, X) -> np.ndarray: ...


# Held-out angle levels, minimum. Below two, y_angle is constant in the test set
# and r2_score returns 0.0 for any imperfect prediction -- a degenerate number
# that looks like a model failure but measures nothing.
MIN_TEST_LEVELS = 2


def split_matrix(df: pd.DataFrame, test_size: float = 0.2, seed: int = 0):
    """Return X_train, X_test, y_train, y_test. X = the strain columns the
    matrix carries (SG1..SG10, or a bench export's own), y = [angle, load].

    Whole angle levels are held out together rather than rows drawn at random.
    On a factorial grid a random split leaves a held-out point's immediate
    neighbours in training, so the test score measures reproduction of the swept
    grid rather than interpolation between its levels.

    Angle is the grouped axis, never load: with only a handful of load levels,
    grouping by load leaves y_load constant in the test set and its R2
    degenerate. Grouping by angle keeps every load level on both sides.
    """
    X = df[feature_columns(df)].to_numpy(dtype=float)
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


class _TierRegistry(Mapping):
    """Tier id -> regressor class, importing the hybrid tier only when asked.

    The hybrid tier is PyTorch, and torch is an optional extra (`hybrid`): a
    plain dict would import it the moment this module loads, and this module is
    imported by everything that trains, tunes or imports a matrix. Listing the
    tiers (`iter`, `in`, `len`) therefore costs nothing; only *fetching* the
    hybrid class imports torch, and a missing torch surfaces there as a
    MissingExtraError naming the extra.
    """

    _names = (PCR_TIER, HYBRID_TIER)      # "pcr" first: it is the default tier

    def __getitem__(self, tier: str):
        if tier == PCR_TIER:
            return PCRRegressor
        if tier == HYBRID_TIER:
            from autofork.core.model_hybrid import HybridMLPCNN

            return HybridMLPCNN
        raise KeyError(tier)

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __contains__(self, tier: object) -> bool:
        # Mapping's default answers this through __getitem__, which would
        # import torch to say whether a name is known.
        return tier in self._names


MODEL_TIERS = _TierRegistry()


def __getattr__(name: str):
    """Keep `from autofork.core.model import HybridMLPCNN` working, lazily."""
    if name == "HybridMLPCNN":
        return MODEL_TIERS[HYBRID_TIER]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def make_regressor(tier: str, seed: int, **hyperparams) -> Regressor:
    """Instantiate the regressor for `tier`. Unknown tier raises ValueError."""
    try:
        cls = MODEL_TIERS[tier]
    except KeyError:
        raise ValueError(f"unknown model tier: {tier!r}")
    return cls(seed=seed, **hyperparams)
