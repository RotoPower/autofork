"""F3.4 — Principal Component Regression (SEAM #2, the sklearn tier).

StandardScaler -> PCA -> LinearRegression, fitted in one closed-form step.
There is no epoch loop here. What the Studio plots instead is the component
sweep: one point per candidate `n_components`, which is the only progress this
model has and, conveniently, the diagnostic worth seeing — where validation
error bottoms out tells the engineer how many independent directions the gauge
readings actually carry.

Ten PCR fits are instantaneous, so the sweep runs on every train rather than
being deferred to a search. `core/tuning.py` is therefore never asked to tune
this tier.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from autofork.core.training import EpochCallback, EpochUpdate

PCR_TIER = "pcr"
MODEL_TYPE = "PCR"
# SG1..SG10 in, (angle, load) out.
N_FEATURES = 10
N_OUTPUTS = 2
# Folds each candidate component count is scored on.
CV_FOLDS = 5
# Sentinel for "sweep the whole range and keep the best".
AUTO = "auto"


def component_ceiling(n_train: int) -> int:
    """Most components PCA can extract from `n_train` rows.

    Bounded by both the feature count and the rank of the centred data; the
    `- 1` is the degree of freedom mean-centring removes. Never returns 0, so a
    degenerate call still yields one fittable candidate.
    """
    return max(1, min(int(n_train) - 1, N_FEATURES))


def angle_folds(y, seed: int, n_folds: int = CV_FOLDS) -> list[np.ndarray]:
    """Held-out boolean masks, one per fold, grouping whole angle levels.

    Grouped rather than random for the reason `split_matrix` gives: on a
    factorial grid a random fold leaves a held-out point's immediate neighbours
    in training, so it would rank component counts on grid reproduction rather
    than on interpolation.

    Levels are shuffled before they are split, so a fold is a spread of the
    angle range rather than a contiguous band at one end of it — a contiguous
    band would score extrapolation. The shuffle is seeded (NFR-2).

    Returns [] when there are fewer than two levels to group, which is the
    caller's signal to monitor the training loss instead.
    """
    angles = np.asarray(y, dtype=float)[:, 0]
    levels = np.unique(angles)
    n_folds = int(min(n_folds, len(levels)))
    if n_folds < 2:
        return []
    shuffled = np.random.default_rng(seed).permutation(levels)
    return [np.isin(angles, group) for group in np.array_split(shuffled, n_folds)]


class PCRRegressor:
    """Multi-output PCR: StandardScaler -> PCA(k) -> LinearRegression.

    `n_components` is either AUTO (sweep 1..N_MAX, keep the best) or a pinned
    integer. A pinned value above what the rows support is clamped rather than
    rejected: the schema cannot know the row count, so a hard error would fire
    on a value the form itself offered.
    """

    def __init__(self, seed: int = 0, n_components=AUTO, **_) -> None:
        self.tier = PCR_TIER
        self.model_type = MODEL_TYPE
        self.seed = int(seed)
        self.n_components = n_components
        self._pipe: Pipeline | None = None
        self.n_components_: int | None = None
        self.n_max_: int | None = None
        self.clamped_ = False

    @staticmethod
    def _pipeline(k: int) -> Pipeline:
        """The scaler belongs inside, for two separate reasons.

        PCA ranks components by variance, so on unscaled gauges a single
        high-variance channel would own the first component. And inside the
        pipeline the scaler refits per fold, so validation statistics never
        leak into training.
        """
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=k)),
            ("lr", LinearRegression()),
        ])

    def _cv_loss(self, X, y, k: int, folds) -> float | None:
        if not folds:
            return None
        losses = []
        for held in folds:
            train = ~held
            # A fold trains on fewer rows than the whole set, so its own
            # ceiling can bite before the sweep's does.
            fold_k = min(k, component_ceiling(int(train.sum())))
            pipe = self._pipeline(fold_k).fit(X[train], y[train])
            losses.append(float(np.mean((pipe.predict(X[held]) - y[held]) ** 2)))
        return float(np.mean(losses))

    def fit(self, X, y, on_epoch: EpochCallback | None = None) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.n_max_ = component_ceiling(len(X))
        # Below CV_FOLDS + 1 rows there is nothing worth holding out, and the
        # sweep monitors the training loss instead.
        folds = angle_folds(y, self.seed) if len(X) > CV_FOLDS else []

        if self.n_components == AUTO:
            self.clamped_ = False
            candidates = range(1, self.n_max_ + 1)
        else:
            pinned = int(self.n_components)
            self.clamped_ = pinned > self.n_max_
            effective = min(pinned, self.n_max_)
            candidates = range(effective, effective + 1)

        best_k, best_loss = None, float("inf")
        for k in candidates:
            pipe = self._pipeline(k).fit(X, y)
            train_loss = float(np.mean((pipe.predict(X) - y) ** 2))
            val_loss = self._cv_loss(X, y, k, folds)
            monitored = train_loss if val_loss is None else val_loss
            # Strictly less, so a tie keeps the smaller k -- the cheaper model.
            if monitored < best_loss:
                best_k, best_loss = k, monitored
            update = EpochUpdate(
                epoch=k, train_loss=train_loss, val_loss=val_loss, lr=0.0
            )
            if on_epoch is not None and on_epoch(update) is False:
                break

        self.n_components_ = best_k
        # Refit at the winner: the last candidate the loop fitted is not
        # generally the best one, and a stopped sweep may have left an
        # over-large k in the pipeline.
        self._pipe = self._pipeline(best_k).fit(X, y)

    def predict(self, X) -> np.ndarray:
        return np.atleast_2d(self._pipe.predict(np.asarray(X, dtype=float)))

    def save(self, folder) -> None:
        joblib.dump(self, Path(folder) / "model.joblib")

    @classmethod
    def load(cls, folder) -> "PCRRegressor":
        return joblib.load(Path(folder) / "model.joblib")
