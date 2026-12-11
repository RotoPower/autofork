# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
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

The losses it reports are each target's squared error in units of that target's
own variance (see `target_scales`), not raw MSE. That is deliberately the same
number the sweep selects on, so the curve the engineer reads bottoms out at the
k the model actually keeps.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)

from autofork.core.training import EpochCallback, EpochUpdate

PCR_TIER = "pcr"
MODEL_TYPE = "PCR"
# Strain readings in (as many as the matrix carries), (angle, load) out.
N_OUTPUTS = 2
# Folds each candidate component count is scored on.
CV_FOLDS = 5
# Sentinel for "sweep the whole range and keep the best".
AUTO = "auto"

# Largest k the sweep considers, and the largest the schema offers. Named rather
# than left implicit in the feature count: the polynomial expansion raises ten
# features to 65, and the cap must not follow it -- k=10 is already full rank on
# the unexpanded block and scores no better than k=2.
MAX_COMPONENTS = 10

HEAD_LINEAR = "linear"
HEAD_RIDGE = "ridge"
HEAD_KERNEL = "kernel-ridge"
HEADS = (HEAD_LINEAR, HEAD_RIDGE, HEAD_KERNEL)

SCALERS = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
}


def component_ceiling(n_train: int, n_features: int | None = None) -> int:
    """Most components the sweep will consider for `n_train` rows.

    Bounded by the rank of the centred data and by MAX_COMPONENTS; the `- 1` is
    the degree of freedom mean-centring removes. Never returns 0, so a
    degenerate call still yields one fittable candidate.

    `n_features` is the matrix's own strain-column count. It only bites below
    MAX_COMPONENTS -- a bench with four gauges in common has four directions to
    keep, and PCA refuses to be asked for more.

    Deliberately not bounded by the *expanded* feature count: with
    `poly_degree=2` there are 65 features, and following that would make the
    sweep six times longer for components the flat CV surface cannot rank.
    """
    ceiling = min(int(n_train) - 1, MAX_COMPONENTS)
    if n_features is not None:
        ceiling = min(ceiling, int(n_features))
    return max(1, ceiling)


def angle_folds(y, seed: int, n_folds: int = CV_FOLDS) -> list[np.ndarray]:
    """Held-out boolean masks, one per fold, grouping whole angle levels.

    Grouped rather than random for the reason `split_matrix` gives: on a
    factorial grid a random fold leaves a held-out point's immediate neighbours
    in training, so it would rank component counts on grid reproduction rather
    than on interpolation.

    Levels are shuffled before they are split, so a fold is a spread of the
    angle range rather than a contiguous band at one end of it — a contiguous
    band would score extrapolation. The shuffle is seeded (NFR-2).

    Returns [] when there are fewer than two levels to group; `selection_folds`
    is what decides what to do about that.
    """
    angles = np.asarray(y, dtype=float)[:, 0]
    levels = np.unique(angles)
    n_folds = int(min(n_folds, len(levels)))
    if n_folds < 2:
        return []
    shuffled = np.random.default_rng(seed).permutation(levels)
    return [np.isin(angles, group) for group in np.array_split(shuffled, n_folds)]


def row_folds(n: int, seed: int, n_folds: int = CV_FOLDS) -> list[np.ndarray]:
    """Held-out boolean masks over shuffled rows, ignoring any grouping. Seeded."""
    n_folds = int(min(n_folds, n))
    if n_folds < 2:
        return []
    order = np.random.default_rng(seed).permutation(n)
    folds = []
    for group in np.array_split(order, n_folds):
        held = np.zeros(n, dtype=bool)
        held[group] = True
        folds.append(held)
    return folds


def selection_folds(y, seed: int, n_folds: int = CV_FOLDS) -> list[np.ndarray]:
    """The folds `n_components` is chosen on: grouped by angle where that means
    something, random rows where it does not.

    A single angle level -- a load-only sweep at a fixed inclination -- leaves
    `angle_folds` nothing to group, and the fallback must not be the in-sample
    error: for nested PCA subspaces that never rises with k, so it would crown
    the largest candidate every time, choosing complexity by the one criterion
    that cannot penalise it. Random folds are sound here precisely because there
    is one level: the neighbour leak that grouping exists to prevent needs two.
    """
    grouped = angle_folds(y, seed, n_folds)
    return grouped if grouped else row_folds(len(y), seed, n_folds)


def target_scales(y) -> np.ndarray:
    """Per-target divisors that make the selection criterion dimensionless.

    Averaging raw squared error across the targets mixes degrees squared with
    kilonewtons squared, so the target carrying the larger numeric range decides
    k -- and the answer changes if the same load is entered in newtons. Dividing
    each column by its own variance removes the units, and with them the
    accidental weighting.

    A constant column (one angle level) has zero variance and no error to
    normalise, so it scales by 1.0 rather than dividing by zero.
    """
    variances = np.var(np.asarray(y, dtype=float), axis=0)
    return np.where(variances > 0.0, variances, 1.0)


def scaled_mse(pred, y, scales) -> float:
    """Mean squared error per target, each in units of its own variance."""
    return float(np.mean((np.asarray(pred, dtype=float) - y) ** 2 / scales))


class PCRRegressor:
    """Multi-output PCR: [scaler] -> [poly] -> PCA(k, whiten) -> [head].

    `n_components` is either AUTO (sweep 1..N_MAX, keep the best) or a pinned
    integer. A pinned value above what the rows support is clamped rather than
    rejected: the schema cannot know the row count, so a hard error would fire
    on a value the form itself offered.

    Every other parameter defaults to what the fixed pipeline already did, so an
    unmodified construction is the previous model exactly.

    `whiten` is a documented no-op for the linear head: whitening is a linear
    reparametrisation of the PCA scores, and LinearRegression is invariant to
    it. It only bites where there is a penalty (ridge) or a distance (the RBF
    kernel).
    """

    def __init__(
        self,
        seed: int = 0,
        n_components=AUTO,
        head: str = HEAD_LINEAR,
        alpha: float = 1e-3,
        gamma: float = 0.1,
        scaler: str = "standard",
        whiten: bool = False,
        poly_degree: int = 1,
        **_,
    ) -> None:
        if head not in HEADS:
            raise ValueError(f"unknown head: {head!r}")
        if scaler not in SCALERS:
            raise ValueError(f"unknown scaler: {scaler!r}")
        self.tier = PCR_TIER
        self.model_type = MODEL_TYPE
        self.seed = int(seed)
        self.n_components = n_components
        self.head = head
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.scaler = scaler
        self.whiten = bool(whiten)
        self.poly_degree = int(poly_degree)
        self._pipe: Pipeline | None = None
        self.n_components_: int | None = None
        self.n_max_: int | None = None
        self.clamped_ = False

    def _head(self):
        """The regression head. Ridge and kernel ridge share `alpha`; only the
        kernel head reads `gamma`."""
        if self.head == HEAD_RIDGE:
            return Ridge(alpha=self.alpha)
        if self.head == HEAD_KERNEL:
            return KernelRidge(alpha=self.alpha, kernel="rbf", gamma=self.gamma)
        return LinearRegression()

    def _pipeline(self, k: int) -> Pipeline:
        """The scaler belongs inside, for two separate reasons.

        PCA ranks components by variance, so on unscaled gauges a single
        high-variance channel would own the first component. And inside the
        pipeline the scaler refits per fold, so validation statistics never
        leak into training.

        The polynomial block is rescaled after expansion for the same
        variance-ranking reason: squared terms carry a variance the linear ones
        do not, so without it the quadratic block owns every early component.
        """
        steps = [("scaler", SCALERS[self.scaler]())]
        if self.poly_degree > 1:
            steps.append((
                "poly",
                PolynomialFeatures(degree=self.poly_degree, include_bias=False),
            ))
            steps.append(("poly_scaler", StandardScaler()))
        steps.append((
            "pca",
            PCA(n_components=k, whiten=self.whiten, random_state=self.seed),
        ))
        steps.append(("head", self._head()))
        return Pipeline(steps)

    def _cv_loss(self, X, y, k: int, folds, scales) -> float | None:
        if not folds:
            return None
        losses = []
        for held in folds:
            train = ~held
            # A fold trains on fewer rows than the whole set, so its own
            # ceiling can bite before the sweep's does.
            fold_k = min(k, component_ceiling(int(train.sum()), X.shape[1]))
            pipe = self._pipeline(fold_k).fit(X[train], y[train])
            losses.append(scaled_mse(pipe.predict(X[held]), y[held], scales))
        return float(np.mean(losses))

    def fit(self, X, y, on_epoch: EpochCallback | None = None) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.n_max_ = component_ceiling(len(X), X.shape[1])
        # Below CV_FOLDS + 1 rows there is nothing worth holding out, and the
        # sweep monitors the training loss instead.
        folds = selection_folds(y, self.seed) if len(X) > CV_FOLDS else []
        # One yardstick for the whole sweep, taken from the full training set:
        # per-fold scales would make the folds incommensurable with each other.
        scales = target_scales(y)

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
            train_loss = scaled_mse(pipe.predict(X), y, scales)
            val_loss = self._cv_loss(X, y, k, folds, scales)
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
