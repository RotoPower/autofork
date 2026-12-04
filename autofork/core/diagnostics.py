# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""F4.2 — training metrics + diagnostic plot data (from the test split).

While strain is stubbed these metrics are PLACEHOLDER only (no physical meaning).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class Diagnostics:
    metrics: dict
    plot_data: dict


def _rmse(actual, predicted) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def angular_error(actual, predicted) -> np.ndarray:
    """Signed angular difference in degrees, correct across the 360 boundary.

    Identical to plain subtraction on the 30-150 envelope shipped today. Adopted
    anyway because plain squared error on a wrapping angle scores a 359-vs-1
    prediction as a 358 degree miss when the real error is 2, and that would be
    a silent wrong number rather than a crash the first time an envelope crosses
    the boundary.
    """
    delta = np.radians(np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float))
    return np.degrees(np.arctan2(np.sin(delta), np.cos(delta)))


def compute_diagnostics(model, X_train, X_test, y_train, y_test) -> Diagnostics:
    y_train = np.asarray(y_train, dtype=float)
    y_test = np.asarray(y_test, dtype=float)
    pred_train = np.atleast_2d(model.predict(X_train))
    pred_test = np.atleast_2d(model.predict(X_test))

    metrics = {
        "r2_train": float(r2_score(y_train, pred_train)),
        "r2_test": float(r2_score(y_test, pred_test)),
        "mae_angle": float(mean_absolute_error(y_test[:, 0], pred_test[:, 0])),
        "mae_load": float(mean_absolute_error(y_test[:, 1], pred_test[:, 1])),
        "rmse_angle": _rmse(y_test[:, 0], pred_test[:, 0]),
        "rmse_load": _rmse(y_test[:, 1], pred_test[:, 1]),
        "n_rows": int(len(y_train) + len(y_test)),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }
    angle_err = angular_error(y_test[:, 0], pred_test[:, 0])
    load_err = pred_test[:, 1] - y_test[:, 1]
    metrics.update({
        # Per target, because a model can look acceptable in aggregate while
        # recovering load well and angle poorly -- the common failure here,
        # since load reaches R2 ~0.999 and angle is the hard target.
        "r2_angle": float(r2_score(y_test[:, 0], pred_test[:, 0])),
        "r2_load": float(r2_score(y_test[:, 1], pred_test[:, 1])),
        "max_err_angle": float(np.max(np.abs(angle_err))),
        "max_err_load": float(np.max(np.abs(load_err))),
    })
    plot_data = {
        "actual_angle": y_test[:, 0].tolist(),
        "predicted_angle": pred_test[:, 0].tolist(),
        "actual_load": y_test[:, 1].tolist(),
        "predicted_load": pred_test[:, 1].tolist(),
        "residual_angle": (-angle_err).tolist(),
        "residual_load": (y_test[:, 1] - pred_test[:, 1]).tolist(),
    }
    return Diagnostics(metrics=metrics, plot_data=plot_data)
