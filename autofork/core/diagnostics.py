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
    plot_data = {
        "actual_angle": y_test[:, 0].tolist(),
        "predicted_angle": pred_test[:, 0].tolist(),
        "actual_load": y_test[:, 1].tolist(),
        "predicted_load": pred_test[:, 1].tolist(),
        "residual_angle": (y_test[:, 0] - pred_test[:, 0]).tolist(),
        "residual_load": (y_test[:, 1] - pred_test[:, 1]).tolist(),
    }
    return Diagnostics(metrics=metrics, plot_data=plot_data)
