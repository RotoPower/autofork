# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from autofork.core.diagnostics import compute_diagnostics, Diagnostics


class LinearStub:
    """Predicts y = X[:, :2] exactly for a controllable error."""
    def fit(self, X, y):
        self._noise = 0.0
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, :2]


def test_metrics_keys_present():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, size=(20, 10))
    y = X[:, :2]
    model = LinearStub(); model.fit(X, y)
    d = compute_diagnostics(model, X, X, y, y)
    assert isinstance(d, Diagnostics)
    for key in ("r2_train", "r2_test", "mae_angle", "mae_load",
               "rmse_angle", "rmse_load", "n_rows", "n_train", "n_test",
               "r2_angle", "r2_load", "max_err_angle", "max_err_load"):
        assert key in d.metrics


def test_perfect_prediction_zero_error():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 10, size=(20, 10))
    y = X[:, :2]
    model = LinearStub(); model.fit(X, y)
    d = compute_diagnostics(model, X, X, y, y)
    assert d.metrics["mae_angle"] < 1e-9
    assert d.metrics["mae_load"] < 1e-9


def test_plot_data_lengths_match_test_set():
    rng = np.random.default_rng(2)
    Xtr = rng.uniform(0, 10, size=(15, 10))
    Xte = rng.uniform(0, 10, size=(5, 10))
    ytr = Xtr[:, :2]; yte = Xte[:, :2]
    model = LinearStub(); model.fit(Xtr, ytr)
    d = compute_diagnostics(model, Xtr, Xte, ytr, yte)
    assert len(d.plot_data["actual_angle"]) == 5
    assert len(d.plot_data["predicted_load"]) == 5
    assert len(d.plot_data["residual_angle"]) == 5


def test_max_error_is_the_worst_row_not_the_mean():
    """One bad row must show up. MAE averages it away; max error is what tells
    an engineer the worst case the recommendation could land on."""
    X = np.zeros((5, 10))
    y = np.array([[10.0, 1.0]] * 5)
    pred = y.copy()
    pred[2, 0] = 40.0                      # one row 30 degrees off

    class Stub:
        def predict(self, X):
            return pred[: len(X)]

    d = compute_diagnostics(Stub(), X, X, y, y)
    assert d.metrics["max_err_angle"] == pytest.approx(30.0)
    assert d.metrics["mae_angle"] == pytest.approx(6.0)


def test_angular_error_wraps():
    """359 deg predicted against 1 deg true is a 2 deg error, not 358. The
    envelope does not wrap today; this keeps the metric correct if one ever does.
    """
    from autofork.core.diagnostics import angular_error
    err = angular_error(np.array([1.0]), np.array([359.0]))
    assert abs(err[0]) == pytest.approx(2.0)
