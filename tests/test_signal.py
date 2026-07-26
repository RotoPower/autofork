"""The matrix must carry a learnable relationship, not noise (spec section 1)."""
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score

from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix
from autofork.core.model import SklearnPlaceholder, split_matrix


def _grid_and_split():
    env = Envelope(
        angle_min=0, angle_max=30, angle_inc=1,
        load_min=0, load_max=10, load_inc=0.5,
    )
    target = [100.0 * (k + 1) for k in range(10)]
    df = build_matrix(env, target, seed=42)
    return df, split_matrix(df, seed=42)


def test_matrix_has_learnable_signal():
    df, (X_train, X_test, y_train, y_test) = _grid_and_split()
    assert len(df) == 651
    model = SklearnPlaceholder(seed=42)
    model.fit(X_train, y_train)
    assert r2_score(y_test, model.predict(X_test)) > 0.8


def test_model_beats_the_mean_baseline():
    _, (X_train, X_test, y_train, y_test) = _grid_and_split()
    dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
    baseline = r2_score(y_test, dummy.predict(X_test))
    model = SklearnPlaceholder(seed=42)
    model.fit(X_train, y_train)
    assert r2_score(y_test, model.predict(X_test)) > baseline + 0.5


def test_matrix_is_reproducible_under_the_same_seed():
    env = Envelope(
        angle_min=0, angle_max=10, angle_inc=2,
        load_min=1, load_max=5, load_inc=1,
    )
    target = [50.0] * 10
    a = build_matrix(env, target, seed=7)
    b = build_matrix(env, target, seed=7)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy())
