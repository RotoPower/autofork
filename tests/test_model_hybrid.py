import numpy as np
import pandas as pd
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.model_hybrid import HybridMLPCNN, SG_GRID_SHAPE, HYBRID_TIER
from autofork.core.model import Regressor


def fake_matrix(n=60):
    rng = np.random.default_rng(0)
    sg = rng.uniform(0, 100, size=(n, 10))
    angle = sg[:, 0] * 1.5 + 10
    load = sg[:, 1] * 0.8 + 5
    data = np.column_stack([np.arange(n), angle, load, sg])
    return pd.DataFrame(data, columns=MATRIX_COLUMNS)


def Xy(df):
    X = df[[f"SG{k}" for k in range(1, 11)]].to_numpy(dtype=float)
    y = df[["angle", "load"]].to_numpy(dtype=float)
    return X, y


def test_grid_shape_constant():
    assert SG_GRID_SHAPE == (2, 5)
    assert SG_GRID_SHAPE[0] * SG_GRID_SHAPE[1] == 10


def test_tier_attribute():
    m = HybridMLPCNN(seed=0, epochs=5)
    assert m.tier == HYBRID_TIER


def test_is_regressor_protocol():
    assert isinstance(HybridMLPCNN(seed=0, epochs=5), Regressor)


def test_fit_predict_shape():
    X, y = Xy(fake_matrix(60))
    m = HybridMLPCNN(seed=0, epochs=5)
    m.fit(X, y)
    pred = m.predict(X[:8])
    assert pred.shape == (8, 2)


def test_seed_reproducible():
    X, y = Xy(fake_matrix(60))
    m1 = HybridMLPCNN(seed=7, epochs=5); m1.fit(X, y)
    m2 = HybridMLPCNN(seed=7, epochs=5); m2.fit(X, y)
    np.testing.assert_allclose(m1.predict(X[:5]), m2.predict(X[:5]), rtol=1e-5, atol=1e-5)


def test_hybrid_save_load_round_trip(tmp_path):
    X, y = Xy(fake_matrix(60))
    m = HybridMLPCNN(seed=3, epochs=5); m.fit(X, y)
    m.save(tmp_path)
    assert (tmp_path / "model.pt").exists()
    assert (tmp_path / "model_arch.json").exists()
    reloaded = HybridMLPCNN.load(tmp_path)
    np.testing.assert_allclose(m.predict(X[:5]), reloaded.predict(X[:5]), rtol=1e-5, atol=1e-5)
