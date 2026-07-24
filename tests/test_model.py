import numpy as np
import pandas as pd
from autofork.core.matrix import SG_COLUMNS, MATRIX_COLUMNS
from autofork.core.model import SklearnPlaceholder, split_matrix, MODEL_TIER


def fake_matrix(n=40):
    rng = np.random.default_rng(0)
    sg = rng.uniform(0, 100, size=(n, 10))
    angle = sg[:, 0] * 1.5 + 10
    load = sg[:, 1] * 0.8 + 5
    data = np.column_stack([np.arange(n), angle, load, sg])
    return pd.DataFrame(data, columns=MATRIX_COLUMNS)


def test_split_shapes():
    df = fake_matrix(50)
    Xtr, Xte, ytr, yte = split_matrix(df, test_size=0.2, seed=1)
    assert Xtr.shape[1] == 10
    assert ytr.shape[1] == 2
    assert len(Xtr) + len(Xte) == 50


def test_fit_predict_round_trip_shape():
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    model = SklearnPlaceholder()
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    assert pred.shape == (len(Xte), 2)


def test_predict_single_row():
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    model = SklearnPlaceholder()
    model.fit(Xtr, ytr)
    one = model.predict(Xte[:1])
    assert one.shape == (1, 2)


def test_model_tier_constant():
    assert MODEL_TIER == "sklearn-placeholder"


def test_sklearn_save_load_round_trip(tmp_path):
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    m = SklearnPlaceholder(); m.fit(Xtr, ytr)
    m.save(tmp_path)
    assert (tmp_path / "model.joblib").exists()
    reloaded = SklearnPlaceholder.load(tmp_path)
    np.testing.assert_allclose(m.predict(Xte[:5]), reloaded.predict(Xte[:5]))
