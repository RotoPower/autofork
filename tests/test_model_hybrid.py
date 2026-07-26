import json

import numpy as np
import pandas as pd
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.model_hybrid import HybridMLPCNN, SG_GRID_SHAPE, HYBRID_TIER
from autofork.core.model import Regressor
from autofork.core.training import EpochUpdate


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


def test_defaults_match_the_spec():
    model = HybridMLPCNN(seed=0)
    assert model.batch_size == 64
    assert model.weight_decay == 1e-5
    assert model.epochs == 200


def test_on_epoch_receives_one_update_per_epoch():
    X, y = Xy(fake_matrix(120))
    seen: list[EpochUpdate] = []
    model = HybridMLPCNN(seed=0, epochs=6)
    model.fit(X, y, on_epoch=lambda update: (seen.append(update), True)[1])
    assert [u.epoch for u in seen] == [1, 2, 3, 4, 5, 6]
    assert all(u.val_loss is not None for u in seen)
    assert all(u.lr > 0 for u in seen)


def test_on_epoch_returning_false_stops_training():
    X, y = Xy(fake_matrix(120))
    seen: list[EpochUpdate] = []

    def stop_after_three(update):
        seen.append(update)
        return len(seen) < 3

    model = HybridMLPCNN(seed=0, epochs=100)
    model.fit(X, y, on_epoch=stop_after_three)
    assert len(seen) == 3
    assert model.predict(X[:4]).shape == (4, 2)


def test_fit_without_callback_still_works():
    X, y = Xy(fake_matrix(120))
    model = HybridMLPCNN(seed=0, epochs=5)
    model.fit(X, y)
    assert model.predict(X[:4]).shape == (4, 2)


def test_early_stopping_reports_before_the_epoch_limit():
    """A flat target converges fast; the run must stop short of the limit."""
    X, y = Xy(fake_matrix(120))
    seen: list[EpochUpdate] = []
    model = HybridMLPCNN(seed=0, epochs=500, lr=0.05)
    model.fit(X, y, on_epoch=lambda update: (seen.append(update), True)[1])
    assert seen[-1].epoch < 500


def test_save_records_the_new_hyperparameters(tmp_path):
    X, y = Xy(fake_matrix(60))
    model = HybridMLPCNN(seed=3, epochs=5, batch_size=16, weight_decay=1e-4)
    model.fit(X, y)
    model.save(tmp_path)
    config = json.loads((tmp_path / "model_arch.json").read_text(encoding="utf-8"))
    assert config["batch_size"] == 16
    assert config["weight_decay"] == 1e-4
    reloaded = HybridMLPCNN.load(tmp_path)
    assert reloaded.batch_size == 16
    np.testing.assert_allclose(
        model.predict(X[:5]), reloaded.predict(X[:5]), rtol=1e-5, atol=1e-5
    )


def test_load_tolerates_an_archive_without_the_new_keys(tmp_path):
    """Runs saved before this change must still load."""
    X, y = Xy(fake_matrix(60))
    model = HybridMLPCNN(seed=3, epochs=5)
    model.fit(X, y)
    model.save(tmp_path)
    path = tmp_path / "model_arch.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    del config["batch_size"], config["weight_decay"]
    path.write_text(json.dumps(config), encoding="utf-8")
    reloaded = HybridMLPCNN.load(tmp_path)
    assert reloaded.batch_size == 64
