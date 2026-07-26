import numpy as np
import pandas as pd
import pytest
from autofork.core.matrix import SG_COLUMNS, MATRIX_COLUMNS
from autofork.core.model import (
    CHUNK_EPOCHS,
    SklearnPlaceholder,
    split_matrix,
    MODEL_TIER,
    make_regressor,
    MODEL_TIERS,
)
from autofork.core.model_hybrid import HybridMLPCNN, HYBRID_TIER
from autofork.core.training import EpochUpdate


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


def test_factory_sklearn():
    m = make_regressor("sklearn-placeholder", seed=1)
    assert isinstance(m, SklearnPlaceholder)


def test_factory_hybrid_passes_hyperparams():
    m = make_regressor(HYBRID_TIER, seed=1, epochs=5, lr=0.02)
    assert isinstance(m, HybridMLPCNN)
    assert m.epochs == 5 and m.lr == 0.02


def test_factory_sklearn_ignores_extra_hyperparams():
    m = make_regressor("sklearn-placeholder", seed=1, epochs=5, lr=0.02)
    assert isinstance(m, SklearnPlaceholder)


def test_factory_unknown_tier_raises():
    with pytest.raises(ValueError):
        make_regressor("nope", seed=1)


def test_model_tiers_registry():
    assert set(MODEL_TIERS) == {"sklearn-placeholder", "hybrid-mlp-cnn"}


def test_fit_accepts_hyperparameters():
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    model = SklearnPlaceholder(seed=1, hidden_layer_sizes=(32, 16), max_iter=200)
    model.fit(Xtr, ytr)
    assert model.predict(Xte).shape == (len(Xte), 2)


def test_on_epoch_receives_updates():
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    seen: list[EpochUpdate] = []
    model = SklearnPlaceholder(seed=1, max_iter=200)
    model.fit(Xtr, ytr, on_epoch=lambda update: (seen.append(update), True)[1])
    assert seen
    assert all(isinstance(update, EpochUpdate) for update in seen)
    assert seen[0].epoch == CHUNK_EPOCHS
    assert [u.epoch for u in seen] == sorted(u.epoch for u in seen)
    assert all(u.val_loss is not None for u in seen)


def test_on_epoch_returning_false_stops_training():
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    seen: list[EpochUpdate] = []

    def stop_after_two(update):
        seen.append(update)
        return len(seen) < 2

    model = SklearnPlaceholder(seed=1, max_iter=1000)
    model.fit(Xtr, ytr, on_epoch=stop_after_two)
    assert len(seen) == 2
    assert model.predict(Xte).shape == (len(Xte), 2)


def test_fit_without_callback_still_works():
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    model = SklearnPlaceholder(seed=1, max_iter=200)
    model.fit(Xtr, ytr)
    assert model.predict(Xte).shape == (len(Xte), 2)


def test_never_exceeds_max_iter():
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    seen: list[EpochUpdate] = []
    model = SklearnPlaceholder(seed=1, max_iter=20)
    model.fit(Xtr, ytr, on_epoch=lambda update: (seen.append(update), True)[1])
    assert seen[-1].epoch <= 20


def test_fit_is_reproducible_under_the_same_seed():
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    a = SklearnPlaceholder(seed=5, max_iter=200); a.fit(Xtr, ytr)
    b = SklearnPlaceholder(seed=5, max_iter=200); b.fit(Xtr, ytr)
    np.testing.assert_allclose(a.predict(Xte[:5]), b.predict(Xte[:5]))
