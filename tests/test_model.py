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
    assert set(MODEL_TIERS) == {"pcr", "sklearn-placeholder", "hybrid-mlp-cnn"}


def test_pcr_is_the_first_registered_tier():
    """The model panel builds its combo in declaration order, so first is the
    default the engineer sees."""
    assert next(iter(MODEL_TIERS)) == "pcr"


def test_factory_pcr():
    from autofork.core.model_pcr import PCRRegressor

    m = make_regressor("pcr", seed=1, n_components=3)
    assert isinstance(m, PCRRegressor)
    assert m.n_components == 3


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


from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix


def grid_matrix():
    """The default envelope -- 13 angle levels x 6 load levels = 78 rows."""
    return build_matrix(Envelope(30, 150, 10, 0, 100, 20), [100.0] * 10, seed=42)


def test_split_holds_out_whole_angle_levels():
    """No angle level may appear on both sides: that is the leak the random
    split allowed, where a held-out row kept its neighbours in training."""
    df = grid_matrix()
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    train_angles = set(ytr[:, 0])
    test_angles = set(yte[:, 0])
    assert train_angles & test_angles == set()


def test_split_holds_out_at_least_two_angle_levels():
    """One held-out level leaves y_angle constant in test, and r2_score then
    returns 0.0 for any imperfect prediction regardless of model quality."""
    df = grid_matrix()
    _, _, _, yte = split_matrix(df, seed=1)
    assert len(set(yte[:, 0])) >= 2


def test_split_keeps_every_load_level_on_both_sides():
    """Grouping by angle must not disturb the load axis -- if a load level were
    held out entirely, r2_load would degenerate the same way."""
    df = grid_matrix()
    _, _, ytr, yte = split_matrix(df, seed=1)
    assert set(ytr[:, 1]) == set(df["load"])
    assert set(yte[:, 1]) == set(df["load"])


def test_split_is_seeded():
    """NFR-2: same seed, same held-out levels."""
    df = grid_matrix()
    a = split_matrix(df, seed=7)[3][:, 0]
    b = split_matrix(df, seed=7)[3][:, 0]
    assert set(a) == set(b)
    other = split_matrix(df, seed=8)[3][:, 0]
    assert set(a) != set(other) or len(set(a)) == 0
