# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import pandas as pd
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.model_hybrid import HybridMLPCNN, HYBRID_TIER, N_FEATURES, _Net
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


def test_conv_branch_is_1d_over_the_gauges():
    """The ten gauges are a length-10 signal, not a 2x5 image.

    The Conv2d-over-a-synthetic-grid arrangement asserted an adjacency between
    SG1 and SG6 that nothing on the bench supports. `padding="same"` is what
    keeps the length at 10 for every kernel, so no (kernel, depth) pair can
    produce a zero-length tensor and crash a trial.
    """
    import torch
    from torch import nn

    convs = [m for m in _Net().modules() if isinstance(m, nn.Conv1d)]
    assert convs, "the conv branch must use Conv1d"
    assert not [m for m in _Net().modules() if isinstance(m, nn.Conv2d)]
    for kernel in (2, 3, 5):
        net = _Net(kernel_size=kernel, n_conv_layers=2, pooling="none")
        net.eval()
        with torch.no_grad():
            # Length survives the whole stack: flatten is channels x 10.
            length = net.cnn[:-1](torch.zeros(1, 1, N_FEATURES)).shape[-1]
        assert length == N_FEATURES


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


def test_defaults_come_from_the_schema():
    """The constructor holds no defaults of its own.

    `batch_size` was 64 here against 32 in the schema for as long as both
    existed; one source of truth is what stops that recurring.
    """
    from autofork.core.hyperparams import defaults_for

    spec = defaults_for(HYBRID_TIER)
    model = HybridMLPCNN(seed=0)
    assert model.batch_size == spec["batch_size"]
    assert model.weight_decay == spec["weight_decay"]
    assert model.epochs == spec["epochs"]
    assert model.lr == spec["lr"]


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


def test_save_records_every_hyperparameter(tmp_path):
    """The archive carries the whole dict, so load rebuilds the same graph."""
    X, y = Xy(fake_matrix(60))
    model = HybridMLPCNN(
        seed=3, epochs=5, batch_size=16, weight_decay=1e-4,
        n_conv_layers=2, conv_channels=8, mlp_units=32, branch_proj_dim=16,
    )
    model.fit(X, y)
    model.save(tmp_path)
    saved = json.loads((tmp_path / "model_arch.json").read_text(encoding="utf-8"))
    assert saved["hyperparams"] == model.hp
    reloaded = HybridMLPCNN.load(tmp_path)
    assert reloaded.batch_size == 16
    np.testing.assert_allclose(
        model.predict(X[:5]), reloaded.predict(X[:5]), rtol=1e-5, atol=1e-5
    )


def test_load_rejects_a_pre_conv1d_archive_by_name(tmp_path):
    """A Conv2d state_dict has no route into a Conv1d net.

    Fail by name rather than let `load_state_dict` raise a shape mismatch no
    engineer can act on. The run folder's matrix and metrics stay readable.
    """
    import pytest

    X, y = Xy(fake_matrix(60))
    model = HybridMLPCNN(seed=3, epochs=5)
    model.fit(X, y)
    model.save(tmp_path)
    path = tmp_path / "model_arch.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    del config["hyperparams"]
    config["grid_shape"] = [2, 5]
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="retrain"):
        HybridMLPCNN.load(tmp_path)
