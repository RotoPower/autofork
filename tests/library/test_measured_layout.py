# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""Bench data in its own layout: any gauge count, a max and a min per gauge.

The fixture mirrors the first real bench export — `load_angle`, `target_load`,
then `la1_max, la1_min, ...` — with invented values: 11 angle levels by 6 load
levels, readings linear in both settings plus noise, minima mostly negative.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import autofork
from autofork.core.errors import MatrixError
from autofork.core.matrix import SG_COLUMNS
from autofork.core.matrix_import import parse_frame
from autofork.core.strain import TargetError

ANGLES = range(-12, 19, 3)
LOADS = range(50, 101, 10)
ENVELOPE = autofork.Envelope(-12.0, 18.0, 3.0, 50.0, 100.0, 10.0)


def bench_frame(n_gauges: int = 6, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for angle in ANGLES:
        for load in LOADS:
            row = {"load_angle": angle, "target_load": load}
            for k in range(1, n_gauges + 1):
                tilt = np.cos(k) * angle * 2.0
                row[f"la{k}_max"] = 10.0 * k + 0.6 * load + tilt + rng.normal(0, 1.5)
                row[f"la{k}_min"] = -5.0 * k - 0.5 * load + tilt + rng.normal(0, 1.5)
            rows.append(row)
    return pd.DataFrame(rows)


def feature_names(n_gauges: int = 6) -> list[str]:
    return [f"la{k}_{end}" for k in range(1, n_gauges + 1) for end in ("max", "min")]


@pytest.fixture(scope="module")
def matrix() -> autofork.Matrix:
    return autofork.Matrix.from_dataframe(bench_frame(), source="measured")


@pytest.fixture(scope="module")
def trained(matrix):
    return autofork.train(matrix, seed=0)


def test_bench_layout_is_read_with_its_own_columns(matrix):
    assert list(matrix.features) == feature_names()
    assert list(matrix.data.columns) == ["index", "angle", "load", *feature_names()]
    assert len(matrix) == 66
    assert (matrix.data[[n for n in feature_names() if n.endswith("_min")]] < 0).any().any()
    assert matrix.envelope.angle_min == -12.0 and matrix.envelope.angle_inc == 3.0
    assert matrix.envelope.load_max == 100.0 and matrix.envelope.load_inc == 10.0


def test_file_round_trip_keeps_the_layout(tmp_path, matrix):
    path = tmp_path / "bench.xlsx"
    bench_frame().to_excel(path, index=False)
    loaded = autofork.load_matrix(path)
    assert loaded.features == matrix.features
    assert loaded.data_hash == matrix.data_hash


def test_sg_layout_hash_ignores_column_names():
    env = autofork.Envelope(0.0, 60.0, 5.0, 0.0, 10.0, 2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sg = autofork.generate_matrix(env, [100.0] * 10, seed=1)
    renamed = sg.data.rename(columns={c: f"g{i}" for i, c in enumerate(SG_COLUMNS, 1)})
    other = autofork.Matrix.from_dataframe(renamed, source="synthetic")
    assert list(sg.features) == SG_COLUMNS
    # Same numbers under other names are other data; SG hashes predate names.
    assert other.data_hash != sg.data_hash


def test_train_beats_the_baseline_and_records_the_columns(trained):
    assert trained.model.meta.features == feature_names()
    assert trained.metrics["r2_angle"] > 0.8
    assert trained.metrics["r2_load"] > 0.8
    assert trained.verdict.beats_baseline


def test_recommend_takes_a_list_or_a_mapping(trained, matrix):
    row = matrix.data.iloc[40]
    as_list = [float(row[name]) for name in feature_names()]
    as_dict = {name.upper(): float(row[name]) for name in reversed(feature_names())}
    by_list = autofork.recommend(trained.model, as_list, ENVELOPE)
    by_dict = autofork.recommend(trained.model, as_dict, ENVELOPE)
    assert (by_list.raw_angle, by_list.raw_load) == (by_dict.raw_angle, by_dict.raw_load)
    assert by_list.out_of_range == []
    assert abs(by_list.raw_angle - row["angle"]) < 6.0
    assert abs(by_list.raw_load - row["load"]) < 15.0


def test_out_of_range_names_the_bench_column(trained, matrix):
    row = matrix.data.iloc[40]
    target = {name: float(row[name]) for name in feature_names()}
    target["la3_min"] = -609.0
    rec = autofork.recommend(trained.model, target, ENVELOPE)
    assert rec.out_of_range == ["la3_min"]


def test_mapping_missing_a_column_names_it(trained, matrix):
    row = matrix.data.iloc[0]
    target = {name: float(row[name]) for name in feature_names() if name != "la4_max"}
    with pytest.raises(TargetError) as err:
        autofork.recommend(trained.model, target, ENVELOPE)
    assert err.value.field == "la4_max"


def test_mapping_extra_column_is_ignored_with_a_warning(trained, matrix):
    row = matrix.data.iloc[0]
    target = {name: float(row[name]) for name in feature_names()}
    with pytest.warns(UserWarning, match="la9_max"):
        rec = autofork.recommend(trained.model, {**target, "la9_max": 1.0}, ENVELOPE)
    assert rec == autofork.recommend(trained.model, target, ENVELOPE)


def test_wrong_length_list_is_rejected(trained):
    with pytest.raises(TargetError):
        autofork.recommend(trained.model, [1.0] * 10, ENVELOPE)
    with pytest.raises(ValueError):
        trained.model.predict([[1.0] * 10])


def test_save_and_load_keep_the_columns(tmp_path, trained, matrix):
    autofork.save_model(trained.model, tmp_path / "m", include_training_data=True)
    loaded = autofork.load_model(tmp_path / "m")
    assert loaded.meta.features == feature_names()
    assert loaded.training_data is not None
    assert loaded.training_data.data_hash == matrix.data_hash
    X = matrix.data[feature_names()].to_numpy()[:5]
    np.testing.assert_allclose(loaded.predict(X), trained.model.predict(X))


def test_mixed_gauge_counts_keep_only_shared_gauges():
    six, eight = bench_frame(6, seed=1), bench_frame(8, seed=2)
    both = pd.concat([six, eight], ignore_index=True)
    merged = autofork.Matrix.from_dataframe(both, source="measured")
    assert list(merged.features) == feature_names(6)
    assert len(merged) == 132
    dropped = [w for w in merged.warnings if "dropped" in w]
    assert len(dropped) == 4
    assert any("la7_max" in w and "66 of 132" in w for w in dropped)


def test_fewer_than_two_shared_gauges_is_an_error():
    frame = bench_frame(2)
    frame.loc[0, ["la1_min", "la2_max", "la2_min"]] = np.nan
    with pytest.raises(MatrixError, match="at least 2"):
        autofork.Matrix.from_dataframe(frame, source="measured")


def test_text_in_a_gauge_cell_is_still_an_error():
    frame = bench_frame().astype(object)
    frame.loc[3, "la2_min"] = "n/a"
    with pytest.raises(MatrixError, match="row 5, column la2_min"):
        autofork.Matrix.from_dataframe(frame, source="measured")


def test_narrow_matrix_caps_the_component_sweep():
    frame = bench_frame(2)
    result = autofork.train(
        autofork.Matrix.from_dataframe(frame, source="measured"), seed=0
    )
    assert result.model.regressor.n_max_ == 4


def test_finetune_refuses_new_data_missing_a_model_column(trained):
    fewer = autofork.Matrix.from_dataframe(bench_frame(5, seed=3), source="measured")
    with pytest.raises(MatrixError, match="la6_max, la6_min"):
        autofork.finetune(trained.model, fewer)


def test_finetune_uses_only_the_model_columns_of_wider_new_data(trained):
    wider = autofork.Matrix.from_dataframe(bench_frame(8, seed=3), source="measured")
    result = autofork.finetune(trained.model, wider)
    assert result.model.meta.features == feature_names(6)


def test_desktop_layout_rejects_bench_columns_by_name():
    result = parse_frame(bench_frame())
    assert result.df is None
    assert any("Python library only" in issue.message for issue in result.errors)


def test_hybrid_follows_the_matrix_width(matrix):
    pytest.importorskip("torch")
    from autofork.core.hyperparams import n_params

    result = autofork.train(matrix, tier="hybrid-mlp-cnn", seed=0, epochs=50)
    net = result.model.regressor._net
    assert net.n_features == 12
    counted = sum(p.numel() for p in net.parameters())
    hp = result.model.meta.hyperparameters
    assert n_params("hybrid-mlp-cnn", hp, n_features=12) == counted
    assert n_params("hybrid-mlp-cnn", hp) != counted
    assert result.model.predict(matrix.data[feature_names()].to_numpy()[:3]).shape == (3, 2)


def test_hybrid_survives_pooling_on_a_narrow_matrix():
    pytest.importorskip("torch")
    import torch

    from autofork.core.model_hybrid import _Net

    net = _Net(n_features=4, n_conv_layers=3, pooling="max2")
    assert net(torch.zeros(5, 4)).shape == (5, 2)
