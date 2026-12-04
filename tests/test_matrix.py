# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
import pandas as pd
from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix, MATRIX_COLUMNS, SG_COLUMNS
from autofork.core.strain import LOAD_REF, NOISE_FRAC


def make_env():
    return Envelope(angle_min=30, angle_max=50, angle_inc=10,
                   load_min=0, load_max=20, load_inc=10)  # 3 x 3 = 9 nodes


def test_matrix_columns_and_shape():
    env = make_env()
    target = [100.0] * 10
    df = build_matrix(env, target, seed=1)
    assert list(df.columns) == MATRIX_COLUMNS
    assert len(df) == 9
    assert df["index"].tolist() == list(range(9))


def test_matrix_sg_columns_present():
    assert SG_COLUMNS == [f"SG{k}" for k in range(1, 11)]


def test_same_seed_reproduces_matrix():
    env = make_env()
    target = [80.0] * 10
    a = build_matrix(env, target, seed=99)
    b = build_matrix(env, target, seed=99)
    pd.testing.assert_frame_equal(a, b)


def test_strain_scales_with_load_up_to_the_reference():
    """Readings are non-negative and scale with load / LOAD_REF, not capped at the
    target: a node at twice the reference load reads a bit under twice the target,
    since the preload blend takes a slice of the applied term.
    """
    env = make_env()
    target = [50.0] * 10
    df = build_matrix(env, target, seed=3)
    sg = df[SG_COLUMNS].to_numpy()
    assert (sg >= 0).all()
    ceiling = 50.0 * (env.load_max / LOAD_REF) * (1 + 4 * NOISE_FRAC)
    assert (sg <= ceiling).all()
    at_zero_load = df[df["load"] == 0][SG_COLUMNS].to_numpy()
    assert (at_zero_load > 0).all()
    assert df[df["load"] == 20]["SG1"].mean() > df[df["load"] == 10]["SG1"].mean()


def full_env():
    """The default envelope from the UI -- 13 angles x 6 loads = 78 rows."""
    return Envelope(angle_min=30, angle_max=150, angle_inc=10,
                    load_min=0, load_max=100, load_inc=20)


def test_matrix_has_no_all_zero_rows():
    """Regression: load = 0 used to collapse every gauge to exact zero, giving
    13 of 78 rows with SG1..SG10 all zero."""
    df = build_matrix(full_env(), [100.0] * 10, seed=42)
    sg = df[SG_COLUMNS].to_numpy()
    assert not (sg == 0).all(axis=1).any()


def test_zero_load_rows_differ_per_angle():
    """Regression: the 13 load = 0 rows shared ONE feature vector but carried 13
    different angle labels -- mutually contradictory training data."""
    df = build_matrix(full_env(), [100.0] * 10, seed=42)
    at_zero = df[df["load"] == 0][SG_COLUMNS].round(6).drop_duplicates()
    assert len(at_zero) == 13
