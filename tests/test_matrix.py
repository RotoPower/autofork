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
    """Readings are non-negative and scale with load / LOAD_REF, not capped at
    the target: a node at twice the reference load reads about twice the target.
    """
    env = make_env()
    target = [50.0] * 10
    df = build_matrix(env, target, seed=3)
    sg = df[SG_COLUMNS].to_numpy()
    assert (sg >= 0).all()
    ceiling = 50.0 * (env.load_max / LOAD_REF) * (1 + 4 * NOISE_FRAC)
    assert (sg <= ceiling).all()
    at_zero_load = df[df["load"] == 0][SG_COLUMNS].to_numpy()
    assert (at_zero_load == 0).all()
    assert df[df["load"] == 20]["SG1"].mean() > df[df["load"] == 10]["SG1"].mean()
