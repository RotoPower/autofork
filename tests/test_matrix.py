import pandas as pd
from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix, MATRIX_COLUMNS, SG_COLUMNS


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


def test_strain_within_target_bounds():
    env = make_env()
    target = [50.0] * 10
    df = build_matrix(env, target, seed=3)
    sg = df[SG_COLUMNS].to_numpy()
    assert (sg >= 0).all()
    assert (sg <= 50.0).all()
