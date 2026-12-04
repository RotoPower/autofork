# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pandas as pd
import pytest
from autofork.core.envelope import Envelope
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.workers.iteration_worker import IterationWorker


def env():
    return Envelope(angle_min=30, angle_max=90, angle_inc=10,
                   load_min=0, load_max=100, load_inc=20)  # 7 x 6 = 42 rows


def import_file(tmp_path, name="bench.csv"):
    rows = []
    for i, (a, l) in enumerate((a, l) for a in (30, 40, 50, 60) for l in (0, 20, 40)):
        rows.append([i, a, l, *[100.0 + i] * 10])
    path = tmp_path / name
    pd.DataFrame(rows, columns=MATRIX_COLUMNS).to_csv(path, index=False)
    return path


def test_generate_matrix_emits_matrix_ready(qtbot):
    w = IterationWorker()
    with qtbot.waitSignal(w.matrix_ready, timeout=5000) as blocker:
        w.generate_matrix(env(), [100.0] * 10, seed=1)
    df = blocker.args[0]
    assert len(df) == 42


def test_invalid_target_emits_failed(qtbot):
    w = IterationWorker()
    with qtbot.waitSignal(w.failed, timeout=5000) as blocker:
        w.generate_matrix(env(), [1.0] * 9, seed=1)  # wrong length
    message, field = blocker.args
    assert field == "SG10"


def test_worker_no_longer_trains():
    """Training moved to TrainingWorker; this worker only sweeps and predicts."""
    worker = IterationWorker()
    assert not hasattr(worker, "train")
    assert not hasattr(worker, "trained")


def test_import_matrix_emits_import_ready_and_leaves_state_untouched(
    qtbot, tmp_path
):
    w = IterationWorker()
    w.generate_matrix(env(), [100.0] * 10, seed=1)
    active = w.matrix

    with qtbot.waitSignal(w.import_ready, timeout=5000) as blocker:
        w.import_matrix(str(import_file(tmp_path)))

    result = blocker.args[0]
    assert len(result.df) == 12
    # Parsing must not adopt: a cancelled preview keeps the active matrix.
    assert w.matrix is active


def test_import_matrix_bad_file_emits_failed(qtbot, tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text("angle,load\n30,0\n", encoding="utf-8")
    w = IterationWorker()

    with qtbot.waitSignal(w.failed, timeout=5000) as blocker:
        w.import_matrix(str(path))

    message, _field = blocker.args
    assert "missing required column" in message
    assert w.matrix is None


def test_adopt_matrix_sets_state_clears_model_and_emits(qtbot, tmp_path):
    from autofork.core.matrix_import import load_matrix_file

    w = IterationWorker()
    w.generate_matrix(env(), [100.0] * 10, seed=1)
    w.set_model(object())
    result = load_matrix_file(import_file(tmp_path))

    with qtbot.waitSignal(w.matrix_adopted, timeout=5000) as blocker:
        w.adopt_matrix(result.df, result.envelope_guess)

    assert blocker.args[0] is result.df
    assert w.matrix is result.df
    assert w.model is None
    assert w._envelope is result.envelope_guess


def test_set_model_enables_prediction():
    from autofork.core.envelope import Envelope
    from autofork.core.model import make_regressor, split_matrix

    worker = IterationWorker()
    env = Envelope(
        angle_min=0, angle_max=10, angle_inc=1, load_min=1, load_max=5, load_inc=0.5
    )
    target = [100.0] * 10
    predictions = []
    worker.predicted.connect(predictions.append)

    worker.generate_matrix(env, target, 42)
    model = make_regressor("pcr", seed=42, n_components=3)
    X_train, _, y_train, _ = split_matrix(worker.matrix, seed=42)
    model.fit(X_train, y_train)
    worker.set_model(model)
    worker.predict(target)

    assert worker.model is model
    assert len(predictions) == 1
