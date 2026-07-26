import numpy as np
import pytest
from autofork.core.envelope import Envelope
from autofork.workers.iteration_worker import IterationWorker


def env():
    return Envelope(angle_min=30, angle_max=90, angle_inc=10,
                   load_min=0, load_max=100, load_inc=20)  # 7 x 6 = 42 rows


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
    model = make_regressor("sklearn-placeholder", seed=42, max_iter=200)
    X_train, _, y_train, _ = split_matrix(worker.matrix, seed=42)
    model.fit(X_train, y_train)
    worker.set_model(model)
    worker.predict(target)

    assert worker.model is model
    assert len(predictions) == 1
