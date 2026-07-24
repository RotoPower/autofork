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


def test_train_then_predict_flow(qtbot):
    w = IterationWorker()
    with qtbot.waitSignal(w.matrix_ready, timeout=5000):
        w.generate_matrix(env(), [100.0] * 10, seed=1)
    with qtbot.waitSignal(w.trained, timeout=20000) as tb:
        w.train("sklearn-placeholder", 1, {})
    metrics, diagnostics = tb.args
    assert "r2_test" in metrics
    with qtbot.waitSignal(w.predicted, timeout=5000) as pb:
        w.predict([100.0] * 10)
    rec = pb.args[0]
    assert hasattr(rec, "angle")


def test_train_before_matrix_emits_failed(qtbot):
    w = IterationWorker()
    with qtbot.waitSignal(w.failed, timeout=5000) as blocker:
        w.train("sklearn-placeholder", 1, {})
    message, field = blocker.args
    assert field == "matrix"


def test_train_hybrid_tier(qtbot):
    w = IterationWorker()
    with qtbot.waitSignal(w.matrix_ready, timeout=5000):
        w.generate_matrix(env(), [100.0] * 10, seed=1)
    with qtbot.waitSignal(w.trained, timeout=30000) as tb:
        w.train("hybrid-mlp-cnn", 1, {"epochs": 5, "lr": 0.05})
    metrics, _ = tb.args
    assert metrics["model_tier"] == "hybrid-mlp-cnn"
