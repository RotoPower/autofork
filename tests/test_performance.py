# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Spec section 2 acceptance criterion, as a regression guard.

The time ceiling is deliberately loose. It guards against a return to
full-batch training (16.8 s before this work, 2.3 s measured after); a bound at
the measured value would be flaky on slower hardware. R2 is the criterion that
must hold precisely.

Timing excludes a warm-up fit. torch registers its `foreach` optimizer ops
lazily on the first `Adam.step()`, which reads hundreds of files under
`torch/distributed/tensor/` — measured at 25-38 s with a cold OS file cache and
under 2 s once warm. That is torch's import cost, not this project's training
loop, and letting it into the measurement makes the test fail on the first run
of a fresh checkout while passing on every run after.
"""
import time

from sklearn.metrics import r2_score

from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix
from autofork.core.model import make_regressor, split_matrix
from autofork.core.training import assess_convergence, baseline_scores

FIT_TIME_CEILING_S = 8.0


def _split():
    env = Envelope(
        angle_min=0, angle_max=30, angle_inc=1,
        load_min=0, load_max=10, load_inc=0.5,
    )
    target = [100.0 * (k + 1) for k in range(10)]
    return split_matrix(build_matrix(env, target, seed=42), seed=42)


def _warm_up_torch(X_train, y_train):
    """Pay torch's lazy `foreach` op registration before anything is timed."""
    make_regressor("hybrid-mlp-cnn", seed=0, epochs=2).fit(X_train[:64], y_train[:64])


def test_hybrid_converges_fast_and_accurately():
    X_train, X_test, y_train, y_test = _split()
    _warm_up_torch(X_train, y_train)

    model = make_regressor("hybrid-mlp-cnn", seed=42)
    history = []
    started = time.perf_counter()
    model.fit(X_train, y_train, on_epoch=lambda u: (history.append(u), True)[1])
    elapsed = time.perf_counter() - started

    assert r2_score(y_test, model.predict(X_test)) >= 0.9
    assert elapsed < FIT_TIME_CEILING_S


def test_hybrid_run_is_judged_converged_and_beats_the_baseline():
    X_train, X_test, y_train, y_test = _split()
    model = make_regressor("hybrid-mlp-cnn", seed=42)
    history = []
    model.fit(X_train, y_train, on_epoch=lambda u: (history.append(u), True)[1])

    baseline = baseline_scores(X_train, y_train, X_test, y_test)
    beats = r2_score(y_test, model.predict(X_test)) > baseline["r2_test"]
    verdict = assess_convergence(history, max_epochs=200, beats_baseline=beats)

    assert verdict.beats_baseline is True
    assert verdict.state in {"converged", "plateau"}
    assert verdict.stopped_epoch < 200
