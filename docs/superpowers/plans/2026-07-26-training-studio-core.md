# Training Studio — Core Foundation (Phases A & B) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the matrix a learnable signal and make training fast, observable, and cancellable — the pure-Python foundation the Training Studio window is built on.

**Architecture:** Phase A replaces the body of `generate_strain()` (SEAM #1) with a synthetic strain-rosette function so the matrix stops being noise. Phase B adds a per-epoch callback to the `Regressor` protocol and two new pure-core modules (`core/training.py`, `core/hyperparams.py`), then rewrites both tiers' fit loops to own their validation split, patience, and epoch reporting. No Qt code changes; the existing Train button keeps working throughout and simply gets faster and accurate.

**Tech Stack:** Python 3.12, numpy, pandas, scikit-learn, PyTorch, pytest.

## Global Constraints

- **Source of truth:** `docs/superpowers/specs/2026-07-26-training-studio-design.md`. Section numbers below refer to it.
- **No new dependencies.** `pyproject.toml` must not change.
- **`core/` imports no Qt.** Everything in this plan is unit-testable without a `QApplication`.
- **SEAM #1 signature is locked:** `generate_strain(angle, load, target, rng)` — only the body changes.
- **NFR-2 (reproducibility):** same envelope + target + seed must reproduce the matrix, the model, and the recommendation. Every random draw goes through a seeded generator.
- **NFR-4 (field-level errors):** validation failures raise an exception carrying the offending field name.
- **PLACEHOLDER labelling stays.** The strain function is invented physics, not bench data. Do not remove or soften any PLACEHOLDER banner or note.
- **Test command:** `./.venv/Scripts/python.exe -m pytest`. The `python -m poetry run pytest` form documented in `CLAUDE.md` is broken in this environment (`No module named poetry.__main__`); do not use it.
- **Baseline:** 93 tests pass before this plan starts.
- **Import order:** never add a PySide6 import ahead of `autofork/import_bootstrap.py`. None of these tasks touch Qt.

---

## File Structure

| File | Responsibility | Task |
|---|---|---|
| `autofork/core/strain.py` | modify — synthetic rosette body for SEAM #1 | 1 |
| `autofork/core/training.py` | create — epoch contract, convergence verdict | 2 |
| `autofork/core/training.py` | extend — validation split, early stopper, baseline | 3 |
| `autofork/core/hyperparams.py` | create — per-tier schema and validation | 4 |
| `autofork/core/model.py` | modify — `Regressor` protocol, `SklearnPlaceholder` loop | 5 |
| `autofork/core/model_hybrid.py` | modify — mini-batch loop, scheduler, callback | 6 |
| `tests/test_strain.py` | modify — range assumption, signal test | 1 |
| `tests/test_training.py` | create | 2, 3 |
| `tests/test_hyperparams.py` | create | 4 |
| `tests/test_model.py` | extend | 5 |
| `tests/test_model_hybrid.py` | extend | 6 |
| `tests/test_performance.py` | create — section 2 acceptance criterion | 7 |

`core/model.py` imports `EpochUpdate` from `core/training.py`. The dependency runs
one way only — `core/training.py` imports nothing from `core/model.py` — so there
is no cycle. Task 2 must land before Task 5.

---

### Task 1: Synthetic strain function (Phase A)

Replaces the random stub with a deterministic rosette model so the matrix carries
signal. This task alone flips measured R² from −0.75 to +0.95 through the
**existing** Train button — no UI work is needed to observe it.

**Files:**
- Modify: `autofork/core/strain.py`
- Test: `tests/test_strain.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `generate_strain(angle, load, target, rng) -> list[float]` (signature
  unchanged); module constants `LOAD_REF: float`, `NOISE_FRAC: float`,
  `GAUGE_BEND: tuple[float, ...]`, `GAUGE_PHASE: tuple[float, ...]`.

- [ ] **Step 1: Replace the outdated range test and add the new behaviour tests**

`tests/test_strain.py` currently asserts `0.0 <= out[k] <= target[k]`. That upper
bound no longer holds: with `LOAD_REF = 10.0`, a load of 50 gives `l = 5`, so
readings run up to about 5 × target. Replace that one test and add the rest.

Replace the body of `test_generate_returns_ten_values_in_range` with:

```python
def test_generate_returns_ten_non_negative_values():
    target = [float(k + 1) * 10 for k in range(10)]
    rng = np.random.default_rng(42)
    out = generate_strain(90, 50, target, rng)
    assert len(out) == 10
    assert all(v >= 0.0 for v in out)
```

Append these tests to the same file:

```python
from autofork.core.strain import GAUGE_BEND, GAUGE_PHASE, LOAD_REF


def test_zero_load_gives_zero_strain():
    target = [100.0] * 10
    out = generate_strain(30, 0.0, target, np.random.default_rng(1))
    assert all(v == 0.0 for v in out)


def test_angle_changes_the_reading():
    target = [100.0] * 10
    a = generate_strain(0, 5.0, target, np.random.default_rng(1))
    b = generate_strain(45, 5.0, target, np.random.default_rng(1))
    assert any(abs(x - y) > 1e-6 for x, y in zip(a, b))


def test_load_changes_the_reading():
    target = [100.0] * 10
    a = generate_strain(30, 2.0, target, np.random.default_rng(1))
    b = generate_strain(30, 8.0, target, np.random.default_rng(1))
    assert any(abs(x - y) > 1e-6 for x, y in zip(a, b))


def test_gauges_respond_differently_to_angle():
    """Distinct phases are what make angle recoverable from the pattern."""
    target = [100.0] * 10
    rng = np.random.default_rng(0)
    at_0 = generate_strain(0, 5.0, target, rng)
    at_60 = generate_strain(60, 5.0, target, rng)
    deltas = [b - a for a, b in zip(at_0, at_60)]
    assert max(deltas) - min(deltas) > 1.0


def test_gauge_constants_keep_readings_positive():
    assert len(GAUGE_BEND) == 10 and len(GAUGE_PHASE) == 10
    assert all(0.0 < b < 0.5 for b in GAUGE_BEND)
    assert LOAD_REF > 0.0


def test_reading_reaches_target_at_reference_load():
    """shape_k == 1 when l == 1 and sin(theta + phi_k) == 1, so SG_k ~= target_k."""
    target = [100.0] * 10
    k = 0
    angle = math.degrees(math.pi / 2 - GAUGE_PHASE[k])
    out = generate_strain(angle, LOAD_REF, target, np.random.default_rng(3))
    assert 90.0 < out[k] < 110.0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_strain.py -q`
Expected: FAIL — `ImportError: cannot import name 'GAUGE_BEND'`.

- [ ] **Step 3: Replace the `generate_strain` body**

In `autofork/core/strain.py`, replace the module docstring and the
`generate_strain` function. Leave `N_GAUGES`, `TargetError`, and
`validate_target` exactly as they are.

```python
"""F3.2 — strain generator (SEAM #1).

A synthetic strain rosette: the 10 gauges sit at different positions around the
tube, so each has its own axial sensitivity, bending sensitivity, and angular
phase. This is invented physics, not bench data — everything downstream stays
labelled PLACEHOLDER — but unlike the previous uniform-random stub it makes
(angle, load) recoverable from the gauge pattern, so a regressor can converge.
This is the single place real bench measurements replace the stub (PRD M5).
"""
```

Add the constants after `N_GAUGES`:

```python
N_GAUGES = 10

# Reference load at which a gauge reads its target value (l == 1).
LOAD_REF = 10.0
# Multiplicative measurement noise, 2 %.
NOISE_FRAC = 0.02
# Per-gauge bending share. All < 0.5, which keeps shape_k > 0 without clamping.
GAUGE_BEND = tuple(0.15 + 0.30 * k / (N_GAUGES - 1) for k in range(N_GAUGES))
# Per-gauge angular position around the tube.
GAUGE_PHASE = tuple(2.0 * math.pi * k / N_GAUGES for k in range(N_GAUGES))
```

Replace the function:

```python
def generate_strain(
    angle: float, load: float, target: list[float], rng: np.random.Generator
) -> list[float]:
    """Return SG1..SG10 for one (angle, load) node. STUB: synthetic rosette."""
    load_ratio = load / LOAD_REF
    theta = math.radians(angle)
    readings: list[float] = []
    for k in range(N_GAUGES):
        bend = GAUGE_BEND[k]
        shape = (1.0 - bend) * load_ratio + bend * load_ratio * math.sin(
            theta + GAUGE_PHASE[k]
        )
        noise = 1.0 + NOISE_FRAC * float(rng.standard_normal())
        # max() is a numerical floor for an absurd noise draw, not a structural
        # clamp: shape is positive by construction because every bend < 0.5.
        readings.append(max(0.0, float(target[k] * shape * noise)))
    return readings
```

- [ ] **Step 4: Run the strain tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_strain.py -q`
Expected: PASS, 12 tests.

- [ ] **Step 5: Add the signal test**

This is the test that proves the whole spec's premise. Create
`tests/test_signal.py`:

```python
"""The matrix must carry a learnable relationship, not noise (spec section 1)."""
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score

from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix
from autofork.core.model import SklearnPlaceholder, split_matrix


def _grid_and_split():
    env = Envelope(
        angle_min=0, angle_max=30, angle_inc=1,
        load_min=0, load_max=10, load_inc=0.5,
    )
    target = [100.0 * (k + 1) for k in range(10)]
    df = build_matrix(env, target, seed=42)
    return df, split_matrix(df, seed=42)


def test_matrix_has_learnable_signal():
    df, (X_train, X_test, y_train, y_test) = _grid_and_split()
    assert len(df) == 651
    model = SklearnPlaceholder(seed=42)
    model.fit(X_train, y_train)
    assert r2_score(y_test, model.predict(X_test)) > 0.8


def test_model_beats_the_mean_baseline():
    _, (X_train, X_test, y_train, y_test) = _grid_and_split()
    dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
    baseline = r2_score(y_test, dummy.predict(X_test))
    model = SklearnPlaceholder(seed=42)
    model.fit(X_train, y_train)
    assert r2_score(y_test, model.predict(X_test)) > baseline + 0.5


def test_matrix_is_reproducible_under_the_same_seed():
    env = Envelope(
        angle_min=0, angle_max=10, angle_inc=2,
        load_min=1, load_max=5, load_inc=1,
    )
    target = [50.0] * 10
    a = build_matrix(env, target, seed=7)
    b = build_matrix(env, target, seed=7)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy())
```

- [ ] **Step 6: Run the signal tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_signal.py -q`
Expected: PASS, 3 tests. Measured R² is about +0.95.

- [ ] **Step 7: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: PASS. Test count rises from 93 to 99.

- [ ] **Step 8: Commit**

```bash
git add autofork/core/strain.py tests/test_strain.py tests/test_signal.py
git commit -m "feat(core): synthetic strain rosette so the matrix carries signal

generate_strain() ignored angle and load entirely, so SG1-SG10 were noise
independent of the targets. Measured R2 test was -0.75 (sklearn) and -0.35
(hybrid) on a 651-row grid: worse than predicting the mean, and impossible
to converge on.

The body now models the 10 gauges as a rosette, each with its own axial and
bending sensitivity and angular phase, making (angle, load) recoverable from
the gauge pattern. Measured R2 test is now +0.95. SEAM #1's signature is
unchanged and rng still drives only the 2% noise, so NFR-2 holds. This is
still a stub and everything stays labelled PLACEHOLDER."
```

---

### Task 2: Convergence verdict (`core/training.py`)

**Files:**
- Create: `autofork/core/training.py`
- Test: `tests/test_training.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `EpochUpdate(epoch: int, train_loss: float, val_loss: float | None,
  lr: float)` with a `.loss` property; type alias `EpochCallback =
  Callable[[EpochUpdate], bool]`; `ConvergenceVerdict(state, stopped_epoch,
  beats_baseline, reason)`; `assess_convergence(history, max_epochs,
  beats_baseline=True) -> ConvergenceVerdict`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_training.py`:

```python
import math

import pytest

from autofork.core.training import (
    ConvergenceVerdict,
    EpochUpdate,
    assess_convergence,
)


def history(losses, start=1, step=1):
    return [
        EpochUpdate(epoch=start + i * step, train_loss=v, val_loss=v, lr=0.01)
        for i, v in enumerate(losses)
    ]


def test_epoch_update_loss_prefers_validation():
    assert EpochUpdate(1, 5.0, 2.0, 0.01).loss == 2.0


def test_epoch_update_loss_falls_back_to_train():
    assert EpochUpdate(1, 5.0, None, 0.01).loss == 5.0


def test_non_finite_loss_is_diverging():
    verdict = assess_convergence(history([1.0, math.nan]), max_epochs=100)
    assert verdict.state == "diverging"


def test_rising_loss_is_diverging():
    verdict = assess_convergence(history([1.0, 0.4, 2.0]), max_epochs=100)
    assert verdict.state == "diverging"


def test_early_stop_with_large_drop_is_converged():
    verdict = assess_convergence(history([1.0, 0.5, 0.2, 0.2]), max_epochs=100)
    assert verdict.state == "converged"
    assert verdict.stopped_epoch == 4
    assert "4" in verdict.reason


def test_early_stop_without_a_large_drop_is_plateau():
    verdict = assess_convergence(history([1.0, 0.95, 0.94, 0.94]), max_epochs=100)
    assert verdict.state == "plateau"


def test_hitting_the_limit_while_falling_is_still_improving():
    losses = [1.0 - 0.09 * i for i in range(10)]
    verdict = assess_convergence(history(losses), max_epochs=10)
    assert verdict.state == "still_improving"


def test_hitting_the_limit_while_flat_is_plateau():
    losses = [1.0, 0.6] + [0.5] * 8
    verdict = assess_convergence(history(losses), max_epochs=10)
    assert verdict.state == "plateau"


def test_limit_is_compared_on_epoch_number_not_history_length():
    """The sklearn tier reports once per 5-epoch chunk (spec section 3)."""
    losses = [1.0 - 0.09 * i for i in range(10)]
    verdict = assess_convergence(history(losses, start=5, step=5), max_epochs=50)
    assert verdict.stopped_epoch == 50
    assert verdict.state == "still_improving"


def test_beats_baseline_is_carried_through():
    verdict = assess_convergence(
        history([1.0, 0.2]), max_epochs=100, beats_baseline=False
    )
    assert verdict.beats_baseline is False


def test_empty_history_raises():
    with pytest.raises(ValueError):
        assess_convergence([], max_epochs=10)


def test_verdict_is_frozen():
    verdict = assess_convergence(history([1.0, 0.2]), max_epochs=100)
    assert isinstance(verdict, ConvergenceVerdict)
    with pytest.raises(AttributeError):
        verdict.state = "converged"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'autofork.core.training'`.

- [ ] **Step 3: Create the module**

Create `autofork/core/training.py`:

```python
"""Per-epoch training contract and convergence assessment.

Pure Python: no Qt, no torch, no model internals. `core/model.py` imports
`EpochUpdate` from here; nothing here imports from `core/model.py`, so the
dependency stays acyclic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal, Sequence

# Fraction of the training rows held out to monitor convergence.
VALIDATION_FRACTION = 0.15
# Epochs without improvement before training stops.
PATIENCE = 20
# Relative improvement across the trailing window below which a run is flat.
PLATEAU_TOL = 0.01
# Share of the history treated as "recent" when judging flatness.
TRAILING_WINDOW_FRAC = 0.20
# Best loss must fall to this share of the first epoch's to count as converged.
CONVERGED_DROP = 0.5
# Final loss above this multiple of the best is a divergence.
DIVERGENCE_RATIO = 1.5


@dataclass(frozen=True)
class EpochUpdate:
    """One epoch's report. `epoch` is the count of epochs completed so far."""

    epoch: int
    train_loss: float
    val_loss: float | None
    lr: float

    @property
    def loss(self) -> float:
        """The series convergence is judged on: validation when available."""
        return self.train_loss if self.val_loss is None else self.val_loss


# Returning False stops training and keeps the best weights seen so far.
EpochCallback = Callable[[EpochUpdate], bool]

VerdictState = Literal["converged", "plateau", "still_improving", "diverging"]


@dataclass(frozen=True)
class ConvergenceVerdict:
    state: VerdictState
    stopped_epoch: int
    beats_baseline: bool
    reason: str


def assess_convergence(
    history: Sequence[EpochUpdate],
    max_epochs: int,
    beats_baseline: bool = True,
) -> ConvergenceVerdict:
    """Judge a finished run from its epoch history. Pure — trains nothing."""
    if not history:
        raise ValueError("history is empty")

    losses = [update.loss for update in history]
    stopped_epoch = history[-1].epoch

    def verdict(state: VerdictState, reason: str) -> ConvergenceVerdict:
        return ConvergenceVerdict(state, stopped_epoch, beats_baseline, reason)

    if any(not math.isfinite(value) for value in losses):
        return verdict(
            "diverging", "Loss became non-finite — the step size is too large."
        )

    best = min(losses)
    if losses[-1] > DIVERGENCE_RATIO * best:
        return verdict(
            "diverging", "Loss increased — the step size is too large."
        )

    if stopped_epoch < max_epochs:
        if best <= CONVERGED_DROP * losses[0]:
            return verdict("converged", f"Converged at epoch {stopped_epoch}.")
        return verdict("plateau", "Stopped improving before converging.")

    window = max(1, int(len(losses) * TRAILING_WINDOW_FRAC))
    earlier = losses[-window - 1] if len(losses) > window else losses[0]
    improvement = (earlier - losses[-1]) / abs(earlier) if earlier else 0.0
    if improvement >= PLATEAU_TOL:
        return verdict("still_improving", "Still improving at the epoch limit.")
    return verdict("plateau", "Stopped improving before converging.")
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training.py -q`
Expected: PASS, 12 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/training.py tests/test_training.py
git commit -m "feat(core): epoch contract and convergence verdict

assess_convergence is a pure function over the epoch history, so every
verdict is testable without training anything. The limit is compared on
epoch number rather than history length because the sklearn tier reports
once per chunk of epochs."
```

---

### Task 3: Validation split, early stopper, baseline gate

**Files:**
- Modify: `autofork/core/training.py`
- Test: `tests/test_training.py`

**Interfaces:**
- Consumes: `PATIENCE`, `VALIDATION_FRACTION` from Task 2.
- Produces: `split_validation(n, seed, fraction=VALIDATION_FRACTION) ->
  tuple[np.ndarray, np.ndarray]` returning `(train_idx, val_idx)`;
  `EarlyStopper(patience=PATIENCE, min_delta=1e-6)` with `.update(epoch, loss)
  -> bool`, `.improved -> bool`, `.best`, `.best_epoch`;
  `baseline_scores(X_train, y_train, X_test, y_test) -> dict` with keys
  `r2_test`, `mae_angle`, `mae_load`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training.py`:

```python
import numpy as np

from autofork.core.training import EarlyStopper, baseline_scores, split_validation


def test_split_validation_partitions_every_row():
    train_idx, val_idx = split_validation(100, seed=1)
    assert len(train_idx) + len(val_idx) == 100
    assert set(train_idx).isdisjoint(val_idx)
    assert len(val_idx) == 15


def test_split_validation_is_seeded():
    a_train, a_val = split_validation(50, seed=3)
    b_train, b_val = split_validation(50, seed=3)
    np.testing.assert_array_equal(a_train, b_train)
    np.testing.assert_array_equal(a_val, b_val)


def test_split_validation_gives_no_validation_for_tiny_input():
    train_idx, val_idx = split_validation(4, seed=1)
    assert len(val_idx) == 0
    assert len(train_idx) == 4


def test_early_stopper_signals_after_patience():
    stopper = EarlyStopper(patience=3)
    assert stopper.update(1, 1.0) is False
    assert stopper.update(2, 1.0) is False
    assert stopper.update(3, 1.0) is False
    assert stopper.update(4, 1.0) is True


def test_early_stopper_resets_on_improvement():
    stopper = EarlyStopper(patience=2)
    stopper.update(1, 1.0)
    stopper.update(2, 1.0)
    assert stopper.update(3, 0.5) is False
    assert stopper.improved is True
    assert stopper.best == 0.5
    assert stopper.best_epoch == 3


def test_early_stopper_tracks_improvement_flag():
    stopper = EarlyStopper(patience=5)
    stopper.update(1, 1.0)
    assert stopper.improved is True
    stopper.update(2, 1.0)
    assert stopper.improved is False


def test_baseline_scores_match_a_mean_predictor():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(50, 10))
    y_train = rng.normal(size=(50, 2)) + 10.0
    X_test = rng.normal(size=(20, 10))
    y_test = rng.normal(size=(20, 2)) + 10.0
    scores = baseline_scores(X_train, y_train, X_test, y_test)
    assert set(scores) == {"r2_test", "mae_angle", "mae_load"}
    assert scores["r2_test"] < 0.1
    expected_mae = float(np.mean(np.abs(y_test[:, 0] - y_train[:, 0].mean())))
    assert scores["mae_angle"] == pytest.approx(expected_mae, rel=1e-6)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training.py -q`
Expected: FAIL — `ImportError: cannot import name 'EarlyStopper'`.

- [ ] **Step 3: Extend the module**

Add to the imports at the top of `autofork/core/training.py`:

```python
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score
```

Append to `autofork/core/training.py`:

```python
def split_validation(
    n: int, seed: int, fraction: float = VALIDATION_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    """Split row indices into (train, validation). Seeded, so NFR-2 holds.

    Below 5 rows there is nothing meaningful to hold out, so validation is
    empty and callers fall back to monitoring the training loss.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_val = max(1, int(n * fraction)) if n > 4 else 0
    return order[n_val:], order[:n_val]


class EarlyStopper:
    """Patience-based early stopping, shared by both tiers.

    Owning this here rather than using sklearn's `early_stopping=True` keeps one
    definition of "stopped improving" across tiers, and survives the chunked
    warm-start loop the sklearn tier needs for live progress.
    """

    def __init__(self, patience: int = PATIENCE, min_delta: float = 1e-6) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.best_epoch = 0
        self.wait = 0

    def update(self, epoch: int, loss: float) -> bool:
        """Record `loss`; return True when the caller should stop."""
        if loss < self.best - self.min_delta:
            self.best = loss
            self.best_epoch = epoch
            self.wait = 0
            return False
        self.wait += 1
        return self.wait >= self.patience

    @property
    def improved(self) -> bool:
        """True when the last update was a new best — snapshot weights now."""
        return self.wait == 0


def baseline_scores(X_train, y_train, X_test, y_test) -> dict:
    """Score a mean predictor. A model that cannot beat this learned nothing."""
    y_train = np.asarray(y_train, dtype=float)
    y_test = np.asarray(y_test, dtype=float)
    dummy = DummyRegressor(strategy="mean")
    dummy.fit(np.asarray(X_train, dtype=float), y_train)
    predicted = np.atleast_2d(dummy.predict(np.asarray(X_test, dtype=float)))
    return {
        "r2_test": float(r2_score(y_test, predicted)),
        "mae_angle": float(mean_absolute_error(y_test[:, 0], predicted[:, 0])),
        "mae_load": float(mean_absolute_error(y_test[:, 1], predicted[:, 1])),
    }
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training.py -q`
Expected: PASS, 19 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/training.py tests/test_training.py
git commit -m "feat(core): shared validation split, early stopper, baseline gate

Both tiers now share one definition of the validation split and of
'stopped improving', so assess_convergence reads a single consistent
series. baseline_scores fits a mean predictor; a model that cannot beat
it has found no signal, which is the check that stops the Studio's
retrain loop from chasing noise."
```

---

### Task 4: Hyperparameter schema (`core/hyperparams.py`)

**Files:**
- Create: `autofork/core/hyperparams.py`
- Test: `tests/test_hyperparams.py`

**Interfaces:**
- Consumes: nothing. The tier names are declared here as literals
  (`SKLEARN_TIER = "sklearn-placeholder"`, `HYBRID_TIER = "hybrid-mlp-cnn"`)
  rather than imported from `core/model.py`, because Task 5 makes `model.py`
  import from the core-training side and an import back would be a cycle. The
  test `test_schema_covers_exactly_the_registered_tiers` pins the two lists
  together so they cannot drift.
- Produces: `HyperparamSpec(name, label, kind, default, low, high, choices,
  help)`; `HYPERPARAM_SCHEMA: dict[str, tuple[HyperparamSpec, ...]]`;
  `HyperparamError(field, message)` with `.field`; `defaults_for(tier) -> dict`;
  `validate_hyperparams(tier, values) -> dict`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_hyperparams.py`:

```python
import pytest

from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    HyperparamError,
    defaults_for,
    validate_hyperparams,
)


def test_schema_covers_exactly_the_registered_tiers():
    """Guards the literals in hyperparams.py against drift from the registry.

    hyperparams.py cannot import model.py (that would be a cycle), so the two
    lists of tier names are pinned together here instead.
    """
    from autofork.core.model import MODEL_TIERS

    assert set(HYPERPARAM_SCHEMA) == set(MODEL_TIERS)


def test_hybrid_defaults_match_the_spec():
    values = defaults_for("hybrid-mlp-cnn")
    assert values["lr"] == 0.01
    assert values["epochs"] == 200
    assert values["batch_size"] == 64
    assert values["weight_decay"] == 1e-5


def test_sklearn_defaults_match_the_spec():
    values = defaults_for("sklearn-placeholder")
    assert values["hidden_layer_sizes"] == (64, 32)
    assert values["learning_rate_init"] == 0.001
    assert values["max_iter"] == 1000


def test_defaults_for_unknown_tier_raises():
    with pytest.raises(ValueError):
        defaults_for("nope")


def test_validate_fills_missing_values_with_defaults():
    values = validate_hyperparams("hybrid-mlp-cnn", {"lr": 0.05})
    assert values["lr"] == 0.05
    assert values["epochs"] == 200


def test_validate_rejects_out_of_range_with_the_field_name():
    with pytest.raises(HyperparamError) as excinfo:
        validate_hyperparams("hybrid-mlp-cnn", {"lr": 10.0})
    assert excinfo.value.field == "lr"


def test_validate_rejects_a_bad_choice_with_the_field_name():
    with pytest.raises(HyperparamError) as excinfo:
        validate_hyperparams("hybrid-mlp-cnn", {"batch_size": 7})
    assert excinfo.value.field == "batch_size"


def test_validate_rejects_a_non_numeric_value():
    with pytest.raises(HyperparamError) as excinfo:
        validate_hyperparams("hybrid-mlp-cnn", {"epochs": "many"})
    assert excinfo.value.field == "epochs"


def test_validate_rejects_an_unknown_key():
    with pytest.raises(HyperparamError) as excinfo:
        validate_hyperparams("hybrid-mlp-cnn", {"momentum": 0.9})
    assert excinfo.value.field == "momentum"


def test_validate_coerces_int_and_normalises_list_choices():
    """run_meta.json round-trips tuples as lists, so both must be accepted."""
    values = validate_hyperparams("hybrid-mlp-cnn", {"epochs": 120.0})
    assert values["epochs"] == 120 and isinstance(values["epochs"], int)
    values = validate_hyperparams("sklearn-placeholder", {"hidden_layer_sizes": [64, 32]})
    assert values["hidden_layer_sizes"] == (64, 32)


def test_every_default_passes_its_own_validation():
    for tier in HYPERPARAM_SCHEMA:
        assert validate_hyperparams(tier, defaults_for(tier)) == defaults_for(tier)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'autofork.core.hyperparams'`.

- [ ] **Step 3: Create the module**

Create `autofork/core/hyperparams.py`:

```python
"""Declarative per-tier hyperparameter schema (spec section 3).

The Training Studio renders its form from this table, so adding a model tier
later touches no UI code. Values are validated here, before they reach
`make_regressor`, so a bad entry is reported against its field (NFR-4) instead
of raising somewhere inside the worker thread.
"""
from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any, Literal

SKLEARN_TIER = "sklearn-placeholder"
HYBRID_TIER = "hybrid-mlp-cnn"

Kind = Literal["int", "float", "log_float", "choice"]


class HyperparamError(ValueError):
    """Validation error carrying the offending field (NFR-4)."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


@dataclass(frozen=True)
class HyperparamSpec:
    name: str
    label: str
    kind: Kind
    default: Any
    low: Any = None
    high: Any = None
    choices: tuple = ()
    help: str = ""


HYPERPARAM_SCHEMA: dict[str, tuple[HyperparamSpec, ...]] = {
    SKLEARN_TIER: (
        HyperparamSpec(
            "hidden_layer_sizes", "Hidden layers", "choice", (64, 32),
            choices=((32, 16), (64, 32), (128, 64)),
            help="Width of the two hidden layers.",
        ),
        HyperparamSpec(
            "learning_rate_init", "Learning rate", "log_float", 1e-3,
            low=1e-4, high=1e-1,
            help="Adam's initial step size.",
        ),
        HyperparamSpec(
            "alpha", "L2 penalty", "log_float", 1e-4, low=1e-5, high=1e-1,
            help="Weight regularisation.",
        ),
        HyperparamSpec(
            "max_iter", "Max epochs", "int", 1000, low=200, high=2000,
            help="Upper bound; early stopping usually fires first.",
        ),
    ),
    HYBRID_TIER: (
        HyperparamSpec(
            "lr", "Learning rate", "log_float", 1e-2, low=1e-4, high=1e-1,
            help="Adam's step size.",
        ),
        HyperparamSpec(
            "epochs", "Max epochs", "int", 200, low=50, high=500,
            help="Upper bound; early stopping usually fires first.",
        ),
        HyperparamSpec(
            "batch_size", "Batch size", "choice", 64,
            choices=(16, 32, 64, 128),
            help="Larger batches train faster at the same accuracy.",
        ),
        HyperparamSpec(
            "weight_decay", "Weight decay", "log_float", 1e-5,
            low=1e-6, high=1e-2,
            help="L2 regularisation applied by Adam.",
        ),
    ),
}


def specs_for(tier: str) -> tuple[HyperparamSpec, ...]:
    try:
        return HYPERPARAM_SCHEMA[tier]
    except KeyError:
        raise ValueError(f"unknown model tier: {tier!r}") from None


def defaults_for(tier: str) -> dict:
    return {spec.name: spec.default for spec in specs_for(tier)}


def _coerce(spec: HyperparamSpec, value: Any) -> Any:
    if spec.kind == "choice":
        candidate = tuple(value) if isinstance(value, (list, tuple)) else value
        if candidate not in spec.choices:
            allowed = ", ".join(str(choice) for choice in spec.choices)
            raise HyperparamError(
                spec.name, f"{spec.label} must be one of: {allowed}"
            )
        return candidate

    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise HyperparamError(spec.name, f"{spec.label} must be a number")
    number = int(value) if spec.kind == "int" else float(value)
    if spec.low is not None and number < spec.low:
        raise HyperparamError(
            spec.name, f"{spec.label} must be at least {spec.low}"
        )
    if spec.high is not None and number > spec.high:
        raise HyperparamError(
            spec.name, f"{spec.label} must be at most {spec.high}"
        )
    return number


def validate_hyperparams(tier: str, values: dict) -> dict:
    """Return a complete, coerced hyperparameter dict for `tier`.

    Missing keys fall back to defaults; unknown keys are an error, because
    silently dropping one would train a different model than the engineer asked
    for.
    """
    specs = specs_for(tier)
    known = {spec.name: spec for spec in specs}
    for name in values:
        if name not in known:
            raise HyperparamError(name, f"unknown hyperparameter: {name}")
    return {
        spec.name: _coerce(spec, values[spec.name])
        if spec.name in values
        else spec.default
        for spec in specs
    }
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py -q`
Expected: PASS, 11 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/hyperparams.py tests/test_hyperparams.py
git commit -m "feat(core): declarative per-tier hyperparameter schema

The Studio form renders from this table, so a future model tier needs no
UI change. Validation happens before make_regressor and reports against
the offending field, matching the NFR-4 pattern used for envelope and
target errors."
```

---

### Task 5: `SklearnPlaceholder` — hyperparameters and epoch reporting

**Files:**
- Modify: `autofork/core/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `EpochUpdate`, `EpochCallback`, `EarlyStopper`, `split_validation`
  from Task 2/3.
- Produces: `Regressor` protocol with
  `fit(X, y, on_epoch: EpochCallback | None = None)`;
  `SklearnPlaceholder(seed=0, hidden_layer_sizes=(64, 32),
  learning_rate_init=1e-3, alpha=1e-4, max_iter=1000)`; module constant
  `CHUNK_EPOCHS = 5`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_model.py`:

```python
from autofork.core.model import CHUNK_EPOCHS
from autofork.core.training import EpochUpdate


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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_model.py -q`
Expected: FAIL — `ImportError: cannot import name 'CHUNK_EPOCHS'`.

- [ ] **Step 3: Rewrite the imports, protocol, and class**

In `autofork/core/model.py`, replace the import block and everything from
`class Regressor` down to the end of `SklearnPlaceholder` (keep `split_matrix`,
`MODEL_TIER`, `MODEL_TYPE`, and the tier-registry block at the bottom).

```python
from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Protocol, runtime_checkable

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from autofork.core.matrix import SG_COLUMNS
from autofork.core.training import (
    EarlyStopper,
    EpochCallback,
    EpochUpdate,
    split_validation,
)

MODEL_TIER = "sklearn-placeholder"
MODEL_TYPE = "MLPRegressor"
# Epochs run per warm-start call. Smaller means a smoother live curve and a
# faster response to Stop, at the cost of more sklearn call overhead.
CHUNK_EPOCHS = 5


@runtime_checkable
class Regressor(Protocol):
    def fit(self, X, y, on_epoch: EpochCallback | None = None) -> None: ...
    def predict(self, X) -> np.ndarray: ...
```

Replace the `SklearnPlaceholder` class body (the `Pipeline` is dropped: the
scaler and the estimator are now separate so the estimator can be warm-started
without re-fitting the scaler):

```python
class SklearnPlaceholder:
    """Multi-output placeholder regressor: StandardScaler -> MLPRegressor.

    The epoch loop is ours: sklearn's own `early_stopping` re-splits and resets
    its patience counter on every `fit()` call, which is meaningless under the
    chunked warm-start loop that live progress needs.
    """

    def __init__(
        self,
        seed: int = 0,
        hidden_layer_sizes=(64, 32),
        learning_rate_init: float = 1e-3,
        alpha: float = 1e-4,
        max_iter: int = 1000,
        **_,
    ) -> None:
        self.tier = MODEL_TIER
        self.model_type = MODEL_TYPE
        self.seed = int(seed)
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.learning_rate_init = float(learning_rate_init)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self._scaler = StandardScaler()
        self._mlp = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            learning_rate_init=self.learning_rate_init,
            alpha=self.alpha,
            max_iter=CHUNK_EPOCHS,
            warm_start=True,
            early_stopping=False,
            random_state=self.seed,
        )

    def fit(self, X, y, on_epoch: EpochCallback | None = None) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        train_idx, val_idx = split_validation(len(X), self.seed)
        scaled = self._scaler.fit_transform(X)

        stopper = EarlyStopper()
        best_state = None
        epoch = 0
        # max_iter=CHUNK_EPOCHS is always "reached", so every chunk would warn.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            while epoch < self.max_iter:
                self._mlp.fit(scaled[train_idx], y[train_idx])
                epoch = min(epoch + CHUNK_EPOCHS, self.max_iter)

                train_loss = float(self._mlp.loss_)
                val_loss = None
                if len(val_idx):
                    residual = self._mlp.predict(scaled[val_idx]) - y[val_idx]
                    val_loss = float(np.mean(residual**2))

                monitored = train_loss if val_loss is None else val_loss
                should_stop = stopper.update(epoch, monitored)
                if stopper.improved:
                    best_state = (
                        copy.deepcopy(self._mlp.coefs_),
                        copy.deepcopy(self._mlp.intercepts_),
                    )

                update = EpochUpdate(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    lr=self.learning_rate_init,
                )
                if on_epoch is not None and on_epoch(update) is False:
                    break
                if should_stop:
                    break

        if best_state is not None:
            self._mlp.coefs_, self._mlp.intercepts_ = best_state

    def predict(self, X) -> np.ndarray:
        scaled = self._scaler.transform(np.asarray(X, dtype=float))
        return np.atleast_2d(self._mlp.predict(scaled))

    def save(self, folder) -> None:
        joblib.dump(self, Path(folder) / "model.joblib")

    @classmethod
    def load(cls, folder) -> "SklearnPlaceholder":
        return joblib.load(Path(folder) / "model.joblib")
```

- [ ] **Step 4: Run the model tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_model.py -q`
Expected: PASS, 19 tests.

- [ ] **Step 5: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: PASS. The `ConvergenceWarning` entries that used to appear in the
warnings summary for `test_model.py` are gone.

- [ ] **Step 6: Commit**

```bash
git add autofork/core/model.py tests/test_model.py
git commit -m "feat(core): sklearn tier reports epochs and takes hyperparameters

fit() gains an on_epoch callback; returning False stops training and keeps
the best weights, which is what drives both the live curve and the Stop
button. The Pipeline is split into a separate scaler and estimator so the
estimator can be warm-started in chunks without re-fitting the scaler, and
the validation split and patience move to core/training so both tiers
share one definition of convergence."
```

---

### Task 6: `HybridMLPCNN` — mini-batch loop, scheduler, epoch reporting

**Files:**
- Modify: `autofork/core/model_hybrid.py`
- Test: `tests/test_model_hybrid.py`

**Interfaces:**
- Consumes: `EpochUpdate`, `EpochCallback`, `EarlyStopper`, `split_validation`
  from Task 2/3.
- Produces: `HybridMLPCNN(seed=0, epochs=200, lr=0.01, batch_size=64,
  weight_decay=1e-5)` with `fit(X, y, on_epoch=None)`; `model_arch.json` gains
  `batch_size` and `weight_decay`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_model_hybrid.py`:

```python
import json

from autofork.core.training import EpochUpdate


def test_defaults_match_the_spec():
    model = HybridMLPCNN(seed=0)
    assert model.batch_size == 64
    assert model.weight_decay == 1e-5
    assert model.epochs == 200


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


def test_save_records_the_new_hyperparameters(tmp_path):
    X, y = Xy(fake_matrix(60))
    model = HybridMLPCNN(seed=3, epochs=5, batch_size=16, weight_decay=1e-4)
    model.fit(X, y)
    model.save(tmp_path)
    config = json.loads((tmp_path / "model_arch.json").read_text(encoding="utf-8"))
    assert config["batch_size"] == 16
    assert config["weight_decay"] == 1e-4
    reloaded = HybridMLPCNN.load(tmp_path)
    assert reloaded.batch_size == 16
    np.testing.assert_allclose(
        model.predict(X[:5]), reloaded.predict(X[:5]), rtol=1e-5, atol=1e-5
    )


def test_load_tolerates_an_archive_without_the_new_keys(tmp_path):
    """Runs saved before this change must still load."""
    X, y = Xy(fake_matrix(60))
    model = HybridMLPCNN(seed=3, epochs=5)
    model.fit(X, y)
    model.save(tmp_path)
    path = tmp_path / "model_arch.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    del config["batch_size"], config["weight_decay"]
    path.write_text(json.dumps(config), encoding="utf-8")
    reloaded = HybridMLPCNN.load(tmp_path)
    assert reloaded.batch_size == 64
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_model_hybrid.py -q`
Expected: FAIL — `AttributeError: 'HybridMLPCNN' object has no attribute 'batch_size'`.

- [ ] **Step 3: Rewrite the fit loop**

In `autofork/core/model_hybrid.py`, add to the imports:

```python
from autofork.core.training import (
    EarlyStopper,
    EpochCallback,
    EpochUpdate,
    split_validation,
)
```

Delete the now-unused module constants `_VAL_FRACTION` and `_PATIENCE` — the
validation fraction and patience live in `core/training.py` so both tiers agree.

Replace `__init__`:

```python
    def __init__(
        self,
        seed: int = 0,
        epochs: int = 200,
        lr: float = 0.01,
        batch_size: int = 64,
        weight_decay: float = 1e-5,
        **_,
    ) -> None:
        self.tier = HYBRID_TIER
        self.model_type = "HybridMLPCNN"
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)
        self._net: _Net | None = None
        # Standardization buffers (filled at fit); predict reuses them.
        self._x_mean = self._x_std = None
        self._y_mean = self._y_std = None
```

Replace `fit`:

```python
    def fit(self, X, y, on_epoch: EpochCallback | None = None) -> None:
        """Mini-batch training with an LR scheduler and reported early stopping.

        Mini-batching makes each epoch more expensive than the previous
        full-batch step, but early stopping fires far sooner: measured on a
        651-row grid, batch_size=64 finishes in 2.3 s against 16.8 s before.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        torch.manual_seed(self.seed)

        self._standardize_fit(X, y)
        Xz = torch.tensor(self._xz(X), dtype=torch.float32)
        yz = torch.tensor(self._yz(y), dtype=torch.float32)

        train_idx, val_idx = split_validation(len(X), self.seed)
        train_t = torch.tensor(np.asarray(train_idx), dtype=torch.long)
        val_t = torch.tensor(np.asarray(val_idx), dtype=torch.long)

        self._net = _Net()
        opt = torch.optim.Adam(
            self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=5
        )
        loss_fn = nn.MSELoss()
        stopper = EarlyStopper()
        best_state = None
        shuffle = torch.Generator().manual_seed(self.seed)

        for epoch in range(1, self.epochs + 1):
            self._net.train()
            order = train_t[torch.randperm(len(train_t), generator=shuffle)]
            running = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self._net(Xz[batch]), yz[batch])
                loss.backward()
                opt.step()
                running += float(loss) * len(batch)
            train_loss = running / max(1, len(order))

            val_loss = None
            if len(val_t):
                self._net.eval()
                with torch.no_grad():
                    val_loss = float(loss_fn(self._net(Xz[val_t]), yz[val_t]))

            monitored = train_loss if val_loss is None else val_loss
            scheduler.step(monitored)
            should_stop = stopper.update(epoch, monitored)
            if stopper.improved:
                best_state = {
                    key: value.clone()
                    for key, value in self._net.state_dict().items()
                }

            update = EpochUpdate(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                lr=float(opt.param_groups[0]["lr"]),
            )
            if on_epoch is not None and on_epoch(update) is False:
                break
            if should_stop:
                break

        if best_state is not None:
            self._net.load_state_dict(best_state)
```

Replace the two persistence methods:

```python
    def save(self, folder) -> None:
        folder = Path(folder)
        torch.save(self._net.state_dict(), folder / "model.pt")
        (folder / "model_arch.json").write_text(json.dumps({
            "tier": self.tier,
            "grid_shape": list(SG_GRID_SHAPE),
            "seed": self.seed, "epochs": self.epochs, "lr": self.lr,
            "batch_size": self.batch_size, "weight_decay": self.weight_decay,
            "x_mean": self._x_mean.tolist(), "x_std": self._x_std.tolist(),
            "y_mean": self._y_mean.tolist(), "y_std": self._y_std.tolist(),
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder) -> "HybridMLPCNN":
        folder = Path(folder)
        cfg = json.loads((folder / "model_arch.json").read_text(encoding="utf-8"))
        # .get() keeps runs saved before batch_size/weight_decay loadable.
        m = cls(
            seed=cfg["seed"], epochs=cfg["epochs"], lr=cfg["lr"],
            batch_size=cfg.get("batch_size", 64),
            weight_decay=cfg.get("weight_decay", 1e-5),
        )
        m._x_mean = np.array(cfg["x_mean"]); m._x_std = np.array(cfg["x_std"])
        m._y_mean = np.array(cfg["y_mean"]); m._y_std = np.array(cfg["y_std"])
        m._net = _Net()
        m._net.load_state_dict(torch.load(folder / "model.pt"))
        m._net.eval()
        return m
```

- [ ] **Step 4: Run the hybrid tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_model_hybrid.py -q`
Expected: PASS, 15 tests.

- [ ] **Step 5: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add autofork/core/model_hybrid.py tests/test_model_hybrid.py
git commit -m "perf(core): mini-batch hybrid training with a scheduler

fit() ran full-batch gradient descent, so epochs=200 was 200 gradient
updates and took 16.8s. It now runs mini-batches (default 64) with a
ReduceLROnPlateau scheduler and reports each epoch through on_epoch, so
the run is observable and cancellable. Measured 2.3s at R2 0.964 on a
651-row grid. Validation split and patience come from core/training so
both tiers agree on what convergence means."
```

---

### Task 7: Acceptance criterion as a regression guard

**Files:**
- Create: `tests/test_performance.py`

**Interfaces:**
- Consumes: everything from Tasks 1–6.
- Produces: nothing consumed by later tasks.

- [ ] **Step 1: Write the test**

Create `tests/test_performance.py`:

```python
"""Spec section 2 acceptance criterion, as a regression guard.

The time ceiling is deliberately loose. It guards against a return to
full-batch training (16.8 s before this work, 2.3 s measured after); a bound at
the measured value would be flaky on slower hardware. R2 is the criterion that
must hold precisely.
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


def test_hybrid_converges_fast_and_accurately():
    X_train, X_test, y_train, y_test = _split()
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
```

- [ ] **Step 2: Run the test**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_performance.py -q`
Expected: PASS, 2 tests. Fit time is about 2.3 s.

- [ ] **Step 3: Run the whole suite and record the count**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: PASS, about 122 tests (93 before this plan, plus roughly 29 added).

- [ ] **Step 4: Update `CLAUDE.md`**

The Status section says "42 tests pass", which was already stale at 93. Replace
that sentence with the real count from Step 3, and add a line after the 3D
matrix cloud paragraph:

```markdown
Training core (2026-07-26): `generate_strain()` is now a synthetic strain rosette
(angle and load both drive the readings), so the matrix carries learnable signal —
measured R² test moved from −0.75 to +0.95. Both tiers report per-epoch progress
through an `on_epoch` callback and share one validation split, patience, and
convergence verdict (`core/training.py`); hyperparameters are declared per tier in
`core/hyperparams.py`. Phases A–B of
`docs/superpowers/specs/2026-07-26-training-studio-design.md`; the Studio window
itself (phases C–E) is not built yet.
```

Also update the architecture tree in `CLAUDE.md` to list the two new modules:

```
│   ├── training.py      # epoch contract, convergence verdict, baseline gate
│   ├── hyperparams.py   # per-tier hyperparameter schema + validation
```

- [ ] **Step 5: Commit**

```bash
git add tests/test_performance.py CLAUDE.md
git commit -m "test: guard the training speed and accuracy criterion

Locks in spec section 2: the hybrid tier must reach R2 >= 0.9 on the
651-row grid and stay well under the full-batch fit time it replaced.
Also refreshes the CLAUDE.md status, whose test count was stale."
```

---

## What this plan does not cover

Phases C, D, and E from spec section 9 — the Training Studio window, automatic
tuning, and per-run attempt history — are **not** in this plan. They get their
own plan, written once these tasks land.

This is a sequencing decision, not a scope reduction. Phases C–E consume the
exact signatures this plan establishes (`EpochUpdate`, `EpochCallback`,
`HYPERPARAM_SCHEMA`, `assess_convergence`, `baseline_scores`). Writing their
tasks now would mean writing UI code against signatures that do not exist yet,
which is precisely the guesswork detailed plans exist to prevent.

Phases A–B leave the application fully working: the existing Train button trains
faster, on data that carries signal, and reports metrics that finally mean
something. That is a shippable state on its own.
