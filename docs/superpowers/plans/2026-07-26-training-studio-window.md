# Training Studio — Window and Attempt History (Phases C & E) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the one-shot Train button with a cockpit-style Training Studio window that walks the engineer through **1 Select model → 2 Set hyperparameters → 3 Train → 4 Evaluate**, and supports the retrain loop with per-run attempt history.

**Architecture:** A non-modal `QDialog` owning its own `TrainingWorker` on a dedicated `QThread`. The worker drives `Regressor.fit(..., on_epoch=...)` (landed in phases A–B), emitting one signal per epoch so the dialog can draw a live loss curve and cancel mid-run. Convergence policy stays in `core/` as pure functions; the dialog only renders and wires. `IterationWorker` loses training and gains `set_model()` so Predict still works from whatever model the Studio hands back.

**Tech Stack:** PySide6 (Qt Widgets), matplotlib `FigureCanvasQTAgg`, pytest + pytest-qt.

## Global Constraints

- **Source of truth:** `docs/superpowers/specs/2026-07-26-training-studio-design.md`. Section numbers below refer to it.
- **No new dependencies.** `pyproject.toml` must not change.
- **`core/` imports no Qt.** Policy (what counts as converged, what to suggest next) lives in `core/`; `ui/` only renders it.
- **NFR-1:** no training on the GUI thread.
- **NFR-2:** seeded and reproducible; the seed comes from the main window.
- **NFR-4:** invalid hyperparameters are reported against their field and never reach the worker.
- **PLACEHOLDER labelling stays.** Strain is invented physics.
- **Cancellation uses `threading.Event`, never a queued signal.** While `fit()` blocks the worker thread, that thread's event loop is not running, so a queued Stop would never arrive.
- **Test command:** `./.venv/Scripts/python.exe -m pytest`. The `python -m poetry run pytest` form is broken in this environment.
- **Baseline:** 147 tests pass before this plan starts.
- **Import order:** never add a PySide6 import ahead of `autofork/import_bootstrap.py`.

---

## File Structure

| File | Responsibility | Task |
|---|---|---|
| `autofork/core/hyperparams.py` | extend — `Suggestion`, `TIER_ROLES`, `suggest_next` | 1 |
| `autofork/core/training.py` | extend — `TrainingOutcome`, `AttemptRecord` | 2 |
| `autofork/workers/training_worker.py` | create — off-thread training, epoch streaming, cancel | 3 |
| `autofork/workers/iteration_worker.py` | modify — drop `train()`, add `set_model()` | 3 |
| `autofork/data/run_store.py` | modify — attempt history (phase E) | 4 |
| `autofork/ui/widgets/training_studio/live_chart.py` | create — loss curve, appends per epoch | 5 |
| `autofork/ui/widgets/training_studio/verdict_banner.py` | create — verdict + baseline pill + suggestion | 6 |
| `autofork/ui/widgets/training_studio/attempt_table.py` | create — attempt history table | 7 |
| `autofork/ui/widgets/training_studio/model_panel.py` | create — tier picker + schema-driven form | 8 |
| `autofork/ui/widgets/training_studio/dialog.py` | create — cockpit shell, stage strip, wiring | 9 |
| `autofork/ui/main_window.py` | modify — step 2 opens the Studio | 10 |

Phase D (automatic tuning) is **not** in this plan — see "What this plan does not cover".

---

### Task 1: Suggested next action (`core/hyperparams.py`)

The verdict → action mapping from spec section 5. It manipulates hyperparameters, so it
lives beside the schema and is unit-testable without Qt.

**Files:**
- Modify: `autofork/core/hyperparams.py`
- Test: `tests/test_hyperparams.py`

**Interfaces:**
- Consumes: `ConvergenceVerdict` from `core/training.py`; `HYPERPARAM_SCHEMA`, `specs_for`.
- Produces: `TIER_ROLES: dict[str, dict[str, str]]`; `Suggestion(label, values)`;
  `suggest_next(verdict, tier, hyperparams) -> Suggestion | None`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_hyperparams.py`:

```python
from autofork.core.hyperparams import Suggestion, suggest_next
from autofork.core.training import ConvergenceVerdict


def verdict(state, beats_baseline=True):
    return ConvergenceVerdict(state, 50, beats_baseline, "reason")


def test_still_improving_suggests_more_epochs():
    current = {"lr": 0.01, "epochs": 100, "batch_size": 64, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("still_improving"), "hybrid-mlp-cnn", current)
    assert isinstance(suggestion, Suggestion)
    assert suggestion.values["epochs"] == 200
    assert suggestion.values["lr"] == 0.01
    assert "epoch" in suggestion.label.lower()


def test_more_epochs_is_clamped_to_the_schema_maximum():
    current = {"lr": 0.01, "epochs": 400, "batch_size": 64, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("still_improving"), "hybrid-mlp-cnn", current)
    assert suggestion.values["epochs"] == 500


def test_plateau_suggests_a_lower_learning_rate():
    current = {"lr": 0.03, "epochs": 200, "batch_size": 64, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("plateau"), "hybrid-mlp-cnn", current)
    assert suggestion.values["lr"] == pytest.approx(0.01)


def test_diverging_suggests_a_much_lower_learning_rate():
    current = {"lr": 0.05, "epochs": 200, "batch_size": 64, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("diverging"), "hybrid-mlp-cnn", current)
    assert suggestion.values["lr"] == pytest.approx(0.005)


def test_learning_rate_is_clamped_to_the_schema_minimum():
    current = {"lr": 0.0002, "epochs": 200, "batch_size": 64, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("diverging"), "hybrid-mlp-cnn", current)
    assert suggestion.values["lr"] == 1e-4


def test_converged_and_beating_the_baseline_suggests_nothing():
    current = defaults_for("hybrid-mlp-cnn")
    assert suggest_next(verdict("converged"), "hybrid-mlp-cnn", current) is None


def test_converged_below_the_baseline_suggests_nothing():
    """No hyperparameter fixes an absent signal — the banner says so instead."""
    current = defaults_for("hybrid-mlp-cnn")
    assert suggest_next(
        verdict("converged", beats_baseline=False), "hybrid-mlp-cnn", current
    ) is None


def test_sklearn_tier_uses_its_own_hyperparameter_names():
    current = defaults_for("sklearn-placeholder")
    suggestion = suggest_next(verdict("still_improving"), "sklearn-placeholder", current)
    assert suggestion.values["max_iter"] == 2000
    suggestion = suggest_next(verdict("plateau"), "sklearn-placeholder", current)
    assert suggestion.values["learning_rate_init"] == pytest.approx(1e-3 / 3)


def test_suggested_values_always_pass_validation():
    for tier in HYPERPARAM_SCHEMA:
        for state in ("still_improving", "plateau", "diverging"):
            suggestion = suggest_next(verdict(state), tier, defaults_for(tier))
            assert validate_hyperparams(tier, suggestion.values) == suggestion.values


def test_every_tier_declares_its_lr_and_epoch_roles():
    for tier, specs in HYPERPARAM_SCHEMA.items():
        names = {spec.name for spec in specs}
        assert TIER_ROLES[tier]["lr"] in names
        assert TIER_ROLES[tier]["epochs"] in names
```

Add `TIER_ROLES` to the import at the top of the file:

```python
from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    TIER_ROLES,
    HyperparamError,
    defaults_for,
    validate_hyperparams,
)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py -q`
Expected: FAIL — `ImportError: cannot import name 'TIER_ROLES'`.

- [ ] **Step 3: Implement**

Append to `autofork/core/hyperparams.py`:

```python
# Which hyperparameter plays which role per tier, so suggest_next() can adjust
# "the learning rate" without knowing each tier's naming.
TIER_ROLES: dict[str, dict[str, str]] = {
    SKLEARN_TIER: {"lr": "learning_rate_init", "epochs": "max_iter"},
    HYBRID_TIER: {"lr": "lr", "epochs": "epochs"},
}

# Verdict -> adjustment. Values are (role, multiplier).
_ADJUSTMENTS: dict[str, tuple[str, float, str]] = {
    "still_improving": ("epochs", 2.0, "Increase epochs"),
    "plateau": ("lr", 1 / 3, "Lower learning rate"),
    "diverging": ("lr", 0.1, "Lower learning rate"),
}


@dataclass(frozen=True)
class Suggestion:
    """A one-click adjustment offered after a disappointing run."""

    label: str
    values: dict


def suggest_next(verdict, tier: str, hyperparams: dict) -> Suggestion | None:
    """Propose hyperparameters to retry with, or None when retrying is not the answer.

    A converged run needs no suggestion: either it beat the baseline and the
    engineer should accept it, or it did not and no hyperparameter will help —
    that is a data problem, and the banner says so.
    """
    adjustment = _ADJUSTMENTS.get(verdict.state)
    if adjustment is None:
        return None
    role, multiplier, label = adjustment

    name = TIER_ROLES[tier][role]
    spec = {s.name: s for s in specs_for(tier)}[name]
    current = dict(validate_hyperparams(tier, hyperparams))

    scaled = current[name] * multiplier
    if spec.kind == "int":
        scaled = int(round(scaled))
    if spec.low is not None:
        scaled = max(spec.low, scaled)
    if spec.high is not None:
        scaled = min(spec.high, scaled)

    current[name] = int(scaled) if spec.kind == "int" else float(scaled)
    return Suggestion(label=label, values=current)
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py -q`
Expected: PASS, 21 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/hyperparams.py tests/test_hyperparams.py
git commit -m "feat(core): suggested next hyperparameters per convergence verdict

Maps a verdict to a one-click retry: more epochs when still improving, a
lower learning rate on plateau or divergence, and nothing at all once
converged. TIER_ROLES lets the mapping adjust 'the learning rate' without
knowing each tier's parameter naming. Suggested values are clamped to the
schema, so they always pass validation."
```

---

### Task 2: Training outcome and attempt record (`core/training.py`)

**Files:**
- Modify: `autofork/core/training.py`
- Test: `tests/test_training.py`

**Interfaces:**
- Consumes: `ConvergenceVerdict`.
- Produces: `TrainingOutcome(model, metrics, diagnostics, verdict, tier, hyperparams,
  epochs_run, duration_s, cancelled, baseline)`; `AttemptRecord(n, tier, hyperparams,
  metrics, verdict, epochs_run, duration_s, source, chosen)` with `.to_dict()` and
  `AttemptRecord.from_outcome(n, outcome, source="manual")`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training.py`:

```python
from autofork.core.training import AttemptRecord, TrainingOutcome


def make_outcome(**overrides):
    defaults = dict(
        model=object(),
        metrics={"r2_test": 0.94, "mae_angle": 1.2, "mae_load": 0.3},
        diagnostics=None,
        verdict=ConvergenceVerdict("converged", 63, True, "Converged at epoch 63."),
        tier="hybrid-mlp-cnn",
        hyperparams={"lr": 0.01, "epochs": 200},
        epochs_run=63,
        duration_s=2.31,
        cancelled=False,
        baseline={"r2_test": -0.02},
    )
    defaults.update(overrides)
    return TrainingOutcome(**defaults)


def test_attempt_record_is_built_from_an_outcome():
    record = AttemptRecord.from_outcome(3, make_outcome())
    assert record.n == 3
    assert record.tier == "hybrid-mlp-cnn"
    assert record.epochs_run == 63
    assert record.source == "manual"
    assert record.chosen is False


def test_attempt_record_serialises_to_json_safe_types():
    record = AttemptRecord.from_outcome(1, make_outcome())
    data = record.to_dict()
    assert data["verdict"] == {
        "state": "converged",
        "stopped_epoch": 63,
        "beats_baseline": True,
        "reason": "Converged at epoch 63.",
    }
    assert data["metrics"]["r2_test"] == 0.94
    assert json.dumps(data)


def test_attempt_record_carries_the_model_nowhere():
    """Records are persisted; the fitted model is not part of them."""
    data = AttemptRecord.from_outcome(1, make_outcome()).to_dict()
    assert "model" not in data
    assert "diagnostics" not in data


def test_attempt_record_normalises_tuple_hyperparameters():
    """json.dumps turns tuples into lists; keep to_dict the only conversion point."""
    outcome = make_outcome(
        tier="sklearn-placeholder", hyperparams={"hidden_layer_sizes": (64, 32)}
    )
    data = AttemptRecord.from_outcome(1, outcome).to_dict()
    assert data["hyperparams"]["hidden_layer_sizes"] == [64, 32]


def test_source_can_be_marked_as_tuned():
    record = AttemptRecord.from_outcome(2, make_outcome(), source="tuned")
    assert record.source == "tuned"
```

Add `import json` to the top of `tests/test_training.py`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training.py -q`
Expected: FAIL — `ImportError: cannot import name 'AttemptRecord'`.

- [ ] **Step 3: Implement**

Append to `autofork/core/training.py`:

```python
@dataclass
class TrainingOutcome:
    """Everything one finished training run produced.

    `model` and `diagnostics` are live objects for the UI to use; they are
    deliberately absent from the persisted AttemptRecord.
    """

    model: object
    metrics: dict
    diagnostics: object
    verdict: ConvergenceVerdict
    tier: str
    hyperparams: dict
    epochs_run: int
    duration_s: float
    cancelled: bool
    baseline: dict


@dataclass(frozen=True)
class AttemptRecord:
    """One row of the Studio's attempt history, and one entry in run_meta.json."""

    n: int
    tier: str
    hyperparams: dict
    metrics: dict
    verdict: ConvergenceVerdict
    epochs_run: int
    duration_s: float
    source: str = "manual"
    chosen: bool = False

    @classmethod
    def from_outcome(
        cls, n: int, outcome: TrainingOutcome, source: str = "manual"
    ) -> "AttemptRecord":
        return cls(
            n=n,
            tier=outcome.tier,
            hyperparams=dict(outcome.hyperparams),
            metrics=dict(outcome.metrics),
            verdict=outcome.verdict,
            epochs_run=outcome.epochs_run,
            duration_s=outcome.duration_s,
            source=source,
        )

    def to_dict(self) -> dict:
        """JSON-safe form. Tuples become lists here and nowhere else."""
        return {
            "n": self.n,
            "tier": self.tier,
            "hyperparams": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in self.hyperparams.items()
            },
            "metrics": dict(self.metrics),
            "verdict": {
                "state": self.verdict.state,
                "stopped_epoch": self.verdict.stopped_epoch,
                "beats_baseline": self.verdict.beats_baseline,
                "reason": self.verdict.reason,
            },
            "epochs_run": self.epochs_run,
            "duration_s": round(self.duration_s, 3),
            "source": self.source,
            "chosen": self.chosen,
        }
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training.py -q`
Expected: PASS, 24 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/training.py tests/test_training.py
git commit -m "feat(core): training outcome and persistable attempt record

TrainingOutcome bundles what one run produced so the worker emits a single
object instead of a six-argument signal. AttemptRecord is its persistable
projection: no model, no diagnostics, and tuple-to-list conversion happens
in to_dict() alone so run_meta.json round-trips cleanly."
```

---

### Task 3: `TrainingWorker` and the `IterationWorker` split

**Files:**
- Create: `autofork/workers/training_worker.py`
- Modify: `autofork/workers/iteration_worker.py`
- Test: `tests/test_training_worker.py`, `tests/test_iteration_worker.py`

**Interfaces:**
- Consumes: `TrainingOutcome`, `assess_convergence`, `baseline_scores` (Task 2 and phase B);
  `validate_hyperparams`, `HyperparamError`.
- Produces: `TrainingWorker` with signals `epoch(object)`, `finished(object)`,
  `failed(str, str)`; slot `train(df, tier, seed, hyperparams)`; methods `cancel()`,
  `reset_cancel()`. `IterationWorker.set_model(model)`.

**Sequencing note.** This task only *adds* to `IterationWorker`. Its `train()` slot and
`trained` signal stay until Task 10, because `main_window._start_worker()` connects to
both and deleting them here would break the app for the seven tasks in between. Task 10
removes them together with the wiring that uses them.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_training_worker.py`:

```python
"""TrainingWorker exercised directly (no thread) — the slot is plain Python."""
import numpy as np
import pandas as pd
import pytest

from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.training import EpochUpdate, TrainingOutcome
from autofork.workers.training_worker import TrainingWorker


def fake_matrix(n=80):
    rng = np.random.default_rng(0)
    sg = rng.uniform(0, 100, size=(n, 10))
    angle = sg[:, 0] * 1.5 + 10
    load = sg[:, 1] * 0.8 + 5
    return pd.DataFrame(
        np.column_stack([np.arange(n), angle, load, sg]), columns=MATRIX_COLUMNS
    )


def collect(worker):
    epochs, outcomes, failures = [], [], []
    worker.epoch.connect(epochs.append)
    worker.finished.connect(outcomes.append)
    worker.failed.connect(lambda message, field: failures.append((message, field)))
    return epochs, outcomes, failures


def test_train_emits_epochs_then_an_outcome(qtbot):
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"epochs": 5})
    assert not failures
    assert epochs and all(isinstance(u, EpochUpdate) for u in epochs)
    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert isinstance(outcome, TrainingOutcome)
    assert outcome.tier == "hybrid-mlp-cnn"
    assert outcome.epochs_run == epochs[-1].epoch
    assert outcome.duration_s > 0
    assert outcome.cancelled is False
    assert "r2_test" in outcome.baseline


def test_hyperparameters_are_validated_and_defaulted(qtbot):
    worker = TrainingWorker()
    _, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"epochs": 5})
    assert not failures
    assert outcomes[0].hyperparams["batch_size"] == 64


def test_bad_hyperparameter_fails_with_its_field(qtbot):
    worker = TrainingWorker()
    _, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"lr": 99.0})
    assert not outcomes
    assert failures[0][1] == "lr"


def test_cancel_stops_training_and_marks_the_outcome(qtbot):
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.epoch.connect(lambda update: worker.cancel())
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"epochs": 200})
    assert not failures
    assert len(epochs) == 1
    assert outcomes[0].cancelled is True
    assert outcomes[0].model is not None


def test_cancel_state_does_not_leak_into_the_next_run(qtbot):
    worker = TrainingWorker()
    worker.cancel()
    epochs, outcomes, _ = collect(worker)
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"epochs": 4})
    assert outcomes[0].cancelled is False
    assert len(epochs) == 4


def test_a_matrix_too_small_to_split_fails_clearly(qtbot):
    worker = TrainingWorker()
    _, outcomes, failures = collect(worker)
    worker.train(fake_matrix(4), "hybrid-mlp-cnn", 42, {"epochs": 5})
    assert not outcomes
    assert failures[0][1] == "matrix"


def test_verdict_is_attached_to_the_outcome(qtbot):
    worker = TrainingWorker()
    _, outcomes, _ = collect(worker)
    worker.train(fake_matrix(), "hybrid-mlp-cnn", 42, {"epochs": 5})
    assert outcomes[0].verdict.state in {
        "converged", "plateau", "still_improving", "diverging"
    }
```

Append to `tests/test_iteration_worker.py`:

```python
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_worker.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'autofork.workers.training_worker'`.

- [ ] **Step 3: Create the worker**

Create `autofork/workers/training_worker.py`:

```python
"""NFR-1 — off-thread training for the Training Studio.

Holds no science of its own: it calls core/ functions and emits signals. The
dialog moves it to a QThread and invokes `train` through a queued connection.
"""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QObject, Signal, Slot

from autofork.core.diagnostics import compute_diagnostics
from autofork.core.hyperparams import HyperparamError, validate_hyperparams
from autofork.core.model import make_regressor, split_matrix
from autofork.core.training import (
    ConvergenceVerdict,
    TrainingOutcome,
    assess_convergence,
    baseline_scores,
)

# Rows below this cannot produce a meaningful train/test split.
MIN_ROWS = 10

PLACEHOLDER_NOTE = (
    "PLACEHOLDER — strain is a synthetic stub, metrics have no physical meaning"
)


class TrainingWorker(QObject):
    epoch = Signal(object)      # EpochUpdate, one per reported epoch
    finished = Signal(object)   # TrainingOutcome
    failed = Signal(str, str)   # message, field

    def __init__(self) -> None:
        super().__init__()
        # Read inside the epoch callback. A queued signal would never arrive:
        # while fit() blocks this worker's thread, its event loop is not running.
        self._cancel = threading.Event()

    def cancel(self) -> None:
        """Safe to call from the GUI thread while training runs."""
        self._cancel.set()

    def reset_cancel(self) -> None:
        self._cancel.clear()

    @Slot(object, str, int, object)
    def train(self, df, tier: str, seed: int, hyperparams: dict) -> None:
        try:
            self._cancel.clear()
            hp = validate_hyperparams(tier, hyperparams)

            if df is None or len(df) < MIN_ROWS:
                self.failed.emit(
                    f"Need at least {MIN_ROWS} matrix rows to train. "
                    "Widen the envelope or reduce the increment.",
                    "matrix",
                )
                return

            X_train, X_test, y_train, y_test = split_matrix(df, seed=seed)
            history: list = []

            def on_epoch(update) -> bool:
                history.append(update)
                self.epoch.emit(update)
                return not self._cancel.is_set()

            model = make_regressor(tier, seed=seed, **hp)
            started = time.perf_counter()
            model.fit(X_train, y_train, on_epoch=on_epoch)
            duration = time.perf_counter() - started

            diagnostics = compute_diagnostics(model, X_train, X_test, y_train, y_test)
            metrics = dict(diagnostics.metrics)
            metrics["model_tier"] = tier
            metrics["note"] = PLACEHOLDER_NOTE

            baseline = baseline_scores(X_train, y_train, X_test, y_test)
            beats = metrics["r2_test"] > baseline["r2_test"]
            max_epochs = hp.get("epochs", hp.get("max_iter", 0))
            verdict = assess_convergence(history, max_epochs, beats)

            cancelled = self._cancel.is_set()
            if cancelled:
                verdict = ConvergenceVerdict(
                    verdict.state,
                    verdict.stopped_epoch,
                    verdict.beats_baseline,
                    f"Stopped by you at epoch {verdict.stopped_epoch}.",
                )

            self.finished.emit(
                TrainingOutcome(
                    model=model,
                    metrics=metrics,
                    diagnostics=diagnostics,
                    verdict=verdict,
                    tier=tier,
                    hyperparams=hp,
                    epochs_run=history[-1].epoch if history else 0,
                    duration_s=duration,
                    cancelled=cancelled,
                    baseline=baseline,
                )
            )
        except HyperparamError as exc:
            self.failed.emit(str(exc), exc.field)
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            self.failed.emit(str(exc), "")
```

- [ ] **Step 4: Add `set_model` to `IterationWorker`**

In `autofork/workers/iteration_worker.py`, add a setter after `generate_matrix`.
Leave `train()` and the `trained` signal alone — Task 10 removes them.

```python
    @Slot(object)
    def set_model(self, model) -> None:
        """Adopt the model the Training Studio produced, so Predict can run."""
        self._model = model
```

- [ ] **Step 5: Run both worker test files**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_worker.py tests/test_iteration_worker.py -q`
Expected: PASS. The existing `train`-based tests still pass — nothing was removed.

- [ ] **Step 6: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: PASS. The app is untouched: the Studio does not exist yet and the old
Train button still works.

- [ ] **Step 7: Commit**

```bash
git add autofork/workers/ tests/test_training_worker.py tests/test_iteration_worker.py
git commit -m "feat(workers): TrainingWorker with epoch streaming and cancellation

Adds the off-thread trainer the Studio drives, and lets IterationWorker
adopt a model through set_model() so Predict can run from a model it did
not fit. IterationWorker.train() stays for now; the main window still
connects to it, and it is removed once the Studio replaces that wiring.

Cancellation is a threading.Event read inside the epoch callback, not a
queued signal: while fit() blocks the worker thread its event loop is not
running, so a queued Stop would never be delivered."
```

---

### Task 4: Attempt history in `RunStore` (phase E)

**Files:**
- Modify: `autofork/data/run_store.py`
- Test: `tests/test_run_store.py`

**Interfaces:**
- Consumes: `AttemptRecord.to_dict()` (Task 2).
- Produces: `RunStore.append_attempt(run_id, record) -> None`;
  `RunStore.set_chosen_attempt(run_id, n) -> None`; `create_run` writes `"attempts": []`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_run_store.py`:

```python
from autofork.core.training import AttemptRecord, ConvergenceVerdict


def make_record(n, r2=0.9, chosen=False):
    return AttemptRecord(
        n=n,
        tier="hybrid-mlp-cnn",
        hyperparams={"lr": 0.01, "epochs": 200},
        metrics={"r2_test": r2, "model_tier": "hybrid-mlp-cnn"},
        verdict=ConvergenceVerdict("converged", 63, True, "Converged at epoch 63."),
        epochs_run=63,
        duration_s=2.3,
        chosen=chosen,
    )


def test_create_run_starts_with_an_empty_attempt_list(tmp_path, matrix_df):
    store = RunStore(tmp_path)
    store.create_run("r1", {}, [1.0] * 10, 42, matrix_df)
    meta = json.loads((tmp_path / "r1" / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["attempts"] == []


def test_attempts_append_in_order(tmp_path, matrix_df):
    store = RunStore(tmp_path)
    store.create_run("r1", {}, [1.0] * 10, 42, matrix_df)
    store.append_attempt("r1", make_record(1, r2=0.2))
    store.append_attempt("r1", make_record(2, r2=0.9))
    meta = json.loads((tmp_path / "r1" / "run_meta.json").read_text(encoding="utf-8"))
    assert [a["n"] for a in meta["attempts"]] == [1, 2]
    assert meta["attempts"][1]["metrics"]["r2_test"] == 0.9
    assert meta["attempts"][0]["verdict"]["state"] == "converged"


def test_set_chosen_marks_exactly_one_attempt(tmp_path, matrix_df):
    store = RunStore(tmp_path)
    store.create_run("r1", {}, [1.0] * 10, 42, matrix_df)
    store.append_attempt("r1", make_record(1))
    store.append_attempt("r1", make_record(2))
    store.set_chosen_attempt("r1", 2)
    store.set_chosen_attempt("r1", 1)
    meta = json.loads((tmp_path / "r1" / "run_meta.json").read_text(encoding="utf-8"))
    assert [a["chosen"] for a in meta["attempts"]] == [True, False]


def test_appending_to_a_run_written_before_attempts_existed(tmp_path, matrix_df):
    """Older run_meta.json files have no attempts key and must still work."""
    store = RunStore(tmp_path)
    store.create_run("r1", {}, [1.0] * 10, 42, matrix_df)
    path = tmp_path / "r1" / "run_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    del meta["attempts"]
    path.write_text(json.dumps(meta), encoding="utf-8")

    store.append_attempt("r1", make_record(1))
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert len(reloaded["attempts"]) == 1
```

If `tests/test_run_store.py` has no `matrix_df` fixture and no `json` import, add both
at the top of the file:

```python
import json

import numpy as np
import pandas as pd
import pytest

from autofork.core.matrix import MATRIX_COLUMNS


@pytest.fixture
def matrix_df():
    rng = np.random.default_rng(0)
    sg = rng.uniform(0, 100, size=(12, 10))
    return pd.DataFrame(
        np.column_stack([np.arange(12), sg[:, 0], sg[:, 1], sg]),
        columns=MATRIX_COLUMNS,
    )
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_run_store.py -q`
Expected: FAIL — `KeyError: 'attempts'`.

- [ ] **Step 3: Implement**

In `autofork/data/run_store.py`, add `"attempts": []` to the `meta` dict inside
`create_run`, directly after `"matrix_rows"`:

```python
            "matrix_rows": int(len(matrix_df)),
            "attempts": [],
```

Append two methods to the class:

```python
    def append_attempt(self, run_id: str, record) -> None:
        """Add one training attempt to the run's history."""
        meta = self._read_meta(run_id)
        # .setdefault keeps runs written before attempts existed readable.
        meta.setdefault("attempts", []).append(record.to_dict())
        self._write_meta(run_id, meta)

    def set_chosen_attempt(self, run_id: str, n: int) -> None:
        """Mark attempt `n` as the one whose model the run uses. Exactly one wins."""
        meta = self._read_meta(run_id)
        for attempt in meta.setdefault("attempts", []):
            attempt["chosen"] = attempt["n"] == n
        self._write_meta(run_id, meta)
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_run_store.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/data/run_store.py tests/test_run_store.py
git commit -m "feat(data): per-run attempt history in run_meta.json

Records every training attempt alongside the existing metrics and
model_tier fields, which the chosen attempt still populates so older runs
stay readable. setdefault keeps run folders written before this change
loadable."
```

---

### Task 5: Live loss chart widget

**Files:**
- Create: `autofork/ui/widgets/training_studio/__init__.py` (empty)
- Create: `autofork/ui/widgets/training_studio/live_chart.py`
- Test: `tests/test_training_studio_widgets.py`

**Interfaces:**
- Consumes: `EpochUpdate`.
- Produces: `LiveLossChart(QWidget)` with `start_attempt(n)`, `append(update)`,
  `flush()`, `clear()`, and read-only `point_count`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_training_studio_widgets.py`:

```python
from autofork.core.training import EpochUpdate
from autofork.ui.widgets.training_studio.live_chart import LiveLossChart


def update(epoch, loss=1.0):
    return EpochUpdate(epoch=epoch, train_loss=loss, val_loss=loss * 0.9, lr=0.01)


def test_chart_starts_empty(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    assert chart.point_count == 0


def test_append_adds_one_point_per_epoch(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.start_attempt(1)
    for epoch in range(1, 6):
        chart.append(update(epoch, 1.0 / epoch))
    chart.flush()
    assert chart.point_count == 5


def test_starting_a_new_attempt_resets_the_series(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.start_attempt(1)
    chart.append(update(1))
    chart.start_attempt(2)
    chart.append(update(1))
    chart.flush()
    assert chart.point_count == 1


def test_clear_empties_the_chart(qtbot):
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.start_attempt(1)
    chart.append(update(1))
    chart.clear()
    assert chart.point_count == 0


def test_non_finite_losses_do_not_crash_the_redraw(qtbot):
    """A diverging run reports inf/nan; the chart must survive to show it."""
    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.start_attempt(1)
    chart.append(update(1, 1.0))
    chart.append(EpochUpdate(2, float("inf"), float("nan"), 0.01))
    chart.flush()
    assert chart.point_count == 2
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: FAIL — `ModuleNotFoundError: ...training_studio.live_chart`.

- [ ] **Step 3: Implement**

Create `autofork/ui/widgets/training_studio/__init__.py` as an empty file.

Create `autofork/ui/widgets/training_studio/live_chart.py`:

```python
"""Loss curve that grows one point per reported epoch."""
from __future__ import annotations

import math
import time

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget

from autofork.ui.theme import COLORS

# Redraws are throttled: 200 epochs of full redraws would starve the GUI thread
# without making the curve any more readable.
REDRAW_INTERVAL_S = 0.1


class LiveLossChart(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._epochs: list[int] = []
        self._train: list[float] = []
        self._val: list[float] = []
        self._last_draw = 0.0

        self._figure = Figure(figsize=(5, 2.6), tight_layout=True)
        self._axes = self._figure.add_subplot(111)
        self._canvas = FigureCanvasQTAgg(self._figure)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._canvas)
        self._render_empty("Pick a model and press Train to see the loss curve.")

    @property
    def point_count(self) -> int:
        return len(self._epochs)

    def start_attempt(self, n: int) -> None:
        self._epochs, self._train, self._val = [], [], []
        self._attempt = n
        self._last_draw = 0.0
        self._render_empty(f"Attempt {n} — waiting for the first epoch…")

    def append(self, update) -> None:
        self._epochs.append(update.epoch)
        self._train.append(update.train_loss)
        self._val.append(
            update.train_loss if update.val_loss is None else update.val_loss
        )
        now = time.monotonic()
        if now - self._last_draw >= REDRAW_INTERVAL_S:
            self._last_draw = now
            self._redraw()

    def flush(self) -> None:
        """Force the final redraw, so the last epochs are never left off."""
        self._redraw()

    def clear(self) -> None:
        self._epochs, self._train, self._val = [], [], []
        self._render_empty("Pick a model and press Train to see the loss curve.")

    def _render_empty(self, message: str) -> None:
        self._axes.clear()
        self._axes.set_axis_off()
        self._axes.text(
            0.5, 0.5, message, ha="center", va="center", fontsize=9,
            color=COLORS["signal_blue"], transform=self._axes.transAxes,
        )
        self._canvas.draw_idle()

    def _redraw(self) -> None:
        self._axes.clear()
        if not self._epochs:
            self._canvas.draw_idle()
            return
        self._axes.set_axis_on()
        self._axes.plot(self._epochs, self._train, label="train", linewidth=1.4)
        self._axes.plot(self._epochs, self._val, label="validation", linewidth=1.4)
        self._axes.set_xlabel("epoch", fontsize=8)
        self._axes.set_ylabel("loss", fontsize=8)
        self._axes.tick_params(labelsize=8)
        # A log scale keeps the interesting tail readable, but only when every
        # plotted value is finite and positive — a diverging run has neither.
        finite = [v for v in self._train + self._val if math.isfinite(v) and v > 0]
        if len(finite) == len(self._train) + len(self._val):
            self._axes.set_yscale("log")
        self._axes.legend(fontsize=8, frameon=False)
        self._canvas.draw_idle()
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: PASS, 5 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/training_studio/ tests/test_training_studio_widgets.py
git commit -m "feat(ui): live loss chart for the Training Studio

Grows one point per reported epoch, throttled to 10 redraws a second so a
200-epoch run does not starve the GUI thread. The log y-scale is applied
only when every value is finite and positive, so a diverging run still
renders instead of blanking the axes."
```

---

### Task 6: Verdict banner widget

**Files:**
- Create: `autofork/ui/widgets/training_studio/verdict_banner.py`
- Test: `tests/test_training_studio_widgets.py`

**Interfaces:**
- Consumes: `ConvergenceVerdict`, `Suggestion` (Task 1).
- Produces: `VerdictBanner(QWidget)` with `set_verdict(verdict, suggestion)`, `clear()`,
  signal `suggestion_accepted(object)` carrying the `Suggestion`, and read-only
  `headline_text`, `suggestion_visible`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training_studio_widgets.py`:

```python
from autofork.core.hyperparams import Suggestion
from autofork.core.training import ConvergenceVerdict
from autofork.ui.widgets.training_studio.verdict_banner import VerdictBanner


def test_banner_starts_blank(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    assert banner.headline_text == ""
    assert banner.suggestion_visible is False


def test_converged_and_beating_baseline_shows_no_suggestion(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("converged", 63, True, "Converged at epoch 63."), None
    )
    assert "Converged" in banner.headline_text
    assert banner.suggestion_visible is False


def test_below_baseline_says_there_is_no_signal(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("converged", 63, False, "Converged at epoch 63."), None
    )
    assert "no learnable signal" in banner.headline_text.lower()


def test_plateau_offers_its_suggestion(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    suggestion = Suggestion("Lower learning rate", {"lr": 0.003})
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, True, "Stopped improving."), suggestion
    )
    assert banner.suggestion_visible is True
    assert banner.button.text() == "Lower learning rate"


def test_clicking_the_suggestion_emits_it(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    suggestion = Suggestion("Increase epochs", {"epochs": 400})
    banner.set_verdict(
        ConvergenceVerdict("still_improving", 200, True, "Still improving."), suggestion
    )
    received = []
    banner.suggestion_accepted.connect(received.append)
    banner.button.click()
    assert received == [suggestion]


def test_clear_blanks_the_banner(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, True, "Stopped improving."),
        Suggestion("Lower learning rate", {}),
    )
    banner.clear()
    assert banner.headline_text == ""
    assert banner.suggestion_visible is False
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: FAIL — `ModuleNotFoundError: ...training_studio.verdict_banner`.

- [ ] **Step 3: Implement**

Create `autofork/ui/widgets/training_studio/verdict_banner.py`:

```python
"""Convergence verdict, baseline gate, and the one action worth taking next."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from autofork.ui.theme import COLORS

# Spec section 5. Below the baseline, more tuning is the wrong advice: no
# hyperparameter recovers a signal the data does not contain.
NO_SIGNAL_HEADLINE = "No learnable signal in this matrix"
NO_SIGNAL_DETAIL = (
    "The model did not beat a mean predictor. That is a data problem, not a "
    "hyperparameter one — check the envelope and the target vector."
)

# Keys must exist in theme.COLORS; the palette is fixed by DESIGN.md and has no
# red, so both "needs another go" states share amber with the other advisories.
_TONE = {
    "converged": "success",
    "still_improving": "signal_blue",
    "plateau": "amber",
    "diverging": "amber",
}


class VerdictBanner(QWidget):
    suggestion_accepted = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._suggestion = None

        self.headline = QLabel("")
        self.headline.setStyleSheet("font-weight:600;")
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setObjectName("Eyebrow")

        self.button = QPushButton("")
        self.button.clicked.connect(self._on_clicked)
        self.button.setVisible(False)

        row = QHBoxLayout()
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(self.headline)
        text.addWidget(self.detail)
        row.addLayout(text, 1)
        row.addWidget(self.button)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(row)

    @property
    def headline_text(self) -> str:
        return self.headline.text()

    @property
    def suggestion_visible(self) -> bool:
        return self.button.isVisible()

    def set_verdict(self, verdict, suggestion) -> None:
        self._suggestion = suggestion
        if not verdict.beats_baseline:
            self.headline.setText(NO_SIGNAL_HEADLINE)
            self.detail.setText(NO_SIGNAL_DETAIL)
            self.headline.setStyleSheet(
                f"font-weight:600; color:{COLORS['amber']};"
            )
            self.button.setVisible(False)
            return

        self.headline.setText(verdict.reason)
        self.detail.setText(
            f"{verdict.state.replace('_', ' ')} · stopped at epoch "
            f"{verdict.stopped_epoch} · beats the mean baseline"
        )
        tone = COLORS.get(_TONE.get(verdict.state, "signal_blue"), COLORS["signal_blue"])
        self.headline.setStyleSheet(f"font-weight:600; color:{tone};")

        if suggestion is None:
            self.button.setVisible(False)
        else:
            self.button.setText(suggestion.label)
            self.button.setVisible(True)

    def clear(self) -> None:
        self._suggestion = None
        self.headline.setText("")
        self.headline.setStyleSheet("font-weight:600;")
        self.detail.setText("")
        self.button.setVisible(False)

    def _on_clicked(self) -> None:
        if self._suggestion is not None:
            self.suggestion_accepted.emit(self._suggestion)
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: PASS, 11 tests.

The `_TONE` keys (`success`, `signal_blue`, `amber`) are all present in
`autofork/ui/theme.py`. Do not add palette entries — `COLORS` is fixed by `DESIGN.md`.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/training_studio/verdict_banner.py tests/test_training_studio_widgets.py
git commit -m "feat(ui): verdict banner with the baseline gate

Renders the convergence verdict and the single action worth taking next.
Below the mean baseline it says so plainly and hides the suggestion: no
hyperparameter recovers a signal the data does not contain, and offering
one there would send the engineer chasing noise."
```

---

### Task 7: Attempt table widget

**Files:**
- Create: `autofork/ui/widgets/training_studio/attempt_table.py`
- Test: `tests/test_training_studio_widgets.py`

**Interfaces:**
- Consumes: `AttemptRecord` (Task 2).
- Produces: `AttemptTable(QWidget)` with `add(record)`, `mark_chosen(n)`, `clear()`,
  and the `table` QTableWidget exposed for assertions.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training_studio_widgets.py`:

```python
from autofork.core.training import AttemptRecord
from autofork.ui.widgets.training_studio.attempt_table import AttemptTable


def record(n, r2=0.9, state="converged"):
    return AttemptRecord(
        n=n,
        tier="hybrid-mlp-cnn",
        hyperparams={"lr": 0.01, "epochs": 200},
        metrics={"r2_test": r2},
        verdict=ConvergenceVerdict(state, 63, True, "reason"),
        epochs_run=63,
        duration_s=2.3,
    )


def test_table_starts_empty(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    assert table.table.rowCount() == 0


def test_each_attempt_adds_a_row_newest_first(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1, r2=0.2))
    table.add(record(2, r2=0.9))
    assert table.table.rowCount() == 2
    assert table.table.item(0, 0).text() == "2"


def test_r_squared_is_shown_to_three_decimals(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1, r2=0.94237))
    assert table.table.item(0, 3).text() == "0.942"


def test_mark_chosen_flags_one_row_only(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1))
    table.add(record(2))
    table.mark_chosen(1)
    table.mark_chosen(2)
    texts = [table.table.item(row, 5).text() for row in range(2)]
    assert texts.count("✓") == 1


def test_clear_empties_the_table(qtbot):
    table = AttemptTable()
    qtbot.addWidget(table)
    table.add(record(1))
    table.clear()
    assert table.table.rowCount() == 0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: FAIL — `ModuleNotFoundError: ...training_studio.attempt_table`.

- [ ] **Step 3: Implement**

Create `autofork/ui/widgets/training_studio/attempt_table.py`:

```python
"""Attempt history — what was tried, and how it went."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

COLUMNS = ("#", "Model", "Hyperparameters", "R² test", "Verdict", "Used")


class AttemptTable(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._rows_by_n: dict[int, int] = {}

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(2, QHeaderView.Stretch)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)

    def add(self, record) -> None:
        """Insert newest-first, so the latest attempt never scrolls out of view."""
        self.table.insertRow(0)
        # Existing rows shifted down by one.
        self._rows_by_n = {n: row + 1 for n, row in self._rows_by_n.items()}
        self._rows_by_n[record.n] = 0

        values = (
            str(record.n),
            record.tier,
            " · ".join(f"{key}={value}" for key, value in record.hyperparams.items()),
            f"{record.metrics.get('r2_test', float('nan')):.3f}",
            record.verdict.state.replace("_", " "),
            "",
        )
        for column, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setTextAlignment(
                Qt.AlignLeft | Qt.AlignVCenter
                if column == 2
                else Qt.AlignCenter
            )
            self.table.setItem(0, column, item)

    def mark_chosen(self, n: int) -> None:
        for attempt_n, row in self._rows_by_n.items():
            item = self.table.item(row, len(COLUMNS) - 1)
            if item is not None:
                item.setText("✓" if attempt_n == n else "")

    def clear(self) -> None:
        self.table.setRowCount(0)
        self._rows_by_n = {}
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: PASS, 16 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/training_studio/attempt_table.py tests/test_training_studio_widgets.py
git commit -m "feat(ui): attempt history table

Newest-first so the latest run never scrolls out of view, which is the
whole point of keeping the history visible while iterating."
```

---

### Task 8: Model and hyperparameter panel

**Files:**
- Create: `autofork/ui/widgets/training_studio/model_panel.py`
- Test: `tests/test_training_studio_widgets.py`

**Interfaces:**
- Consumes: `HYPERPARAM_SCHEMA`, `specs_for`, `defaults_for`, `validate_hyperparams`,
  `HyperparamError`.
- Produces: `ModelPanel(QWidget)` with `tier` property, `values()` (raises
  `HyperparamError`), `set_values(dict)`, `set_error(field, message)`, `clear_error()`,
  signal `tier_changed(str)`, and `editors: dict[str, QWidget]`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training_studio_widgets.py`:

```python
import pytest

from autofork.core.hyperparams import HyperparamError, defaults_for
from autofork.ui.widgets.training_studio.model_panel import ModelPanel


def test_panel_starts_on_the_sklearn_tier_with_its_defaults(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.tier == "sklearn-placeholder"
    assert panel.values() == defaults_for("sklearn-placeholder")


def test_switching_tier_rebuilds_the_form(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    assert set(panel.editors) == {"lr", "epochs", "batch_size", "weight_decay"}
    assert panel.values() == defaults_for("hybrid-mlp-cnn")


def test_switching_tier_emits_the_change(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    seen = []
    panel.tier_changed.connect(seen.append)
    panel.set_tier("hybrid-mlp-cnn")
    assert seen == ["hybrid-mlp-cnn"]


def test_set_values_prefills_the_form(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_values({"lr": 0.003, "epochs": 400, "batch_size": 32,
                      "weight_decay": 1e-5})
    assert panel.values()["lr"] == pytest.approx(0.003)
    assert panel.values()["epochs"] == 400
    assert panel.values()["batch_size"] == 32


def test_an_out_of_range_entry_raises_with_its_field(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.editors["lr"].setText("99")
    with pytest.raises(HyperparamError) as excinfo:
        panel.values()
    assert excinfo.value.field == "lr"


def test_an_unparseable_entry_raises_with_its_field(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.editors["epochs"].setText("lots")
    with pytest.raises(HyperparamError) as excinfo:
        panel.values()
    assert excinfo.value.field == "epochs"


def test_set_error_shows_the_message_and_clear_hides_it(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_error("lr", "Learning rate must be at most 0.1")
    assert panel.error_label.isVisible()
    assert "0.1" in panel.error_label.text()
    panel.clear_error()
    assert not panel.error_label.isVisible()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: FAIL — `ModuleNotFoundError: ...training_studio.model_panel`.

- [ ] **Step 3: Implement**

Create `autofork/ui/widgets/training_studio/model_panel.py`:

```python
"""Stages 1 and 2 — pick a model, set its hyperparameters.

The form is generated from HYPERPARAM_SCHEMA, so adding a model tier later
needs no change here.
"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    HyperparamError,
    defaults_for,
    specs_for,
    validate_hyperparams,
)
from autofork.ui.theme import COLORS

TIER_LABELS = {
    "sklearn-placeholder": "Placeholder (sklearn)",
    "hybrid-mlp-cnn": "Hybrid MLP+CNN (PyTorch)",
}


class ModelPanel(QWidget):
    tier_changed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.editors: dict[str, QWidget] = {}

        self.tier_combo = QComboBox()
        for tier in HYPERPARAM_SCHEMA:
            self.tier_combo.addItem(TIER_LABELS.get(tier, tier), tier)
        self.tier_combo.currentIndexChanged.connect(self._on_tier_changed)

        self.form_host = QWidget()
        self.form = QFormLayout(self.form_host)
        self.form.setContentsMargins(0, 0, 0, 0)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(f"color:{COLORS['amber']}; font-size:11px;")
        self.error_label.setVisible(False)

        model_label = QLabel("MODEL")
        model_label.setObjectName("Eyebrow")
        hp_label = QLabel("HYPERPARAMETERS")
        hp_label.setObjectName("Eyebrow")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(model_label)
        layout.addWidget(self.tier_combo)
        layout.addWidget(hp_label)
        layout.addWidget(self.form_host)
        layout.addWidget(self.error_label)

        self._build_form()

    @property
    def tier(self) -> str:
        return self.tier_combo.currentData()

    def set_tier(self, tier: str) -> None:
        index = self.tier_combo.findData(tier)
        if index >= 0:
            self.tier_combo.setCurrentIndex(index)

    def values(self) -> dict:
        """Parsed and validated hyperparameters. Raises HyperparamError (NFR-4)."""
        raw: dict = {}
        for spec in specs_for(self.tier):
            editor = self.editors[spec.name]
            if spec.kind == "choice":
                raw[spec.name] = editor.currentData()
                continue
            text = editor.text().strip()
            try:
                raw[spec.name] = float(text)
            except ValueError:
                raise HyperparamError(
                    spec.name, f"{spec.label} must be a number"
                ) from None
        return validate_hyperparams(self.tier, raw)

    def set_values(self, values: dict) -> None:
        for spec in specs_for(self.tier):
            if spec.name not in values:
                continue
            value = values[spec.name]
            editor = self.editors[spec.name]
            if spec.kind == "choice":
                index = editor.findData(
                    tuple(value) if isinstance(value, list) else value
                )
                if index >= 0:
                    editor.setCurrentIndex(index)
            else:
                editor.setText(self._format(spec, value))

    def set_error(self, field: str, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(True)
        editor = self.editors.get(field)
        if isinstance(editor, QLineEdit):
            editor.setFocus()

    def clear_error(self) -> None:
        self.error_label.setText("")
        self.error_label.setVisible(False)

    def set_enabled_inputs(self, enabled: bool) -> None:
        self.tier_combo.setEnabled(enabled)
        self.form_host.setEnabled(enabled)

    @staticmethod
    def _format(spec, value) -> str:
        return str(int(value)) if spec.kind == "int" else f"{float(value):g}"

    def _on_tier_changed(self) -> None:
        self._build_form()
        self.clear_error()
        self.tier_changed.emit(self.tier)

    def _build_form(self) -> None:
        while self.form.count():
            item = self.form.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.editors = {}

        defaults = defaults_for(self.tier)
        for spec in specs_for(self.tier):
            if spec.kind == "choice":
                editor = QComboBox()
                for choice in spec.choices:
                    editor.addItem(str(choice), choice)
                editor.setCurrentIndex(list(spec.choices).index(spec.default))
            else:
                editor = QLineEdit(self._format(spec, defaults[spec.name]))
            editor.setToolTip(spec.help)
            self.editors[spec.name] = editor
            self.form.addRow(spec.label, editor)
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: PASS, 23 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/training_studio/model_panel.py tests/test_training_studio_widgets.py
git commit -m "feat(ui): schema-driven model and hyperparameter panel

The form is generated from HYPERPARAM_SCHEMA rather than hand-built per
tier, so adding a model tier later needs no UI change. Parse failures and
range violations both surface as HyperparamError against their field,
matching how envelope and target errors already behave."
```

---

### Task 9: The Studio dialog

**Files:**
- Create: `autofork/ui/widgets/training_studio/dialog.py`
- Test: `tests/test_training_studio.py`

**Interfaces:**
- Consumes: every widget from Tasks 5–8, `TrainingWorker`, `AttemptRecord`,
  `suggest_next`.
- Produces: `TrainingStudioDialog(QDialog)` with `set_matrix(df, seed)`, `reset()`,
  signal `model_accepted(object)` carrying the chosen `TrainingOutcome`, plus
  `attempt_count`, and the widgets `model_panel`, `chart`, `banner`, `attempts`,
  `btn_train`, `btn_stop`, `btn_use`, `stage_badges`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_training_studio.py`:

```python
"""Studio dialog wiring. Training runs synchronously here: the tests drive the
worker directly rather than through its thread, so there is nothing to wait on.
"""
import numpy as np
import pandas as pd
import pytest

from autofork.core.matrix import MATRIX_COLUMNS
from autofork.ui.widgets.training_studio.dialog import TrainingStudioDialog


def fake_matrix(n=80):
    rng = np.random.default_rng(0)
    sg = rng.uniform(0, 100, size=(n, 10))
    angle = sg[:, 0] * 1.5 + 10
    load = sg[:, 1] * 0.8 + 5
    return pd.DataFrame(
        np.column_stack([np.arange(n), angle, load, sg]), columns=MATRIX_COLUMNS
    )


@pytest.fixture
def studio(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    dialog.set_matrix(fake_matrix(), seed=42)
    dialog.model_panel.set_tier("hybrid-mlp-cnn")
    dialog.model_panel.set_values({"epochs": 50})
    return dialog


def train_once(dialog):
    """Run one attempt on this thread, bypassing the queued signal."""
    dialog._start_attempt(direct=True)


def test_train_is_disabled_without_a_matrix(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    assert dialog.btn_train.isEnabled() is False


def test_matrix_enables_training(studio):
    assert studio.btn_train.isEnabled() is True
    assert studio.btn_use.isEnabled() is False


def test_one_attempt_fills_chart_banner_and_table(studio):
    train_once(studio)
    assert studio.attempt_count == 1
    assert studio.chart.point_count > 0
    assert studio.banner.headline_text != ""
    assert studio.attempts.table.rowCount() == 1


def test_a_second_attempt_appends_to_the_history(studio):
    train_once(studio)
    train_once(studio)
    assert studio.attempt_count == 2
    assert studio.attempts.table.rowCount() == 2


def test_training_enables_use_this_model(studio):
    train_once(studio)
    assert studio.btn_use.isEnabled() is True


def test_use_this_model_emits_the_outcome_and_marks_the_attempt(studio):
    train_once(studio)
    received = []
    studio.model_accepted.connect(received.append)
    studio.btn_use.click()
    assert len(received) == 1
    assert received[0].model is not None
    chosen = [
        studio.attempts.table.item(row, 5).text()
        for row in range(studio.attempts.table.rowCount())
    ]
    assert chosen.count("✓") == 1


def test_stage_badges_advance_with_progress(studio):
    assert studio.stage_badges[3].text() == "4"
    train_once(studio)
    assert studio.stage_badges[2].text() == "✓"
    assert studio.stage_badges[3].text() == "✓"


def test_an_invalid_hyperparameter_never_starts_training(studio):
    studio.model_panel.editors["lr"].setText("99")
    train_once(studio)
    assert studio.attempt_count == 0
    assert studio.model_panel.error_label.isVisible()
    assert "Learning rate" in studio.model_panel.error_label.text()


def test_accepting_a_suggestion_prefills_the_form(studio):
    from autofork.core.hyperparams import Suggestion

    studio.banner.suggestion_accepted.emit(Suggestion("Increase epochs", {"epochs": 120}))
    assert studio.model_panel.values()["epochs"] == 120


def test_reset_clears_everything(studio):
    train_once(studio)
    studio.reset()
    assert studio.attempt_count == 0
    assert studio.attempts.table.rowCount() == 0
    assert studio.chart.point_count == 0
    assert studio.banner.headline_text == ""
    assert studio.btn_use.isEnabled() is False
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio.py -q`
Expected: FAIL — `ModuleNotFoundError: ...training_studio.dialog`.

- [ ] **Step 3: Implement**

Create `autofork/ui/widgets/training_studio/dialog.py`:

```python
"""Training Studio — the cockpit for the 4-stage training workflow.

Stages are shown as status, not navigation: the strip marks progress and gates
buttons, but never forces the engineer to step back and forth. The workflow is
a loop, and a wizard would hide the previous attempt exactly when it is needed
for comparison.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from autofork.core.hyperparams import HyperparamError, suggest_next
from autofork.core.training import AttemptRecord
from autofork.ui.theme import BADGE_STATES, amber_style
from autofork.ui.widgets.training_studio.attempt_table import AttemptTable
from autofork.ui.widgets.training_studio.live_chart import LiveLossChart
from autofork.ui.widgets.training_studio.model_panel import ModelPanel
from autofork.ui.widgets.training_studio.verdict_banner import VerdictBanner
from autofork.workers.training_worker import TrainingWorker

STAGES = ("Select model", "Set hyperparameters", "Train", "Evaluate")


def _badge(text: str) -> QLabel:
    badge = QLabel(text)
    badge.setObjectName("StepBadge")
    badge.setFixedSize(24, 24)
    badge.setAlignment(Qt.AlignCenter)
    badge.setStyleSheet(BADGE_STATES["idle"])
    return badge


class TrainingStudioDialog(QDialog):
    request_train = Signal(object, str, int, object)
    model_accepted = Signal(object)  # TrainingOutcome

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AutoFork — Training Studio")
        self.resize(980, 700)

        self._matrix = None
        self._seed = 42
        self._attempt_count = 0
        self._last_outcome = None
        self._training = False

        self._build_ui()
        self._start_worker()
        self._refresh_stages()

    # ---- construction ----------------------------------------------------
    def _build_ui(self) -> None:
        self.stage_badges: list[QLabel] = []
        strip = QHBoxLayout()
        for position, name in enumerate(STAGES, start=1):
            badge = _badge(str(position))
            label = QLabel(name)
            label.setObjectName("Eyebrow")
            self.stage_badges.append(badge)
            strip.addWidget(badge)
            strip.addWidget(label)
            if position < len(STAGES):
                strip.addWidget(QLabel("→"))
        strip.addStretch(1)

        self.model_panel = ModelPanel()
        self.btn_train = QPushButton("Train")
        self.btn_train.setObjectName("Primary")
        self.btn_train.setEnabled(False)
        # Wrapped: clicked() would otherwise pass its `checked` bool straight
        # into `direct`, making the test-only path depend on Qt's argument.
        self.btn_train.clicked.connect(lambda: self._start_attempt())
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop)

        rail = QVBoxLayout()
        rail.addWidget(self.model_panel)
        rail.addWidget(self.btn_train)
        rail.addWidget(self.btn_stop)
        rail.addStretch(1)
        rail_host = QWidget()
        rail_host.setLayout(rail)
        rail_host.setFixedWidth(280)

        self.banner = VerdictBanner()
        self.banner.suggestion_accepted.connect(self._on_suggestion)
        self.chart = LiveLossChart()
        self.attempts = AttemptTable()

        right = QVBoxLayout()
        right.addWidget(self.banner)
        right.addWidget(self.chart, 1)
        history_label = QLabel("ATTEMPT HISTORY")
        history_label.setObjectName("Eyebrow")
        right.addWidget(history_label)
        right.addWidget(self.attempts, 1)
        right_host = QWidget()
        right_host.setLayout(right)

        body = QHBoxLayout()
        body.addWidget(rail_host)
        body.addWidget(right_host, 1)

        note = QLabel(
            "⚠ PLACEHOLDER — strain is a synthetic stub (PRD M5). Metrics describe "
            "the stub's structure, not the physical bench."
        )
        note.setWordWrap(True)
        note.setStyleSheet(amber_style())

        self.btn_use = QPushButton("Use this model")
        self.btn_use.setObjectName("Primary")
        self.btn_use.setEnabled(False)
        self.btn_use.clicked.connect(self._on_use)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)
        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(close_button)
        footer.addWidget(self.btn_use)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 20, 20, 20)
        outer.setSpacing(12)
        outer.addLayout(strip)
        outer.addWidget(self._divider())
        outer.addLayout(body, 1)
        outer.addWidget(note)
        outer.addLayout(footer)

    @staticmethod
    def _divider() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Plain)
        return line

    def _start_worker(self) -> None:
        self.thread = QThread(self)
        self.worker = TrainingWorker()
        self.worker.moveToThread(self.thread)
        self.request_train.connect(self.worker.train)
        self.worker.epoch.connect(self._on_epoch)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.thread.start()

    # ---- public API ------------------------------------------------------
    @property
    def attempt_count(self) -> int:
        return self._attempt_count

    def set_matrix(self, df, seed: int) -> None:
        self._matrix = df
        self._seed = seed
        self.btn_train.setEnabled(df is not None)
        self._refresh_stages()

    def reset(self) -> None:
        self._attempt_count = 0
        self._last_outcome = None
        self.attempts.clear()
        self.chart.clear()
        self.banner.clear()
        self.btn_use.setEnabled(False)
        self._refresh_stages()

    # ---- actions ---------------------------------------------------------
    def _start_attempt(self, direct: bool = False) -> None:
        """Begin one training attempt.

        `direct=True` runs the worker slot on this thread — used by tests so
        there is no thread to wait on.
        """
        if self._matrix is None or self._training:
            return
        self.model_panel.clear_error()
        try:
            hyperparams = self.model_panel.values()
        except HyperparamError as exc:
            self.model_panel.set_error(exc.field, str(exc))
            return

        self._set_training(True)
        self.chart.start_attempt(self._attempt_count + 1)
        self.banner.clear()
        tier = self.model_panel.tier
        if direct:
            self.worker.train(self._matrix, tier, self._seed, hyperparams)
        else:
            self.request_train.emit(self._matrix, tier, self._seed, hyperparams)

    def _on_stop(self) -> None:
        self.worker.cancel()
        self.btn_stop.setEnabled(False)

    def _on_use(self) -> None:
        if self._last_outcome is None:
            return
        self.attempts.mark_chosen(self._attempt_count)
        self.model_accepted.emit(self._last_outcome)

    def _on_suggestion(self, suggestion) -> None:
        self.model_panel.set_values(suggestion.values)

    # ---- worker signals --------------------------------------------------
    def _on_epoch(self, update) -> None:
        self.chart.append(update)

    def _on_finished(self, outcome) -> None:
        self.chart.flush()
        self._attempt_count += 1
        self._last_outcome = outcome

        record = AttemptRecord.from_outcome(self._attempt_count, outcome)
        self.attempts.add(record)

        suggestion = suggest_next(
            outcome.verdict, outcome.tier, outcome.hyperparams
        )
        self.banner.set_verdict(outcome.verdict, suggestion)

        self._set_training(False)
        self.btn_use.setEnabled(True)
        self._refresh_stages()

    def _on_failed(self, message: str, field: str) -> None:
        self._set_training(False)
        self.model_panel.set_error(field, message)
        self._refresh_stages()

    # ---- state -----------------------------------------------------------
    def _set_training(self, training: bool) -> None:
        self._training = training
        self.btn_train.setEnabled(not training and self._matrix is not None)
        self.btn_stop.setEnabled(training)
        self.model_panel.set_enabled_inputs(not training)
        self._refresh_stages()

    def _refresh_stages(self) -> None:
        trained = self._attempt_count > 0
        states = (
            "done",
            "done" if self._matrix is not None else "idle",
            "active" if self._training else ("done" if trained else "idle"),
            "done" if trained else "idle",
        )
        for index, (badge, state) in enumerate(zip(self.stage_badges, states)):
            badge.setStyleSheet(BADGE_STATES[state])
            badge.setText("✓" if state == "done" else str(index + 1))

    def closeEvent(self, event) -> None:
        """Stop any run in flight and join the thread before the window goes."""
        self.worker.cancel()
        self.thread.quit()
        self.thread.wait(5000)
        super().closeEvent(event)
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio.py -q`
Expected: PASS, 10 tests.

Note on `test_stage_badges_advance_with_progress`: stage 1 is always `done` (a tier is
always selected), so its badge shows ✓ from the start. The test asserts on stages 3 and 4
only, which are the ones that actually move.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/training_studio/dialog.py tests/test_training_studio.py
git commit -m "feat(ui): Training Studio cockpit dialog

Four stages shown as status rather than navigation: the strip gates buttons
and marks progress but never forces stepping back and forth, because the
workflow is a loop and a wizard would hide the previous attempt exactly
when it is needed for comparison. Retrain therefore costs two clicks with
the history still on screen.

closeEvent cancels any run in flight and joins the worker thread, so
closing mid-training cannot leave an orphaned thread behind."
```

---

### Task 10: Wire the Studio into `MainWindow`

**Files:**
- Modify: `autofork/ui/main_window.py`
- Modify: `autofork/workers/iteration_worker.py`
- Test: `tests/test_widgets.py`, `tests/test_iteration_worker.py`

**Interfaces:**
- Consumes: `TrainingStudioDialog.model_accepted`, `IterationWorker.set_model`,
  `RunStore.append_attempt` / `set_chosen_attempt`.
- Produces: nothing consumed by later tasks.

This task removes `IterationWorker.train()` and the `trained` signal **together with**
the wiring that uses them, so the app is never left half-disconnected.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_iteration_worker.py`:

```python
def test_worker_no_longer_trains():
    """Training moved to TrainingWorker; this worker only sweeps and predicts."""
    worker = IterationWorker()
    assert not hasattr(worker, "train")
    assert not hasattr(worker, "trained")
```

Append to `tests/test_widgets.py`:

```python
def test_step_two_opens_the_studio(qtbot, tmp_path):
    window = MainWindow(tmp_path)
    qtbot.addWidget(window)
    assert "Studio" in window.btn_train.text()
    assert not hasattr(window, "tier_combo")
    assert not hasattr(window, "hp_row_widget")


def test_studio_button_is_gated_on_a_matrix(qtbot, tmp_path):
    window = MainWindow(tmp_path)
    qtbot.addWidget(window)
    assert window.btn_train.isEnabled() is False


def test_placeholder_banner_no_longer_calls_the_strain_random(qtbot, tmp_path):
    """Phase A replaced the uniform-random stub with a synthetic rosette."""
    window = MainWindow(tmp_path)
    qtbot.addWidget(window)
    assert "random stub" not in window.placeholder_banner.text()
    assert "synthetic stub" in window.placeholder_banner.text()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_widgets.py -q`
Expected: FAIL — `AssertionError` on the button text.

- [ ] **Step 3: Remove the old training controls**

In `autofork/ui/main_window.py`:

1. Delete the tier selector and hyperparameter row — everything from
   `# Model-tier selector (F3.4 / PRD §7 two-tier table).` down to and including
   `self.tier_combo.currentIndexChanged.connect(self._on_tier_changed)`.
2. Delete the methods `_on_tier_changed`, `_read_hyperparams`, and `_on_train`.
3. Delete the `request_train` signal and its `self.request_train.connect(self.worker.train)`
   line, plus `self.worker.trained.connect(self._on_trained)`.
4. Remove the now-unused imports `QComboBox` and `HYBRID_TIER`.

Then, in `autofork/workers/iteration_worker.py`, delete the whole `train` slot and the
`trained` signal, and drop the imports they alone used: `compute_diagnostics`,
`make_regressor`, `split_matrix`. Update the module docstring's first line to:

```python
"""NFR-1 — off-thread orchestration of the sweep and prediction.
```
5. Rename the step-2 hint to match the new flow:

```python
        step2_title = QLabel("Train Model")
        step2_hint = QLabel("Pick a model, tune it, and train in the Studio.")
```

6. Point the button at the Studio:

```python
        self.btn_train = QPushButton("Open Training Studio →")
        self.btn_train.setObjectName("Primary")
        self.btn_train.setEnabled(False)
        self.btn_train.clicked.connect(self._on_open_studio)
        flow_l.addWidget(self.btn_train)
```

- [ ] **Step 4: Add the Studio and its handlers**

Add the import beside the other widget imports:

```python
from autofork.ui.widgets.training_studio.dialog import TrainingStudioDialog
```

In `__init__`, beside the other dialogs:

```python
        self.studio = TrainingStudioDialog(self)
        self.studio.model_accepted.connect(self._on_model_accepted)
```

Give the placeholder banner a name so it can be asserted on and correct its wording —
strain is no longer random:

```python
        self.placeholder_banner = QLabel(
            "⚠ PLACEHOLDER — strain is a synthetic stub (PRD M5). "
            "Metrics & recommendation have no physical meaning yet."
        )
        self.placeholder_banner.setWordWrap(True)
        self.placeholder_banner.setStyleSheet(amber_style())
        layout.addWidget(self.placeholder_banner)
```

Add the two handlers beside `_on_open_report`:

```python
    def _on_open_studio(self) -> None:
        self.studio.set_matrix(self.worker.matrix, self.seed)
        self.studio.show()
        self.studio.raise_()
        self.studio.activateWindow()

    def _on_model_accepted(self, outcome) -> None:
        """Adopt the Studio's model: fill the cards, persist, enable Predict."""
        metrics = outcome.metrics
        self.card_r2.set_value(f"{metrics['r2_test']:.3f}")
        self.card_mae_angle.set_value(f"{metrics['mae_angle']:.2f}")
        self.card_mae_load.set_value(f"{metrics['mae_load']:.2f}")
        self.report_dialog.update_report(metrics, outcome.diagnostics)
        self.worker.set_model(outcome.model)

        if self.current_run_id:
            record = AttemptRecord.from_outcome(self.studio.attempt_count, outcome)
            self.store.append_attempt(self.current_run_id, record)
            self.store.set_chosen_attempt(self.current_run_id, record.n)
            self.store.save_training(
                self.current_run_id, outcome.model, metrics,
                self.report_dialog.charts.to_png_bytes(),
            )

        self._set_status("Model adopted (metrics are PLACEHOLDER)")
        self.btn_predict.setEnabled(True)
        self.btn_open_report.setEnabled(True)
        self._refresh_step_badges()
```

Add the import for `AttemptRecord`:

```python
from autofork.core.training import AttemptRecord
```

- [ ] **Step 5: Update the remaining references**

- `_refresh_step_badges` reads `self.worker.model`, which `set_model` now fills — no
  change needed.
- `_on_matrix_ready`: after `self.btn_train.setEnabled(True)`, add
  `self.studio.set_matrix(df, self.seed)` and `self.studio.reset()` so a new matrix
  starts a fresh attempt history.
- `_on_reset`: add `self.studio.reset()` and `self.studio.close()` beside the other
  dialog teardown.
- Delete `_on_trained` entirely — `_on_model_accepted` replaces it.
- `_set_busy` still disables `btn_train`; leave it, and in `_end_busy` re-enable it with
  `self.btn_train.setEnabled(self.worker.matrix is not None)`.

- [ ] **Step 6: Delete the tests for the path that no longer exists**

Five existing tests cover training through the main window and `IterationWorker`.
Delete exactly these — each is replaced by a test written earlier in this plan:

| Delete | File | Replaced by |
|---|---|---|
| `test_tier_dropdown_toggles_hyperparam_row` | `tests/test_widgets.py` | `test_switching_tier_rebuilds_the_form` (Task 8) |
| `test_invalid_hyperparams_do_not_dispatch` | `tests/test_widgets.py` | `test_an_invalid_hyperparameter_never_starts_training` (Task 9) |
| `test_train_then_predict_flow` | `tests/test_iteration_worker.py` | `test_set_model_enables_prediction` (Task 3) |
| `test_train_before_matrix_emits_failed` | `tests/test_iteration_worker.py` | `test_a_matrix_too_small_to_split_fails_clearly` (Task 3) |
| `test_train_hybrid_tier` | `tests/test_iteration_worker.py` | `test_train_emits_epochs_then_an_outcome` (Task 3) |

After deleting, remove any import in those two files left unused (in
`tests/test_iteration_worker.py` this is typically `HYBRID_TIER`).

- [ ] **Step 7: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: PASS.

- [ ] **Step 8: Update `CLAUDE.md`**

Replace the "Training core (2026-07-26)" paragraph's last sentence with:

```markdown
Training Studio (2026-07-26): step 2 opens a non-modal cockpit window
(`TrainingStudioDialog`) running the four-stage workflow — select model → set
hyperparameters → train → evaluate — with a live loss curve, a Stop button, a
convergence verdict with baseline gate, and per-run attempt history in
`run_meta.json`. Automatic hyperparameter tuning (spec phase D) is still deferred.
```

Update the architecture tree, replacing the `training_report_dialog.py` line's
neighbours with:

```
│   │   ├── training_studio/          # PRD F3.4: 4-stage training cockpit
│   │   │   ├── dialog.py             # shell, stage strip, worker wiring
│   │   │   ├── model_panel.py        # stages 1-2: tier + schema-driven HP form
│   │   │   ├── live_chart.py         # stage 3: loss curve, one point per epoch
│   │   │   ├── verdict_banner.py     # stage 4: verdict + baseline gate
│   │   │   └── attempt_table.py      # attempt history
```

And in the workers block:

```
├── workers/
│   ├── iteration_worker.py  # NFR-1: sweep + predict
│   └── training_worker.py   # NFR-1: training, epoch streaming, cancellation
```

Update the `run_meta.json` line under "Data Model Reference" to mention `attempts`.

- [ ] **Step 9: Commit**

```bash
git add autofork/ui/main_window.py autofork/workers/iteration_worker.py \
        tests/test_widgets.py tests/test_iteration_worker.py CLAUDE.md
git commit -m "feat(ui): step 2 opens the Training Studio

The tier dropdown and epochs/lr row leave the left column; all model
decisions now live in the Studio, which hands its chosen model back through
model_accepted. IterationWorker adopts it via set_model so Predict is
unchanged.

Also corrects the PLACEHOLDER banner: it still described strain as a random
stub, which stopped being true when the synthetic rosette landed."
```

---

## What this plan does not cover

**Phase D — automatic hyperparameter tuning** (`core/tuning.py`, successive halving,
the measured cost estimate, and the amber advisory above 60 s) is deliberately left for
its own plan. It is an escalation *within* stage 2, not part of the workflow's spine:
the Studio is complete and useful without it, and every piece it needs — the epoch
callback, the verdict, the attempt record — exists once this plan lands.

Phase E (attempt history) is folded into Task 4 and Task 10 rather than deferred,
because the attempt table built in Task 7 wants somewhere to persist to, and splitting
those apart would mean shipping a history that silently forgets itself.
