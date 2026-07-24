# Hybrid MLP+CNN Model Swap-in Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a PyTorch Hybrid MLP+CNN regressor as a second, coexisting model tier selectable per run from the Train panel, behind the existing `Regressor` seam.

**Architecture:** New `HybridMLPCNN` implements the same `fit`/`predict`/`save`/`load` interface as `SklearnPlaceholder`. A `make_regressor(tier, seed, **hp)` factory in `core/model.py` picks the tier. The worker's `train` slot widens to `(tier, seed, hyperparams)`; `RunStore` delegates persistence to `model.save(folder)`. The UI gains a tier dropdown + epochs/lr fields shown only for Hybrid. Sweep, strain stub, matrix, `recommend`, and `diagnostics` are untouched.

**Tech Stack:** Python 3.12, PySide6, PyTorch (new), scikit-learn, numpy, pandas, pytest, pytest-qt.

## Global Constraints

- Python `^3.12`; Poetry via `python -m poetry`.
- `core/` stays Qt-free and unit-testable; only `workers/` imports Qt from the science side.
- `Regressor` protocol is the swap seam (ML-1) — sweep/strain/matrix/recommend/diagnostics code must NOT change.
- NFR-2 reproducibility: same envelope + target + seed → same matrix, model, recommendation. Seed recorded per run.
- NFR-4 fail-safe: invalid input reported with the offending field; never train/predict on broken input.
- Both tiers produce PLACEHOLDER metrics (strain still stubbed) — keep the disclaimer labels.
- Existing 42 tests must stay green.
- CNN reshape governed by one module constant `SG_GRID_SHAPE = (2, 5)`.
- Hybrid defaults: `epochs=200`, `lr=0.01`. Tests use tiny epochs (~5) for speed.
- Commit after each task. Run tests via `python -m poetry run pytest`.

---

### Task 1: Add torch dependency

**Files:**
- Modify: `pyproject.toml` (dependencies array)

**Interfaces:**
- Consumes: nothing.
- Produces: `torch` importable in the environment.

- [ ] **Step 1: Add torch to dependencies**

In `pyproject.toml`, under the `[project]` `dependencies` array (alongside `"scikit-learn (>=1.6.1,<2.0.0)"`), add:

```toml
    "torch (>=2.6,<3.0)",
```

- [ ] **Step 2: Install**

Run: `python -m poetry install`
Expected: resolves and installs torch (CPU build). May take several minutes.

- [ ] **Step 3: Verify import**

Run: `python -c "import torch; print(torch.__version__)"`
Expected: prints a version `2.6.x` or higher, no traceback.

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml poetry.lock
git commit -m "build: add torch (CPU) for Hybrid MLP+CNN tier"
```

---

### Task 2: HybridMLPCNN model

**Files:**
- Create: `autofork/core/model_hybrid.py`
- Test: `tests/test_model_hybrid.py`

**Interfaces:**
- Consumes: `SG_COLUMNS` from `autofork.core.matrix` (list of 10 column names, already exists).
- Produces:
  - `SG_GRID_SHAPE: tuple[int, int]` = `(2, 5)`
  - `HYBRID_TIER: str` = `"hybrid-mlp-cnn"`
  - `class HybridMLPCNN` with:
    - `__init__(self, seed: int = 0, epochs: int = 200, lr: float = 0.01, **_)`
    - attribute `self.tier` = `"hybrid-mlp-cnn"`, `self.model_type` = `"HybridMLPCNN"`
    - `fit(self, X, y) -> None`
    - `predict(self, X) -> np.ndarray` (shape `(N, 2)`)
    - `save(self, folder: Path) -> None` (writes `model.pt` + `model_arch.json`)
    - `classmethod load(cls, folder: Path) -> "HybridMLPCNN"`

- [ ] **Step 1: Write the failing test**

Create `tests/test_model_hybrid.py`:

```python
import numpy as np
import pandas as pd
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.model_hybrid import HybridMLPCNN, SG_GRID_SHAPE, HYBRID_TIER
from autofork.core.model import Regressor


def fake_matrix(n=60):
    rng = np.random.default_rng(0)
    sg = rng.uniform(0, 100, size=(n, 10))
    angle = sg[:, 0] * 1.5 + 10
    load = sg[:, 1] * 0.8 + 5
    data = np.column_stack([np.arange(n), angle, load, sg])
    return pd.DataFrame(data, columns=MATRIX_COLUMNS)


def Xy(df):
    X = df[[f"SG{k}" for k in range(1, 11)]].to_numpy(dtype=float)
    y = df[["angle", "load"]].to_numpy(dtype=float)
    return X, y


def test_grid_shape_constant():
    assert SG_GRID_SHAPE == (2, 5)
    assert SG_GRID_SHAPE[0] * SG_GRID_SHAPE[1] == 10


def test_tier_attribute():
    m = HybridMLPCNN(seed=0, epochs=5)
    assert m.tier == HYBRID_TIER


def test_is_regressor_protocol():
    assert isinstance(HybridMLPCNN(seed=0, epochs=5), Regressor)


def test_fit_predict_shape():
    X, y = Xy(fake_matrix(60))
    m = HybridMLPCNN(seed=0, epochs=5)
    m.fit(X, y)
    pred = m.predict(X[:8])
    assert pred.shape == (8, 2)


def test_seed_reproducible():
    X, y = Xy(fake_matrix(60))
    m1 = HybridMLPCNN(seed=7, epochs=5); m1.fit(X, y)
    m2 = HybridMLPCNN(seed=7, epochs=5); m2.fit(X, y)
    np.testing.assert_allclose(m1.predict(X[:5]), m2.predict(X[:5]), rtol=1e-5, atol=1e-5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m poetry run pytest tests/test_model_hybrid.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'autofork.core.model_hybrid'`

- [ ] **Step 3: Write the implementation**

Create `autofork/core/model_hybrid.py`:

```python
"""PRD M6 — Hybrid MLP+CNN (PyTorch) regressor. Implements the Regressor seam.

CNN branch over SG1..10 reshaped to a small 2D grid + an MLP branch → a shared
regression head → (angle, load). Coexists with SklearnPlaceholder; F3 code is
untouched by the swap (ML-1). While strain is stubbed the metrics are PLACEHOLDER.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Single seam for the 10→2D reshape (PRD R5). One-line change to switch layout
# or plug a real gauge map at M5.
SG_GRID_SHAPE: tuple[int, int] = (2, 5)
HYBRID_TIER = "hybrid-mlp-cnn"
N_FEATURES = 10
N_TARGETS = 2

_MLP_H1, _MLP_H2 = 32, 16
_CNN_C1, _CNN_C2 = 8, 16
_HEAD_H = 32
_VAL_FRACTION = 0.15
_PATIENCE = 20


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        r, c = SG_GRID_SHAPE
        self.cnn = nn.Sequential(
            nn.Conv2d(1, _CNN_C1, kernel_size=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(_CNN_C1, _CNN_C2, kernel_size=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            cnn_out = self.cnn(torch.zeros(1, 1, r, c)).shape[1]
        self.mlp = nn.Sequential(
            nn.Linear(N_FEATURES, _MLP_H1), nn.ReLU(),
            nn.Linear(_MLP_H1, _MLP_H2), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(cnn_out + _MLP_H2, _HEAD_H), nn.ReLU(),
            nn.Linear(_HEAD_H, N_TARGETS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r, c = SG_GRID_SHAPE
        grid = x.view(-1, 1, r, c)
        return self.head(torch.cat([self.cnn(grid), self.mlp(x)], dim=1))


class HybridMLPCNN:
    """Hybrid MLP+CNN regressor behind the fit/predict/save/load interface."""

    def __init__(self, seed: int = 0, epochs: int = 200, lr: float = 0.01, **_) -> None:
        self.tier = HYBRID_TIER
        self.model_type = "HybridMLPCNN"
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self._net: _Net | None = None
        # Standardization buffers (filled at fit); predict reuses them.
        self._x_mean = self._x_std = None
        self._y_mean = self._y_std = None

    # ---- internal helpers ------------------------------------------------
    def _standardize_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._x_mean, self._x_std = X.mean(0), X.std(0) + 1e-8
        self._y_mean, self._y_std = y.mean(0), y.std(0) + 1e-8

    def _xz(self, X):
        return (X - self._x_mean) / self._x_std

    def _yz(self, y):
        return (y - self._y_mean) / self._y_std

    def _y_inv(self, z):
        return z * self._y_std + self._y_mean

    # ---- Regressor protocol ---------------------------------------------
    def fit(self, X, y) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        self._standardize_fit(X, y)
        Xz = torch.tensor(self._xz(X), dtype=torch.float32)
        yz = torch.tensor(self._yz(y), dtype=torch.float32)

        n = len(X)
        idx = rng.permutation(n)
        n_val = max(1, int(n * _VAL_FRACTION)) if n > 4 else 0
        val_idx, tr_idx = idx[:n_val], idx[n_val:]

        self._net = _Net()
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        wait = 0
        for _ in range(self.epochs):
            self._net.train()
            opt.zero_grad()
            pred = self._net(Xz[tr_idx])
            loss = loss_fn(pred, yz[tr_idx])
            loss.backward()
            opt.step()
            if n_val:
                self._net.eval()
                with torch.no_grad():
                    vloss = float(loss_fn(self._net(Xz[val_idx]), yz[val_idx]))
                if vloss < best_val - 1e-6:
                    best_val, best_state, wait = vloss, self._net.state_dict(), 0
                else:
                    wait += 1
                    if wait >= _PATIENCE:
                        break
        if best_state is not None:
            self._net.load_state_dict(best_state)

    def predict(self, X) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("model is not fitted")
        X = np.asarray(X, dtype=float)
        self._net.eval()
        with torch.no_grad():
            z = self._net(torch.tensor(self._xz(X), dtype=torch.float32)).numpy()
        return np.atleast_2d(self._y_inv(z))

    # ---- persistence -----------------------------------------------------
    def save(self, folder) -> None:
        folder = Path(folder)
        torch.save(self._net.state_dict(), folder / "model.pt")
        (folder / "model_arch.json").write_text(json.dumps({
            "tier": self.tier,
            "grid_shape": list(SG_GRID_SHAPE),
            "seed": self.seed, "epochs": self.epochs, "lr": self.lr,
            "x_mean": self._x_mean.tolist(), "x_std": self._x_std.tolist(),
            "y_mean": self._y_mean.tolist(), "y_std": self._y_std.tolist(),
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder) -> "HybridMLPCNN":
        folder = Path(folder)
        cfg = json.loads((folder / "model_arch.json").read_text(encoding="utf-8"))
        m = cls(seed=cfg["seed"], epochs=cfg["epochs"], lr=cfg["lr"])
        m._x_mean = np.array(cfg["x_mean"]); m._x_std = np.array(cfg["x_std"])
        m._y_mean = np.array(cfg["y_mean"]); m._y_std = np.array(cfg["y_std"])
        m._net = _Net()
        m._net.load_state_dict(torch.load(folder / "model.pt"))
        m._net.eval()
        return m
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m poetry run pytest tests/test_model_hybrid.py -v`
Expected: all 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/model_hybrid.py tests/test_model_hybrid.py
git commit -m "feat: add HybridMLPCNN regressor (PRD M6)"
```

---

### Task 3: save/load round-trip + sklearn save/load parity

**Files:**
- Modify: `autofork/core/model.py` (add `save`/`load` to `SklearnPlaceholder`)
- Modify: `tests/test_model_hybrid.py` (add round-trip test)
- Test: `tests/test_model.py` (add sklearn save/load test)

**Interfaces:**
- Consumes: `HybridMLPCNN.save/load` (Task 2), `SklearnPlaceholder` (existing).
- Produces:
  - `SklearnPlaceholder.save(self, folder) -> None` (writes `model.joblib`)
  - `SklearnPlaceholder.load(folder) -> SklearnPlaceholder` (classmethod)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_model_hybrid.py`:

```python
def test_hybrid_save_load_round_trip(tmp_path):
    X, y = Xy(fake_matrix(60))
    m = HybridMLPCNN(seed=3, epochs=5); m.fit(X, y)
    m.save(tmp_path)
    assert (tmp_path / "model.pt").exists()
    assert (tmp_path / "model_arch.json").exists()
    reloaded = HybridMLPCNN.load(tmp_path)
    np.testing.assert_allclose(m.predict(X[:5]), reloaded.predict(X[:5]), rtol=1e-5, atol=1e-5)
```

Append to `tests/test_model.py`:

```python
def test_sklearn_save_load_round_trip(tmp_path):
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    m = SklearnPlaceholder(); m.fit(Xtr, ytr)
    m.save(tmp_path)
    assert (tmp_path / "model.joblib").exists()
    reloaded = SklearnPlaceholder.load(tmp_path)
    np.testing.assert_allclose(m.predict(Xte[:5]), reloaded.predict(Xte[:5]))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m poetry run pytest tests/test_model.py::test_sklearn_save_load_round_trip tests/test_model_hybrid.py::test_hybrid_save_load_round_trip -v`
Expected: FAIL — `SklearnPlaceholder` has no `save` (AttributeError); hybrid test should PASS already (from Task 2) but is run together for the suite.

- [ ] **Step 3: Add save/load to SklearnPlaceholder**

In `autofork/core/model.py`, add imports at the top (after existing imports):

```python
from pathlib import Path

import joblib
```

Then add these two methods to the `SklearnPlaceholder` class (after `predict`):

```python
    def save(self, folder) -> None:
        joblib.dump(self, Path(folder) / "model.joblib")

    @classmethod
    def load(cls, folder) -> "SklearnPlaceholder":
        return joblib.load(Path(folder) / "model.joblib")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m poetry run pytest tests/test_model.py tests/test_model_hybrid.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/model.py tests/test_model.py tests/test_model_hybrid.py
git commit -m "feat: add save/load to both regressor tiers"
```

---

### Task 4: Model registry + factory

**Files:**
- Modify: `autofork/core/model.py` (add registry + `make_regressor`)
- Test: `tests/test_model.py` (add factory tests)

**Interfaces:**
- Consumes: `SklearnPlaceholder` (existing), `HybridMLPCNN` + `HYBRID_TIER` (Task 2).
- Produces:
  - `MODEL_TIERS: dict[str, type]` = `{"sklearn-placeholder": SklearnPlaceholder, "hybrid-mlp-cnn": HybridMLPCNN}`
  - `make_regressor(tier: str, seed: int, **hyperparams) -> Regressor`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_model.py`:

```python
import pytest
from autofork.core.model import make_regressor, MODEL_TIERS
from autofork.core.model_hybrid import HybridMLPCNN, HYBRID_TIER


def test_factory_sklearn():
    m = make_regressor("sklearn-placeholder", seed=1)
    assert isinstance(m, SklearnPlaceholder)


def test_factory_hybrid_passes_hyperparams():
    m = make_regressor(HYBRID_TIER, seed=1, epochs=5, lr=0.02)
    assert isinstance(m, HybridMLPCNN)
    assert m.epochs == 5 and m.lr == 0.02


def test_factory_sklearn_ignores_extra_hyperparams():
    m = make_regressor("sklearn-placeholder", seed=1, epochs=5, lr=0.02)
    assert isinstance(m, SklearnPlaceholder)


def test_factory_unknown_tier_raises():
    with pytest.raises(ValueError):
        make_regressor("nope", seed=1)


def test_model_tiers_registry():
    assert set(MODEL_TIERS) == {"sklearn-placeholder", "hybrid-mlp-cnn"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m poetry run pytest tests/test_model.py -k factory -v`
Expected: FAIL — `make_regressor` / `MODEL_TIERS` not defined (ImportError).

- [ ] **Step 3: Add registry + factory**

In `autofork/core/model.py`, at the bottom of the file, add:

```python
from autofork.core.model_hybrid import HYBRID_TIER, HybridMLPCNN

MODEL_TIERS = {
    MODEL_TIER: SklearnPlaceholder,       # "sklearn-placeholder"
    HYBRID_TIER: HybridMLPCNN,            # "hybrid-mlp-cnn"
}


def make_regressor(tier: str, seed: int, **hyperparams) -> Regressor:
    """Instantiate the regressor for `tier`. Unknown tier raises ValueError."""
    try:
        cls = MODEL_TIERS[tier]
    except KeyError:
        raise ValueError(f"unknown model tier: {tier!r}")
    return cls(seed=seed, **hyperparams)
```

Note: `SklearnPlaceholder.__init__` already accepts only `seed`; widen it to ignore extras. Change its signature in `autofork/core/model.py` from:

```python
    def __init__(self, seed: int = 0) -> None:
```

to:

```python
    def __init__(self, seed: int = 0, **_) -> None:
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m poetry run pytest tests/test_model.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/model.py tests/test_model.py
git commit -m "feat: add model tier registry and make_regressor factory"
```

---

### Task 5: RunStore delegates persistence to the model

**Files:**
- Modify: `autofork/data/run_store.py` (`save_training` uses `model.save(folder)`)
- Test: `tests/test_run_store.py` (update DummyModel, add hybrid-shape test)

**Interfaces:**
- Consumes: any object with `save(folder)` (Tasks 2–3).
- Produces: `save_training` calls `model.save(folder)` instead of `joblib.dump`. Signature unchanged: `save_training(run_id, model, metrics, diagnostics_png_bytes=None)`.

- [ ] **Step 1: Update the existing test's DummyModel and add a delegation test**

In `tests/test_run_store.py`, replace the `DummyModel` class with one that has a `save` method:

```python
class DummyModel:
    """Module-level so it can be constructed in tests; save writes a sentinel file."""

    def save(self, folder):
        (folder / "model.joblib").write_bytes(b"MODEL")
```

The existing `test_save_training_updates_meta_and_artifacts` already asserts `(folder / "model.joblib").exists()` — it now passes through the new delegation. Add a second test that a model writing a `.pt` file is honored:

```python
class DummyTorchModel:
    def save(self, folder):
        (folder / "model.pt").write_bytes(b"PT")
        (folder / "model_arch.json").write_text("{}")


def test_save_training_delegates_to_model_save(tmp_path):
    store = RunStore(tmp_path)
    store.create_run("runT", {"angle": [30, 40, 10], "load": [0, 20, 20]},
                    [100.0] * 10, 1, matrix())
    store.save_training("runT", DummyTorchModel(),
                        {"r2_test": 0.5, "model_tier": "hybrid-mlp-cnn"}, b"PNG")
    folder = tmp_path / "runT"
    assert (folder / "model.pt").exists()
    assert (folder / "model_arch.json").exists()
    assert (folder / "diagnostics.png").read_bytes() == b"PNG"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m poetry run pytest tests/test_run_store.py -v`
Expected: `test_save_training_delegates_to_model_save` FAILS (RunStore still calls `joblib.dump`, so `model.pt` is never written; `joblib.dump(DummyTorchModel())` would write `model.joblib` instead).

- [ ] **Step 3: Delegate to model.save**

In `autofork/data/run_store.py`, in `save_training`, replace:

```python
        joblib.dump(model, folder / "model.joblib")
```

with:

```python
        model.save(folder)
```

The `import joblib` at the top is now unused in this file — remove the line `import joblib` (it stays used only inside model tiers). Keep everything else in `save_training` unchanged.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m poetry run pytest tests/test_run_store.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/data/run_store.py tests/test_run_store.py
git commit -m "refactor: RunStore delegates model persistence to model.save"
```

---

### Task 6: Widen worker train slot to (tier, seed, hyperparams)

**Files:**
- Modify: `autofork/workers/iteration_worker.py`
- Test: `tests/test_iteration_worker.py`

**Interfaces:**
- Consumes: `make_regressor` (Task 4).
- Produces: `IterationWorker.train(self, tier: str, seed: int, hyperparams: dict) -> None`. The `trained` signal payload is unchanged `(metrics: dict, diagnostics)`, with `metrics["model_tier"] == tier`.

- [ ] **Step 1: Update existing test + add hybrid-tier test**

In `tests/test_iteration_worker.py`, the existing `test_train_then_predict_flow` calls `w.train(seed=1)`. Update that call to the new signature:

```python
    with qtbot.waitSignal(w.trained, timeout=20000) as tb:
        w.train("sklearn-placeholder", 1, {})
```

And the `test_train_before_matrix_emits_failed` call from `w.train(seed=1)` to:

```python
        w.train("sklearn-placeholder", 1, {})
```

Add a hybrid-tier test:

```python
def test_train_hybrid_tier(qtbot):
    w = IterationWorker()
    with qtbot.waitSignal(w.matrix_ready, timeout=5000):
        w.generate_matrix(env(), [100.0] * 10, seed=1)
    with qtbot.waitSignal(w.trained, timeout=30000) as tb:
        w.train("hybrid-mlp-cnn", 1, {"epochs": 5, "lr": 0.05})
    metrics, _ = tb.args
    assert metrics["model_tier"] == "hybrid-mlp-cnn"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m poetry run pytest tests/test_iteration_worker.py -v`
Expected: FAIL — `train()` still takes `(seed)` only; new calls pass 3 args (TypeError), and `model_tier` is hardcoded to the sklearn constant.

- [ ] **Step 3: Widen the train slot**

In `autofork/workers/iteration_worker.py`:

Change the import line:

```python
from autofork.core.model import MODEL_TIER, SklearnPlaceholder, split_matrix
```

to:

```python
from autofork.core.model import make_regressor, split_matrix
```

Change the `train` slot decorator and signature from:

```python
    @Slot(int)
    def train(self, seed: int) -> None:
```

to:

```python
    @Slot(str, int, object)
    def train(self, tier: str, seed: int, hyperparams: dict) -> None:
```

Inside `train`, replace:

```python
            model = SklearnPlaceholder(seed=seed)
```

with:

```python
            model = make_regressor(tier, seed=seed, **hyperparams)
```

And replace:

```python
            metrics["model_tier"] = MODEL_TIER
```

with:

```python
            metrics["model_tier"] = tier
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m poetry run pytest tests/test_iteration_worker.py -v`
Expected: all PASS (hybrid test may take ~10s).

- [ ] **Step 5: Commit**

```bash
git add autofork/workers/iteration_worker.py tests/test_iteration_worker.py
git commit -m "feat: worker train slot accepts model tier and hyperparams"
```

---

### Task 7: UI — tier dropdown + hyperparam row + validation

**Files:**
- Modify: `autofork/ui/main_window.py`
- Test: `tests/test_widgets.py` (add a window-level test)

**Interfaces:**
- Consumes: widened `request_train` signal, `MODEL_TIERS` keys, `HYBRID_TIER`.
- Produces: `MainWindow` emits `request_train.emit(tier, seed, hyperparams_dict)`; hyperparam row visible only when Hybrid selected; invalid hyperparams reported inline without dispatching.

- [ ] **Step 1: Write the failing test**

In `tests/test_widgets.py`, add (adapt the import/construction to how existing window tests build `MainWindow` — it takes a `run_root: Path`):

```python
from autofork.ui.main_window import MainWindow
from autofork.core.model_hybrid import HYBRID_TIER


def test_tier_dropdown_toggles_hyperparam_row(qtbot, tmp_path):
    w = MainWindow(tmp_path)
    qtbot.addWidget(w)
    # sklearn default → hyperparam row hidden
    assert w.hp_row_widget.isVisibleTo(w) is False
    # switch to hybrid → row shown
    idx = w.tier_combo.findData(HYBRID_TIER)
    w.tier_combo.setCurrentIndex(idx)
    assert w.hp_row_widget.isVisibleTo(w) is True


def test_invalid_hyperparams_do_not_dispatch(qtbot, tmp_path):
    w = MainWindow(tmp_path)
    qtbot.addWidget(w)
    idx = w.tier_combo.findData(HYBRID_TIER)
    w.tier_combo.setCurrentIndex(idx)
    w.epochs_input.setText("0")   # invalid: epochs must be > 0
    dispatched = []
    w.request_train.connect(lambda *a: dispatched.append(a))
    w._on_train()
    assert dispatched == []
    assert w.env_error_label.isVisible() is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m poetry run pytest tests/test_widgets.py -k tier -v`
Expected: FAIL — `w.tier_combo` / `w.hp_row_widget` / `w.epochs_input` do not exist (AttributeError).

- [ ] **Step 3: Add the dropdown + hyperparam row**

In `autofork/ui/main_window.py`, add imports to the `PySide6.QtWidgets` import block:

```python
    QComboBox,
```

Add the import near the other core imports:

```python
from autofork.core.model_hybrid import HYBRID_TIER
```

In `_build_input_column`, inside the `flow_panel` section, **before** the `step2_row` block (right after `flow_panel, flow_l = _panel("Train & Predict")`), insert:

```python
        # Model-tier selector (F3.4 / PRD §7 two-tier table).
        self.tier_combo = QComboBox()
        self.tier_combo.addItem("Placeholder (sklearn)", "sklearn-placeholder")
        self.tier_combo.addItem("Hybrid MLP+CNN (PyTorch)", HYBRID_TIER)
        tier_label = QLabel("MODEL")
        tier_label.setObjectName("Eyebrow")
        flow_l.addWidget(tier_label)
        flow_l.addWidget(self.tier_combo)

        # Hyperparam row — shown only for the Hybrid tier.
        self.hp_row_widget = QWidget()
        hp_row = QHBoxLayout(self.hp_row_widget)
        hp_row.setContentsMargins(0, 0, 0, 0)
        hp_row.setSpacing(8)
        epochs_box = QVBoxLayout(); epochs_box.setSpacing(3)
        epochs_lbl = QLabel("EPOCHS"); epochs_lbl.setObjectName("Eyebrow")
        self.epochs_input = QLineEdit("200")
        epochs_box.addWidget(epochs_lbl); epochs_box.addWidget(self.epochs_input)
        lr_box = QVBoxLayout(); lr_box.setSpacing(3)
        lr_lbl = QLabel("LEARNING RATE"); lr_lbl.setObjectName("Eyebrow")
        self.lr_input = QLineEdit("0.01")
        lr_box.addWidget(lr_lbl); lr_box.addWidget(self.lr_input)
        hp_row.addLayout(epochs_box, 1)
        hp_row.addLayout(lr_box, 1)
        flow_l.addWidget(self.hp_row_widget)
        self.hp_row_widget.setVisible(False)
        self.tier_combo.currentIndexChanged.connect(self._on_tier_changed)
```

Add these two methods to `MainWindow` (near `_on_train`):

```python
    def _on_tier_changed(self) -> None:
        self.hp_row_widget.setVisible(self.tier_combo.currentData() == HYBRID_TIER)

    def _read_hyperparams(self) -> dict | None:
        """Return hyperparams for the Hybrid tier, or {} for sklearn.

        Returns None (and shows an inline error) on invalid input — NFR-4.
        """
        if self.tier_combo.currentData() != HYBRID_TIER:
            return {}
        try:
            epochs = int(self.epochs_input.text())
            lr = float(self.lr_input.text())
        except ValueError:
            self.env_error_label.setText("Epochs must be an integer and learning rate a number.")
            self.env_error_label.setVisible(True)
            return None
        if epochs <= 0 or lr <= 0:
            self.env_error_label.setText("Epochs and learning rate must be greater than zero.")
            self.env_error_label.setVisible(True)
            return None
        return {"epochs": epochs, "lr": lr}
```

Replace the existing `_on_train`:

```python
    def _on_train(self) -> None:
        self._set_busy("Training placeholder regressor…")
        self.request_train.emit(self.seed)
```

with:

```python
    def _on_train(self) -> None:
        hp = self._read_hyperparams()
        if hp is None:
            return
        tier = self.tier_combo.currentData()
        label = "Hybrid MLP+CNN" if tier == HYBRID_TIER else "placeholder regressor"
        self._set_busy(f"Training {label}…")
        self.request_train.emit(tier, self.seed, hp)
```

Update the `request_train` signal declaration at class scope from:

```python
    request_train = Signal(int)
```

to:

```python
    request_train = Signal(str, int, object)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m poetry run pytest tests/test_widgets.py -k tier -v`
Expected: both tests PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/main_window.py tests/test_widgets.py
git commit -m "feat: model-tier dropdown + Hybrid hyperparam inputs (F3.4)"
```

---

### Task 8: Full-suite green + manual smoke

**Files:**
- None (verification only).

**Interfaces:**
- Consumes: everything above.
- Produces: confirmation the whole suite passes and the app launches.

- [ ] **Step 1: Run the full test suite**

Run: `python -m poetry run pytest`
Expected: all tests PASS (original 42 + new hybrid/factory/UI tests), no failures, no errors.

- [ ] **Step 2: Launch the app**

Run: `python -m poetry run autofork`
Expected: window opens. Enter defaults, Generate Matrix, switch MODEL dropdown to "Hybrid MLP+CNN (PyTorch)" — epochs/lr row appears. Train — completes, metric cards populate (labeled PLACEHOLDER). Predict — hero shows angle/load. Close.

- [ ] **Step 3: Verify hybrid artifacts persisted**

Check the newest folder under `runs/` contains `model.pt` and `model_arch.json` (not `model.joblib`) for the hybrid run.

- [ ] **Step 4: Commit any doc touch-ups (if needed)**

If CLAUDE.md's stack table or model note needs the torch/hybrid mention updated:

```bash
git add CLAUDE.md
git commit -m "docs: note Hybrid MLP+CNN tier is implemented"
```

---

## Self-Review

**Spec coverage:**
- §1 HybridMLPCNN architecture → Task 2 ✓
- §2 registry + factory → Task 4 ✓
- §3 persistence (save/load, tier-agnostic RunStore) → Tasks 3, 5 ✓
- §4 worker seam widened → Task 6 ✓
- §5 UI dropdown + hyperparam row + validation → Task 7 ✓
- §6 torch dep → Task 1 ✓
- Testing section → tests in every task + Task 8 full-suite ✓
- NFR-2 reproducibility → Task 2 `test_seed_reproducible` ✓
- NFR-4 fail-safe → Task 7 `test_invalid_hyperparams_do_not_dispatch` ✓
- R5 reshape constant → Task 2 `test_grid_shape_constant` ✓

**Placeholder scan:** No TBD/TODO; all code shown in full.

**Type consistency:** `make_regressor(tier, seed, **hp)`, `train(tier, seed, hyperparams)`, `request_train = Signal(str, int, object)`, `model.save(folder)`/`load(folder)`, `HYBRID_TIER == "hybrid-mlp-cnn"`, `SG_GRID_SHAPE == (2, 5)` — consistent across Tasks 2, 4, 5, 6, 7.
