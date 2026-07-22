# AutoFork F1–F4 Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the AutoFork desktop app (PySide6 native Qt Widgets) implementing the PRD v2.0 in-app training flow: envelope input → target strain → Generate Matrix → Train → Predict → recommendation, with file-based per-run persistence and matplotlib training diagnostics.

**Architecture:** Pure-Python science layer (`core/`, `data/`) with zero Qt imports, orchestrated by a `QThread` worker that emits signals to a native Qt Widgets UI styled from a design-token module. Two isolated swappable seams: `generate_strain()` (stub) and the `Regressor` interface (sklearn placeholder).

**Tech Stack:** Python 3.12, Poetry, PySide6, numpy, pandas, scikit-learn, scipy, joblib, matplotlib, openpyxl. Dev: pytest, pytest-qt.

## Global Constraints

- Python `^3.12`; Poetry for dependency management.
- `core/` and `data/` modules MUST NOT import any Qt/PySide6 module (keeps science unit-testable).
- Two swappable seams stay isolated: `core/strain.generate_strain()` and `core/model.Regressor`. Swapping either must not touch worker or UI code.
- All heavy work (generate matrix, train, predict) runs off the GUI thread (NFR-1).
- Reproducibility (NFR-2): `generate_strain()` is seeded via a numpy `Generator`; the seed is recorded per run.
- Fail-safe input (NFR-4): invalid envelope/target is reported with the offending field; the app never trains/predicts on broken input.
- Strain is a random stub (no physical meaning); all metrics and recommendations are labeled **PLACEHOLDER** in UI and files (R1).
- 10 strain gauges: SG1–SG10 (not 16).
- Envelope snap tie-break: on an exact tie between two increments, snap **down** (toward min).
- NO hardware communication, NO calibration features, NO auth screens (hard scope constraints).
- Frequent commits: one commit per task minimum.

---

## File Structure

```
autofork/
├── pyproject.toml                  # Task 1
├── autofork/
│   ├── __init__.py                 # Task 1
│   ├── __main__.py                 # Task 12
│   ├── app.py                      # Task 12
│   ├── core/
│   │   ├── __init__.py             # Task 1
│   │   ├── envelope.py             # Task 2
│   │   ├── strain.py               # Task 3
│   │   ├── matrix.py               # Task 4
│   │   ├── model.py                # Task 5
│   │   ├── recommend.py            # Task 6
│   │   └── diagnostics.py          # Task 7
│   ├── data/
│   │   ├── __init__.py             # Task 1
│   │   └── run_store.py            # Task 8
│   ├── workers/
│   │   ├── __init__.py             # Task 1
│   │   └── iteration_worker.py     # Task 9
│   └── ui/
│       ├── __init__.py             # Task 1
│       ├── theme.py                # Task 10
│       ├── widgets/
│       │   ├── __init__.py         # Task 11
│       │   ├── metric_card.py      # Task 11
│       │   └── training_charts.py  # Task 11
│       ├── panels/                 # Task 12 (inline in main_window for first build)
│       └── main_window.py          # Task 12
└── tests/
    ├── __init__.py                 # Task 1
    ├── test_envelope.py            # Task 2
    ├── test_strain.py             # Task 3
    ├── test_matrix.py             # Task 4
    ├── test_model.py              # Task 5
    ├── test_recommend.py          # Task 6
    ├── test_diagnostics.py        # Task 7
    ├── test_run_store.py          # Task 8
    └── test_iteration_worker.py   # Task 9
```

---

### Task 1: Project scaffold (Poetry + package skeleton)

**Files:**
- Create: `pyproject.toml`
- Create: `autofork/__init__.py`, `autofork/core/__init__.py`, `autofork/data/__init__.py`, `autofork/workers/__init__.py`, `autofork/ui/__init__.py`
- Create: `tests/__init__.py`

**Interfaces:**
- Consumes: nothing.
- Produces: the `autofork` package importable; `poetry run pytest` runnable.

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[tool.poetry]
name = "autofork"
version = "0.1.0"
description = "AutoFork — Automatic Front Fork Iteration Bench (analysis & recommendation)"
authors = ["RotoPower"]
readme = "README.md"
packages = [{ include = "autofork" }]

[tool.poetry.dependencies]
python = "^3.12"
pyside6 = "^6.8.2.1"
numpy = "^2.2.3"
pandas = "^2.2.3"
scikit-learn = "^1.6.1"
scipy = "^1.15.2"
joblib = "^1.4"
matplotlib = "^3.9"
openpyxl = "^3.1"

[tool.poetry.group.dev.dependencies]
pytest = "^8.3"
pytest-qt = "^4.4"

[tool.poetry.scripts]
autofork = "autofork.__main__:main"

[tool.pytest.ini_options]
testpaths = ["tests"]

[build-system]
requires = ["poetry-core"]
build-backend = "poetry.core.masonry.api"
```

- [ ] **Step 2: Create empty package files**

Create these files, each containing a single line docstring:

`autofork/__init__.py`:
```python
"""AutoFork — Automatic Front Fork Iteration Bench."""
```

`autofork/core/__init__.py`:
```python
"""Pure-Python science layer (no Qt imports)."""
```

`autofork/data/__init__.py`:
```python
"""Persistence layer (no Qt imports)."""
```

`autofork/workers/__init__.py`:
```python
"""Off-thread orchestration workers."""
```

`autofork/ui/__init__.py`:
```python
"""Native Qt Widgets UI."""
```

`tests/__init__.py`:
```python
```

Create `README.md`:
```markdown
# AutoFork

Desktop analysis & recommendation app for a front-fork durability test bench.
See `docs/superpowers/specs/` for the design and `PRD.md` for requirements.

## Dev

    poetry install
    poetry run autofork      # launch the app
    poetry run pytest        # run tests
```

- [ ] **Step 3: Install dependencies**

Run: `poetry install`
Expected: resolves and installs all deps; creates a virtualenv.

- [ ] **Step 4: Verify pytest runs (no tests yet)**

Run: `poetry run pytest`
Expected: exits 0 with "no tests ran" (collected 0 items).

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml poetry.lock README.md autofork/ tests/__init__.py
git commit -m "chore: scaffold Poetry project and package skeleton"
```

---

### Task 2: Envelope (F1 — validation, grid, snap)

**Files:**
- Create: `autofork/core/envelope.py`
- Test: `tests/test_envelope.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `class EnvelopeError(ValueError)` — carries `.field: str`.
  - `@dataclass(frozen=True) class Envelope` with fields `angle_min, angle_max, angle_inc, load_min, load_max, load_inc` (all `float`).
    - `validate() -> None` — raises `EnvelopeError(field=...)`.
    - `axis_values(kind: str) -> list[float]` where `kind in {"angle","load"}` — inclusive steps min..max by inc.
    - `grid() -> list[tuple[float, float]]` — all `(angle, load)` nodes, angle-major order.
    - `snap(angle: float, load: float) -> tuple[float, float]` — snap each to nearest axis value; tie → toward min.
    - `contains(angle: float, load: float) -> bool` — within [min, max] on both axes.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_envelope.py
import pytest
from autofork.core.envelope import Envelope, EnvelopeError


def make(**kw):
    base = dict(angle_min=30, angle_max=150, angle_inc=10,
               load_min=0, load_max=100, load_inc=20)
    base.update(kw)
    return Envelope(**base)


def test_axis_values_inclusive():
    env = make()
    assert env.axis_values("angle") == [30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
    assert env.axis_values("load") == [0, 20, 40, 60, 80, 100]


def test_grid_count_is_product():
    env = make()
    grid = env.grid()
    assert len(grid) == 13 * 6
    assert grid[0] == (30, 0)


def test_validate_rejects_max_below_min():
    with pytest.raises(EnvelopeError) as ei:
        make(angle_max=10).validate()
    assert ei.value.field == "angle_max"


def test_validate_rejects_non_positive_increment():
    with pytest.raises(EnvelopeError) as ei:
        make(load_inc=0).validate()
    assert ei.value.field == "load_inc"


def test_validate_rejects_empty_grid():
    # inc larger than span still yields the min node, so this stays valid;
    # an empty grid only arises if axis_values returns nothing — guard via inc>0.
    env = make()
    env.validate()  # valid case does not raise


def test_snap_to_nearest_value():
    env = make()
    assert env.snap(63, 51) == (60, 60)


def test_snap_tie_breaks_toward_min():
    env = make()  # angle values ..., 60, 70; midpoint 65 -> snap down to 60
    assert env.snap(65, 10) == (60, 20)  # load 10 -> tie between 0 and 20 -> 0


def test_contains():
    env = make()
    assert env.contains(60, 40) is True
    assert env.contains(200, 40) is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_envelope.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'autofork.core.envelope'`.

- [ ] **Step 3: Write the implementation**

```python
# autofork/core/envelope.py
"""F1 — bench envelope: validation, grid enumeration, snap-to-increment."""
from __future__ import annotations

from dataclasses import dataclass


class EnvelopeError(ValueError):
    """Validation error carrying the offending field name (NFR-4)."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


@dataclass(frozen=True)
class Envelope:
    angle_min: float
    angle_max: float
    angle_inc: float
    load_min: float
    load_max: float
    load_inc: float

    def validate(self) -> None:
        for axis, lo, hi, inc in (
            ("angle", self.angle_min, self.angle_max, self.angle_inc),
            ("load", self.load_min, self.load_max, self.load_inc),
        ):
            if inc <= 0:
                raise EnvelopeError(f"{axis}_inc", f"{axis} increment must be > 0")
            if hi < lo:
                raise EnvelopeError(f"{axis}_max", f"{axis} max must be >= {axis} min")
        if not self.grid():
            raise EnvelopeError("angle_min", "envelope produces an empty grid")

    def axis_values(self, kind: str) -> list[float]:
        if kind == "angle":
            lo, hi, inc = self.angle_min, self.angle_max, self.angle_inc
        elif kind == "load":
            lo, hi, inc = self.load_min, self.load_max, self.load_inc
        else:
            raise ValueError(f"unknown axis kind: {kind}")
        if inc <= 0 or hi < lo:
            return []
        values: list[float] = []
        v = lo
        # Guard against float drift: stop when strictly past hi + tiny epsilon.
        eps = inc * 1e-9
        while v <= hi + eps:
            values.append(round(v, 9))
            v += inc
        return values

    def grid(self) -> list[tuple[float, float]]:
        angles = self.axis_values("angle")
        loads = self.axis_values("load")
        return [(a, l) for a in angles for l in loads]

    def _snap_axis(self, value: float, kind: str) -> float:
        values = self.axis_values(kind)
        if not values:
            return value
        # Nearest; on tie choose the smaller (toward min).
        best = values[0]
        best_dist = abs(value - best)
        for candidate in values[1:]:
            dist = abs(value - candidate)
            if dist < best_dist:
                best, best_dist = candidate, dist
        return best

    def snap(self, angle: float, load: float) -> tuple[float, float]:
        return self._snap_axis(angle, "angle"), self._snap_axis(load, "load")

    def contains(self, angle: float, load: float) -> bool:
        return (
            self.angle_min <= angle <= self.angle_max
            and self.load_min <= load <= self.load_max
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_envelope.py -v`
Expected: all PASS.

Note on tie-break: `_snap_axis` iterates ascending and only replaces `best` on strictly-smaller distance, so an exact tie keeps the earlier (smaller) value — snapping toward min.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/envelope.py tests/test_envelope.py
git commit -m "feat(core): envelope validation, grid enumeration, snap-to-increment"
```

---

### Task 3: Strain generator (F3.2 — seam #1, stub)

**Files:**
- Create: `autofork/core/strain.py`
- Test: `tests/test_strain.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `N_GAUGES = 10`
  - `class TargetError(ValueError)` — carries `.field: str` (e.g. `"SG7"`).
  - `validate_target(target: list[float]) -> None` — raises `TargetError` if not exactly 10 numeric non-negative values.
  - `generate_strain(angle: float, load: float, target: list[float], rng: numpy.random.Generator) -> list[float]` — per gauge k returns `rng.uniform(0, target[k])`. **The single seam** for real machine data later.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_strain.py
import numpy as np
import pytest
from autofork.core.strain import generate_strain, validate_target, TargetError, N_GAUGES


def test_n_gauges_is_ten():
    assert N_GAUGES == 10


def test_generate_returns_ten_values_in_range():
    target = [float(k + 1) * 10 for k in range(10)]
    rng = np.random.default_rng(42)
    out = generate_strain(90, 50, target, rng)
    assert len(out) == 10
    for k in range(10):
        assert 0.0 <= out[k] <= target[k]


def test_same_seed_reproduces_output():
    target = [100.0] * 10
    a = generate_strain(90, 50, target, np.random.default_rng(7))
    b = generate_strain(90, 50, target, np.random.default_rng(7))
    assert a == b


def test_validate_target_rejects_wrong_length():
    with pytest.raises(TargetError) as ei:
        validate_target([1.0] * 9)
    assert ei.value.field == "SG10"


def test_validate_target_rejects_negative_with_gauge_name():
    bad = [1.0] * 10
    bad[6] = -5.0
    with pytest.raises(TargetError) as ei:
        validate_target(bad)
    assert ei.value.field == "SG7"


def test_validate_target_rejects_non_numeric():
    bad = [1.0] * 10
    bad[0] = None
    with pytest.raises(TargetError) as ei:
        validate_target(bad)
    assert ei.value.field == "SG1"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_strain.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'autofork.core.strain'`.

- [ ] **Step 3: Write the implementation**

```python
# autofork/core/strain.py
"""F3.2 — strain generator (SEAM #1).

Currently a random stub: per gauge k, a value in [0, target[k]]. This is the
single place real bench measurements will replace the stub later (PRD M5).
Nothing else in F3 changes when this function's body is swapped.
"""
from __future__ import annotations

import numbers

import numpy as np

N_GAUGES = 10


class TargetError(ValueError):
    """Target-vector validation error carrying the offending gauge (NFR-4)."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


def validate_target(target: list[float]) -> None:
    if target is None or len(target) != N_GAUGES:
        raise TargetError(
            f"SG{N_GAUGES}",
            f"target must have exactly {N_GAUGES} values (SG1..SG{N_GAUGES})",
        )
    for k, value in enumerate(target):
        gauge = f"SG{k + 1}"
        if value is None or isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TargetError(gauge, f"{gauge} must be a number")
        if value < 0:
            raise TargetError(gauge, f"{gauge} must be >= 0")


def generate_strain(
    angle: float, load: float, target: list[float], rng: np.random.Generator
) -> list[float]:
    """Return SG1..SG10 for one (angle, load) node. STUB: uniform [0, target[k]]."""
    return [float(rng.uniform(0.0, target[k])) for k in range(N_GAUGES)]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_strain.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/strain.py tests/test_strain.py
git commit -m "feat(core): strain generator stub (seam #1) with target validation"
```

---

### Task 4: Matrix builder (F3.1/F3.3)

**Files:**
- Create: `autofork/core/matrix.py`
- Test: `tests/test_matrix.py`

**Interfaces:**
- Consumes: `Envelope` (Task 2), `generate_strain`, `validate_target`, `N_GAUGES` (Task 3).
- Produces:
  - `SG_COLUMNS = ["SG1", ..., "SG10"]`
  - `MATRIX_COLUMNS = ["index", "angle", "load", *SG_COLUMNS]`
  - `build_matrix(envelope: Envelope, target: list[float], seed: int) -> pandas.DataFrame` — validates inputs, seeds one `np.random.default_rng(seed)`, sweeps the grid, rows `index, angle, load, SG1..SG10`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_matrix.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_matrix.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'autofork.core.matrix'`.

- [ ] **Step 3: Write the implementation**

```python
# autofork/core/matrix.py
"""F3.1/F3.3 — sweep the envelope grid and assemble the training matrix."""
from __future__ import annotations

import numpy as np
import pandas as pd

from autofork.core.envelope import Envelope
from autofork.core.strain import N_GAUGES, generate_strain, validate_target

SG_COLUMNS = [f"SG{k}" for k in range(1, N_GAUGES + 1)]
MATRIX_COLUMNS = ["index", "angle", "load", *SG_COLUMNS]


def build_matrix(envelope: Envelope, target: list[float], seed: int) -> pd.DataFrame:
    """Sweep every (angle, load) node, populate SG1..SG10 via the stub, return a DataFrame."""
    envelope.validate()
    validate_target(target)
    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    for i, (angle, load) in enumerate(envelope.grid()):
        strain = generate_strain(angle, load, target, rng)
        rows.append([i, angle, load, *strain])
    return pd.DataFrame(rows, columns=MATRIX_COLUMNS)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_matrix.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/matrix.py tests/test_matrix.py
git commit -m "feat(core): matrix builder — sweep grid + populate strain"
```

---

### Task 5: Regressor interface + sklearn placeholder (F3.4 — seam #2)

**Files:**
- Create: `autofork/core/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `SG_COLUMNS`, `MATRIX_COLUMNS` (Task 4).
- Produces:
  - `class Regressor(Protocol)` with `fit(self, X, y) -> None` and `predict(self, X) -> numpy.ndarray`.
  - `MODEL_TIER = "sklearn-placeholder"`, `MODEL_TYPE = "MLPRegressor"`.
  - `class SklearnPlaceholder` implementing the protocol; wraps `StandardScaler` + `MLPRegressor` in a `Pipeline` for multi-output `y = (angle, load)`; `predict` returns an `(n, 2)` array.
  - `split_matrix(df, test_size=0.2, seed=0) -> tuple[X_train, X_test, y_train, y_test]` where X = SG columns, y = `[angle, load]`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_model.py
import numpy as np
import pandas as pd
from autofork.core.matrix import SG_COLUMNS, MATRIX_COLUMNS
from autofork.core.model import SklearnPlaceholder, split_matrix, MODEL_TIER


def fake_matrix(n=40):
    rng = np.random.default_rng(0)
    sg = rng.uniform(0, 100, size=(n, 10))
    angle = sg[:, 0] * 1.5 + 10
    load = sg[:, 1] * 0.8 + 5
    data = np.column_stack([np.arange(n), angle, load, sg])
    return pd.DataFrame(data, columns=MATRIX_COLUMNS)


def test_split_shapes():
    df = fake_matrix(50)
    Xtr, Xte, ytr, yte = split_matrix(df, test_size=0.2, seed=1)
    assert Xtr.shape[1] == 10
    assert ytr.shape[1] == 2
    assert len(Xtr) + len(Xte) == 50


def test_fit_predict_round_trip_shape():
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    model = SklearnPlaceholder()
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    assert pred.shape == (len(Xte), 2)


def test_predict_single_row():
    df = fake_matrix(60)
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    model = SklearnPlaceholder()
    model.fit(Xtr, ytr)
    one = model.predict(Xte[:1])
    assert one.shape == (1, 2)


def test_model_tier_constant():
    assert MODEL_TIER == "sklearn-placeholder"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'autofork.core.model'`.

- [ ] **Step 3: Write the implementation**

```python
# autofork/core/model.py
"""F3.4 — regressor interface (SEAM #2) + sklearn placeholder.

The Hybrid MLP+CNN (PyTorch) later implements the same Regressor protocol (PRD M6);
F3 code is untouched by the swap (ML-1).
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from autofork.core.matrix import SG_COLUMNS

MODEL_TIER = "sklearn-placeholder"
MODEL_TYPE = "MLPRegressor"


@runtime_checkable
class Regressor(Protocol):
    def fit(self, X, y) -> None: ...
    def predict(self, X) -> np.ndarray: ...


def split_matrix(df: pd.DataFrame, test_size: float = 0.2, seed: int = 0):
    """Return X_train, X_test, y_train, y_test. X = SG1..SG10, y = [angle, load]."""
    X = df[SG_COLUMNS].to_numpy(dtype=float)
    y = df[["angle", "load"]].to_numpy(dtype=float)
    return train_test_split(X, y, test_size=test_size, random_state=seed)


class SklearnPlaceholder:
    """Multi-output placeholder regressor: StandardScaler -> MLPRegressor."""

    def __init__(self, seed: int = 0) -> None:
        self.tier = MODEL_TIER
        self.model_type = MODEL_TYPE
        self._pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(self, X, y) -> None:
        self._pipe.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))

    def predict(self, X) -> np.ndarray:
        pred = self._pipe.predict(np.asarray(X, dtype=float))
        return np.atleast_2d(pred)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_model.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/model.py tests/test_model.py
git commit -m "feat(core): regressor interface (seam #2) + sklearn placeholder"
```

---

### Task 6: Recommendation (F3.5 + F4 — predict, snap, envelope check)

**Files:**
- Create: `autofork/core/recommend.py`
- Test: `tests/test_recommend.py`

**Interfaces:**
- Consumes: `Envelope` (Task 2), `Regressor` (Task 5).
- Produces:
  - `@dataclass class Recommendation` with `angle, load, raw_angle, raw_load` (float) and `in_envelope` (bool).
  - `recommend(model: Regressor, target: list[float], envelope: Envelope) -> Recommendation` — predicts on the target vector, records raw prediction, checks `envelope.contains(raw)`, snaps to increments.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_recommend.py
import numpy as np
from autofork.core.envelope import Envelope
from autofork.core.recommend import recommend, Recommendation


class StubModel:
    def __init__(self, out):
        self._out = np.array([out], dtype=float)
    def fit(self, X, y):
        pass
    def predict(self, X):
        return self._out


def env():
    return Envelope(angle_min=30, angle_max=150, angle_inc=10,
                   load_min=0, load_max=100, load_inc=20)


def test_in_envelope_prediction_is_snapped():
    model = StubModel([63.0, 51.0])
    rec = recommend(model, [100.0] * 10, env())
    assert isinstance(rec, Recommendation)
    assert (rec.raw_angle, rec.raw_load) == (63.0, 51.0)
    assert (rec.angle, rec.load) == (60.0, 60.0)
    assert rec.in_envelope is True


def test_out_of_envelope_flagged():
    model = StubModel([200.0, 51.0])
    rec = recommend(model, [100.0] * 10, env())
    assert rec.in_envelope is False
    # still snapped to nearest achievable value (clamped by axis values)
    assert rec.angle == 150.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_recommend.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'autofork.core.recommend'`.

- [ ] **Step 3: Write the implementation**

```python
# autofork/core/recommend.py
"""F3.5 + F4 — predict from the target vector, snap and envelope-check."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autofork.core.envelope import Envelope


@dataclass
class Recommendation:
    angle: float
    load: float
    raw_angle: float
    raw_load: float
    in_envelope: bool


def recommend(model, target: list[float], envelope: Envelope) -> Recommendation:
    x = np.asarray([target], dtype=float)
    pred = np.atleast_2d(model.predict(x))
    raw_angle = float(pred[0, 0])
    raw_load = float(pred[0, 1])
    in_env = envelope.contains(raw_angle, raw_load)
    angle, load = envelope.snap(raw_angle, raw_load)
    return Recommendation(
        angle=angle,
        load=load,
        raw_angle=raw_angle,
        raw_load=raw_load,
        in_envelope=in_env,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_recommend.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/recommend.py tests/test_recommend.py
git commit -m "feat(core): recommendation — predict, snap, envelope check"
```

---

### Task 7: Diagnostics (F4.2 — metrics + plot data)

**Files:**
- Create: `autofork/core/diagnostics.py`
- Test: `tests/test_diagnostics.py`

**Interfaces:**
- Consumes: `Regressor` (Task 5).
- Produces:
  - `@dataclass class Diagnostics` with `metrics: dict` and `plot_data: dict`.
    - `metrics` keys: `r2_train, r2_test, mae_angle, mae_load, rmse_angle, rmse_load, n_rows, n_train, n_test`.
    - `plot_data` keys: `actual_angle, predicted_angle, actual_load, predicted_load, residual_angle, residual_load` (each a `list[float]`, from the TEST split).
  - `compute_diagnostics(model, X_train, X_test, y_train, y_test) -> Diagnostics`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_diagnostics.py
import numpy as np
from autofork.core.diagnostics import compute_diagnostics, Diagnostics


class LinearStub:
    """Predicts y = X[:, :2] exactly for a controllable error."""
    def fit(self, X, y):
        self._noise = 0.0
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, :2]


def test_metrics_keys_present():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, size=(20, 10))
    y = X[:, :2]
    model = LinearStub(); model.fit(X, y)
    d = compute_diagnostics(model, X, X, y, y)
    assert isinstance(d, Diagnostics)
    for key in ("r2_train", "r2_test", "mae_angle", "mae_load",
               "rmse_angle", "rmse_load", "n_rows", "n_train", "n_test"):
        assert key in d.metrics


def test_perfect_prediction_zero_error():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 10, size=(20, 10))
    y = X[:, :2]
    model = LinearStub(); model.fit(X, y)
    d = compute_diagnostics(model, X, X, y, y)
    assert d.metrics["mae_angle"] < 1e-9
    assert d.metrics["mae_load"] < 1e-9


def test_plot_data_lengths_match_test_set():
    rng = np.random.default_rng(2)
    Xtr = rng.uniform(0, 10, size=(15, 10))
    Xte = rng.uniform(0, 10, size=(5, 10))
    ytr = Xtr[:, :2]; yte = Xte[:, :2]
    model = LinearStub(); model.fit(Xtr, ytr)
    d = compute_diagnostics(model, Xtr, Xte, ytr, yte)
    assert len(d.plot_data["actual_angle"]) == 5
    assert len(d.plot_data["predicted_load"]) == 5
    assert len(d.plot_data["residual_angle"]) == 5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_diagnostics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'autofork.core.diagnostics'`.

- [ ] **Step 3: Write the implementation**

```python
# autofork/core/diagnostics.py
"""F4.2 — training metrics + diagnostic plot data (from the test split).

While strain is stubbed these metrics are PLACEHOLDER only (no physical meaning).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class Diagnostics:
    metrics: dict
    plot_data: dict


def _rmse(actual, predicted) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def compute_diagnostics(model, X_train, X_test, y_train, y_test) -> Diagnostics:
    y_train = np.asarray(y_train, dtype=float)
    y_test = np.asarray(y_test, dtype=float)
    pred_train = np.atleast_2d(model.predict(X_train))
    pred_test = np.atleast_2d(model.predict(X_test))

    metrics = {
        "r2_train": float(r2_score(y_train, pred_train)),
        "r2_test": float(r2_score(y_test, pred_test)),
        "mae_angle": float(mean_absolute_error(y_test[:, 0], pred_test[:, 0])),
        "mae_load": float(mean_absolute_error(y_test[:, 1], pred_test[:, 1])),
        "rmse_angle": _rmse(y_test[:, 0], pred_test[:, 0]),
        "rmse_load": _rmse(y_test[:, 1], pred_test[:, 1]),
        "n_rows": int(len(y_train) + len(y_test)),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }
    plot_data = {
        "actual_angle": y_test[:, 0].tolist(),
        "predicted_angle": pred_test[:, 0].tolist(),
        "actual_load": y_test[:, 1].tolist(),
        "predicted_load": pred_test[:, 1].tolist(),
        "residual_angle": (y_test[:, 0] - pred_test[:, 0]).tolist(),
        "residual_load": (y_test[:, 1] - pred_test[:, 1]).tolist(),
    }
    return Diagnostics(metrics=metrics, plot_data=plot_data)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_diagnostics.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/diagnostics.py tests/test_diagnostics.py
git commit -m "feat(core): training diagnostics — metrics + plot data"
```

---

### Task 8: Run store (F3.6 / NFR-3 — per-run file persistence)

**Files:**
- Create: `autofork/data/run_store.py`
- Test: `tests/test_run_store.py`

**Interfaces:**
- Consumes: `Recommendation` (Task 6), `Diagnostics` (Task 7).
- Produces:
  - `class RunStore` constructed with a `root: pathlib.Path`.
    - `create_run(run_id, envelope_dict, target, seed, matrix_df) -> Path` — writes folder + `matrix.csv` + `run_meta.json` (`trained=False`, `recommendation=None`).
    - `save_training(run_id, model, metrics: dict, diagnostics_png_bytes: bytes | None) -> None` — writes `model.joblib`, `metrics.json`, optional `diagnostics.png`; updates meta `trained=True`.
    - `save_recommendation(run_id, rec: Recommendation) -> None` — updates meta `recommendation`.
    - `list_runs() -> list[dict]` — parsed `run_meta.json` for every run folder, newest first.
    - `load_matrix(run_id) -> pandas.DataFrame`.
    - `make_run_id(now_iso: str, short: str) -> str` — deterministic id (no clock inside; caller passes timestamp).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_run_store.py
import json
import numpy as np
import pandas as pd
import pytest
from autofork.core.recommend import Recommendation
from autofork.data.run_store import RunStore


def matrix():
    return pd.DataFrame(
        {"index": [0, 1], "angle": [30, 40], "load": [0, 20],
         **{f"SG{k}": [1.0, 2.0] for k in range(1, 11)}}
    )


def test_create_run_writes_matrix_and_meta(tmp_path):
    store = RunStore(tmp_path)
    run_id = "2026-07-22T14-30-05_abc123"
    folder = store.create_run(
        run_id, {"angle": [30, 40, 10], "load": [0, 20, 20]},
        [100.0] * 10, seed=42, matrix_df=matrix(),
    )
    assert (folder / "matrix.csv").exists()
    meta = json.loads((folder / "run_meta.json").read_text())
    assert meta["run_id"] == run_id
    assert meta["seed"] == 42
    assert meta["trained"] is False
    assert meta["recommendation"] is None
    assert meta["matrix_rows"] == 2


def test_save_training_updates_meta_and_artifacts(tmp_path):
    store = RunStore(tmp_path)
    run_id = "run1"
    store.create_run(run_id, {"angle": [30, 40, 10], "load": [0, 20, 20]},
                    [100.0] * 10, 1, matrix())

    class DummyModel:
        pass

    store.save_training(run_id, DummyModel(), {"r2_test": 0.9}, b"PNGBYTES")
    folder = tmp_path / run_id
    assert (folder / "model.joblib").exists()
    assert (folder / "diagnostics.png").read_bytes() == b"PNGBYTES"
    meta = json.loads((folder / "run_meta.json").read_text())
    assert meta["trained"] is True
    assert meta["metrics"]["r2_test"] == 0.9


def test_save_recommendation_updates_meta(tmp_path):
    store = RunStore(tmp_path)
    run_id = "run2"
    store.create_run(run_id, {"angle": [30, 40, 10], "load": [0, 20, 20]},
                    [100.0] * 10, 1, matrix())
    rec = Recommendation(angle=60, load=60, raw_angle=63, raw_load=51, in_envelope=True)
    store.save_recommendation(run_id, rec)
    meta = json.loads((tmp_path / run_id / "run_meta.json").read_text())
    assert meta["recommendation"]["angle"] == 60
    assert meta["recommendation"]["in_envelope"] is True


def test_list_runs_and_load_matrix(tmp_path):
    store = RunStore(tmp_path)
    store.create_run("run_a", {"angle": [30, 40, 10], "load": [0, 20, 20]},
                    [100.0] * 10, 1, matrix())
    runs = store.list_runs()
    assert len(runs) == 1
    df = store.load_matrix("run_a")
    assert len(df) == 2


def test_make_run_id_is_deterministic(tmp_path):
    store = RunStore(tmp_path)
    rid = store.make_run_id("2026-07-22T14:30:05", "abc123")
    assert rid == "2026-07-22T14-30-05_abc123"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_run_store.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'autofork.data.run_store'`.

- [ ] **Step 3: Write the implementation**

```python
# autofork/data/run_store.py
"""F3.6 / NFR-3 — per-run file persistence: one folder per run."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd


class RunStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def make_run_id(self, now_iso: str, short: str) -> str:
        safe = now_iso.replace(":", "-")
        return f"{safe}_{short}"

    def _folder(self, run_id: str) -> Path:
        return self.root / run_id

    def _meta_path(self, run_id: str) -> Path:
        return self._folder(run_id) / "run_meta.json"

    def _read_meta(self, run_id: str) -> dict:
        return json.loads(self._meta_path(run_id).read_text(encoding="utf-8"))

    def _write_meta(self, run_id: str, meta: dict) -> None:
        self._meta_path(run_id).write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    def create_run(
        self,
        run_id: str,
        envelope_dict: dict,
        target: list[float],
        seed: int,
        matrix_df: pd.DataFrame,
    ) -> Path:
        folder = self._folder(run_id)
        folder.mkdir(parents=True, exist_ok=True)
        matrix_df.to_csv(folder / "matrix.csv", index=False)
        meta = {
            "run_id": run_id,
            "created_at": run_id.split("_")[0],
            "envelope": envelope_dict,
            "target": list(target),
            "seed": seed,
            "matrix_rows": int(len(matrix_df)),
            "model_tier": None,
            "trained": False,
            "metrics": None,
            "recommendation": None,
        }
        self._write_meta(run_id, meta)
        return folder

    def save_training(
        self,
        run_id: str,
        model,
        metrics: dict,
        diagnostics_png_bytes: bytes | None = None,
    ) -> None:
        folder = self._folder(run_id)
        joblib.dump(model, folder / "model.joblib")
        (folder / "metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        if diagnostics_png_bytes is not None:
            (folder / "diagnostics.png").write_bytes(diagnostics_png_bytes)
        meta = self._read_meta(run_id)
        meta["trained"] = True
        meta["metrics"] = metrics
        meta["model_tier"] = metrics.get("model_tier")
        self._write_meta(run_id, meta)

    def save_recommendation(self, run_id: str, rec) -> None:
        meta = self._read_meta(run_id)
        meta["recommendation"] = asdict(rec)
        self._write_meta(run_id, meta)

    def load_matrix(self, run_id: str) -> pd.DataFrame:
        return pd.read_csv(self._folder(run_id) / "matrix.csv")

    def list_runs(self) -> list[dict]:
        runs: list[dict] = []
        for meta_file in self.root.glob("*/run_meta.json"):
            try:
                runs.append(json.loads(meta_file.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
        runs.sort(key=lambda m: m.get("run_id", ""), reverse=True)
        return runs
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_run_store.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/data/run_store.py tests/test_run_store.py
git commit -m "feat(data): per-run file persistence (matrix, model, metrics, meta)"
```

---

### Task 9: Iteration worker (NFR-1 — off-thread orchestration)

**Files:**
- Create: `autofork/workers/iteration_worker.py`
- Test: `tests/test_iteration_worker.py`

**Interfaces:**
- Consumes: everything in `core/` + `RunStore` (Task 8).
- Produces:
  - `class IterationWorker(QObject)` with signals:
    - `progress = Signal(int, str)`
    - `matrix_ready = Signal(object)` (pandas DataFrame)
    - `trained = Signal(dict, object)` (metrics dict, `Diagnostics`)
    - `predicted = Signal(object)` (`Recommendation`)
    - `failed = Signal(str, str)` (message, field)
  - Slots (each catches exceptions → `failed`): `generate_matrix(envelope, target, seed)`, `train(seed)`, `predict()`.
  - It holds internal state (`_matrix`, `_model`, `_diagnostics`) between calls.
- Note: this task imports Qt, so it is NOT part of the Qt-free core. Tests use `pytest-qt`'s `qtbot.waitSignal`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_iteration_worker.py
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
        w.train(seed=1)
    metrics, diagnostics = tb.args
    assert "r2_test" in metrics
    with qtbot.waitSignal(w.predicted, timeout=5000) as pb:
        w.predict([100.0] * 10)
    rec = pb.args[0]
    assert hasattr(rec, "angle")


def test_train_before_matrix_emits_failed(qtbot):
    w = IterationWorker()
    with qtbot.waitSignal(w.failed, timeout=5000) as blocker:
        w.train(seed=1)
    message, field = blocker.args
    assert field == "matrix"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_iteration_worker.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'autofork.workers.iteration_worker'`.

- [ ] **Step 3: Write the implementation**

```python
# autofork/workers/iteration_worker.py
"""NFR-1 — off-thread orchestration of the F3 pipeline.

This is the only science-orchestrating class that imports Qt. It holds no
science logic itself; it calls core/ functions and emits signals. In the app it
is moved to a QThread; the slots are invoked via queued connections.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal, Slot

from autofork.core.diagnostics import compute_diagnostics
from autofork.core.envelope import Envelope, EnvelopeError
from autofork.core.matrix import build_matrix
from autofork.core.model import MODEL_TIER, SklearnPlaceholder, split_matrix
from autofork.core.recommend import recommend
from autofork.core.strain import TargetError


class IterationWorker(QObject):
    progress = Signal(int, str)
    matrix_ready = Signal(object)
    trained = Signal(dict, object)
    predicted = Signal(object)
    failed = Signal(str, str)

    def __init__(self) -> None:
        super().__init__()
        self._matrix = None
        self._model = None
        self._diagnostics = None
        self._envelope: Envelope | None = None

    @Slot(object, object, int)
    def generate_matrix(self, envelope: Envelope, target: list, seed: int) -> None:
        try:
            self.progress.emit(10, "Sweeping grid…")
            df = build_matrix(envelope, target, seed)
            self._matrix = df
            self._envelope = envelope
            self._model = None
            self._diagnostics = None
            self.progress.emit(100, "Matrix ready")
            self.matrix_ready.emit(df)
        except EnvelopeError as exc:
            self.failed.emit(str(exc), exc.field)
        except TargetError as exc:
            self.failed.emit(str(exc), exc.field)
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            self.failed.emit(str(exc), "")

    @Slot(int)
    def train(self, seed: int) -> None:
        try:
            if self._matrix is None:
                self.failed.emit("Generate the matrix before training.", "matrix")
                return
            self.progress.emit(20, "Splitting matrix…")
            X_train, X_test, y_train, y_test = split_matrix(self._matrix, seed=seed)
            self.progress.emit(40, "Training model…")
            model = SklearnPlaceholder(seed=seed)
            model.fit(X_train, y_train)
            self.progress.emit(80, "Computing diagnostics…")
            diagnostics = compute_diagnostics(model, X_train, X_test, y_train, y_test)
            metrics = dict(diagnostics.metrics)
            metrics["model_tier"] = MODEL_TIER
            metrics["note"] = "PLACEHOLDER — strain stubbed, metrics have no physical meaning"
            self._model = model
            self._diagnostics = diagnostics
            self.progress.emit(100, "Trained")
            self.trained.emit(metrics, diagnostics)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc), "")

    @Slot(object)
    def predict(self, target: list) -> None:
        try:
            if self._model is None:
                self.failed.emit("Train the model before predicting.", "model")
                return
            if self._envelope is None:
                self.failed.emit("No envelope available.", "envelope")
                return
            rec = recommend(self._model, target, self._envelope)
            self.predicted.emit(rec)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc), "")

    # Accessors for the UI to persist artifacts after signals.
    @property
    def model(self):
        return self._model

    @property
    def matrix(self):
        return self._matrix

    @property
    def diagnostics(self):
        return self._diagnostics
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_iteration_worker.py -v`
Expected: all PASS (train test may take several seconds).

- [ ] **Step 5: Commit**

```bash
git add autofork/workers/iteration_worker.py tests/test_iteration_worker.py
git commit -m "feat(workers): iteration worker orchestrating generate/train/predict"
```

---

### Task 10: Theme (design-token module → global QSS)

**Files:**
- Create: `autofork/ui/theme.py`
- Test: `tests/test_theme.py`

**Interfaces:**
- Consumes: nothing (imports Qt only for font loading, guarded).
- Produces:
  - `COLORS: dict[str, str]`, `RADIUS: dict[str, int]`, `SPACING: dict[str, int]` from `DESIGN.md`.
  - `build_qss() -> str` — a global stylesheet string built from the tokens.
  - `matplotlib_rc() -> dict` — rcParams (colors/font) for `TrainingCharts`.
- Note: `build_qss()` and `matplotlib_rc()` are pure (no Qt), so they are unit-testable. Font loading (`load_fonts(app)`) imports Qt and is not unit-tested here.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_theme.py
from autofork.ui.theme import COLORS, build_qss, matplotlib_rc


def test_signal_blue_present():
    assert COLORS["signal_blue"] == "#2563EB"


def test_qss_is_nonempty_string_with_tokens():
    qss = build_qss()
    assert isinstance(qss, str)
    assert "#2563EB" in qss           # signal blue drives primary buttons
    assert "QPushButton" in qss


def test_matplotlib_rc_has_face_and_font():
    rc = matplotlib_rc()
    assert "axes.edgecolor" in rc
    assert "font.family" in rc
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_theme.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'autofork.ui.theme'`.

- [ ] **Step 3: Write the implementation**

```python
# autofork/ui/theme.py
"""Design-token module → global QSS + matplotlib rcParams (from DESIGN.md)."""
from __future__ import annotations

COLORS = {
    "deep_slate": "#0F172A",
    "instrument_gray": "#64748B",
    "signal_blue": "#2563EB",
    "cool_fog": "#F4F5F7",
    "surface": "#FFFFFF",
    "ink": "#0B1220",
    "hairline": "#E5E7EB",
    "live_teal": "#14B8A6",
    "success": "#16A34A",
}

RADIUS = {"sm": 6, "md": 10, "lg": 14, "full": 9999}
SPACING = {"xs": 4, "sm": 8, "md": 16, "lg": 24, "xl": 32}

FONT_UI = "Inter"      # Geist fallback; ship Geist later
FONT_MONO = "JetBrains Mono"


def build_qss() -> str:
    c = COLORS
    return f"""
    QWidget {{
        background: {c['cool_fog']};
        color: {c['deep_slate']};
        font-family: "{FONT_UI}";
        font-size: 14px;
    }}
    QFrame#Panel {{
        background: {c['surface']};
        border: 1px solid {c['hairline']};
        border-radius: {RADIUS['lg']}px;
    }}
    QLabel#Eyebrow {{
        color: {c['instrument_gray']};
        font-family: "{FONT_MONO}";
        font-size: 11px;
        letter-spacing: 1px;
    }}
    QLabel#Metric {{
        color: {c['deep_slate']};
        font-size: 32px;
        font-weight: 700;
    }}
    QPushButton {{
        background: {c['surface']};
        border: 1px solid {c['hairline']};
        border-radius: {RADIUS['md']}px;
        padding: 8px 16px;
    }}
    QPushButton#Primary {{
        background: {c['signal_blue']};
        color: {c['surface']};
        border: none;
    }}
    QPushButton#Primary:disabled {{
        background: {c['hairline']};
        color: {c['instrument_gray']};
    }}
    QPushButton:focus {{
        border: 2px solid {c['signal_blue']};
    }}
    QLineEdit {{
        background: {c['surface']};
        border: 1px solid {c['hairline']};
        border-radius: {RADIUS['sm']}px;
        padding: 6px 8px;
    }}
    QLineEdit:focus {{
        border: 2px solid {c['signal_blue']};
    }}
    QTableView {{
        background: {c['surface']};
        border: 1px solid {c['hairline']};
        gridline-color: {c['hairline']};
    }}
    """


def matplotlib_rc() -> dict:
    c = COLORS
    return {
        "figure.facecolor": c["surface"],
        "axes.facecolor": c["surface"],
        "axes.edgecolor": c["hairline"],
        "axes.labelcolor": c["deep_slate"],
        "axes.titlecolor": c["deep_slate"],
        "xtick.color": c["instrument_gray"],
        "ytick.color": c["instrument_gray"],
        "grid.color": c["hairline"],
        "text.color": c["deep_slate"],
        "font.family": FONT_UI,
        "font.size": 9,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_theme.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/theme.py tests/test_theme.py
git commit -m "feat(ui): design-token theme -> global QSS + matplotlib rc"
```

---

### Task 11: Reusable widgets (MetricCard, TrainingCharts)

**Files:**
- Create: `autofork/ui/widgets/__init__.py`
- Create: `autofork/ui/widgets/metric_card.py`
- Create: `autofork/ui/widgets/training_charts.py`
- Test: `tests/test_widgets.py`

**Interfaces:**
- Consumes: `theme` (Task 10), `Diagnostics` (Task 7).
- Produces:
  - `class MetricCard(QFrame)` — `__init__(eyebrow: str, value: str, caption: str = "")`; `set_value(value: str)`; `set_placeholder(is_placeholder: bool)` toggles a "PLACEHOLDER" caption.
  - `class TrainingCharts(FigureCanvasQTAgg)` — `render(diagnostics: Diagnostics) -> None` draws actual-vs-predicted (angle+load), residual, error bars; `to_png_bytes() -> bytes`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_widgets.py
import numpy as np
import pytest
from autofork.core.diagnostics import Diagnostics
from autofork.ui.widgets.metric_card import MetricCard
from autofork.ui.widgets.training_charts import TrainingCharts


def test_metric_card_sets_value(qtbot):
    card = MetricCard("R² TEST", "0.91", "placeholder")
    qtbot.addWidget(card)
    card.set_value("0.95")
    assert card.value_label.text() == "0.95"


def test_metric_card_placeholder_toggle(qtbot):
    card = MetricCard("R² TEST", "0.91")
    qtbot.addWidget(card)
    card.set_placeholder(True)
    assert "PLACEHOLDER" in card.caption_label.text().upper()


def test_training_charts_render_and_png(qtbot):
    diag = Diagnostics(
        metrics={},
        plot_data={
            "actual_angle": [30.0, 40.0, 50.0],
            "predicted_angle": [31.0, 39.0, 52.0],
            "actual_load": [0.0, 20.0, 40.0],
            "predicted_load": [1.0, 19.0, 41.0],
            "residual_angle": [-1.0, 1.0, -2.0],
            "residual_load": [-1.0, 1.0, -1.0],
        },
    )
    charts = TrainingCharts()
    qtbot.addWidget(charts)
    charts.render(diag)
    png = charts.to_png_bytes()
    assert isinstance(png, bytes)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"  # PNG magic
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_widgets.py -v`
Expected: FAIL with `ModuleNotFoundError` for the widget modules.

- [ ] **Step 3: Write the implementations**

`autofork/ui/widgets/__init__.py`:
```python
"""Reusable UI widgets."""
```

`autofork/ui/widgets/metric_card.py`:
```python
"""Metric-first card (DESIGN.md atomic unit): eyebrow, big value, caption."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class MetricCard(QFrame):
    def __init__(self, eyebrow: str, value: str, caption: str = "") -> None:
        super().__init__()
        self.setObjectName("Panel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(4)

        self.eyebrow_label = QLabel(eyebrow.upper())
        self.eyebrow_label.setObjectName("Eyebrow")

        self.value_label = QLabel(value)
        self.value_label.setObjectName("Metric")

        self.caption_label = QLabel(caption)
        self.caption_label.setObjectName("Eyebrow")

        layout.addWidget(self.eyebrow_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.caption_label)
        layout.addStretch(1)

    def set_value(self, value: str) -> None:
        self.value_label.setText(value)

    def set_placeholder(self, is_placeholder: bool) -> None:
        self.caption_label.setText("PLACEHOLDER — no physical meaning" if is_placeholder else "")
```

`autofork/ui/widgets/training_charts.py`:
```python
"""matplotlib diagnostic charts embedded in Qt (FigureCanvasQTAgg)."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from autofork.core.diagnostics import Diagnostics
from autofork.ui.theme import COLORS, matplotlib_rc


class TrainingCharts(FigureCanvasQTAgg):
    def __init__(self) -> None:
        self._fig = Figure(figsize=(7, 4.5), tight_layout=True)
        super().__init__(self._fig)
        matplotlib.rcParams.update(matplotlib_rc())

    def render(self, diagnostics: Diagnostics) -> None:
        d = diagnostics.plot_data
        self._fig.clear()
        blue = COLORS["signal_blue"]
        teal = COLORS["live_teal"]
        gray = COLORS["instrument_gray"]

        # Actual vs predicted — angle
        ax1 = self._fig.add_subplot(2, 2, 1)
        ax1.scatter(d["actual_angle"], d["predicted_angle"], color=blue, s=18)
        _add_identity(ax1, d["actual_angle"], d["predicted_angle"], gray)
        ax1.set_title("Angle: actual vs predicted")
        ax1.set_xlabel("actual"); ax1.set_ylabel("predicted")

        # Actual vs predicted — load
        ax2 = self._fig.add_subplot(2, 2, 2)
        ax2.scatter(d["actual_load"], d["predicted_load"], color=teal, s=18)
        _add_identity(ax2, d["actual_load"], d["predicted_load"], gray)
        ax2.set_title("Load: actual vs predicted")
        ax2.set_xlabel("actual"); ax2.set_ylabel("predicted")

        # Residuals — angle
        ax3 = self._fig.add_subplot(2, 2, 3)
        ax3.scatter(d["predicted_angle"], d["residual_angle"], color=blue, s=18)
        ax3.axhline(0, color=gray, linewidth=1)
        ax3.set_title("Angle residuals")
        ax3.set_xlabel("predicted"); ax3.set_ylabel("residual")

        # Residuals — load
        ax4 = self._fig.add_subplot(2, 2, 4)
        ax4.scatter(d["predicted_load"], d["residual_load"], color=teal, s=18)
        ax4.axhline(0, color=gray, linewidth=1)
        ax4.set_title("Load residuals")
        ax4.set_xlabel("predicted"); ax4.set_ylabel("residual")

        self.draw()

    def to_png_bytes(self) -> bytes:
        buf = io.BytesIO()
        self._fig.savefig(buf, format="png", dpi=110)
        return buf.getvalue()


def _add_identity(ax, actual, predicted, color) -> None:
    if not actual:
        return
    lo = min(min(actual), min(predicted))
    hi = max(max(actual), max(predicted))
    ax.plot([lo, hi], [lo, hi], color=color, linestyle="--", linewidth=1)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_widgets.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/ tests/test_widgets.py
git commit -m "feat(ui): MetricCard + TrainingCharts widgets"
```

---

### Task 12: Main window + app wiring (F1–F4 end-to-end)

**Files:**
- Create: `autofork/ui/main_window.py`
- Create: `autofork/app.py`
- Create: `autofork/__main__.py`
- Test: manual smoke run (documented) — no unit test (UI wiring).

**Interfaces:**
- Consumes: `IterationWorker` (Task 9), `RunStore` (Task 8), `theme` (Task 10), `MetricCard` + `TrainingCharts` (Task 11), all `core/` types.
- Produces: `class MainWindow(QMainWindow)`; `main()` entry point.

**Notes on threading:** `MainWindow` creates one `QThread`, moves an `IterationWorker` onto it, and connects button clicks to worker slots via queued connections (`QueuedConnection`) so the work runs off the GUI thread (NFR-1). Persistence (`RunStore`) is called from the GUI thread inside the signal handlers using the worker's `.matrix` / `.model` / `.diagnostics` accessors. Timestamps for `run_id` come from `datetime.now()` **in the GUI handler** (allowed here — this file is not part of the reproducible core).

- [ ] **Step 1: Write `main_window.py`**

```python
# autofork/ui/main_window.py
"""MainWindow — F1–F4 layout and wiring to the off-thread IterationWorker."""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from autofork.core.envelope import Envelope
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.data.run_store import RunStore
from autofork.ui.widgets.metric_card import MetricCard
from autofork.ui.widgets.training_charts import TrainingCharts
from autofork.workers.iteration_worker import IterationWorker


def _panel(title: str) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("Panel")
    outer = QVBoxLayout(frame)
    outer.setContentsMargins(24, 24, 24, 24)
    outer.setSpacing(16)
    eyebrow = QLabel(title.upper())
    eyebrow.setObjectName("Eyebrow")
    outer.addWidget(eyebrow)
    return frame, outer


class MainWindow(QMainWindow):
    # Signals to invoke worker slots on its own thread (queued).
    request_generate = Signal(object, object, int)
    request_train = Signal(int)
    request_predict = Signal(object)

    def __init__(self, run_root: Path) -> None:
        super().__init__()
        self.setWindowTitle("AutoFork — Automatic Front Fork Iteration Bench")
        self.resize(1200, 780)
        self.store = RunStore(run_root)
        self.current_run_id: str | None = None
        self.seed = 42

        self._build_ui()
        self._start_worker()

    # ---- UI construction -------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(24)

        root.addWidget(self._build_input_column(), 0)
        root.addWidget(self._build_results_column(), 1)

    def _build_input_column(self) -> QWidget:
        col = QWidget()
        col.setFixedWidth(380)
        layout = QVBoxLayout(col)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(24)

        # Envelope panel
        env_panel, env_l = _panel("Envelope")
        grid = QGridLayout()
        self.env_inputs: dict[str, QLineEdit] = {}
        rows = [
            ("angle", "Angle (°)", [30, 150, 10]),
            ("load", "Load (kN)", [0, 100, 20]),
        ]
        grid.addWidget(QLabel("min"), 0, 1)
        grid.addWidget(QLabel("max"), 0, 2)
        grid.addWidget(QLabel("inc"), 0, 3)
        for r, (key, label, defaults) in enumerate(rows, start=1):
            grid.addWidget(QLabel(label), r, 0)
            for c, part in enumerate(("min", "max", "inc"), start=1):
                edit = QLineEdit(str(defaults[c - 1]))
                self.env_inputs[f"{key}_{part}"] = edit
                grid.addWidget(edit, r, c)
        env_l.addLayout(grid)
        layout.addWidget(env_panel)

        # Target strain panel
        tgt_panel, tgt_l = _panel("Target Strain")
        tgt_grid = QGridLayout()
        self.sg_inputs: list[QLineEdit] = []
        for k in range(10):
            row, coln = divmod(k, 5)
            box = QVBoxLayout()
            box.addWidget(QLabel(f"SG{k + 1}"))
            edit = QLineEdit("100")
            self.sg_inputs.append(edit)
            box.addWidget(edit)
            container = QWidget()
            container.setLayout(box)
            tgt_grid.addWidget(container, row, coln)
        tgt_l.addLayout(tgt_grid)
        layout.addWidget(tgt_panel)

        # Buttons
        self.btn_generate = QPushButton("Generate Matrix")
        self.btn_generate.setObjectName("Primary")
        self.btn_train = QPushButton("Train")
        self.btn_train.setObjectName("Primary")
        self.btn_train.setEnabled(False)
        self.btn_predict = QPushButton("Predict")
        self.btn_predict.setObjectName("Primary")
        self.btn_predict.setEnabled(False)

        self.btn_generate.clicked.connect(self._on_generate)
        self.btn_train.clicked.connect(self._on_train)
        self.btn_predict.clicked.connect(self._on_predict)

        layout.addWidget(self.btn_generate)
        layout.addWidget(self.btn_train)
        layout.addWidget(self.btn_predict)

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("Eyebrow")
        layout.addWidget(self.status_label)
        layout.addStretch(1)
        return col

    def _build_results_column(self) -> QWidget:
        col = QWidget()
        layout = QVBoxLayout(col)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(24)

        # Matrix table
        matrix_panel, matrix_l = _panel("Matrix")
        self.table = QTableWidget(0, len(MATRIX_COLUMNS))
        self.table.setHorizontalHeaderLabels(MATRIX_COLUMNS)
        matrix_l.addWidget(self.table)
        export_row = QHBoxLayout()
        self.btn_export_csv = QPushButton("Export CSV")
        self.btn_export_xlsx = QPushButton("Export Excel")
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        self.btn_export_xlsx.clicked.connect(self._on_export_xlsx)
        export_row.addWidget(self.btn_export_csv)
        export_row.addWidget(self.btn_export_xlsx)
        export_row.addStretch(1)
        matrix_l.addLayout(export_row)
        layout.addWidget(matrix_panel, 2)

        # Training panel
        train_panel, train_l = _panel("Training (PLACEHOLDER)")
        cards_row = QHBoxLayout()
        self.card_r2 = MetricCard("R² TEST", "—", "PLACEHOLDER — no physical meaning")
        self.card_mae_angle = MetricCard("MAE ANGLE", "—", "°")
        self.card_mae_load = MetricCard("MAE LOAD", "—", "kN")
        cards_row.addWidget(self.card_r2)
        cards_row.addWidget(self.card_mae_angle)
        cards_row.addWidget(self.card_mae_load)
        train_l.addLayout(cards_row)
        self.charts = TrainingCharts()
        train_l.addWidget(self.charts)
        layout.addWidget(train_panel, 3)

        # Recommendation panel
        rec_panel, rec_l = _panel("Recommendation")
        self.rec_label = QLabel("Run Predict to see the recommended setting.")
        self.rec_label.setObjectName("Metric")
        rec_l.addWidget(self.rec_label)
        self.rec_status = QLabel("")
        self.rec_status.setObjectName("Eyebrow")
        rec_l.addWidget(self.rec_status)
        layout.addWidget(rec_panel, 1)
        return col

    # ---- worker thread ---------------------------------------------------
    def _start_worker(self) -> None:
        self.thread = QThread(self)
        self.worker = IterationWorker()
        self.worker.moveToThread(self.thread)

        self.request_generate.connect(self.worker.generate_matrix)
        self.request_train.connect(self.worker.train)
        self.request_predict.connect(self.worker.predict)

        self.worker.matrix_ready.connect(self._on_matrix_ready)
        self.worker.trained.connect(self._on_trained)
        self.worker.predicted.connect(self._on_predicted)
        self.worker.failed.connect(self._on_failed)
        self.worker.progress.connect(self._on_progress)

        self.thread.start()

    # ---- input parsing ---------------------------------------------------
    def _read_envelope(self) -> Envelope:
        def val(name: str) -> float:
            return float(self.env_inputs[name].text())

        return Envelope(
            angle_min=val("angle_min"), angle_max=val("angle_max"), angle_inc=val("angle_inc"),
            load_min=val("load_min"), load_max=val("load_max"), load_inc=val("load_inc"),
        )

    def _read_target(self) -> list[float]:
        out: list[float] = []
        for edit in self.sg_inputs:
            text = edit.text().strip()
            out.append(float(text) if text else None)
        return out

    # ---- button handlers -------------------------------------------------
    def _on_generate(self) -> None:
        try:
            envelope = self._read_envelope()
            target = self._read_target()
        except ValueError:
            QMessageBox.warning(self, "Invalid input", "Envelope and target must be numbers.")
            return
        self._set_busy(True, "Generating matrix…")
        self._pending_target = target
        self.request_generate.emit(envelope, target, self.seed)

    def _on_train(self) -> None:
        self._set_busy(True, "Training…")
        self.request_train.emit(self.seed)

    def _on_predict(self) -> None:
        self._set_busy(True, "Predicting…")
        self.request_predict.emit(self._read_target())

    # ---- worker signal handlers -----------------------------------------
    def _on_matrix_ready(self, df) -> None:
        self._populate_table(df)
        # persist a new run
        now = datetime.now().isoformat(timespec="seconds")
        run_id = self.store.make_run_id(now, uuid.uuid4().hex[:6])
        env = self._read_envelope()
        self.store.create_run(
            run_id,
            {"angle": [env.angle_min, env.angle_max, env.angle_inc],
             "load": [env.load_min, env.load_max, env.load_inc]},
            self._pending_target, self.seed, df,
        )
        self.current_run_id = run_id
        self.btn_train.setEnabled(True)
        self.btn_predict.setEnabled(False)
        self._set_busy(False, f"Matrix ready ({len(df)} rows) — run {run_id}")

    def _on_trained(self, metrics: dict, diagnostics) -> None:
        self.card_r2.set_value(f"{metrics['r2_test']:.3f}")
        self.card_mae_angle.set_value(f"{metrics['mae_angle']:.2f}")
        self.card_mae_load.set_value(f"{metrics['mae_load']:.2f}")
        self.charts.render(diagnostics)
        if self.current_run_id:
            self.store.save_training(
                self.current_run_id, self.worker.model, metrics, self.charts.to_png_bytes()
            )
        self.btn_predict.setEnabled(True)
        self._set_busy(False, "Trained (metrics are PLACEHOLDER)")

    def _on_predicted(self, rec) -> None:
        self.rec_label.setText(f"Angle {rec.angle:g}°   ·   Load {rec.load:g} kN")
        status = "✓ in envelope" if rec.in_envelope else "⚠ prediction was outside envelope — snapped"
        self.rec_status.setText(status)
        if self.current_run_id:
            self.store.save_recommendation(self.current_run_id, rec)
        self._set_busy(False, "Recommendation ready")

    def _on_failed(self, message: str, field: str) -> None:
        self._set_busy(False, "Failed")
        detail = f"{message}" + (f"\n\nField: {field}" if field else "")
        QMessageBox.warning(self, "Cannot proceed", detail)

    def _on_progress(self, pct: int, msg: str) -> None:
        self.status_label.setText(f"{msg} ({pct}%)")

    # ---- helpers ---------------------------------------------------------
    def _populate_table(self, df) -> None:
        self.table.setRowCount(len(df))
        for r in range(len(df)):
            for c, col in enumerate(MATRIX_COLUMNS):
                item = QTableWidgetItem(f"{df.iloc[r][col]:g}")
                self.table.setItem(r, c, item)

    def _set_busy(self, busy: bool, message: str) -> None:
        for btn in (self.btn_generate, self.btn_train, self.btn_predict):
            btn.setEnabled(not busy and btn.isEnabled() if not busy else False)
        # Re-enable is handled explicitly by success handlers; on busy, disable all.
        if not busy:
            self.btn_generate.setEnabled(True)
        self.status_label.setText(message)

    def _on_export_csv(self) -> None:
        if self.current_run_id is None:
            return
        df = self.store.load_matrix(self.current_run_id)
        out = self.store.root / self.current_run_id / "export.csv"
        df.to_csv(out, index=False)
        self.status_label.setText(f"Exported CSV → {out}")

    def _on_export_xlsx(self) -> None:
        if self.current_run_id is None:
            return
        df = self.store.load_matrix(self.current_run_id)
        out = self.store.root / self.current_run_id / "export.xlsx"
        df.to_excel(out, index=False)
        self.status_label.setText(f"Exported Excel → {out}")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.thread.quit()
        self.thread.wait(2000)
        super().closeEvent(event)
```

- [ ] **Step 2: Write `app.py`**

```python
# autofork/app.py
"""QApplication bootstrap: apply global QSS, open MainWindow."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication

from autofork.ui.main_window import MainWindow
from autofork.ui.theme import build_qss


def run() -> int:
    app = QApplication([])
    app.setStyleSheet(build_qss())
    run_root = Path.home() / "AutoFork" / "runs"
    window = MainWindow(run_root)
    window.show()
    return app.exec()
```

- [ ] **Step 3: Write `__main__.py`**

```python
# autofork/__main__.py
"""Entry point: poetry run autofork."""
from __future__ import annotations

import sys

from autofork.app import run


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the full test suite**

Run: `poetry run pytest -v`
Expected: all tests from Tasks 2–11 PASS.

- [ ] **Step 5: Manual smoke run**

Run: `poetry run autofork`
Expected: window opens; with default inputs, click **Generate Matrix** → table fills (91 rows for defaults) and a run folder appears under `~/AutoFork/runs/`; **Train** enables, click it → metric cards + charts populate (labeled PLACEHOLDER); **Predict** enables, click it → recommendation shows angle/load with envelope status. Verify `~/AutoFork/runs/<id>/` contains `matrix.csv`, `model.joblib`, `metrics.json`, `diagnostics.png`, `run_meta.json`.

- [ ] **Step 6: Commit**

```bash
git add autofork/ui/main_window.py autofork/app.py autofork/__main__.py
git commit -m "feat(ui): main window + app wiring — F1-F4 end-to-end"
```

---

## Self-Review

**Spec coverage:**
- F1 envelope → Task 2 ✓; F2 target → Task 3 (validate) + Task 12 (input) ✓
- F3.1 sweep / F3.3 matrix → Task 4 ✓; F3.2 strain seam → Task 3 ✓
- F3.4 train off-thread → Task 5 + Task 9 ✓; F3.5 predict → Task 6 ✓; F3.6 log → Task 8 ✓
- F4.1 recommendation → Task 6 + Task 12 ✓; F4.2 metrics + charts (PLACEHOLDER) → Task 7 + Task 11 ✓
- NFR-1 off-thread → Task 9 + Task 12 QThread ✓; NFR-2 seed reproducibility → Tasks 3/4/8 ✓
- NFR-3 traceability → Task 8 per-run meta ✓; NFR-4 fail-safe → Tasks 2/3 validation + Task 9 failed signal ✓
- ML-1/ML-2 isolated seams → Tasks 3/5 ✓; ML-3 train per run, no bundle → Task 9 ✓
- Persistence (matrix.csv, model.joblib, metrics.json, diagnostics.png, run_meta.json) → Task 8 ✓
- Theme from DESIGN.md → Task 10 ✓; export CSV/Excel → Task 12 ✓

**Placeholder scan:** No "TBD/TODO/handle appropriately" — every code step shows full code. ✓

**Type consistency:** `Envelope`, `generate_strain(angle, load, target, rng)`, `build_matrix(envelope, target, seed)`, `SklearnPlaceholder`, `split_matrix`, `Recommendation`, `Diagnostics`, `RunStore` method names, worker signals — all names used identically across tasks. ✓

**Out of scope confirmed absent:** no hardware comm, no calibration, no auth, no 3D. ✓
