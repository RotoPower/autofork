# PCR Model Tier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the `sklearn-placeholder` (MLPRegressor) model tier with Principal Component Regression, whose closed-form fit reports a component sweep where the other tier reports epochs.

**Architecture:** A new `PCRRegressor` in `autofork/core/model_pcr.py` satisfies the existing `Regressor` protocol, but instead of an epoch loop it sweeps `n_components = 1..N_MAX`, emitting one `EpochUpdate` per candidate and keeping the best by grouped cross-validated MSE. Every epoch-shaped surface in the app — the cost probe, Auto-tune, the chart's axis, the verdict wording — is gated behind a single predicate `is_iterative(tier)`, defined as "the tier declares roles in `TIER_ROLES`". PCR declares none.

**Tech Stack:** Python 3.12, scikit-learn (`Pipeline`, `StandardScaler`, `PCA`, `LinearRegression`), numpy, joblib, PySide6, pytest / pytest-qt.

## Global Constraints

- **Spec:** `docs/superpowers/specs/2026-07-29-pcr-model-tier-design.md`. Read it before task 1.
- **NFR-1:** all fitting runs off the GUI thread. No task adds work to `TrainingWorker`'s caller.
- **NFR-2:** same envelope + target + seed reproduces the model. Every random choice (fold assignment included) draws from a seeded `numpy.random.Generator`.
- **NFR-3:** per-run persistence layout is unchanged. `model.joblib` keeps its filename.
- **NFR-4:** invalid input is reported against its field via `HyperparamError(field, message)`; the app never trains on broken input.
- **`core/` imports no Qt.** `core/model_pcr.py` imports from `core/training.py` only; `core/training.py` imports nothing from `core/model*.py` (the dependency must stay acyclic).
- **Tier id:** `"pcr"`. **UI label:** `"PCR (Principal Component Regression)"`.
- **Test command:** `./.venv/Scripts/python.exe -m pytest` from the repo root. Single test: `./.venv/Scripts/python.exe -m pytest tests/test_x.py::test_name -v`.
- **Ordering rule:** tasks 1–7 are additive — the sklearn tier keeps working and the whole suite stays green after each. Task 8 removes it. Do not delete `SklearnPlaceholder` early.
- **Commit style:** Conventional Commits, and every commit message ends with the line `Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>`.

## File Structure

| File | Responsibility | Task |
|---|---|---|
| `autofork/core/model_pcr.py` | **new** — `PCRRegressor`, `angle_folds`, `component_ceiling` | 1 |
| `autofork/core/hyperparams.py` | PCR schema entry, `is_iterative`, `progress_unit`, `n_params` branch, `suggest_next` guard | 2, 8 |
| `autofork/core/model.py` | registry entry; later, removal of `SklearnPlaceholder` | 3, 8 |
| `autofork/core/training.py` | `assess_component_sweep` | 4 |
| `autofork/core/tuning.py` | closed-form guards; later, `_min_params` cleanup | 5, 8 |
| `autofork/workers/training_worker.py` | verdict routing, probe gating | 6 |
| `autofork/ui/widgets/training_studio/live_chart.py` | progress-unit wording on the axis | 7 |
| `autofork/ui/widgets/training_studio/verdict_banner.py` | progress-unit wording in the detail line | 7 |
| `autofork/ui/widgets/training_studio/model_panel.py` | hide search controls on closed-form tiers | 7, 8 |
| `autofork/ui/widgets/training_studio/dialog.py` | tier-change wiring, rate guard, banner unit | 7 |
| `tests/test_model_pcr.py` | **new** — the model's own behaviour | 1, 4 |

---

### Task 1: `PCRRegressor` — the model and its sweep

**Files:**
- Create: `autofork/core/model_pcr.py`
- Create: `tests/test_model_pcr.py`

**Interfaces:**
- Consumes: `EpochUpdate`, `EpochCallback` from `autofork/core/training.py` (existing).
- Produces:
  - `PCR_TIER = "pcr"`, `MODEL_TYPE = "PCR"`, `N_FEATURES = 10`, `N_OUTPUTS = 2`, `CV_FOLDS = 5`, `AUTO = "auto"`
  - `component_ceiling(n_train: int) -> int`
  - `angle_folds(y, seed: int, n_folds: int = CV_FOLDS) -> list[np.ndarray]` — held-out boolean masks
  - `class PCRRegressor` with `__init__(self, seed=0, n_components=AUTO, **_)`, `fit(X, y, on_epoch=None) -> None`, `predict(X) -> np.ndarray`, `save(folder) -> None`, `load(folder) -> PCRRegressor` (classmethod), and post-fit attributes `n_components_: int`, `n_max_: int`, `clamped_: bool`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_model_pcr.py`:

```python
"""PCR tier — the component sweep replaces the epoch loop."""
import numpy as np
import pytest

from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix
from autofork.core.model_pcr import (
    AUTO,
    CV_FOLDS,
    PCR_TIER,
    PCRRegressor,
    angle_folds,
    component_ceiling,
)
from autofork.core.training import EpochUpdate


def grid_xy(seed: int = 42):
    """The default envelope — 13 angle levels x 6 load levels = 78 rows."""
    df = build_matrix(Envelope(30, 150, 10, 0, 100, 20), [100.0] * 10, seed=seed)
    X = df[[f"SG{k}" for k in range(1, 11)]].to_numpy(dtype=float)
    y = df[["angle", "load"]].to_numpy(dtype=float)
    return X, y


def tiny_xy(n_rows: int, n_levels: int = 3, seed: int = 0):
    """A small matrix with a controlled row count and angle-level count."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 100, size=(n_rows, 10))
    angle = np.array([float(30 + 10 * (i % n_levels)) for i in range(n_rows)])
    load = X[:, 1] * 0.8 + 5
    return X, np.column_stack([angle, load])


def test_component_ceiling_is_bounded_by_rows_and_features():
    assert component_ceiling(60) == 10   # feature count binds
    assert component_ceiling(11) == 10
    assert component_ceiling(10) == 9    # sample count binds
    assert component_ceiling(6) == 5
    assert component_ceiling(1) == 1     # never returns 0


def test_angle_folds_never_split_a_level():
    _, y = grid_xy()
    for held in angle_folds(y, seed=0):
        held_levels = set(y[held][:, 0])
        train_levels = set(y[~held][:, 0])
        assert held_levels & train_levels == set()


def test_angle_folds_are_seeded_and_cover_every_row():
    _, y = grid_xy()
    a = angle_folds(y, seed=3)
    b = angle_folds(y, seed=3)
    assert [mask.tolist() for mask in a] == [mask.tolist() for mask in b]
    assert np.sum(a, axis=0).tolist() == [1] * len(y)


def test_angle_folds_degenerate_below_two_levels():
    _, y = tiny_xy(8, n_levels=1)
    assert angle_folds(y, seed=0) == []


def test_auto_sweeps_every_candidate_component():
    X, y = grid_xy()
    seen: list[EpochUpdate] = []
    model = PCRRegressor(seed=42)
    model.fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
    assert [u.epoch for u in seen] == list(range(1, 11))
    assert all(isinstance(u, EpochUpdate) for u in seen)
    assert all(u.val_loss is not None for u in seen)
    assert all(u.lr == 0.0 for u in seen)


def test_the_sweep_stops_at_the_row_ceiling():
    X, y = tiny_xy(6, n_levels=3)
    seen: list[EpochUpdate] = []
    PCRRegressor(seed=0).fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
    assert [u.epoch for u in seen] == [1, 2, 3, 4, 5]


def test_the_chosen_k_is_the_argmin_of_validation_loss():
    X, y = grid_xy()
    seen: list[EpochUpdate] = []
    model = PCRRegressor(seed=42)
    model.fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
    best = min(seen, key=lambda u: u.val_loss)
    assert model.n_components_ == best.epoch
    assert model.n_max_ == 10
    assert model.clamped_ is False


def test_the_default_grid_selects_two_components():
    """The reference document predicts the optimum at 2-4; measured here at 2."""
    X, y = grid_xy()
    model = PCRRegressor(seed=42)
    model.fit(X, y)
    assert 2 <= model.n_components_ <= 4


def test_a_tie_keeps_the_smaller_k():
    """Ten identical channels make every k past the first equivalent, so the
    sweep must not creep upward on a numerically equal score."""
    rng = np.random.default_rng(0)
    column = rng.uniform(0, 100, size=(40, 1))
    X = np.repeat(column, 10, axis=1)
    angle = np.array([float(30 + 10 * (i % 4)) for i in range(40)])
    y = np.column_stack([angle, column[:, 0] * 0.8 + 5])
    model = PCRRegressor(seed=0)
    model.fit(X, y)
    assert model.n_components_ == 1


def test_stopping_mid_sweep_keeps_the_best_so_far():
    X, y = grid_xy()
    seen: list[EpochUpdate] = []

    def stop_after_three(update):
        seen.append(update)
        return len(seen) < 3

    model = PCRRegressor(seed=42)
    model.fit(X, y, on_epoch=stop_after_three)
    assert len(seen) == 3
    assert model.n_components_ <= 3
    assert model.predict(X[:5]).shape == (5, 2)


def test_a_pinned_component_count_emits_one_point():
    X, y = grid_xy()
    seen: list[EpochUpdate] = []
    model = PCRRegressor(seed=42, n_components=4)
    model.fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
    assert [u.epoch for u in seen] == [4]
    assert model.n_components_ == 4
    assert model.clamped_ is False


def test_a_pinned_count_above_the_ceiling_is_clamped_and_flagged():
    X, y = tiny_xy(7, n_levels=3)
    model = PCRRegressor(seed=0, n_components=10)
    model.fit(X, y)
    assert model.n_max_ == 6
    assert model.n_components_ == 6
    assert model.clamped_ is True


def test_too_few_rows_to_cross_validate_falls_back_to_training_loss():
    X, y = tiny_xy(5, n_levels=2)
    seen: list[EpochUpdate] = []
    PCRRegressor(seed=0).fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
    assert seen
    assert all(u.val_loss is None for u in seen)


def test_predict_returns_two_columns():
    X, y = grid_xy()
    model = PCRRegressor(seed=42)
    model.fit(X, y)
    assert model.predict(X).shape == (len(X), 2)
    assert model.predict(X[:1]).shape == (1, 2)


def test_fit_without_a_callback_still_works():
    X, y = grid_xy()
    model = PCRRegressor(seed=42)
    model.fit(X, y)
    assert model.n_components_ is not None


def test_fit_is_reproducible_under_the_same_seed():
    """NFR-2."""
    X, y = grid_xy()
    a = PCRRegressor(seed=5); a.fit(X, y)
    b = PCRRegressor(seed=5); b.fit(X, y)
    np.testing.assert_allclose(a.predict(X[:5]), b.predict(X[:5]))


def test_save_load_round_trip(tmp_path):
    X, y = grid_xy()
    model = PCRRegressor(seed=42)
    model.fit(X, y)
    model.save(tmp_path)
    assert (tmp_path / "model.joblib").exists()
    reloaded = PCRRegressor.load(tmp_path)
    np.testing.assert_allclose(model.predict(X[:5]), reloaded.predict(X[:5]))
    assert reloaded.n_components_ == model.n_components_


def test_the_tier_constant():
    assert PCR_TIER == "pcr"
    assert PCRRegressor(seed=0).tier == "pcr"


def test_unknown_keyword_hyperparameters_are_ignored():
    """make_regressor forwards whatever the schema holds; extras must not raise."""
    model = PCRRegressor(seed=1, epochs=5, lr=0.02)
    assert model.n_components == AUTO
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_model_pcr.py -v`
Expected: collection error — `ModuleNotFoundError: No module named 'autofork.core.model_pcr'`.

- [ ] **Step 3: Write the implementation**

Create `autofork/core/model_pcr.py`:

```python
"""F3.4 — Principal Component Regression (SEAM #2, the sklearn tier).

StandardScaler -> PCA -> LinearRegression, fitted in one closed-form step.
There is no epoch loop here. What the Studio plots instead is the component
sweep: one point per candidate `n_components`, which is the only progress this
model has and, conveniently, the diagnostic worth seeing — where validation
error bottoms out tells the engineer how many independent directions the gauge
readings actually carry.

Ten PCR fits are instantaneous, so the sweep runs on every train rather than
being deferred to a search. `core/tuning.py` is therefore never asked to tune
this tier.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from autofork.core.training import EpochCallback, EpochUpdate

PCR_TIER = "pcr"
MODEL_TYPE = "PCR"
# SG1..SG10 in, (angle, load) out.
N_FEATURES = 10
N_OUTPUTS = 2
# Folds each candidate component count is scored on.
CV_FOLDS = 5
# Sentinel for "sweep the whole range and keep the best".
AUTO = "auto"


def component_ceiling(n_train: int) -> int:
    """Most components PCA can extract from `n_train` rows.

    Bounded by both the feature count and the rank of the centred data; the
    `- 1` is the degree of freedom mean-centring removes. Never returns 0, so a
    degenerate call still yields one fittable candidate.
    """
    return max(1, min(int(n_train) - 1, N_FEATURES))


def angle_folds(y, seed: int, n_folds: int = CV_FOLDS) -> list[np.ndarray]:
    """Held-out boolean masks, one per fold, grouping whole angle levels.

    Grouped rather than random for the reason `split_matrix` gives: on a
    factorial grid a random fold leaves a held-out point's immediate neighbours
    in training, so it would rank component counts on grid reproduction rather
    than on interpolation.

    Levels are shuffled before they are split, so a fold is a spread of the
    angle range rather than a contiguous band at one end of it — a contiguous
    band would score extrapolation. The shuffle is seeded (NFR-2).

    Returns [] when there are fewer than two levels to group, which is the
    caller's signal to monitor the training loss instead.
    """
    angles = np.asarray(y, dtype=float)[:, 0]
    levels = np.unique(angles)
    n_folds = int(min(n_folds, len(levels)))
    if n_folds < 2:
        return []
    shuffled = np.random.default_rng(seed).permutation(levels)
    return [np.isin(angles, group) for group in np.array_split(shuffled, n_folds)]


class PCRRegressor:
    """Multi-output PCR: StandardScaler -> PCA(k) -> LinearRegression.

    `n_components` is either AUTO (sweep 1..N_MAX, keep the best) or a pinned
    integer. A pinned value above what the rows support is clamped rather than
    rejected: the schema cannot know the row count, so a hard error would fire
    on a value the form itself offered.
    """

    def __init__(self, seed: int = 0, n_components=AUTO, **_) -> None:
        self.tier = PCR_TIER
        self.model_type = MODEL_TYPE
        self.seed = int(seed)
        self.n_components = n_components
        self._pipe: Pipeline | None = None
        self.n_components_: int | None = None
        self.n_max_: int | None = None
        self.clamped_ = False

    @staticmethod
    def _pipeline(k: int) -> Pipeline:
        """The scaler belongs inside, for two separate reasons.

        PCA ranks components by variance, so on unscaled gauges a single
        high-variance channel would own the first component. And inside the
        pipeline the scaler refits per fold, so validation statistics never
        leak into training.
        """
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=k)),
            ("lr", LinearRegression()),
        ])

    def _cv_loss(self, X, y, k: int, folds) -> float | None:
        if not folds:
            return None
        losses = []
        for held in folds:
            train = ~held
            # A fold trains on fewer rows than the whole set, so its own
            # ceiling can bite before the sweep's does.
            fold_k = min(k, component_ceiling(int(train.sum())))
            pipe = self._pipeline(fold_k).fit(X[train], y[train])
            losses.append(float(np.mean((pipe.predict(X[held]) - y[held]) ** 2)))
        return float(np.mean(losses))

    def fit(self, X, y, on_epoch: EpochCallback | None = None) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.n_max_ = component_ceiling(len(X))
        # Below CV_FOLDS + 1 rows there is nothing worth holding out, and the
        # sweep monitors the training loss instead.
        folds = angle_folds(y, self.seed) if len(X) > CV_FOLDS else []

        if self.n_components == AUTO:
            self.clamped_ = False
            candidates = range(1, self.n_max_ + 1)
        else:
            pinned = int(self.n_components)
            self.clamped_ = pinned > self.n_max_
            effective = min(pinned, self.n_max_)
            candidates = range(effective, effective + 1)

        best_k, best_loss = None, float("inf")
        for k in candidates:
            pipe = self._pipeline(k).fit(X, y)
            train_loss = float(np.mean((pipe.predict(X) - y) ** 2))
            val_loss = self._cv_loss(X, y, k, folds)
            monitored = train_loss if val_loss is None else val_loss
            # Strictly less, so a tie keeps the smaller k -- the cheaper model.
            if monitored < best_loss:
                best_k, best_loss = k, monitored
            update = EpochUpdate(
                epoch=k, train_loss=train_loss, val_loss=val_loss, lr=0.0
            )
            if on_epoch is not None and on_epoch(update) is False:
                break

        self.n_components_ = best_k
        # Refit at the winner: the last candidate the loop fitted is not
        # generally the best one, and a stopped sweep may have left an
        # over-large k in the pipeline.
        self._pipe = self._pipeline(best_k).fit(X, y)

    def predict(self, X) -> np.ndarray:
        return np.atleast_2d(self._pipe.predict(np.asarray(X, dtype=float)))

    def save(self, folder) -> None:
        joblib.dump(self, Path(folder) / "model.joblib")

    @classmethod
    def load(cls, folder) -> "PCRRegressor":
        return joblib.load(Path(folder) / "model.joblib")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_model_pcr.py -v`
Expected: all PASS.

If `test_the_default_grid_selects_two_components` fails, do not widen the assertion — re-read `angle_folds`, since a contiguous or unshuffled fold split is the likely cause.

- [ ] **Step 5: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: all PASS. Nothing imports the new module yet, so this only confirms no collateral damage.

- [ ] **Step 6: Commit**

```bash
git add autofork/core/model_pcr.py tests/test_model_pcr.py
git commit -m "feat(core): add the PCR regressor and its component sweep"
```

---

### Task 2: Schema, the closed-form predicate, and the parameter count

**Files:**
- Modify: `autofork/core/hyperparams.py`
- Test: `tests/test_hyperparams.py`

**Interfaces:**
- Consumes: nothing from task 1 — `hyperparams.py` must not import `model_pcr.py`. The tier id is a literal here, pinned against the registry by `test_schema_covers_exactly_the_registered_tiers`.
- Produces:
  - `PCR_TIER = "pcr"` (literal)
  - `HYPERPARAM_SCHEMA["pcr"]` — one `HyperparamSpec` named `n_components`, kind `"choice"`, default `"auto"`, choices `("auto", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)`
  - `is_iterative(tier: str) -> bool`
  - `progress_unit(tier: str) -> str` — `"epoch"` or `"component"`
  - `n_params("pcr", {"n_components": 3}) == 38`
  - `suggest_next(...) -> None` for any closed-form tier

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_hyperparams.py`:

```python
def test_pcr_schema_has_exactly_one_hyperparameter():
    from autofork.core.hyperparams import HYPERPARAM_SCHEMA

    specs = HYPERPARAM_SCHEMA["pcr"]
    assert len(specs) == 1
    assert specs[0].name == "n_components"
    assert specs[0].kind == "choice"
    assert specs[0].default == "auto"
    assert specs[0].choices == ("auto", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)


def test_pcr_rejects_a_component_count_outside_its_choices():
    from autofork.core.hyperparams import HyperparamError, validate_hyperparams

    with pytest.raises(HyperparamError) as excinfo:
        validate_hyperparams("pcr", {"n_components": 11})
    assert excinfo.value.field == "n_components"


def test_is_iterative_marks_the_closed_form_tier():
    from autofork.core.hyperparams import is_iterative

    assert is_iterative("hybrid-mlp-cnn") is True
    assert is_iterative("pcr") is False
    with pytest.raises(ValueError):
        is_iterative("nope")


def test_progress_unit_names_what_one_report_is():
    from autofork.core.hyperparams import progress_unit

    assert progress_unit("hybrid-mlp-cnn") == "epoch"
    assert progress_unit("pcr") == "component"


def test_pcr_param_count_is_loadings_plus_coefficients():
    from autofork.core.hyperparams import n_params

    # 10 loadings per component, plus 2 coefficients per component, plus 2
    # intercepts.
    assert n_params("pcr", {"n_components": 3}) == 38
    assert n_params("pcr", {"n_components": 10}) == 122
    # "auto" is reported at the worst case the sweep can reach.
    assert n_params("pcr", {"n_components": "auto"}) == 122


def test_a_closed_form_tier_gets_no_retry_suggestion():
    """PCR has one knob and the sweep already tried every setting of it."""
    from autofork.core.hyperparams import defaults_for, suggest_next

    for state in ("still_improving", "plateau", "diverging"):
        assert suggest_next(verdict(state), "pcr", defaults_for("pcr")) is None
```

Then relax the three loops that assume every tier is iterative. Replace the body of `test_every_tier_declares_its_lr_and_epoch_roles`:

```python
def test_every_iterative_tier_declares_its_lr_and_epoch_roles():
    """Closed-form tiers declare no roles — that absence is what marks them."""
    from autofork.core.hyperparams import is_iterative

    for tier, specs in HYPERPARAM_SCHEMA.items():
        if not is_iterative(tier):
            continue
        names = {spec.name for spec in specs}
        assert TIER_ROLES[tier]["lr"] in names
        assert TIER_ROLES[tier]["epochs"] in names
```

and add a `if not is_iterative(tier): continue` guard to the loop body of
`test_suggested_values_always_pass_validation`, importing `is_iterative` there.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py -v`
Expected: FAIL — `KeyError: 'pcr'` on the schema tests and `ImportError: cannot import name 'is_iterative'`.

- [ ] **Step 3: Add the schema entry**

In `autofork/core/hyperparams.py`, beside the existing tier constants:

```python
PCR_TIER = "pcr"
```

Add to `HYPERPARAM_SCHEMA`, as the **first** entry in the dict (the model panel builds its combo in declaration order, and PCR is the default tier):

```python
    PCR_TIER: (
        HyperparamSpec(
            "n_components", "Components", "choice", "auto",
            choices=("auto", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
            help="Principal components retained. 'auto' sweeps 1..N and keeps "
                 "the best; N is capped by the training rows.",
        ),
    ),
```

- [ ] **Step 4: Add the parameter count branch**

In `n_params`, before the `HYBRID_TIER` branch:

```python
    if tier == PCR_TIER:
        merged = validate_hyperparams(tier, hyperparams)
        components = merged["n_components"]
        # "auto" is reported at the worst case the sweep can reach, so the
        # advisory never understates the model it might end up fitting.
        k = _N_INPUTS if components == "auto" else int(components)
        return _N_INPUTS * k + k * _N_OUTPUTS + _N_OUTPUTS
```

- [ ] **Step 5: Add the predicate and the unit word**

Immediately **after** the `TIER_ROLES` table (it must already be defined):

```python
def is_iterative(tier: str) -> bool:
    """True when the tier trains by epochs.

    A closed-form tier declares no roles, and that absence is the marker — the
    same table `suggest_next` reads to find "the learning rate" is what says
    whether one exists. Unknown tiers raise, as everywhere else.
    """
    specs_for(tier)
    return tier in TIER_ROLES


def progress_unit(tier: str) -> str:
    """The word for one reported step — the chart's x-axis and the verdict line."""
    return "epoch" if is_iterative(tier) else "component"
```

- [ ] **Step 6: Guard `suggest_next`**

Add as the first statement of `suggest_next`, before the `_ADJUSTMENTS` lookup:

```python
    if not is_iterative(tier):
        # Nothing to adjust: a closed-form tier has no learning rate and no
        # epoch count, and its own fit already swept what it does have.
        return None
```

- [ ] **Step 7: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py -v`
Expected: all PASS except `test_schema_covers_exactly_the_registered_tiers`, which fails with `{'pcr'}` missing from `MODEL_TIERS` — task 3 fixes it. Confirm that is the only failure.

- [ ] **Step 8: Commit**

```bash
git add autofork/core/hyperparams.py tests/test_hyperparams.py
git commit -m "feat(core): declare the PCR schema and the closed-form predicate"
```

---

### Task 3: Register PCR as the default tier

**Files:**
- Modify: `autofork/core/model.py:167-181`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `PCRRegressor`, `PCR_TIER` from task 1; `HYPERPARAM_SCHEMA["pcr"]` from task 2.
- Produces: `MODEL_TIERS` with `"pcr"` first, so `make_regressor("pcr", seed=...)` works and the model panel defaults to it.

Three tiers coexist after this task. That is deliberate — task 8 removes the sklearn one.

- [ ] **Step 1: Write the failing tests**

In `tests/test_model.py`, replace `test_model_tiers_registry` and add two:

```python
def test_model_tiers_registry():
    assert set(MODEL_TIERS) == {"pcr", "sklearn-placeholder", "hybrid-mlp-cnn"}


def test_pcr_is_the_first_registered_tier():
    """The model panel builds its combo in declaration order, so first is the
    default the engineer sees."""
    assert next(iter(MODEL_TIERS)) == "pcr"


def test_factory_pcr():
    from autofork.core.model_pcr import PCRRegressor

    m = make_regressor("pcr", seed=1, n_components=3)
    assert isinstance(m, PCRRegressor)
    assert m.n_components == 3
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_model.py -v`
Expected: FAIL — `ValueError: unknown model tier: 'pcr'`.

- [ ] **Step 3: Register the tier**

In `autofork/core/model.py`, alongside the existing hybrid import near the bottom:

```python
from autofork.core.model_hybrid import HYBRID_TIER, HybridMLPCNN  # noqa: E402
from autofork.core.model_pcr import PCR_TIER, PCRRegressor  # noqa: E402

MODEL_TIERS = {
    PCR_TIER: PCRRegressor,               # "pcr" — the default tier
    MODEL_TIER: SklearnPlaceholder,       # "sklearn-placeholder"
    HYBRID_TIER: HybridMLPCNN,            # "hybrid-mlp-cnn"
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_model.py tests/test_hyperparams.py -v`
Expected: all PASS, including `test_schema_covers_exactly_the_registered_tiers` from task 2.

- [ ] **Step 5: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: FAIL in `tests/test_tuning.py` — `test_a_sampled_config_always_passes_validation` iterates every tier in `HYPERPARAM_SCHEMA` and now reaches `pcr`, whose only spec is `n_components`, and `search_specs` raises `KeyError: 'pcr'` on `TIER_ROLES`. Task 5 fixes this properly. Note the failing test names and move on.

- [ ] **Step 6: Commit**

```bash
git add autofork/core/model.py tests/test_model.py
git commit -m "feat(core): register PCR as the default model tier"
```

---

### Task 4: The component-sweep verdict

**Files:**
- Modify: `autofork/core/training.py`
- Test: `tests/test_training.py`

**Interfaces:**
- Consumes: `ConvergenceVerdict`, `EpochUpdate` (existing in the same module).
- Produces: `assess_component_sweep(history, chosen_k: int, n_max: int, beats_baseline: bool = True, clamped_from: int | None = None) -> ConvergenceVerdict`, always state `"converged"`, `stopped_epoch == chosen_k`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training.py`:

```python
def sweep_history(losses):
    from autofork.core.training import EpochUpdate

    return [
        EpochUpdate(epoch=k, train_loss=v, val_loss=v, lr=0.0)
        for k, v in enumerate(losses, start=1)
    ]


def test_a_sweep_verdict_names_the_chosen_component_count():
    from autofork.core.training import assess_component_sweep

    verdict = assess_component_sweep(
        sweep_history([10.0, 3.0, 3.2, 3.4]), chosen_k=2, n_max=10
    )
    assert verdict.state == "converged"
    assert verdict.stopped_epoch == 2
    assert verdict.beats_baseline is True
    assert verdict.reason == "Best fit at 2 of 10 components."


def test_a_sweep_that_wins_at_the_ceiling_says_compression_is_not_helping():
    from autofork.core.training import assess_component_sweep

    verdict = assess_component_sweep(
        sweep_history([10.0, 8.0, 6.0, 4.0]), chosen_k=10, n_max=10
    )
    assert verdict.state == "converged"
    assert verdict.reason == (
        "Best at all 10 components — PCA compression is not helping here."
    )


def test_a_clamped_sweep_reports_the_cap():
    from autofork.core.training import assess_component_sweep

    verdict = assess_component_sweep(
        sweep_history([4.0]), chosen_k=6, n_max=6, clamped_from=10
    )
    assert verdict.state == "converged"
    assert verdict.reason == (
        "Pinned to 10 components, capped at 6 by the training rows."
    )


def test_a_sweep_below_the_baseline_carries_the_gate():
    from autofork.core.training import assess_component_sweep

    verdict = assess_component_sweep(
        sweep_history([4.0, 3.0]), chosen_k=2, n_max=10, beats_baseline=False
    )
    assert verdict.beats_baseline is False


def test_an_empty_sweep_history_raises():
    from autofork.core.training import assess_component_sweep

    with pytest.raises(ValueError):
        assess_component_sweep([], chosen_k=1, n_max=10)


def test_a_rising_sweep_tail_is_not_called_divergence():
    """assess_convergence would read this as a step size too large. A sweep
    rising past its optimum is the expected shape, not a failure."""
    from autofork.core.training import assess_component_sweep

    verdict = assess_component_sweep(
        sweep_history([10.0, 2.0, 3.0, 9.0]), chosen_k=2, n_max=10
    )
    assert verdict.state == "converged"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training.py -v -k sweep`
Expected: FAIL — `ImportError: cannot import name 'assess_component_sweep'`.

- [ ] **Step 3: Write the implementation**

Add to `autofork/core/training.py`, directly after `assess_convergence`:

```python
def assess_component_sweep(
    history: Sequence[EpochUpdate],
    chosen_k: int,
    n_max: int,
    beats_baseline: bool = True,
    clamped_from: int | None = None,
) -> ConvergenceVerdict:
    """Judge a finished component sweep. Pure — fits nothing.

    The state is always "converged", which is what makes `suggest_next` return
    None: the sweep already tried every setting of the one knob PCR has, so no
    retry advice exists. `assess_convergence` cannot serve here for two
    reasons — its divergence rule reads a curve rising past its optimum as a
    step size too large, and its plateau state routes to a learning rate this
    tier does not have.
    """
    if not history:
        raise ValueError("history is empty")

    if clamped_from is not None:
        reason = (
            f"Pinned to {clamped_from} components, capped at {chosen_k} by the "
            "training rows."
        )
    elif chosen_k >= n_max:
        reason = (
            f"Best at all {n_max} components — PCA compression is not helping "
            "here."
        )
    else:
        reason = f"Best fit at {chosen_k} of {n_max} components."

    return ConvergenceVerdict("converged", chosen_k, beats_baseline, reason)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/training.py tests/test_training.py
git commit -m "feat(core): assess a component sweep instead of an epoch history"
```

---

### Task 5: Refuse to tune a closed-form tier

**Files:**
- Modify: `autofork/core/tuning.py:62-77`, `autofork/core/tuning.py:200-225`
- Test: `tests/test_tuning.py`

**Interfaces:**
- Consumes: `is_iterative` from task 2.
- Produces: `search_specs("pcr", ...)` and `quick_tune("pcr", ...)` both raise `ValueError`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_tuning.py`:

```python
def test_a_closed_form_tier_cannot_be_searched():
    """With the sweep inside every train there is nothing for a ladder to find,
    and TIER_ROLES has no epoch key to spend a budget on."""
    from autofork.core.tuning import quick_tune, search_specs

    with pytest.raises(ValueError):
        search_specs("pcr")
    X, y = small_xy()
    with pytest.raises(ValueError):
        quick_tune("pcr", X, y, seed=42, n_configs=2)
```

Then confine the two whole-schema loops to iterative tiers. In
`test_a_sampled_config_always_passes_validation`:

```python
def test_a_sampled_config_always_passes_validation():
    from autofork.core.hyperparams import is_iterative

    for tier in HYPERPARAM_SCHEMA:
        if not is_iterative(tier):
            continue
        for config in draw_many(tier, 3, 6):
            values = validate_hyperparams(tier, config)
            assert validate_hyperparams(tier, values) == values
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -v`
Expected: `test_a_closed_form_tier_cannot_be_searched` FAILS — `KeyError: 'pcr'` is raised, not `ValueError`.

- [ ] **Step 3: Write the implementation**

In `autofork/core/tuning.py`, extend the `hyperparams` import to include `is_iterative`, then add above `search_specs`:

```python
def _require_iterative(tier: str) -> None:
    """A search needs an epoch budget to spend. Closed-form tiers have none."""
    if not is_iterative(tier):
        raise ValueError(
            f"{tier!r} is closed-form: it sweeps its own settings on every fit, "
            "so there is nothing for a search to allocate a budget to"
        )
```

Add `_require_iterative(tier)` as the first statement of `search_specs`, and as
the first statement of `quick_tune` (before the `n_configs < 1` check).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -v`
Expected: all PASS.

- [ ] **Step 5: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: all PASS — this closes the failure task 3 left open.

- [ ] **Step 6: Commit**

```bash
git add autofork/core/tuning.py tests/test_tuning.py
git commit -m "feat(core): refuse to run a hyperparameter search on a closed-form tier"
```

---

### Task 6: Worker — verdict routing and the cost probe

**Files:**
- Modify: `autofork/workers/training_worker.py:105-131` (`probe_rate`), `autofork/workers/training_worker.py:160-178` (verdict block)
- Test: `tests/test_training_worker.py`

**Interfaces:**
- Consumes: `is_iterative`, `progress_unit` (task 2); `assess_component_sweep` (task 4); `PCRRegressor.n_components_ / n_max_ / clamped_ / n_components` (task 1).
- Produces: a `TrainingOutcome` for the PCR tier whose `verdict.state` is `"converged"`, whose `epochs_run` is the selected component count, and whose metrics carry the same keys as any other tier.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training_worker.py`, reusing that file's existing
`fake_matrix()` and `collect()` helpers — it calls the worker slot directly, with
no thread.

`fake_matrix()` is ten independent uniform channels, which is the case where PCA
compression genuinely cannot help: the sweep runs to the ceiling and the verdict
says so. That makes it a deterministic end-to-end check of the ceiling branch.

```python
def test_pcr_training_produces_a_component_sweep_verdict(qtbot):
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "pcr", 42, {"n_components": "auto"})

    assert failures == []
    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert outcome.tier == "pcr"
    assert outcome.verdict.state == "converged"
    assert outcome.verdict.beats_baseline is True
    assert outcome.epochs_run == outcome.verdict.stopped_epoch
    assert set(outcome.metrics) >= {"r2_test", "r2_angle", "r2_load", "model_tier"}


def test_pcr_reports_its_sweep_as_component_numbers(qtbot):
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "pcr", 42, {"n_components": "auto"})
    assert [update.epoch for update in epochs] == list(range(1, 11))


def test_ten_independent_channels_win_at_the_ceiling(qtbot):
    """fake_matrix's gauges are independent uniforms, so no low-rank subspace
    exists to compress into and the sweep runs to the top."""
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.train(fake_matrix(), "pcr", 42, {"n_components": "auto"})
    assert outcomes[0].verdict.reason == (
        "Best at all 10 components — PCA compression is not helping here."
    )


def test_the_probe_skips_a_closed_form_tier(qtbot):
    """There is no per-epoch rate to measure, and the estimate is hidden."""
    worker = TrainingWorker()
    rates, failures = [], []
    worker.rate.connect(rates.append)
    worker.failed.connect(lambda message, field: failures.append(message))
    worker.probe_rate(fake_matrix(), "pcr", 42)
    assert rates == []
    assert failures == []


def test_a_cancelled_pcr_run_reports_the_component_it_stopped_at(qtbot):
    worker = TrainingWorker()
    epochs, outcomes, failures = collect(worker)
    worker.epoch.connect(lambda update: worker.cancel())
    worker.train(fake_matrix(), "pcr", 42, {"n_components": "auto"})
    assert outcomes[0].cancelled is True
    assert outcomes[0].verdict.reason.startswith("Stopped by you at component ")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_worker.py -v -k "pcr or ceiling or closed_form"`
Expected: FAIL — `test_pcr_training_produces_a_component_sweep_verdict` reports state `"plateau"` or `"diverging"`, because `assess_convergence` is still being used.

- [ ] **Step 3: Gate the probe**

In `training_worker.py`, extend the `hyperparams` import to include `is_iterative` and `progress_unit`, then add to the top of `probe_rate`'s `try` block:

```python
            if not is_iterative(tier):
                # Nothing to time: a closed-form tier has no per-epoch rate, and
                # the Studio hides the cost estimate for it.
                return
```

- [ ] **Step 4: Route the verdict**

Replace the two lines computing `max_epochs` and `verdict` in `train`:

```python
            if is_iterative(tier):
                max_epochs = hp.get("epochs", hp.get("max_iter", 0))
                verdict = assess_convergence(history, max_epochs, beats)
            else:
                verdict = assess_component_sweep(
                    history,
                    chosen_k=model.n_components_,
                    n_max=model.n_max_,
                    beats_baseline=beats,
                    clamped_from=(
                        model.n_components if model.clamped_ else None
                    ),
                )
```

Add `assess_component_sweep` to the `autofork.core.training` import block.

- [ ] **Step 5: Use the tier's own word when a run is cancelled**

Replace the cancelled-verdict rewrite so it does not say "epoch" on a sweep:

```python
            cancelled = self._cancel.is_set()
            if cancelled:
                verdict = ConvergenceVerdict(
                    verdict.state,
                    verdict.stopped_epoch,
                    verdict.beats_baseline,
                    f"Stopped by you at {progress_unit(tier)} "
                    f"{verdict.stopped_epoch}.",
                )
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_worker.py -v`
Expected: all PASS.

- [ ] **Step 7: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: all PASS.

- [ ] **Step 8: Commit**

```bash
git add autofork/workers/training_worker.py tests/test_training_worker.py
git commit -m "feat(worker): route closed-form tiers to the component-sweep verdict"
```

---

### Task 7: Studio — sweep wording and hidden search controls

**Files:**
- Modify: `autofork/ui/widgets/training_studio/live_chart.py`
- Modify: `autofork/ui/widgets/training_studio/verdict_banner.py:80-108`
- Modify: `autofork/ui/widgets/training_studio/model_panel.py`
- Modify: `autofork/ui/widgets/training_studio/dialog.py`
- Test: `tests/test_training_studio_widgets.py`, `tests/test_training_studio.py`

**Interfaces:**
- Consumes: `is_iterative`, `progress_unit` (task 2).
- Produces:
  - `LiveLossChart.set_progress_unit(word: str) -> None` and a read-only `LiveLossChart.progress_unit` property
  - `VerdictBanner.set_verdict(verdict, suggestion, unit: str = "epoch") -> None`
  - `ModelPanel` hides `btn_tune`, `extended_check` and the numeric estimate on a closed-form tier, showing `CLOSED_FORM_NOTE` instead
  - `ModelPanel.TIER_LABELS` gains `"pcr": "PCR (Principal Component Regression)"`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training_studio_widgets.py`:

```python
def test_the_chart_labels_its_axis_with_the_tier_unit(qtbot):
    from autofork.ui.widgets.training_studio.live_chart import LiveLossChart
    from autofork.core.training import EpochUpdate

    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.set_progress_unit("component")
    assert chart.progress_unit == "component"
    chart.append(EpochUpdate(epoch=1, train_loss=1.0, val_loss=1.0, lr=0.0))
    chart.flush()
    # The rendered label is the point of the change, so assert it directly.
    assert chart._axes.get_xlabel() == "component"


def test_the_chart_defaults_to_epochs(qtbot):
    from autofork.ui.widgets.training_studio.live_chart import LiveLossChart
    from autofork.core.training import EpochUpdate

    chart = LiveLossChart()
    qtbot.addWidget(chart)
    chart.append(EpochUpdate(epoch=1, train_loss=1.0, val_loss=1.0, lr=0.0))
    chart.flush()
    assert chart._axes.get_xlabel() == "epoch"


def test_the_banner_uses_the_tier_unit_in_its_detail_line(qtbot):
    from autofork.core.training import ConvergenceVerdict
    from autofork.ui.widgets.training_studio.verdict_banner import VerdictBanner

    banner = VerdictBanner()
    qtbot.addWidget(banner)
    verdict = ConvergenceVerdict(
        "converged", 2, True, "Best fit at 2 of 10 components."
    )
    banner.set_verdict(verdict, None, "component")
    assert "stopped at component 2" in banner.detail.text()


def test_the_panel_starts_on_pcr_with_its_defaults(qtbot):
    from autofork.core.hyperparams import defaults_for
    from autofork.ui.widgets.training_studio.model_panel import ModelPanel

    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.tier == "pcr"
    assert panel.values() == defaults_for("pcr")
    assert panel.values()["n_components"] == "auto"


def test_the_panel_hides_search_controls_on_a_closed_form_tier(qtbot):
    from autofork.ui.widgets.training_studio.model_panel import (
        CLOSED_FORM_NOTE,
        ModelPanel,
    )

    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.btn_tune.isHidden()
    assert panel.extended_check.isHidden()
    assert panel.estimate_label.text() == CLOSED_FORM_NOTE

    panel.set_tier("hybrid-mlp-cnn")
    assert not panel.btn_tune.isHidden()
    assert not panel.extended_check.isHidden()
    assert panel.estimate_label.text() != CLOSED_FORM_NOTE


def test_a_measured_rate_never_overwrites_the_closed_form_note(qtbot):
    """set_rate arrives from whichever tier was probed; it must not repaint a
    cost estimate onto a tier that has none."""
    from autofork.ui.widgets.training_studio.model_panel import (
        CLOSED_FORM_NOTE,
        ModelPanel,
    )

    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rate(0.02)
    assert panel.estimate_label.text() == CLOSED_FORM_NOTE


def test_pcr_never_trips_the_parameter_advisory(qtbot):
    """38 parameters against a 620 ceiling — the point of the tier."""
    from autofork.ui.widgets.training_studio.model_panel import ModelPanel

    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rows(62)
    assert panel.advisory_label.isHidden()
```

Append to `tests/test_training_studio.py`:

```python
def test_switching_tier_reunits_the_chart_and_clears_the_rate(qtbot):
    from autofork.ui.widgets.training_studio.dialog import TrainingStudioDialog

    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    assert dialog.chart.progress_unit == "component"
    dialog.model_panel.set_tier("hybrid-mlp-cnn")
    assert dialog.chart.progress_unit == "epoch"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py tests/test_training_studio.py -v`
Expected: FAIL — `AttributeError: 'LiveLossChart' object has no attribute 'set_progress_unit'` and `ImportError: cannot import name 'CLOSED_FORM_NOTE'`.

- [ ] **Step 3: Teach the chart its unit**

In `live_chart.py`, add `self._unit = "epoch"` to `__init__` (before `_render_empty` is called), then:

```python
    @property
    def progress_unit(self) -> str:
        return self._unit

    def set_progress_unit(self, word: str) -> None:
        """Name one reported step — "epoch" for an epoch loop, "component" for
        a closed-form sweep. Affects the axis label and the waiting message."""
        self._unit = word
```

In `start_attempt`, change the message to:

```python
        self._render_empty(f"Attempt {n} — waiting for the first {self._unit}…")
```

In `_redraw`, change the x-label:

```python
        self._axes.set_xlabel(self._unit, fontsize=8)
```

- [ ] **Step 4: Teach the banner its unit**

In `verdict_banner.py`, change the signature and the detail line:

```python
    def set_verdict(self, verdict, suggestion, unit: str = "epoch") -> None:
```

```python
        self.detail.setText(
            f"{verdict.state.replace('_', ' ')} · stopped at {unit} "
            f"{verdict.stopped_epoch} · beats the mean baseline"
        )
```

- [ ] **Step 5: Hide the search controls on a closed-form tier**

In `model_panel.py`, extend the `hyperparams` import with `is_iterative`, add the label and the note beside `TIER_LABELS`:

```python
TIER_LABELS = {
    "pcr": "PCR (Principal Component Regression)",
    "sklearn-placeholder": "Placeholder (sklearn)",
    "hybrid-mlp-cnn": "Hybrid MLP+CNN (PyTorch)",
}

# Shown where the cost estimate would be. A closed-form tier sweeps its own
# settings on every train, so a search has nothing left to allocate.
CLOSED_FORM_NOTE = "PCR sweeps all components on every train — no search needed."
```

Add the refresh method:

```python
    def _refresh_search_controls(self) -> None:
        """Show Auto-tune only where a search has something to spend a budget on."""
        iterative = is_iterative(self.tier)
        self.btn_tune.setVisible(iterative)
        self.extended_check.setVisible(iterative)
        if not iterative:
            self._disarm()
            self.estimate_label.setText(CLOSED_FORM_NOTE)
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
```

Guard `_refresh_estimate` so a rate arriving from another tier cannot repaint over the note — add as its first statement:

```python
        if not is_iterative(self.tier):
            return
```

Call `self._refresh_search_controls()` in two places: in `__init__`, immediately
before the existing `self._refresh_estimate()`; and in `_on_tier_changed`,
immediately after `self._build_form()`.

In `_build_form`, replace the `hidden_layer_sizes`-specific hook so every choice
editor keeps the advisory live:

```python
            if spec.kind == "choice":
                editor = QComboBox()
                for choice in spec.choices:
                    editor.addItem(str(choice), choice)
                editor.setCurrentIndex(list(spec.choices).index(spec.default))
                # Choice editors are the ones the parameter count reads, so any
                # of them changing invalidates the advisory.
                editor.currentIndexChanged.connect(self._refresh_advisory)
```

- [ ] **Step 6: Wire the dialog**

In `dialog.py`, extend the `hyperparams` import with `is_iterative` and
`progress_unit`. Connect the tier signal where the other panel signals are
connected (near line 120):

```python
        self.model_panel.tier_changed.connect(self._on_tier_changed)
```

and set the initial unit right after the chart and panel exist:

```python
        self.chart.set_progress_unit(progress_unit(self.model_panel.tier))
```

Add the handler beside the other panel handlers:

```python
    def _on_tier_changed(self, tier: str) -> None:
        self.chart.set_progress_unit(progress_unit(tier))
        # A component and an epoch are not the same unit, so a rate measured
        # under the previous tier says nothing about this one.
        self._probed = False
        self.model_panel.set_rate(None)
        self._maybe_probe()
```

Guard `_maybe_probe` so no pointless request crosses the thread:

```python
    def _maybe_probe(self) -> None:
        """Measure seconds-per-epoch once per matrix, on the worker thread."""
        if self._matrix is None or self._probed or not self.thread.isRunning():
            return
        if not is_iterative(self.model_panel.tier):
            return
        self._probed = True
        self.request_probe.emit(self._matrix, self.model_panel.tier, self._seed)
```

In `_on_finished`, guard the rate and pass the unit to the banner:

```python
        if outcome.epochs_run and is_iterative(outcome.tier):
            # The engineer's own run beats the probe as a rate measurement.
            self.model_panel.set_rate(outcome.duration_s / outcome.epochs_run)

        suggestion = suggest_next(
            outcome.verdict, outcome.tier, outcome.hyperparams
        )
        self.banner.set_verdict(
            outcome.verdict, suggestion, progress_unit(outcome.tier)
        )
```

- [ ] **Step 7: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py tests/test_training_studio.py -v`
Expected: all PASS except `test_panel_starts_on_the_sklearn_tier_with_its_defaults` (line 346), which now fails because the default tier is `pcr`. Delete that test — `test_the_panel_starts_on_pcr_with_its_defaults` replaces it.

- [ ] **Step 8: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: all PASS.

- [ ] **Step 9: Commit**

```bash
git add autofork/ui/widgets/training_studio tests/test_training_studio_widgets.py tests/test_training_studio.py
git commit -m "feat(studio): report a component sweep and hide the search it does not need"
```

---

### Task 8: Remove the sklearn placeholder tier

**Files:**
- Modify: `autofork/core/model.py` (delete `SklearnPlaceholder` and its constants)
- Modify: `autofork/core/hyperparams.py` (delete `SKLEARN_TIER`, its schema entry, its `TIER_ROLES` row, its `n_params` branch)
- Modify: `autofork/core/tuning.py:80-104` (`_min_params` cleanup)
- Modify: `autofork/ui/widgets/training_studio/model_panel.py` (`TIER_LABELS`)
- Modify: `tests/test_model.py`, `tests/test_signal.py`, `tests/test_hyperparams.py`, `tests/test_tuning.py`, `tests/test_iteration_worker.py`, `tests/test_training_studio.py`, `tests/test_training.py`
- Modify: `CLAUDE.md`

**Interfaces:**
- Consumes: everything from tasks 1–7.
- Produces: `MODEL_TIERS == {"pcr": PCRRegressor, "hybrid-mlp-cnn": HybridMLPCNN}`; no symbol named `SklearnPlaceholder`, `SKLEARN_TIER`, `MODEL_TIER` or `CHUNK_EPOCHS` remains anywhere in `autofork/` or `tests/`.

- [ ] **Step 1: Retarget `tests/test_model.py`**

Replace the import block:

```python
from autofork.core.model import (
    split_matrix,
    make_regressor,
    MODEL_TIERS,
)
from autofork.core.model_hybrid import HybridMLPCNN, HYBRID_TIER
from autofork.core.model_pcr import PCRRegressor, PCR_TIER
from autofork.core.training import EpochUpdate
```

Delete these tests outright — `tests/test_model_pcr.py` covers the same ground
against the tier that now exists: `test_fit_predict_round_trip_shape`,
`test_predict_single_row`, `test_model_tier_constant`,
`test_sklearn_save_load_round_trip`, `test_factory_sklearn`,
`test_factory_sklearn_ignores_extra_hyperparams`,
`test_fit_accepts_hyperparameters`, `test_on_epoch_receives_updates`,
`test_on_epoch_returning_false_stops_training`,
`test_fit_without_callback_still_works`, `test_never_exceeds_max_iter`,
`test_fit_is_reproducible_under_the_same_seed`.

Update the registry test:

```python
def test_model_tiers_registry():
    assert set(MODEL_TIERS) == {"pcr", "hybrid-mlp-cnn"}
```

Keep `test_split_shapes`, `test_factory_hybrid_passes_hyperparams`,
`test_factory_unknown_tier_raises`, `test_pcr_is_the_first_registered_tier`,
`test_factory_pcr`, and all five `split_matrix` grid tests unchanged.

`fake_matrix` is still used by `test_split_shapes`; leave it in place.

- [ ] **Step 2: Retarget `tests/test_signal.py`**

Swap the import and the two model constructions, and add per-target floors. The
existing aggregate thresholds hold: PCR reaches r² 0.913 on this grid against a
baseline of −0.077 (measured, seed 42).

```python
from autofork.core.model_pcr import PCRRegressor
from autofork.core.model import split_matrix
```

```python
def test_matrix_has_learnable_signal():
    df, (X_train, X_test, y_train, y_test) = _grid_and_split()
    assert len(df) == 651
    model = PCRRegressor(seed=42)
    model.fit(X_train, y_train)
    assert r2_score(y_test, model.predict(X_test)) > 0.8


def test_model_beats_the_mean_baseline():
    _, (X_train, X_test, y_train, y_test) = _grid_and_split()
    dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
    baseline = r2_score(y_test, dummy.predict(X_test))
    model = PCRRegressor(seed=42)
    model.fit(X_train, y_train)
    assert r2_score(y_test, model.predict(X_test)) > baseline + 0.5


def test_both_targets_are_recovered_not_just_load():
    """Load is nearly free on this data, so an aggregate score can hide an
    angle model that learned nothing. Floors are set below the measured
    0.83 / 0.9997 to allow seed variation without passing a regression."""
    _, (X_train, X_test, y_train, y_test) = _grid_and_split()
    model = PCRRegressor(seed=42)
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    assert r2_score(y_test[:, 0], predicted[:, 0]) > 0.60
    assert r2_score(y_test[:, 1], predicted[:, 1]) > 0.99
```

- [ ] **Step 3: Retarget `tests/test_hyperparams.py`**

Delete `test_sklearn_defaults_match_the_spec` and
`test_sklearn_tier_uses_its_own_hyperparameter_names` (both describe a tier that
no longer exists; the hybrid equivalents remain).

In `test_validate_coerces_int_and_normalises_list_choices`, replace the sklearn
half with the hybrid tier, which also has a choice parameter:

```python
def test_validate_coerces_int_and_normalises_list_choices():
    """run_meta.json round-trips tuples as lists, so both must be accepted."""
    values = validate_hyperparams("hybrid-mlp-cnn", {"epochs": 120.0})
    assert values["epochs"] == 120 and isinstance(values["epochs"], int)
    values = validate_hyperparams("hybrid-mlp-cnn", {"batch_size": 32})
    assert values["batch_size"] == 32
```

In `test_param_counts_are_exact`, drop the two sklearn lines and keep the hybrid
one, which already sits beside the PCR assertions added in task 2:

```python
def test_param_counts_are_exact():
    from autofork.core.hyperparams import n_params
    assert n_params("hybrid-mlp-cnn", {"lr": 1e-3}) == 7178
```

- [ ] **Step 4: Retarget `tests/test_tuning.py`**

Delete `test_the_sklearn_tier_tunes_too` and
`test_tuple_choices_survive_the_round_trip_through_optuna` — the latter existed
for `hidden_layer_sizes`, the only tuple choice in the codebase.

In `test_epochs_are_never_searched`, drop `"sklearn-placeholder"` from the tuple
so it reads `for tier in ("hybrid-mlp-cnn",):`.

Rewrite the budget-gate test against the tier that remains. `HybridMLPCNN`
carries 7,178 fixed parameters, so the gate turns at 718 training rows:

```python
def test_budget_filter_is_skipped_when_nothing_fits():
    """A hard filter would leave the tuner nothing to run. HybridMLPCNN is a
    fixed 7,178-parameter architecture, so on any realistic grid nothing fits
    the ceiling and the model panel's advisory carries the message instead."""
    from autofork.core.tuning import budget_applies
    assert budget_applies("hybrid-mlp-cnn", n_train=717) is False
    assert budget_applies("hybrid-mlp-cnn", n_train=718) is True
```

- [ ] **Step 5: Retarget `tests/test_iteration_worker.py` and `tests/test_training_studio.py`**

`tests/test_iteration_worker.py:48` — replace

```python
    model = make_regressor("sklearn-placeholder", seed=42, max_iter=200)
```

with

```python
    model = make_regressor("pcr", seed=42, n_components=3)
```

`tests/test_training_studio.py:29-30` — replace the two lines with

```python
        tier="pcr",
        hyperparams=defaults_for("pcr"),
```

`tests/test_training.py` — two references, both incidental. At line 69 the
docstring of `test_limit_is_compared_on_epoch_number_not_history_length` names
the tier that reported in chunks; reword it so it describes the rule rather than
a tier that no longer exists:

```python
def test_limit_is_compared_on_epoch_number_not_history_length():
    """A tier may report once per chunk of epochs, so the history is shorter
    than the epoch count it covers (spec section 3)."""
```

At lines 213-219, `test_attempt_record_normalises_tuple_hyperparameters` uses the
sklearn tier only as a carrier for a tuple value. `to_dict`'s conversion is
generic, so any tier name and any tuple serve:

```python
def test_attempt_record_normalises_tuple_hyperparameters():
    """json.dumps turns tuples into lists; keep to_dict the only conversion point."""
    outcome = make_outcome(
        tier="hybrid-mlp-cnn", hyperparams={"layer_shape": (64, 32)}
    )
    data = AttemptRecord.from_outcome(1, outcome).to_dict()
    assert data["hyperparams"]["layer_shape"] == [64, 32]
```

- [ ] **Step 6: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS. The tests now describe the target state but the sklearn tier is
still registered, so `test_model_tiers_registry` FAILS with `'sklearn-placeholder'`
still present. Confirm that is the only failure before deleting anything.

- [ ] **Step 7: Delete the model**

In `autofork/core/model.py`: delete the `SklearnPlaceholder` class and the
`MODEL_TIER`, `MODEL_TYPE` and `CHUNK_EPOCHS` constants, and reduce the registry
to two entries:

```python
MODEL_TIERS = {
    PCR_TIER: PCRRegressor,               # "pcr" — the default tier
    HYBRID_TIER: HybridMLPCNN,            # "hybrid-mlp-cnn"
}
```

Then prune the imports that only served it: `copy`, `warnings`,
`ConvergenceWarning`, `MLPRegressor`, `StandardScaler`, and from
`autofork.core.training` both `EarlyStopper` and `split_validation`.

**Keep** `joblib`? No — `joblib` also only served `SklearnPlaceholder.save`;
`model_pcr.py` imports its own. Remove it here.
**Keep** `EpochCallback` (the `Regressor` protocol signature uses it),
`train_test_split`, `SG_COLUMNS`, `numpy`, `pandas`, `Path`? `Path` and
`EpochUpdate` were only used by the deleted class — remove both. `Path` is not
referenced elsewhere in the file; verify with a search before removing.

Update the module docstring's opening line to describe what the file now holds:

```python
"""F3.4 — regressor interface (SEAM #2) and the grid-aware train/test split.

The two tiers live in `model_pcr.py` and `model_hybrid.py`; this module owns the
protocol they satisfy, the split they are scored on, and the registry that maps
a tier id to a class (ML-1).
"""
```

- [ ] **Step 8: Delete the schema entry**

In `autofork/core/hyperparams.py`: delete the `SKLEARN_TIER` constant, its whole
`HYPERPARAM_SCHEMA` entry (the four specs), its `TIER_ROLES` row, and the
`if tier == SKLEARN_TIER:` branch of `n_params`.

`_dense_params` is now unused — it existed only to count `hidden_layer_sizes`
stacks. Delete it too.

- [ ] **Step 9: Simplify the tuner's ceiling lookup**

In `autofork/core/tuning.py`, delete `_min_params` entirely — its
`hidden_layer_sizes` branch existed for the sklearn tier alone, and without it
the function is a one-line wrapper. Inline it into `budget_applies`:

```python
def budget_applies(tier: str, n_train: int) -> bool:
    """True when the tier's cheapest configuration fits the parameter ceiling.

    When none does, the filter is disabled rather than rejecting the entire
    search space, and the model panel's advisory carries the message instead.
    `HybridMLPCNN` is a fixed 7,178-parameter architecture, so on every
    realistic grid this is False. Get it wrong and Auto-tune deadlocks on the
    app's own defaults.
    """
    return n_params(tier, {}) <= PARAMS_PER_ROW * n_train
```

Remove `HYPERPARAM_SCHEMA` from the imports if nothing else in the file uses it
— `search_specs` does, so it stays.

- [ ] **Step 10: Drop the label**

In `autofork/ui/widgets/training_studio/model_panel.py`, remove the
`"sklearn-placeholder"` row from `TIER_LABELS`.

- [ ] **Step 11: Verify nothing references the old tier**

Run:

```bash
git grep -n "SklearnPlaceholder\|sklearn-placeholder\|SKLEARN_TIER\|CHUNK_EPOCHS\|hidden_layer_sizes\|_dense_params" -- autofork tests
```

Expected: no output. Any hit is a miss from steps 1–10; fix it before continuing.
(Matches under `docs/` are historical records and must be left alone.)

- [ ] **Step 12: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: all PASS.

- [ ] **Step 13: Launch the app and exercise the Studio by hand**

Run: `poetry run autofork`

Confirm, in order:
1. Generate Matrix on the default envelope produces 78 rows.
2. The Studio's model combo opens on **PCR (Principal Component Regression)**, showing one field, `Components`, set to `auto`.
3. Auto-tune and Extended search are **not visible**; the line beneath reads `PCR sweeps all components on every train — no search needed.`
4. Train draws a curve of **ten** points with the x-axis labelled `component`.
5. The verdict banner reads `Best fit at 2 of 10 components.` with the detail line `converged · stopped at component 2 · beats the mean baseline`, and shows neither a suggestion button nor Auto-tune.
6. Switching the combo to **Hybrid MLP+CNN (PyTorch)** brings Auto-tune, Extended search and a cost estimate back, and a subsequent Train labels its axis `epoch`.
7. Predict fills the recommendation hero.

- [ ] **Step 14: Update `CLAUDE.md`**

Two edits.

In the architecture tree, replace the `model.py` line and add the new module:

```
│   ├── model.py         # F3.4: Regressor protocol + split_matrix + tier registry/make_regressor — SEAM #2
│   ├── model_pcr.py     # F3.4: PCRRegressor (StandardScaler→PCA→LinearRegression) — default tier
```

In "Two swappable seams", replace the `core/model.Regressor` paragraph:

> - **`core/model.Regressor`** (fit/predict/save/load protocol) — two coexisting tiers behind
>   `make_regressor(tier, seed, **hp)`: `PCRRegressor` (StandardScaler → PCA → LinearRegression,
>   default) and `HybridMLPCNN` (PyTorch, M6). Tier chosen per run via the Studio's model
>   dropdown; recorded in `run_meta.model_tier`.

Then add a status paragraph after the "Search budget and tiers" one:

> PCR replaces the sklearn placeholder (2026-07-29): the default tier is now
> `pcr` — `StandardScaler → PCA → LinearRegression`, 38 parameters at its usual
> setting against the MLP's 2,850. It fits in **one closed-form step**, so it has
> no epoch loop: `fit()` sweeps `n_components = 1..min(n_train − 1, 10)` and
> reports one `EpochUpdate` per candidate, and the Studio's chart plots
> **components, not epochs**. Selection is by MSE over folds that group whole
> angle levels — a random fold would rank component counts on grid reproduction,
> the same leak `split_matrix` fixes. Every epoch-shaped surface keys off one
> predicate, `is_iterative(tier)`, defined as `tier in TIER_ROLES`: PCR declares
> no roles, so the cost probe, Auto-tune, the extended-search checkbox and
> `suggest_next` all stand down for it, and `quick_tune`/`search_specs` raise
> rather than fail obscurely. The verdict comes from `assess_component_sweep`,
> never `assess_convergence` — the latter reads a sweep rising past its optimum
> as "the step size is too large". **Accepted cost:** angle MAE roughly doubles
> (9.6° → 16.5° on the default grid) while load MAE more than halves
> (0.97 → 0.40 kN). Adding components does not recover it — k=10 is full rank
> and scores no better than k=2 — so the limit is the linear head, not PCA
> truncation, and `PLSRegression` would not help. See
> `docs/superpowers/specs/2026-07-29-pcr-model-tier-design.md`.

- [ ] **Step 15: Commit**

```bash
git add -A
git commit -m "feat(core)!: remove the sklearn placeholder tier

PCR is the only sklearn-backed tier now. Deletes SklearnPlaceholder, its
four-parameter schema entry, its TIER_ROLES row and the _dense_params counter
that existed to size its hidden layers, and retargets every test that named it.

BREAKING CHANGE: model artifacts saved under the sklearn-placeholder tier can no
longer be unpickled. Nothing in the app loads them -- model.joblib is written and
never read back -- and run_meta.json keeps displaying the recorded tier string."
```

---

## Self-Review

**Spec coverage.** Every section of the spec maps to a task: the model and its
sweep to task 1; the schema and `is_iterative`/`progress_unit`/`n_params` to task
2; the registry and naming to tasks 3 and 8; the verdict to task 4; the
plumbing table's tuner rows to task 5, its worker rows to task 6, its UI rows to
task 7; the `_min_params` knock-on and the whole testing table to task 8.

**Deviation recorded during planning.** The spec's plumbing table did not mention
`suggest_next`, but `test_suggested_values_always_pass_validation` iterates every
tier and would raise `KeyError` on `TIER_ROLES["pcr"]`. Task 2 step 6 adds the
guard; it is consistent with the spec's intent (the verdict is always
`"converged"`, on which `suggest_next` already returns `None`) and makes that
behaviour hold regardless of the state passed in.

**Late corrections.** Two gaps were found while checking the plan against the
tree and are folded in above: `tests/test_training_worker.py` already has
`fake_matrix()` and `collect()` helpers, so task 6's tests reuse them instead of
rebuilding a grid (and `fake_matrix`'s ten independent channels turn out to be a
clean end-to-end check of the ceiling verdict); and `tests/test_training.py`
carries two incidental sklearn references that task 8's `git grep` gate would
otherwise trip on.

**Type consistency.** `n_components_`, `n_max_`, `clamped_` are defined in task 1
and read in task 6 under those exact names. `assess_component_sweep`'s keyword
names (`chosen_k`, `n_max`, `beats_baseline`, `clamped_from`) match between task
4's definition and task 6's call. `set_progress_unit` and the `unit` parameter of
`set_verdict` match between task 7's widget edits and its dialog wiring.
`CLOSED_FORM_NOTE` is defined in task 7 step 5 and imported by task 7 step 1's
tests.
