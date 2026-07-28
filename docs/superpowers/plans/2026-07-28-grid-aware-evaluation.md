# Grid-Aware Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stop the train/test split from leaking neighbouring angle levels, report metrics per target rather than only in aggregate, and gate the convergence verdict on both targets instead of an aggregate that hides angle failure.

**Architecture:** Three changes, in dependency order. `core/model.split_matrix()` becomes a seeded grouped holdout on the angle column (signature unchanged, so every caller is untouched). `core/diagnostics.compute_diagnostics()` gains per-target R², max error, and a wrap-safe angular difference — additively, because `r2_test` is read by three UI sites and lives in every stored `run_meta.json`. `core/training.baseline_scores()` gains per-target R², and `workers/training_worker.py` gates on both.

**Tech Stack:** Python 3.12, numpy, pandas, scikit-learn, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-07-28-grid-aware-evaluation-and-search-budget-design.md`

## Global Constraints

- `split_matrix(df, test_size=0.2, seed=0)`'s **signature is locked**. `training_worker.py:68`, `training_worker.py:105`, `test_signal.py:18`, `test_performance.py:33`, and `test_iteration_worker.py:49` all call it and must not need editing.
- **At least two angle levels must be held out.** With one, `y_angle` is constant in the test set and `r2_score` returns `0.0` for any imperfect prediction regardless of model quality — the degeneracy documented as Finding 2 in the spec. This is the single most important property to get right.
- **Grouping is by angle, never by load.** Grouping by load leaves `y_load` constant in 4 of 5 folds. All load levels must remain present in both splits.
- **Seeded** — the same seed picks the same held-out angle levels (NFR-2). Use `np.random.default_rng(seed)`, consistent with the rest of `core/`.
- `metrics` keys are **added, never removed or renamed**. `r2_test` in particular is read at `main_window.py:612`, `training_report_dialog.py:71`, and `attempt_table.py:44`.
- No new dependencies, no new files, no UI layout changes in this plan.
- Out of scope: Cartesian encoding, any new model tier, `mae_load_grouped`, `PATIENCE`, the search budget (that is the sibling plan).

## Baseline before starting

```bash
./.venv/Scripts/python.exe -m pytest -q
```

Expected: **273 passed**, per `CLAUDE.md`. The suite takes over two minutes; per-file runs during the tasks are much faster, and only the last step of each task needs the whole suite.

## Note on the test fixtures

`tests/test_model.py::fake_matrix` builds angles as `sg[:, 0] * 1.5 + 10` — continuous, so **every row has a unique angle**. Grouping by angle there degenerates to a per-row split, which is harmless and keeps `test_split_shapes` (`len(Xtr) + len(Xte) == 50`) passing. Do not "fix" that fixture; a real grid is exercised through `build_matrix` in Task 1's new tests.

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `autofork/core/model.py` | Regressor seam + the split | Modify: rewrite `split_matrix` body |
| `autofork/core/diagnostics.py` | F4.2 metrics + plot data | Modify: add per-target R², max error, wrap-safe angular error |
| `autofork/core/training.py` | Epoch contract, verdict, baseline | Modify: `baseline_scores` gains per-target R² |
| `autofork/workers/training_worker.py` | NFR-1 off-thread training | Modify: one line — the baseline gate |
| `tests/test_model.py` | Split tests | Modify: add grouped-split tests |
| `tests/test_diagnostics.py` | Metrics tests | Modify: extend the key list, add per-target tests |
| `tests/test_training.py` | Verdict/baseline tests | Modify: `baseline_scores` key set assertion |

---

### Task 1: Grouped holdout in `split_matrix`

**Files:**
- Modify: `autofork/core/model.py:42-46`
- Test: `tests/test_model.py` (append)

**Interfaces:**
- Consumes: `SG_COLUMNS` from `autofork.core.matrix` (already imported).
- Produces: no new public symbols. `split_matrix(df, test_size=0.2, seed=0)` returns `(X_train, X_test, y_train, y_test)` exactly as before.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_model.py`:

```python
from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix


def grid_matrix():
    """The default envelope -- 13 angle levels x 6 load levels = 78 rows."""
    return build_matrix(Envelope(30, 150, 10, 0, 100, 20), [100.0] * 10, seed=42)


def test_split_holds_out_whole_angle_levels():
    """No angle level may appear on both sides: that is the leak the random
    split allowed, where a held-out row kept its neighbours in training."""
    df = grid_matrix()
    Xtr, Xte, ytr, yte = split_matrix(df, seed=1)
    train_angles = set(ytr[:, 0])
    test_angles = set(yte[:, 0])
    assert train_angles & test_angles == set()


def test_split_holds_out_at_least_two_angle_levels():
    """One held-out level leaves y_angle constant in test, and r2_score then
    returns 0.0 for any imperfect prediction regardless of model quality."""
    df = grid_matrix()
    _, _, _, yte = split_matrix(df, seed=1)
    assert len(set(yte[:, 0])) >= 2


def test_split_keeps_every_load_level_on_both_sides():
    """Grouping by angle must not disturb the load axis -- if a load level were
    held out entirely, r2_load would degenerate the same way."""
    df = grid_matrix()
    _, _, ytr, yte = split_matrix(df, seed=1)
    assert set(ytr[:, 1]) == set(df["load"])
    assert set(yte[:, 1]) == set(df["load"])


def test_split_is_seeded():
    """NFR-2: same seed, same held-out levels."""
    df = grid_matrix()
    a = split_matrix(df, seed=7)[3][:, 0]
    b = split_matrix(df, seed=7)[3][:, 0]
    assert set(a) == set(b)
    other = split_matrix(df, seed=8)[3][:, 0]
    assert set(a) != set(other) or len(set(a)) == 0
```

- [ ] **Step 2: Run them to verify they fail**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_model.py -q -k "split"
```

Expected: `test_split_holds_out_whole_angle_levels` fails — the random split puts the same angle level on both sides. The other three may pass incidentally; that is fine, they are guards.

- [ ] **Step 3: Rewrite `split_matrix`**

In `autofork/core/model.py`, replace lines 42-46 with:

```python
# Held-out angle levels, minimum. Below two, y_angle is constant in the test set
# and r2_score returns 0.0 for any imperfect prediction -- a degenerate number
# that looks like a model failure but measures nothing.
MIN_TEST_LEVELS = 2


def split_matrix(df: pd.DataFrame, test_size: float = 0.2, seed: int = 0):
    """Return X_train, X_test, y_train, y_test. X = SG1..SG10, y = [angle, load].

    Whole angle levels are held out together rather than rows drawn at random.
    On a factorial grid a random split leaves a held-out point's immediate
    neighbours in training, so the test score measures reproduction of the swept
    grid rather than interpolation between its levels.

    Angle is the grouped axis, never load: with only a handful of load levels,
    grouping by load leaves y_load constant in the test set and its R2
    degenerate. Grouping by angle keeps every load level on both sides.
    """
    X = df[SG_COLUMNS].to_numpy(dtype=float)
    y = df[["angle", "load"]].to_numpy(dtype=float)
    levels = np.unique(y[:, 0])

    n_test = max(MIN_TEST_LEVELS, round(len(levels) * test_size))
    if len(levels) - n_test < MIN_TEST_LEVELS:
        # Too few distinct angles to group meaningfully -- fall back to the row
        # split rather than return a train set with nothing to learn from.
        return train_test_split(X, y, test_size=test_size, random_state=seed)

    rng = np.random.default_rng(seed)
    held_out = set(rng.choice(levels, size=n_test, replace=False).tolist())
    in_test = np.array([value in held_out for value in y[:, 0]])
    return X[~in_test], X[in_test], y[~in_test], y[in_test]
```

`train_test_split` stays imported — the fallback uses it.

- [ ] **Step 4: Run the model tests**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_model.py -q
```

Expected: all pass, including `test_split_shapes` (the `fake_matrix` fixture has 50 unique angles, so the grouped split still partitions all 50 rows).

- [ ] **Step 5: Run the suites that consume the split**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_signal.py tests/test_performance.py tests/test_iteration_worker.py tests/test_training_worker.py -q
```

Expected: all pass. `test_performance.py` asserts `verdict.beats_baseline is True` on a real grid — if that now fails, **stop and report the number** rather than relaxing the assertion. It would mean the grouped split changed model quality materially, which Finding 1 predicts it should not.

- [ ] **Step 6: Verify the split changed the numbers as little as predicted**

```bash
./.venv/Scripts/python.exe -c "
import autofork.import_bootstrap
from sklearn.metrics import r2_score, mean_absolute_error
from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix
from autofork.core.model import make_regressor, split_matrix
import numpy as np
df = build_matrix(Envelope(30,150,10,0,100,20), [100.0]*10, 42)
Xtr, Xte, ytr, yte = split_matrix(df, seed=42)
m = make_regressor('hybrid-mlp-cnn', seed=42); m.fit(Xtr, ytr)
p = np.atleast_2d(m.predict(Xte))
print('held-out angle levels:', sorted(set(yte[:,0])))
print('R2 angle %.3f  R2 load %.3f  MAE angle %.2f  MAE load %.2f' % (
    r2_score(yte[:,0],p[:,0]), r2_score(yte[:,1],p[:,1]),
    mean_absolute_error(yte[:,0],p[:,0]), mean_absolute_error(yte[:,1],p[:,1])))
"
```

Expected: at least 3 held-out angle levels; R² angle in the neighbourhood of 0.85–0.90 and R² load near 0.999, consistent with the spec's measured angle-grouped row. A single split is noisier than the 5-fold mean, so treat this as a sanity range, not an exact target. **R² load below 0.9 means the grouping went wrong** — most likely grouped by load instead of angle.

- [ ] **Step 7: Run the full suite**

```bash
./.venv/Scripts/python.exe -m pytest -q
```

Expected: 277 passed (273 baseline + 4 new).

- [ ] **Step 8: Commit**

```bash
git add autofork/core/model.py tests/test_model.py
git commit -m "feat(eval): hold out whole angle levels instead of random rows"
```

---

### Task 2: Per-target metrics and max error

**Files:**
- Modify: `autofork/core/diagnostics.py:19-48`
- Test: `tests/test_diagnostics.py:21-23` (extend), append two tests

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces: four new keys in `Diagnostics.metrics` — `r2_angle`, `r2_load`, `max_err_angle`, `max_err_load` — plus a module-level `angular_error(actual, predicted) -> np.ndarray`, importable by tests and by Task 3.

- [ ] **Step 1: Extend the key assertion and add the new tests**

In `tests/test_diagnostics.py`, extend the tuple at lines 21-22 to include the four new keys:

```python
    for key in ("r2_train", "r2_test", "mae_angle", "mae_load",
               "rmse_angle", "rmse_load", "n_rows", "n_train", "n_test",
               "r2_angle", "r2_load", "max_err_angle", "max_err_load"):
```

Then append:

```python
def test_max_error_is_the_worst_row_not_the_mean():
    """One bad row must show up. MAE averages it away; max error is what tells
    an engineer the worst case the recommendation could land on."""
    X = np.zeros((5, 10))
    y = np.array([[10.0, 1.0]] * 5)
    pred = y.copy()
    pred[2, 0] = 40.0                      # one row 30 degrees off

    class Stub:
        def predict(self, X):
            return pred[: len(X)]

    d = compute_diagnostics(Stub(), X, X, y, y)
    assert d.metrics["max_err_angle"] == pytest.approx(30.0)
    assert d.metrics["mae_angle"] == pytest.approx(6.0)


def test_angular_error_wraps():
    """359 deg predicted against 1 deg true is a 2 deg error, not 358. The
    envelope does not wrap today; this keeps the metric correct if one ever does.
    """
    from autofork.core.diagnostics import angular_error
    err = angular_error(np.array([1.0]), np.array([359.0]))
    assert abs(err[0]) == pytest.approx(2.0)
```

`tests/test_diagnostics.py` does not currently import `pytest` — add it to the imports.

- [ ] **Step 2: Run them to verify they fail**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_diagnostics.py -q
```

Expected: `test_metrics_keys_present` fails on the first missing key, `test_max_error_is_the_worst_row_not_the_mean` fails on `KeyError`, and `test_angular_error_wraps` fails on `ImportError`.

- [ ] **Step 3: Add `angular_error` and the new metrics**

In `autofork/core/diagnostics.py`, after `_rmse` (line 21), add:

```python
def angular_error(actual, predicted) -> np.ndarray:
    """Signed angular difference in degrees, correct across the 360 boundary.

    Identical to plain subtraction on the 30-150 envelope shipped today. Adopted
    anyway because plain squared error on a wrapping angle scores a 359-vs-1
    prediction as a 358 degree miss when the real error is 2, and that would be
    a silent wrong number rather than a crash the first time an envelope crosses
    the boundary.
    """
    delta = np.radians(np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float))
    return np.degrees(np.arctan2(np.sin(delta), np.cos(delta)))
```

Then inside `compute_diagnostics`, after the existing `metrics` dict is built, add the per-target entries. Angle uses the wrap-safe residual; load is a plain difference:

```python
    angle_err = angular_error(y_test[:, 0], pred_test[:, 0])
    load_err = pred_test[:, 1] - y_test[:, 1]
    metrics.update({
        # Per target, because a model can look acceptable in aggregate while
        # recovering load well and angle poorly -- the common failure here,
        # since load reaches R2 ~0.999 and angle is the hard target.
        "r2_angle": float(r2_score(y_test[:, 0], pred_test[:, 0])),
        "r2_load": float(r2_score(y_test[:, 1], pred_test[:, 1])),
        "max_err_angle": float(np.max(np.abs(angle_err))),
        "max_err_load": float(np.max(np.abs(load_err))),
    })
```

Leave `r2_train`, `r2_test`, `mae_angle`, `mae_load`, `rmse_angle`, `rmse_load` exactly as they are: `r2_test` is read by three UI call sites and sits in every stored `run_meta.json`.

- [ ] **Step 4: Update the `plot_data` residuals to the wrap-safe form**

In the same function, `plot_data["residual_angle"]` is currently `(y_test[:, 0] - pred_test[:, 0]).tolist()`. Replace it with `(-angle_err).tolist()` so the chart and the metric agree on sign and on wrapping. Leave `residual_load` unchanged.

- [ ] **Step 5: Run the diagnostics tests**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_diagnostics.py -q
```

Expected: all pass, including `test_perfect_prediction_zero_error` and `test_plot_data_lengths_match_test_set`.

- [ ] **Step 6: Run the full suite**

```bash
./.venv/Scripts/python.exe -m pytest -q
```

Expected: 279 passed (277 after Task 1, plus 2).

- [ ] **Step 7: Commit**

```bash
git add autofork/core/diagnostics.py tests/test_diagnostics.py
git commit -m "feat(metrics): per-target R2, max error, wrap-safe angular error"
```

---

### Task 3: Per-target baseline gate

**Files:**
- Modify: `autofork/core/training.py:142-153`, `autofork/workers/training_worker.py:149`
- Test: `tests/test_training.py:148` (fix assertion), append one test

**Interfaces:**
- Consumes: nothing from Tasks 1-2 at import time. `baseline_scores` keeps using sklearn's `r2_score` directly.
- Produces: `baseline_scores(...)` returns two additional keys, `r2_angle` and `r2_load`, alongside the existing `r2_test`, `mae_angle`, `mae_load`.

Background: `training_worker.py:149` gates the whole convergence verdict on aggregate `r2_test`. Load is nearly free on this data (R² ~0.999) and angle is the hard target, so a model that learned only load passes the gate. The gate exists to answer "did this learn anything?", and "learned load, not angle" is not a yes.

- [ ] **Step 1: Fix the key-set assertion and add the failing test**

In `tests/test_training.py`, line 148 asserts an exact key set. Change it to:

```python
    assert set(scores) == {"r2_test", "mae_angle", "mae_load", "r2_angle", "r2_load"}
```

Then append:

```python
def test_baseline_reports_each_target_separately():
    """A mean predictor scores about 0 on both targets. Reporting them apart is
    what lets the gate refuse a model that learned load and ignored angle."""
    rng = np.random.default_rng(3)
    X_train = rng.uniform(0, 10, size=(40, 10))
    y_train = rng.uniform(0, 100, size=(40, 2))
    X_test = rng.uniform(0, 10, size=(10, 10))
    y_test = rng.uniform(0, 100, size=(10, 2))
    scores = baseline_scores(X_train, y_train, X_test, y_test)
    assert scores["r2_angle"] < 0.1
    assert scores["r2_load"] < 0.1
```

- [ ] **Step 2: Run it to verify it fails**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_training.py -q -k baseline
```

Expected: both fail on the missing keys.

- [ ] **Step 3: Add per-target R² to `baseline_scores`**

In `autofork/core/training.py`, extend the returned dict (lines 149-153):

```python
    return {
        "r2_test": float(r2_score(y_test, predicted)),
        "r2_angle": float(r2_score(y_test[:, 0], predicted[:, 0])),
        "r2_load": float(r2_score(y_test[:, 1], predicted[:, 1])),
        "mae_angle": float(mean_absolute_error(y_test[:, 0], predicted[:, 0])),
        "mae_load": float(mean_absolute_error(y_test[:, 1], predicted[:, 1])),
    }
```

- [ ] **Step 4: Move the gate**

In `autofork/workers/training_worker.py`, replace line 149:

```python
            beats = metrics["r2_test"] > baseline["r2_test"]
```

with:

```python
            # Both targets, not the aggregate. Load reaches R2 ~0.999 on this
            # data while angle is the hard target, so an aggregate gate passes a
            # model that learned load and nothing else.
            beats = (
                metrics["r2_angle"] > baseline["r2_angle"]
                and metrics["r2_load"] > baseline["r2_load"]
            )
```

- [ ] **Step 5: Run the training and worker suites**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_training.py tests/test_training_worker.py tests/test_performance.py -q
```

Expected: all pass. `test_performance.py:65` asserts `verdict.beats_baseline is True` against a real trained model — with R² angle ~0.88 against a mean predictor's ~0, it should still hold comfortably. If it fails, report the two R² pairs rather than relaxing the assertion.

- [ ] **Step 6: Run the full suite**

```bash
./.venv/Scripts/python.exe -m pytest -q
```

Expected: 280 passed.

- [ ] **Step 7: Commit**

```bash
git add autofork/core/training.py autofork/workers/training_worker.py tests/test_training.py
git commit -m "feat(eval): gate the verdict on both targets, not aggregate R2"
```

---

## Verification after all three tasks

Confirm the end-to-end numbers rather than trusting the tests alone:

```bash
./.venv/Scripts/python.exe -c "
import autofork.import_bootstrap
from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix
from autofork.core.model import make_regressor, split_matrix
from autofork.core.diagnostics import compute_diagnostics
from autofork.core.training import baseline_scores
df = build_matrix(Envelope(30,150,10,0,100,20), [100.0]*10, 42)
Xtr, Xte, ytr, yte = split_matrix(df, seed=42)
m = make_regressor('hybrid-mlp-cnn', seed=42); m.fit(Xtr, ytr)
d = compute_diagnostics(m, Xtr, Xte, ytr, yte)
b = baseline_scores(Xtr, ytr, Xte, yte)
for k in ('r2_test','r2_angle','r2_load','mae_angle','mae_load','max_err_angle','max_err_load'):
    print(f'{k:>16}: {d.metrics[k]:.3f}')
print('beats baseline on both:', d.metrics['r2_angle'] > b['r2_angle'] and d.metrics['r2_load'] > b['r2_load'])
"
```

Expected: `beats baseline on both: True`, `r2_load` near 0.999, `r2_angle` in the 0.85-0.90 range, and `max_err_angle` meaningfully larger than `mae_angle` — that gap is the point of adding it.

Then update `CLAUDE.md`'s Status section with a short paragraph covering the grouped split, the per-target metrics and gate, and the recorded load-interpolation limitation (MAE load roughly 3x worse between swept load levels than the reported figure). Commit that separately.
