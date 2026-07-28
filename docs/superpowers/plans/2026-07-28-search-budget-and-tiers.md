# Search Budget and Parameter Tiers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Spend the Auto-tune budget better — search fewer dimensions, scale the number of configurations to the size of the matrix, keep the search out of hyperparameter ranges known to be unusable, and tell the engineer when a model carries far more parameters than the data can support.

**Architecture:** Four changes, largely independent. `HyperparamSpec` gains a `tier` field and `SEARCH_SPACES` filters on it, so the default search covers tier 1 only and an "Extended search" checkbox opts into tier 2. `TUNE_CONFIGS` becomes `configs_for_rows(n)`. A new `n_params(tier, hyperparams)` powers a preference filter in `quick_tune` and an amber advisory in the model panel. Finally the `lr` ceiling, `batch_size` choices, and `weight_decay` zero-reachability are corrected.

**Tech Stack:** Python 3.12, optuna, PySide6, pytest, pytest-qt. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-07-28-grid-aware-evaluation-and-search-budget-design.md`

**Sibling plan:** `docs/superpowers/plans/2026-07-28-grid-aware-evaluation.md`. Independent — either may land first.

## Global Constraints

- **Optuna stays on ask-and-tell. No pruner, no `study.optimize()`.** `core/tuning.py`'s docstring explains why and it still holds: the cost estimate must be computable before the search starts, Stop must cancel through `on_epoch`, and NFR-2 needs the epoch budget itself to be deterministic. The reference document specifies a median pruner; it is **rejected** for these three reasons.
- **The ladder keeps its single held-out split.** No k-fold inside `quick_tune`.
- **The parameter ceiling is a preference, never a mandate.** It must skip over-budget configurations *only when at least one configuration in the tier's space fits*. On the default 78-row envelope nothing fits — the ceiling is 620 and the cheapest configuration anywhere is 914 — so a hard filter would leave the tuner with nothing to run. Get this wrong and Auto-tune deadlocks on the app's own defaults.
- **For `hybrid-mlp-cnn` the parameter count is constant** across every searched hyperparameter, because `_Net` has a fixed architecture. The ceiling can only ever advise for that tier, never discriminate. Do not add architecture hyperparameters to make it discriminate — that is M5 work.
- `validate_hyperparams` must keep rejecting unknown keys. Adding `tier` to `HyperparamSpec` must not make it a settable hyperparameter.
- Ladder rung epochs stay below the schema minimum by design — they bypass `validate_hyperparams` and go straight to `make_regressor`. Do not "fix" that.
- Out of scope: new model tiers, Cartesian encoding, `PATIENCE`, an `optimizer` dimension, changes to `assess_convergence`.

## Baseline before starting

```bash
./.venv/Scripts/python.exe -m pytest -q
```

Expected: **273 passed** (or 280 if the sibling plan landed first — adjust the per-task expectations by the same offset).

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `autofork/core/hyperparams.py` | Per-tier schema + validation | Modify: add `tier` to `HyperparamSpec`, tag each spec, correct ranges |
| `autofork/core/tuning.py` | Budgeted search ladder | Modify: tier-filtered `SEARCH_SPACES`, `configs_for_rows`, budget preference |
| `autofork/core/model_hybrid.py` | Hybrid tier | Modify: default `lr` only |
| `autofork/workers/training_worker.py` | Off-thread training/tuning | Modify: pass row count and extended flag through |
| `autofork/ui/widgets/training_studio/model_panel.py` | Stages 1-2 | Modify: extended checkbox, parameter advisory |
| `tests/test_hyperparams.py`, `tests/test_tuning.py`, `tests/test_training_studio_widgets.py` | | Modify: new tests |

---

### Task 1: Parameter tiers and a tier-filtered search space

**Files:**
- Modify: `autofork/core/hyperparams.py:28-81`, `autofork/core/tuning.py:47-50`
- Test: `tests/test_hyperparams.py`, `tests/test_tuning.py`

**Interfaces:**
- Produces: `HyperparamSpec.tier: int = 1`; `search_specs(tier, extended=False) -> tuple[HyperparamSpec, ...]` in `core/tuning.py`, replacing the module-level `SEARCH_SPACES` dict.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_tuning.py`:

```python
def test_default_search_covers_tier_one_only():
    """With 15 configs of which 4 are TPE's random startup, 11 guided draws
    across 3 dimensions model almost nothing. Two is a search."""
    from autofork.core.tuning import search_specs
    names = {s.name for s in search_specs("hybrid-mlp-cnn")}
    assert names == {"lr", "batch_size"}


def test_extended_search_adds_tier_two():
    from autofork.core.tuning import search_specs
    names = {s.name for s in search_specs("hybrid-mlp-cnn", extended=True)}
    assert names == {"lr", "batch_size", "weight_decay"}


def test_epochs_are_never_searched():
    """The ladder owns the epoch budget at every tier level."""
    from autofork.core.tuning import search_specs
    for tier in ("hybrid-mlp-cnn", "sklearn-placeholder"):
        for extended in (False, True):
            names = {s.name for s in search_specs(tier, extended=extended)}
            assert "epochs" not in names and "max_iter" not in names
```

- [ ] **Step 2: Run them to verify they fail**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -q -k "search_specs or tier_one or tier_two or never_searched"
```

Expected: `ImportError` on `search_specs`.

- [ ] **Step 3: Add the `tier` field**

In `autofork/core/hyperparams.py`, add to `HyperparamSpec` (after `help`):

```python
    # 1 = always searched; 2 = searched only in extended mode; 3 = never searched.
    # Tier 3 parameters are not declared here at all -- they are constants in the
    # model classes -- so only 1 and 2 appear.
    tier: int = 1
```

Then tag the tier-2 entries. `weight_decay` (hybrid) and `alpha` (sklearn) are the regularisation parameters — secondary effects on this data. Add `tier=2` to each:

```python
        HyperparamSpec(
            "alpha", "L2 penalty", "log_float", 1e-4, low=1e-5, high=1e-1,
            help="Weight regularisation.", tier=2,
        ),
```

```python
        HyperparamSpec(
            "weight_decay", "Weight decay", "log_float", 1e-5,
            low=1e-6, high=1e-2,
            help="L2 regularisation applied by Adam.", tier=2,
        ),
```

Leave `hidden_layer_sizes`, `learning_rate_init`, `lr`, and `batch_size` at the default `tier=1`. The epoch parameters (`max_iter`, `epochs`) keep `tier=1` in the schema but are excluded from the search by the existing `TIER_ROLES` mechanism — the ladder owns them.

- [ ] **Step 4: Replace `SEARCH_SPACES` with `search_specs`**

In `autofork/core/tuning.py`, replace the `SEARCH_SPACES` dict (lines 47-50) with:

```python
def search_specs(tier: str, extended: bool = False) -> tuple[HyperparamSpec, ...]:
    """The parameters this search may vary, in declaration order.

    Two exclusions. The epoch parameter belongs to the ladder, which sets it per
    rung. And tier-2 parameters are held at their defaults unless the engineer
    asks for an extended search: on a budget of ~15 configurations, of which the
    first few are TPE's random startup, every extra dimension thins the guided
    draws that remain. Tier-2 parameters stay settable by hand -- they are simply
    not varied by the search.
    """
    epoch_key = TIER_ROLES[tier]["epochs"]
    max_tier = 2 if extended else 1
    return tuple(
        spec for spec in HYPERPARAM_SCHEMA[tier]
        if spec.name != epoch_key and spec.tier <= max_tier
    )
```

Update `suggest_config(tier, trial)` to take the specs rather than looking them up: `suggest_config(specs, trial)`, iterating `for spec in specs`. Update its one call site in `quick_tune`.

- [ ] **Step 5: Thread `extended` through `quick_tune`**

Add an `extended: bool = False` parameter to `quick_tune` and compute `specs = search_specs(tier, extended)` once, before the rung loop. Pass `specs` to `suggest_config`.

- [ ] **Step 6: Run the tuning tests**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_tuning.py tests/test_hyperparams.py -q
```

Expected: all pass. If a test asserted on `SEARCH_SPACES` directly, update it to call `search_specs` — the behaviour it was pinning is unchanged for `extended=True`.

- [ ] **Step 7: Commit**

```bash
git add autofork/core/hyperparams.py autofork/core/tuning.py tests/test_tuning.py tests/test_hyperparams.py
git commit -m "feat(tuning): tier-1-only search by default, tier 2 behind extended mode"
```

---

### Task 2: Budget scaled to matrix rows

**Files:**
- Modify: `autofork/core/tuning.py:29-31`
- Test: `tests/test_tuning.py`

**Interfaces:**
- Produces: `configs_for_rows(n_rows: int) -> int`. `TUNE_CONFIGS` stays as the fallback default so `model_panel.py`'s estimate keeps working before a matrix exists.

- [ ] **Step 1: Write the failing test**

```python
def test_budget_scales_with_matrix_rows():
    """A full-size search against a 78-row grid overfits the search itself."""
    from autofork.core.tuning import configs_for_rows
    assert configs_for_rows(78) == 15
    assert configs_for_rows(250) == 30
    assert configs_for_rows(1000) == 50
    assert configs_for_rows(5000) == 80
```

- [ ] **Step 2: Run it to verify it fails, then implement**

In `autofork/core/tuning.py`, alongside `TUNE_CONFIGS`:

```python
# Configurations to screen, by matrix size. A full-size search against a small
# grid overfits the search itself, and the wider configurations would carry more
# parameters than there are training rows.
ROW_BUDGETS = ((100, 15), (500, 30), (2000, 50))
MAX_CONFIGS = 80


def configs_for_rows(n_rows: int) -> int:
    """Screening budget for a matrix of `n_rows`."""
    for limit, configs in ROW_BUDGETS:
        if n_rows < limit:
            return configs
    return MAX_CONFIGS
```

- [ ] **Step 3: Use it where the row count is known**

In `autofork/workers/training_worker.py`, `tune()` currently defaults `n_configs` to `TUNE_CONFIGS`. Change the default to `0` and, when it is falsy, compute `configs_for_rows(len(df))` after the split guard. Keep the explicit parameter working — `tests/test_training_worker.py` passes a small value to keep tests fast.

- [ ] **Step 4: Run the suites and commit**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_tuning.py tests/test_training_worker.py -q
```

```bash
git add autofork/core/tuning.py autofork/workers/training_worker.py tests/test_tuning.py
git commit -m "feat(tuning): scale the config budget to matrix row count"
```

---

### Task 3: Parameter count — preference in the tuner, advisory in the panel

**Files:**
- Modify: `autofork/core/hyperparams.py` (new function), `autofork/core/tuning.py` (filter), `autofork/ui/widgets/training_studio/model_panel.py` (advisory)
- Test: `tests/test_hyperparams.py`, `tests/test_tuning.py`

**Interfaces:**
- Produces: `n_params(tier: str, hyperparams: dict) -> int` and `PARAMS_PER_ROW = 10` in `core/hyperparams.py`.

Reference counts, verified: sklearn `(32, 16)` = 914, `(64, 32)` = 2,850, `(128, 64)` = 9,794; hybrid = 7,178 for every configuration.

- [ ] **Step 1: Write the failing tests**

```python
def test_param_counts_are_exact():
    from autofork.core.hyperparams import n_params
    assert n_params("sklearn-placeholder", {"hidden_layer_sizes": (32, 16)}) == 914
    assert n_params("sklearn-placeholder", {"hidden_layer_sizes": (64, 32)}) == 2850
    assert n_params("hybrid-mlp-cnn", {"lr": 1e-3}) == 7178


def test_hybrid_param_count_ignores_searched_hyperparams():
    """_Net's architecture is fixed, so the ceiling can only advise for this
    tier -- never discriminate between its configurations."""
    from autofork.core.hyperparams import n_params
    a = n_params("hybrid-mlp-cnn", {"lr": 1e-4, "batch_size": 8})
    b = n_params("hybrid-mlp-cnn", {"lr": 1e-2, "batch_size": 64})
    assert a == b


def test_budget_filter_is_skipped_when_nothing_fits():
    """On the default 78-row envelope the ceiling is 620 and the cheapest config
    anywhere is 914. A hard filter would leave the tuner nothing to run."""
    from autofork.core.tuning import budget_applies
    assert budget_applies("sklearn-placeholder", n_train=62) is False
    assert budget_applies("sklearn-placeholder", n_train=149) is True
```

- [ ] **Step 2: Implement `n_params`**

In `core/hyperparams.py`. For the sklearn tier, count a dense stack from 10 inputs to 2 outputs with biases. For the hybrid tier, import the count lazily from `core/model_hybrid` (instantiating `_Net` once and caching) rather than hard-coding 7,178, so the number cannot drift out of sync with the architecture.

```python
# The reference document's rule of thumb: trainable parameters should stay within
# ten times the training row count.
PARAMS_PER_ROW = 10
```

- [ ] **Step 3: Implement `budget_applies` and the tuner preference**

In `core/tuning.py`:

```python
def budget_applies(tier: str, n_train: int) -> bool:
    """True when at least one configuration in this tier's space fits the ceiling.

    When none does -- the case on the default 78-row envelope -- the filter is
    disabled rather than rejecting the entire search space, and the model panel's
    advisory carries the message instead.
    """
```

Implement it by evaluating `n_params` over the cheapest configuration the space allows (the smallest `choices` entry for any width parameter; for a fixed-architecture tier, the single value). In `quick_tune`, when `budget_applies` is True, skip a sampled configuration whose `n_params` exceeds the ceiling — `study.tell(ask, state=optuna.trial.TrialState.FAIL)` and continue, so TPE learns to avoid that region without the ladder wasting a rung on it.

`quick_tune` needs the training row count; pass `n_train=len(X)`.

- [ ] **Step 4: Add the model-panel advisory**

In `model_panel.py`, add a non-blocking amber label below the form, styled like the existing `estimate_label` amber branch. It needs the matrix row count, so add `set_rows(n_rows: int | None)` alongside the existing `set_rate`, and have the Studio call it when a matrix arrives. Text when over budget:

```
7,178 params · 62 training rows · 11.6× the recommended ceiling
```

Non-blocking, matching the R2 small-grid advisory precedent. It must not disable Train.

- [ ] **Step 5: Run everything and commit**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py tests/test_tuning.py tests/test_training_studio_widgets.py -q
```

```bash
git add autofork/core/hyperparams.py autofork/core/tuning.py autofork/ui/widgets/training_studio/model_panel.py tests/
git commit -m "feat(tuning): parameter-count ceiling as tuner preference and panel advisory"
```

---

### Task 4: Range corrections

**Files:**
- Modify: `autofork/core/hyperparams.py:61-80`, `autofork/core/model_hybrid.py:71`
- Test: `tests/test_hyperparams.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_lr_ceiling_stops_at_adam_instability():
    """1e-2 is where Adam destabilises on standardised inputs. The old ceiling of
    1e-1 let the ladder spend rungs on configurations known to diverge."""
    spec = {s.name: s for s in specs_for("hybrid-mlp-cnn")}["lr"]
    assert spec.high == 1e-2
    assert spec.default < spec.high   # a default on the boundary is a bad default


def test_batch_size_floor_suits_a_small_grid():
    """At 62 training rows, 128 is a single full-batch step."""
    spec = {s.name: s for s in specs_for("hybrid-mlp-cnn")}["batch_size"]
    assert spec.choices == (8, 16, 32, 64)


def test_weight_decay_can_reach_exact_zero():
    """Without this the search can never conclude that no L2 is needed."""
    assert validate_hyperparams("hybrid-mlp-cnn", {"weight_decay": 0.0})["weight_decay"] == 0.0
```

- [ ] **Step 2: Apply the changes**

In `core/hyperparams.py`, hybrid tier: `lr` becomes `low=1e-4, high=1e-2` with `default=1e-3`; `batch_size` choices become `(8, 16, 32, 64)` with default `32`; `weight_decay` gains zero-reachability.

For zero: `low=1e-6` with a `log_float` kind cannot represent 0. Give the spec `low=0.0` and have `_coerce` accept exactly `0.0` as a special case, while `suggest_config` samples log-uniform over `[1e-6, 1e-2]` and draws zero as a separate categorical branch — mirroring the reference document's "separate on/off flag." Keep the sampling deterministic under a fixed seed (NFR-2).

In `core/model_hybrid.py:71`, change the constructor default `lr: float = 0.01` to `0.001` so a directly-constructed model matches the schema default.

- [ ] **Step 3: Check nothing pinned the old defaults**

```bash
./.venv/Scripts/python.exe -m pytest -q
```

`tests/test_model_hybrid.py` and `tests/test_performance.py` construct hybrid models; if either asserted `lr == 0.01`, update the assertion. If a *performance* test regresses, report the numbers rather than reverting the range — a lower learning rate may need more epochs, and the ladder budget is the place to address that.

- [ ] **Step 4: Commit**

```bash
git add autofork/core/hyperparams.py autofork/core/model_hybrid.py tests/
git commit -m "feat(tuning): correct lr ceiling, batch_size floor, weight_decay zero"
```

---

### Task 5: Extended-search checkbox

**Files:**
- Modify: `autofork/ui/widgets/training_studio/model_panel.py`, `autofork/ui/widgets/training_studio/dialog.py`, `autofork/workers/training_worker.py`
- Test: `tests/test_training_studio_widgets.py`

- [ ] **Step 1: Add the checkbox**

A `QCheckBox("Extended search")` directly below `btn_tune`, unchecked by default, with the tooltip: *"Also search secondary parameters. Costs search density — prefer it on larger grids."* Expose `extended: bool` as a property on `ModelPanel`.

- [ ] **Step 2: Thread it through**

`dialog.py` reads `model_panel.extended` when emitting the tune request; `TrainingWorker.tune` gains an `extended: bool = False` parameter and passes it to `quick_tune`. The `Slot` signature gains `bool`.

- [ ] **Step 3: Test**

```python
def test_extended_checkbox_defaults_off(qtbot):
    panel = ModelPanel(); qtbot.addWidget(panel)
    assert panel.extended is False
```

- [ ] **Step 4: Run the full suite and commit**

```bash
./.venv/Scripts/python.exe -m pytest -q
```

```bash
git add autofork/ui/widgets/training_studio/ autofork/workers/training_worker.py tests/
git commit -m "feat(studio): extended-search checkbox for tier-2 hyperparameters"
```

---

## Verification after all tasks

```bash
./.venv/Scripts/python.exe -c "
import autofork.import_bootstrap
from autofork.core.tuning import search_specs, configs_for_rows, budget_applies, ladder_epoch_units
from autofork.core.hyperparams import n_params
for tier in ('sklearn-placeholder','hybrid-mlp-cnn'):
    print(tier)
    print('  tier-1 search:', [s.name for s in search_specs(tier)])
    print('  extended     :', [s.name for s in search_specs(tier, extended=True)])
    print('  budget applies at 62 / 149 train rows:',
          budget_applies(tier, 62), budget_applies(tier, 149))
for rows in (78, 250, 1000, 5000):
    n = configs_for_rows(rows)
    print(f'rows {rows:>5} -> {n:>2} configs -> {ladder_epoch_units(n):>5} epoch-units')
"
```

Expected: tier-1 search is 2 dimensions per tier; `budget_applies` is `False` at 62 training rows for both tiers and `True` for sklearn at 149; the 78-row grid gives 15 configs.

Then run an actual Auto-tune from the app on the default envelope to confirm it completes rather than deadlocking on the budget filter — that is the failure mode this plan works hardest to avoid.

Finally, update `CLAUDE.md`'s Status section: tier-1-only default search, row-scaled budget, the parameter ceiling and why it is a preference rather than a rule, and the corrected ranges.
