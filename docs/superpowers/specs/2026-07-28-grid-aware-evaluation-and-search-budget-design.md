# Design — Grid-aware evaluation, per-target metrics, and a row-scaled search budget

**Date:** 2026-07-28
**Status:** Approved for planning
**PRD refs:** F3.4 (training), F4.2 (metrics/diagnostics), NFR-2 (reproducibility),
NFR-4 (input validation).
**Source:** an external reference document, *Hyperparameter Tuning — Feature
Documentation*, describing a 7-model comparison harness for the same
10-gauge → (load, angle) problem.

## What this is, and what it deliberately is not

The reference document specifies two separable things: a **model zoo** (Linear
Regression, Ridge, PCR, MLP, CNN, MLP+CNN, KAN) and an **evaluation and search
methodology** (Cartesian target encoding, grid-aware cross-validation, per-target
metrics, budgets scaled to dataset size, a parameter-count ceiling).

Only the methodology is adopted here, and only the part of it that survived
measurement. The model zoo is **deferred to M5**, when real bench data replaces
`generate_strain()`. Adding five more model families on top of a synthetic strain
stub would produce a rigorous comparison of which architecture best fits
`strain.py`'s invented physics — a result with no bearing on the bench.

## The measurement that shaped this design

Before committing to the document's central claim, it was tested on the default
envelope (angle 30–150 step 10 × load 0–100 step 20 = 78 rows), seed 42, both
model tiers at their default hyperparameters. Random 5-fold against grouped
5-fold, like for like:

**`hybrid-mlp-cnn`**

| Scheme | R² angle | R² load | MAE angle | MAE load |
|---|---|---|---|---|
| random 5-fold | 0.883 | 0.998 | 7.47° | 1.19 kN |
| angle-grouped | 0.885 | 0.999 | 6.64° | 1.07 kN |
| load-grouped | 0.860 | 0.200 | 8.63° | **3.84 kN** |

**`sklearn-placeholder`**

| Scheme | R² angle | R² load | MAE angle | MAE load |
|---|---|---|---|---|
| random 5-fold | 0.519 | 0.872 | 16.23° | 5.73 kN |
| angle-grouped | 0.829 | 0.999 | 8.89° | 0.94 kN |
| load-grouped | 0.821 | 0.194 | 10.57° | 2.87 kN |

Three findings drive every decision below.

### Finding 1 — there is no grid memorisation on angle

The document's central claim is that standard K-fold on a factorial grid
"flatters every model," because a held-out point keeps its immediate neighbours
in training. On this data it does not: angle-grouped scores match random 5-fold
almost exactly (0.885 against 0.883 R² angle on the hybrid tier).

The claim is not wrong in general — it is simply not true of a smooth synthetic
generator sampled densely in angle. It becomes plausible again at M5 with real,
noisier measurements, which is why the grouped split is still adopted.

### Finding 2 — R² is structurally unreliable under grouped CV

Grouping by a target destroys that target's variance in the held-out fold. With
6 load levels and 5 splits, `GroupKFold` holds out **exactly one load level in 4
of 5 folds** (verified):

```
load levels: 6
  fold 0 held-out levels: [0, 100]   n_test: 26
  fold 1 held-out levels: [80]       n_test: 13
  fold 2 held-out levels: [60]       n_test: 13
  fold 3 held-out levels: [40]       n_test: 13
  fold 4 held-out levels: [20]       n_test: 13
```

When `y_true` is constant, `r2_score` returns `0.0` for any imperfect prediction,
independent of model quality. The "R² load 0.194 / 0.200" rows above are that
artefact, not a measurement.

The reference document does not mention this. Its section 9 metrics table asserts
R² is "valid because the angular range does not wrap" — true, and unrelated to
this failure. **Under grouped CV, only MAE is interpretable on the grouped
target.**

### Finding 3 — the real weakness is load interpolation, and nothing reports it

MAE load degrades from 1.19 kN to 3.84 kN when whole load levels are held out — a
roughly threefold loss the random split conceals entirely. This is the one place
the document's methodology found something real, and no metric the app currently
computes would reveal it.

## Decisions

1. **`split_matrix` groups by angle level** instead of splitting rows at random.
   All load levels stay represented in the test set, so `r2_load` remains
   well-defined (Finding 2), while the angle axis can no longer leak neighbours.
2. **Metrics become per-target**, and gain max error. Angular error uses the
   wrap-safe form.
3. **The baseline gate moves from aggregate R² to per-target**: a model must beat
   the mean predictor on angle **and** load.
4. **Finding 3 is recorded, not automated.** See "Load interpolation" below.
5. **Search budget scales with row count**; the parameter-count ceiling is
   enforced in the tuner and advisory in manual training.
6. **Hyperparameters gain a tier**, and the default search covers tier 1 only.
7. **Search ranges are corrected** — `lr` ceiling, `batch_size` floor, reachable
   zero `weight_decay`.

### Rejected alternatives

| Option | Why not |
|---|---|
| **Cartesian target encoding** | The document's case for it is that polar targets structurally handicap Linear Regression, Ridge, and PCR. None of those are being built. The app's models are neural, and the document itself notes neural models absorb the polar non-linearity. Meanwhile the cost applies in full: `Fx = load·cos(angle)`, `Fy = load·sin(angle)` sends all 13 `load = 0` rows to an identical `(0, 0)` target — reintroducing, on the label side, exactly the contradictory-data defect fixed on 2026-07-27 on the feature side. Revisit at M5 alongside the linear models |
| **A Cross-validate action in the Studio** | Three schemes × 5 folds is ~15 fits with no natural rendering in a cockpit built around one loss curve, one Stop, one verdict. Cut on scope grounds |
| **Full three-scheme CV table** | Follows the action above. Its one informative output, the load-grouped MAE, is recorded as a measured characteristic instead — see Change 2 |
| **Computing load-grouped MAE per training** | Five refits, 2.4–2.6 s measured — roughly doubles a training run to report a number that cannot move while the strain generator is a fixed stub |
| **Replacing the training regime with CV** | The shipped model should see all 78 rows. Grouped CV is an evaluation method, not a training method |
| **Grouping by load level for the main split** | Degenerate — 4 of 5 folds leave `y_load` constant (Finding 2) |
| **Hard-rejecting over-budget parameter counts** | Would break the app on its own default envelope (see below). Advisory instead, matching the R2 small-grid precedent |
| **Changing `PATIENCE` from 20 to 15** | The document fixes patience at 15. Adopting it makes every recorded `AttemptRecord` non-comparable with future ones, for no measurable gain |
| **Adding an `optimizer` (Adam/AdamW) search dimension** | A new dimension on a budget being deliberately narrowed. Belongs with the model zoo at M5 |
| **Grouped CV inside the tuner's scoring** | `core/tuning.py` already declines this in its docstring: k-fold multiplies a 700-epoch ladder by k, and the ladder's promotion step is the lucky-split catch |

## Change 1 — grouped holdout in `core/model.split_matrix`

`split_matrix` currently calls `train_test_split`, which draws rows at random.
It becomes a grouped holdout on the angle column: whole angle levels move to the
test set together.

Constraints on the implementation:

- **At least two angle levels must be held out.** With one level, `y_angle` is
  constant in test and `r2_angle` degenerates exactly as Finding 2 describes.
- **All load levels stay in both splits**, which is automatic when grouping by
  angle and is what keeps `r2_load` meaningful.
- **Seeded** — the same seed selects the same held-out levels, so NFR-2 holds.
- The signature `split_matrix(df, test_size=0.2, seed=0)` is unchanged, so
  `training_worker.py`, `test_signal.py`, `test_performance.py`, and
  `test_iteration_worker.py` need no edit.

Expected effect on reported numbers: small. That is the honest prediction from
Finding 1, and the plan verifies it rather than asserting it.

## Change 2 — per-target metrics in `core/diagnostics.py`

`metrics` gains keys and loses none, because `r2_test` is read by
`main_window.py:612`, `training_report_dialog.py:71`, and `attempt_table.py:44`,
and appears in every stored `run_meta.json`.

| Key | Status |
|---|---|
| `r2_train`, `r2_test` | unchanged (aggregate, uniform-average across outputs) |
| `mae_angle`, `mae_load`, `rmse_angle`, `rmse_load` | unchanged |
| `n_rows`, `n_train`, `n_test` | unchanged |
| `r2_angle`, `r2_load` | **new** — per target |
| `max_err_angle`, `max_err_load` | **new** |

Angular error uses the wrap-safe difference:

```
error = atan2(sin(θ_pred − θ_true), cos(θ_pred − θ_true))
```

On the 30–150° envelope this is numerically identical to plain subtraction. It is
adopted anyway because it costs nothing and stops the metric from silently
becoming wrong the first time an engineer types an envelope that crosses 360°.

### Load interpolation — a measured characteristic, deliberately not a metric

Finding 3 (MAE load 1.19 kN → 3.84 kN under load-grouping) is **recorded here and
in `CLAUDE.md`, not computed at runtime.** Producing it needs five grouped
refits, measured at 2.4–2.6 s on the default grid — roughly doubling a training
run, and growing with the grid.

The reason not to pay that per attempt: while `generate_strain()` is a fixed
stub, this degradation is a property of the generator and the model architecture,
not of any individual run. Recomputing it every training would report the same
number every time. It becomes worth automating at M5, when real bench data varies
per run and the figure can actually move.

**Known limitation, therefore:** predictions at load values *between* the swept
increments carry roughly three times the error the reported `mae_load` suggests.
The reported figure is measured at load levels the model has seen.

## Change 3 — the baseline gate goes per-target

`workers/training_worker.py:149` currently reads:

```python
beats = metrics["r2_test"] > baseline["r2_test"]
```

That aggregate is precisely the number that hides the failure the reference
document calls most common — a model that recovers load well and angle poorly.
Load is nearly free on this data (R² 0.998); angle is the hard target. A model
can therefore pass this gate while being useless.

It becomes: beat the mean predictor on **both** targets. `baseline_scores()`
gains `r2_angle` and `r2_load` alongside its existing keys.

Consequence, accepted: some runs that pass today will start failing. That is the
gate working.

## Change 4 — search budget, parameter ceiling, tiers, ranges

### Parameter ceiling

The document's validation layer rejects any neural configuration whose trainable
parameter count exceeds ten times the training sample count. Measured against the
default envelope (78 rows → 62 training samples → a 620-parameter ceiling):

| | Trainable params | Ratio to ceiling |
|---|---|---|
| `HybridMLPCNN` (fixed architecture) | **7,178** | 11.6× over |
| `SklearnPlaceholder` at `(128, 64)` | 9,794 | 15.8× over |
| `SklearnPlaceholder` at default `(64, 32)` | **2,850** | 4.6× over |
| `SklearnPlaceholder` at smallest `(32, 16)` | 914 | 1.5× over |

**Every configuration the app offers exceeds the ceiling on the default
envelope**, including the smallest one. The rule is a heuristic for i.i.d.
tabular data; this matrix is a smooth deterministic function plus 2% noise, a far
easier target, and Finding 1 shows no memorisation.

Two structural facts constrain how it can be applied:

- For `hybrid-mlp-cnn` the architecture is **fixed** — `lr`, `batch_size`, and
  `weight_decay` do not change the parameter count. The ceiling can never
  discriminate between that tier's configurations, only reject all of them.
- On the default 78-row grid the ceiling is 620 and the cheapest configuration
  available anywhere is 914, so a naive filter would reject the entire search
  space and the tuner would have nothing to run.

The ceiling only begins to discriminate on a denser grid:

| Grid rows | Training rows | Ceiling | Configurations that fit |
|---|---|---|---|
| 78 (default) | 62 | 620 | none |
| 187 | 149 | 1,490 | sklearn `(32, 16)` |
| 280 | 224 | 2,240 | sklearn `(32, 16)` |
| 651 | 520 | 5,200 | sklearn `(32, 16)`, `(64, 32)` |

Therefore:

- **Preferred in the tuner, not mandated.** `quick_tune` skips over-budget
  configurations **only when at least one configuration in the tier's space fits**.
  When none fit, enforcement is disabled for that search and the advisory carries
  the message instead. Without this rule the tuner deadlocks on the app's own
  default envelope.
- **Advisory in manual training** — an amber, non-blocking line in the model
  panel, mirroring the existing R2 small-grid advisory.

### Budget scaled to rows

`TUNE_CONFIGS = 12` becomes a function of matrix row count, per the document's
section 10 table: `< 100 → 15`, `100–500 → 30`, `500–2000 → 50`, `> 2000 → 80`.
On the default envelope this is 15, barely a change; it matters once an engineer
densifies the grid, which the document identifies as the most effective way to
make neural models viable.

### Parameter tiers

`HyperparamSpec` gains `tier: int = 1`. `SEARCH_SPACES` filters to tier 1 by
default; an "Extended search" checkbox under Auto-tune includes tier 2.

| Model tier | Searched today | Tier 1 only |
|---|---|---|
| `hybrid-mlp-cnn` | `lr`, `batch_size`, `weight_decay` — 3 dims | `lr`, `batch_size` — 2 dims |
| `sklearn-placeholder` | `hidden_layer_sizes`, `learning_rate_init`, `alpha` — 3 dims | `hidden_layer_sizes`, `learning_rate_init` — 2 dims |

The budget argument carries this: with 15 configurations of which 4 are TPE's
random startup, 11 guided draws across 3 dimensions models almost nothing.
Dropping to 2 roughly doubles effective search density. Tier-2 parameters remain
hand-settable in the form — they are simply not searched.

Consequence, accepted: Auto-tune proposals become narrower. A run that previously
stumbled onto a good `weight_decay` will now leave it at its default.

### Range corrections

| Parameter | From | To | Reason |
|---|---|---|---|
| `lr` (hybrid) | 1e-4 → 1e-1 | 1e-4 → **1e-2** | The document places Adam's destabilisation point on standardised inputs at 1e-2. The current space runs a decade past it, so the ladder can burn rungs on known-bad configurations |
| `lr` default (hybrid) | 1e-2 | **1e-3** | The old default sat exactly on the new ceiling. A default at the boundary of "known unstable" is a bad default regardless of where the boundary is |
| `batch_size` | 16, 32, 64, 128 | **8**, 16, 32, 64 | At 62 training rows, 128 is a single full-batch step — the top choice is degenerate on the app's own default grid |
| `weight_decay` | 1e-6 → 1e-2 log | same, **plus a reachable exact zero** | The search cannot currently conclude "no L2 needed" |

## Out of scope

- **`generate_strain()` is untouched.** SEAM #1 does not move.
- **No Cartesian encoding**, no `core/encoding.py`, no codec wrapper, no
  run-level encoding switch. Deferred to M5 with the linear models.
- **No new model tiers.** Linear Regression, Ridge, PCR, standalone MLP,
  standalone CNN, and KAN are all M5. No `efficient_kan` dependency.
- **No Cross-validate UI**, no `cv.json`, no three-scheme table.
- **`PATIENCE` stays 20.** `optimizer` stays Adam.
- **The tuner keeps its single held-out split.** No k-fold inside the ladder.
- **`SG_GRID_SHAPE` stays `(2, 5)`.** The document's warning that convolution
  requires physically ordered gauge channels is correct and currently
  unsatisfiable — there is no gauge map until M5. Recorded here so it is not
  rediscovered later.
