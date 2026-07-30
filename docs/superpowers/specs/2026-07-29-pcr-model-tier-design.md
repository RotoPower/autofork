# Principal Component Regression replaces the sklearn placeholder tier — design

**Date:** 2026-07-29
**Status:** approved, ready for planning
**Touches:** `autofork/core/model.py`, `autofork/core/model_pcr.py` (new),
`autofork/core/hyperparams.py`, `autofork/core/training.py`,
`autofork/core/tuning.py`, `autofork/workers/training_worker.py`,
`autofork/ui/widgets/training_studio/{dialog,model_panel,live_chart,verdict_banner}.py`

## Problem

The default model tier is `sklearn-placeholder`: `StandardScaler → MLPRegressor`
with four hyperparameters, a chunked warm-start epoch loop, and 2,850 trainable
parameters against a 78-row matrix. It is to be replaced by Principal Component
Regression — `StandardScaler → PCA → LinearRegression` — which has exactly one
hyperparameter, 38 parameters at its expected setting, and a closed-form fit.

Closed form is the difficulty. The Training Studio is built end to end on an
epoch loop: `EpochUpdate` per epoch, a live loss curve, patience-based early
stopping, a convergence verdict phrased in epochs, an Auto-tune ladder that
spends a budget measured in epoch-units, and a `TIER_ROLES` table that promises
every tier has a learning rate and an epoch count. PCR has none of those. The
design's real work is deciding what those surfaces show for a model that fits in
one step.

## Measured baseline

PCR against the current tier on the default envelope (angle 30–150 inc 10, load
0–100 inc 20 → 78 rows), grouped holdout, seed 42, 60 train / 18 test rows:

| | r² angle | MAE angle | r² load | MAE load |
|---|---|---|---|---|
| PCR k=1 | −0.009 | 36.2° | +0.9957 | 1.76 kN |
| PCR k=2 | +0.696 | 16.5° | +0.9979 | 1.22 kN |
| PCR k=3 | +0.692 | 16.5° | +0.9997 | 0.40 kN |
| PCR k=10 | +0.683 | 17.0° | +0.9999 | 0.23 kN |
| `sklearn-placeholder` | +0.847 | 9.6° | +0.9988 | 0.97 kN |

Three findings this design is built on.

**PCR clears the baseline gate on both targets** — the gate `training_worker.py`
applies (beat the mean predictor on angle *and* load, not on aggregate r²) passes
comfortably from k=2 upward.

**PCR is a downgrade on angle and an upgrade on load.** Angular error roughly
doubles, because recovering angle from `sin(θ + φ_k)` readings is nonlinear and
PCR's head is linear. Load error at k=3 is less than half the MLP's. This is
accepted, not overlooked.

**The reference document's remedy does not apply here.** Its known-limitation
note attributes a load-good/angle-poor result to PCA truncating a low-variance
angular direction, and proposes `PLSRegression`, which selects components using
the targets. The measurement rules that mechanism out: k=10 is full rank — no
truncation at all, equivalent to plain OLS on the scaled gauges — and scores no
better than k=2. The ceiling is the linear head, not the component selection, so
PLS would not recover it. Anything better needs a nonlinear model; the hybrid
tier remains available for that.

The document's underfitting prediction holds exactly: k=1 cannot separate load
from angle. Its "expect the optimum at 2–4" does not survive contact with this
data, and the implementation must not assume it. The test-set optimum *plateau*
begins at k=2, but it is a plateau, not a peak — r² angle moves only from +0.696
to +0.683 across k=2..10. Cross-validated, the spread between the best and worst
of k=2..10 is 4–12%, so **which** k wins moves with the fold shuffle: measured
winners span k=3..8 across seeds, on both the full grid and the training split.
k=1 costs 3.0–3.7× the best loss at every seed.

Two consequences, both load-bearing. Selection quality barely matters here — any
k ≥ 2 lands within a percent or two of the best achievable angle error. And no
test may pin a particular k; the assertable property is that k=1 is rejected.

## Decisions

Five choices were settled during design, each closing off a reasonable
alternative.

1. **The component sweep is the progress axis.** `fit()` evaluates
   `k = 1..N_MAX` and reports one point per k, so stage 3's chart plots
   validation MSE against component count — the exact diagnostic the reference
   document describes, obtained for free because ten PCR fits are instantaneous.
   The alternative, a single fit at a hand-set k emitting one chart point, keeps
   more invariants intact but leaves a degenerate one-marker plot and pushes the
   ten-point grid out to an Auto-tune round trip.
2. **Auto-tune is disabled on the PCR tier**, not reimplemented with Optuna's
   `GridSampler`. With the sweep inside every train there is nothing left for a
   search to find. `core/tuning.py`, the ladder, the cost estimate and the
   parameter ceiling stay exactly as they are and keep serving the hybrid tier.
3. **Folds group by angle level.** The reference document specifies plain
   `KFold`; this deviates for the reason recorded in the 2026-07-28 grid-aware
   evaluation spec. On a factorial grid a random fold leaves a held-out point's
   immediate neighbours in training, so it would select k on grid reproduction
   rather than on interpolation.
4. **One predicate, not scattered tier checks.** `is_iterative(tier)` is defined
   as `tier in TIER_ROLES`; PCR simply gets no `TIER_ROLES` entry, and every
   epoch-shaped feature keys off the predicate.
5. **`n_components` is a combo box, not a typed integer.** It cannot be
   half-typed, and `ModelPanel._current_values()` reads choice editors only, so a
   combo keeps the parameter advisory live.

## The model

New file `autofork/core/model_pcr.py`, mirroring `model_hybrid.py`.

```python
PCR_TIER = "pcr"
MODEL_TYPE = "PCR"
N_FEATURES = 10          # SG1..SG10
CV_FOLDS = 5
AUTO = "auto"

class PCRRegressor:
    def __init__(self, seed: int = 0, n_components=AUTO, **_): ...
    def fit(self, X, y, on_epoch: EpochCallback | None = None) -> None: ...
    def predict(self, X) -> np.ndarray: ...
    def save(self, folder) -> None: ...
    @classmethod
    def load(cls, folder) -> "PCRRegressor": ...
```

The estimator is `Pipeline([("scaler", StandardScaler()), ("pca", PCA(k)),
("lr", LinearRegression())])`. The scaler sits **inside** the pipeline for both
reasons the reference document gives: PCA ranks components by variance, so
unscaled gauges let one high-variance channel dominate the first component; and
inside the pipeline it refits per fold, so validation statistics never leak into
training.

`predict` returns `np.atleast_2d(...)` of shape `(n, 2)`, matching the other
tiers.

### The component ceiling

```python
N_MAX = min(n_train - 1, N_FEATURES)
```

evaluated at fit time, where `n_train` is the rows the fit sees. The `− 1`
accounts for mean-centring. Inside a fold the ceiling is recomputed against that
fold's own training portion, so a fold never asks PCA for more components than it
can extract.

`n_components` pinned above `N_MAX` is **clamped, not rejected**: the schema
cannot know the row count, so a hard error would fire on a value the form
presented as legal. The clamp is reported in the verdict reason.

### The sweep

`fit(X, y, on_epoch)`:

- With `n_components="auto"` (the default), evaluate `k = 1..N_MAX` in order.
  For each k emit
  `EpochUpdate(epoch=k, train_loss=<in-sample MSE>, val_loss=<mean CV MSE>, lr=0.0)`.
  Keep the k with the lowest `val_loss`; ties resolve to the smaller k, which is
  the cheaper model. Refit the pipeline on all training rows at that k and record
  `self.n_components_`.
- With `n_components` pinned to an integer, clamp to `N_MAX` and emit that single
  point.
- `on_epoch` returning `False` aborts the sweep immediately and keeps the best k
  reached so far, so the Studio's Stop button behaves as it does on the other
  tiers.
- `lr=0.0` because the dataclass field is required and PCR has no learning rate.
  Nothing reads it for this tier.

`train_loss` is the in-sample MSE of a full-data fit at that k; `val_loss` is the
mean fold MSE. Both are raw-unit MSE over `[angle, load]` jointly, matching the
other tiers, which means angle in degrees dominates the sum — appropriate here,
since angle is the hard target and the one the selection should serve.

### Folds

Grouped by angle level, 5 folds, capped at the number of distinct angle levels
present. `y[:, 0]` is the angle, so the grouping key is available inside `fit`
without changing the `Regressor` signature. Below two angle levels there is
nothing to group; the fit falls back to a plain `KFold`, and below `CV_FOLDS + 1`
rows it falls back to in-sample MSE with `val_loss=None`, matching
`split_validation`'s existing behaviour on tiny inputs.

## Schema

`HYPERPARAM_SCHEMA` gains one tier with one entry and loses `SKLEARN_TIER`
entirely:

```python
PCR_TIER: (
    HyperparamSpec(
        "n_components", "Components", "choice", "auto",
        choices=("auto", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
        help="Principal components retained. 'auto' sweeps 1..N and keeps the "
             "best; N is capped by the training rows.",
    ),
),
```

`TIER_ROLES` gains no PCR entry — that absence *is* the closed-form marker.
`SKLEARN_TIER` and its `TIER_ROLES` row are deleted.

`n_params("pcr", hp)` returns `N_FEATURES * k + k * N_OUTPUTS + N_OUTPUTS` — the
PCA loadings plus the regression coefficients and intercepts, 38 at k=3. Under
`"auto"` the count is taken at `N_FEATURES`, the worst case the sweep can reach.
The parameter advisory therefore stays silent on every realistic matrix, which is
the honest headline of this change: 38 parameters against a 620 ceiling where the
MLP wanted 2,850.

## Closed-form tiers across the plumbing

`is_iterative(tier: str) -> bool` and `progress_unit(tier: str) -> str` live in
`hyperparams.py` beside `TIER_ROLES`. `progress_unit` returns `"epoch"` for
iterative tiers and `"component"` otherwise.

| Site | Change |
|---|---|
| `training_worker.probe_rate` | Returns early on a non-iterative tier — nothing to time, and no estimate is shown. |
| `dialog._on_finished` | Skips `model_panel.set_rate(...)`, else a PCR attempt feeds a seconds-per-*component* figure into the hybrid tier's cost estimate. |
| `ModelPanel` | Hides Auto-tune, the extended checkbox and the estimate row on a non-iterative tier, showing instead: *"PCR sweeps all components on every train — no search needed."* |
| `dialog` tune wiring | The verdict banner's Auto-tune route is already gated on `plateau`, which PCR never returns; no extra gate needed. |
| `tuning.search_specs`, `tuning.quick_tune` | Raise `ValueError` on a non-iterative tier rather than fail obscurely inside `TIER_ROLES[tier]["epochs"]`. |
| `LiveLossChart` | Gains `set_progress_unit(word)`; the x-label and the "waiting for the first …" message use it. |
| `VerdictBanner.set_verdict` | Takes the unit word for its `stopped at <unit> N` line. |

`AttemptRecord.epochs_run` keeps its name and holds the component count for PCR
attempts. Renaming it would rewrite the `run_meta.json` key that every existing
run carries, for a field the attempt table does not display.

### One knock-on inside the tuner

`tuning._min_params` branches on a `hidden_layer_sizes` spec to find the cheapest
configuration in a tier's search space. That branch existed for the sklearn tier
alone; with it gone the function reduces to `n_params(tier, {})`, and the branch
is deleted rather than left as dead code.

The behaviour it fed does not change. `HybridMLPCNN` carries 7,178 fixed
parameters, so `budget_applies("hybrid-mlp-cnn", n)` stays `False` below 718
training rows — the ceiling filter remains disabled on every realistic grid, and
the model panel's advisory carries the message, exactly as the 2026-07-28 spec
intends. The two `budget_applies` assertions in `test_tuning.py` are retargeted
to that 718-row threshold rather than to the sklearn tier's 62/149.

## The verdict

`assess_convergence` is wrong for a sweep, in two specific ways. Its divergence
rule fires when the final loss exceeds 1.5× the best, which for a sweep means
"the curve rose past its optimum" and would be reported as *"the step size is too
large"*. And a `plateau` state routes through `suggest_next` to a learning-rate
adjustment PCR has no field for, so `TIER_ROLES[tier]["lr"]` would raise.

New function in `core/training.py`:

```python
def assess_component_sweep(
    history, chosen_k: int, n_max: int, beats_baseline: bool, clamped: bool = False
) -> ConvergenceVerdict
```

It always returns state `"converged"`, so `suggest_next` returns `None`: no
hyperparameter retry makes sense when the model has one knob and the sweep
already tried every setting of it. `stopped_epoch` is `chosen_k`. The reason
carries the finding:

- optimum below the ceiling → `"Best fit at 2 of 10 components."`
- optimum at the ceiling → `"Best at all 10 components — PCA compression is not helping here."`
- pinned and clamped → `"Pinned to 10 components, capped at 6 by the training rows."`

No new `VerdictState`, so `theme.BADGE_STATES`, the banner's `_TONE` map and
`_TUNABLE_STATES` are untouched. The baseline gate is unchanged and still
evaluated per target.

## Registry and naming

`core/model.py` keeps the `Regressor` protocol, `split_matrix`, `MIN_TEST_LEVELS`,
the registry and `make_regressor`. `SklearnPlaceholder`, `MODEL_TIER`,
`MODEL_TYPE` and `CHUNK_EPOCHS` are deleted from it.

```python
MODEL_TIERS = {
    PCR_TIER: PCRRegressor,      # "pcr" — default
    HYBRID_TIER: HybridMLPCNN,   # "hybrid-mlp-cnn"
}
```

PCR is first, so it is the combo's default. `TIER_LABELS` gains
`"pcr": "PCR (Principal Component Regression)"` and loses the placeholder entry.

Nothing in the app calls `Regressor.load` — `model.joblib` is written and never
read back — so deleting the class breaks no live path. Existing
`runs/*/model.joblib` files become unloadable; existing `run_meta.json` files
keep displaying their recorded `sklearn-placeholder` tier string as data.

The rename removes a standing ambiguity. "Placeholder" belongs to the strain
stub, never to the model, and the permanent R1 banner keeps saying so.

## Testing

Existing tests carrying the tier name: `test_model.py`, `test_signal.py`,
`test_hyperparams.py`, `test_tuning.py`, `test_iteration_worker.py`,
`test_training_studio.py`, `test_training_studio_widgets.py`. Each is retargeted
at `pcr` or, where the case is specifically about a searched multi-parameter
space, at `hybrid-mlp-cnn`.

New coverage:

| Behaviour | Assertion |
|---|---|
| Sweep length | `auto` on a 60-row train set emits exactly 10 points, `epoch` running 1..10 |
| Ceiling | 6 training rows emit 5 points, not 10 |
| Selection | The chosen k is the argmin of `val_loss`, ties to the smaller k |
| Underfitting | k=1 is never chosen on the default grid, at any seed, and costs ≥ 2× the best loss — the one assertable fact about which k wins |
| Stop | `on_epoch` returning `False` at k=3 leaves a fitted model at the best k ≤ 3 |
| Pinned | `n_components=4` emits one point; `n_components=10` on 7 training rows clamps to 6 and reports it |
| Folds | Fold assignment groups whole angle levels; no level spans two folds |
| Determinism | Two fits at the same seed give identical predictions (NFR-2) |
| Round trip | `save`/`load` reproduces predictions |
| Params | `n_params("pcr", {"n_components": 3}) == 38`; `"auto"` returns the k=10 count |
| Gating | `is_iterative("pcr")` is `False`; `probe_rate` emits no rate; `quick_tune("pcr", ...)` raises `ValueError` |
| Verdict | Optimum, ceiling and clamped cases produce their three distinct reasons, all state `"converged"` |
| Signal floor | `test_signal.py` pins r² angle ≥ 0.60 and r² load ≥ 0.99 on the default grid |

The signal floors are set below the measured 0.696 / 0.9979 to leave room for
seed variation without letting a genuine regression through.

## Out of scope

- `PLSRegression`, Ridge, or any third sklearn tier. The measurement shows
  component selection is not what limits angle here, so a targets-aware
  decomposition would not move the number.
- Improving angular recovery. That needs a nonlinear model or real bench data
  (PRD M5); the hybrid tier already exists for the former.
- Migrating existing `runs/` folders. Old runs stay readable as records; their
  saved model artifacts were never loadable by the app anyway.
