# PCR hyperparameter tuning — design

**Date:** 2026-08-01
**Status:** approved, ready for an implementation plan
**Supersedes nothing.** Extends `2026-07-31-tuning-search-space-design.md` (the
Tuning toggle) and `2026-07-29-pcr-model-tier-design.md` (the PCR tier).

## The problem

The Tuning toggle turns the hyperparameter form into a search space, but it is
invisible on the default tier. Two reasons, and both have to go:

1. **PCR has one hyperparameter, and its own fit already sweeps it.**
   `n_components` is swept 1..n_max on every train, scored on grouped folds, and
   the best kept. A search over that space would re-find the same answer more
   slowly. There is nothing to tune.
2. **`is_iterative("pcr")` is False**, and that one predicate hides the toggle,
   the Run-search button, `searchable_specs`, and `quick_tune`. Even a widened
   space would be unreachable.

So this is two pieces of work: give PCR a space worth searching, and let the
search machinery reach a tier that has no epoch loop.

The accuracy case for the first is recorded in `CLAUDE.md`: past k=2 the
cross-validated surface is flat, k=10 is full rank and scores no better than
k=2. **The limit is the linear head, not PCA truncation.** A search that varies
only `n_components` cannot move it; a search that varies the head might.

## Decisions

| Question | Decision |
|---|---|
| What does PCR's space contain? | Seven parameters: components, head, alpha, gamma, scaler, whiten, poly degree |
| How is the budget spent? | Flat TPE, one full grouped-CV score per configuration. No ladder. |
| Outer search vs inner sweep? | The search pins `k`; the inner sweep stands down. That is the existing pinned path. |
| Manual form? | All seven rows, defaults reproducing today's model exactly |
| Predicate? | New `is_searchable(tier)`; `is_iterative` keeps its exact current meaning |
| Kernel head? | Included; `n_params` reports `n_train` for it |

## 1. The model — PCR gains a real hyperparameter space

`PCRRegressor` becomes a configurable pipeline instead of a fixed one:

```
[scaler] -> [PolynomialFeatures(degree)] -> PCA(k, whiten) -> [head]
```

### Schema

`HYPERPARAM_SCHEMA["pcr"]`, defaults chosen so an unmodified form reproduces
today's model exactly:

| Parameter | Kind | Default | Search space | Tier |
|---|---|---|---|---|
| `n_components` | choice | `"auto"` | 1..10 (**`auto` excluded**) | 1 |
| `head` | choice | `linear` | linear / ridge / kernel-ridge | 1 |
| `alpha` | log_float | 1e-3 | 1e-4..1e2 — ridge and kernel-ridge only | 1 |
| `gamma` | log_float | 0.1 | 1e-3..1e1 — kernel-ridge only | 2 |
| `scaler` | choice | `standard` | standard / robust / minmax | 2 |
| `whiten` | choice | `False` | False / True | 2 |
| `poly_degree` | choice | `1` | 1 / 2 | 2 |

Tier 1 parameters start ticked in the tuning form; tier 2 are opt-in. That is
the existing `spec.tier` mechanism, unchanged.

### `search_exclude` — a new `HyperparamSpec` field

`n_components="auto"` means *run the inner sweep*, which is precisely what a
search must not do: the outer search pins `k`, and a configuration that drew
`"auto"` would silently re-choose it, so TPE would be told a score for a `k` it
did not select.

`search_exclude=("auto",)` on the spec keeps the sentinel available manually and
out of every search space. `searchable_specs` and `search_specs` filter it from
`spec.choices` before the space reaches `suggest_config`; `narrow` rejects it in
a choice subset for the same reason.

A declared field rather than a rule about sentinel values, because the schema is
where this belongs — and because `hyperparams.py` importing `model_pcr.AUTO`
would invert the dependency direction the schema deliberately keeps.

### `depends_on` — a second new field

`alpha` is meaningless for a linear head; `gamma` for anything but kernel ridge.
Declared once as `depends_on=("head", ("ridge", "kernel-ridge"))`, one field
serves two consumers:

- **`suggest_config`** skips the draw and takes the spec default when the parent
  does not call for it. Without this, two configurations differing only in a
  dead `alpha` are distinct trials to TPE and both burn a slot — roughly a third
  of a 15-configuration budget spent on duplicates.
- **The manual form** disables the row, so it never reads as a live setting.

In tuning mode the **tick** is what greys, not the range editors, so a dead
dimension cannot be searched.

**When the parent is itself searched**, the dependent parameter cannot be
greyed — some configurations will call for it and some will not — so the tick
stays live and `suggest_config` decides per trial. When the parent is *not*
searched, the panel resolves it against the parent's fixed value: with `head`
pinned to `linear`, the `alpha` tick greys off. Both cases reduce to one rule —
**a dependent parameter is offered whenever any reachable parent value calls for
it** — and `suggest_config` is the single place that decides per-configuration.

**Epoch-parameter exclusion.** `searchable_specs` and `search_specs` currently
drop the epoch parameter via `TIER_ROLES[tier]["epochs"]`, which would raise a
`KeyError` for PCR. Both look the key up only when `is_iterative(tier)` and
exclude nothing otherwise: a closed-form tier has no epoch parameter to drop.

### `whiten` is a documented no-op for the linear head

Whitening is a linear reparametrisation of the PCA scores, and
`LinearRegression` is invariant to it. It only bites where there is a penalty
(ridge) or a distance (the RBF kernel).

It deliberately gets **no `depends_on`**: unlike `alpha` it is harmless and
costs one extra binary dimension only when the engineer opts into tier 2. The
honest statement is a docstring, not a dependency.

### Ripples in the arithmetic

**`component_ceiling`** hard-codes `N_FEATURES = 10`, which the implementation
renames `MAX_COMPONENTS` to say what it is. It deliberately does **not** follow
the expanded feature count: with `poly_degree=2` there are 65 features, and
sweeping to 65 would make every closed-form fit six times longer for components
the flat CV surface cannot rank. The cap binds first; the feature count does not
reach it.

**`n_params`** gains an optional `n_train` and a per-head branch:

- linear / ridge: `n_features * k + k * 2 + 2`, with `n_features` expanded by
  the polynomial degree.
- kernel-ridge: `n_train` — one dual coefficient per training row. This is
  honest rather than exact-in-the-same-units, and it makes the advisory fire
  exactly when it should: a kernel model on a small grid is precisely the
  over-parameterised case the ceiling exists to flag.

**Consequence worth naming.** On the default grid (78 rows, 62 training) the
ceiling is 620. `poly_degree=2` at `k=10` costs 672, and the cheapest
configuration (k=1, linear, degree 1) costs 14. So `budget_applies` is **True
for PCR** — the first tier for which it is — and `quick_tune`'s parameter filter
goes live, pruning exactly the over-wide corner without any risk of the deadlock
`budget_applies` exists to prevent.

### `fixed` — non-searched values reach the search

`depends_on` resolves `alpha` against the current `head`. When `head` is not
itself searched, its value lives in the panel's editor, which `suggest_config`
never sees — so an engineer who pins `head = ridge` and searches only `alpha`
would get a winner recorded as `head = linear`.

A `fixed` dict threads from `ModelPanel.fixed_values()` through the worker into
`quick_tune`, which merges it under the winner before validation. This also
fixes the same latent loss on the hybrid tier, where an unticked parameter has
always been replaced by the schema default rather than the engineer's value.

### Accuracy: a hypothesis, not a promise

The documented bottleneck is linearity, so kernel ridge and the degree-2
expansion are the two knobs that can move the recorded 16.5 degree angle MAE.
Whether they do is empirical. The implementation records one measurement (see
section 4); this document asserts nothing about the outcome in advance.

## 2. The search — flat TPE reaches a closed-form tier

### What already works

`quick_tune`'s trial body needs no change for PCR. With `n_components` pinned,
`PCRRegressor.fit()` computes `val_loss = self._cv_loss(...)` — the grouped-CV
scaled MSE — and reports it as its single `EpochUpdate`. `quick_tune` already
scores a trial as `min(update.loss for update in history)`.

**One `fit` call is one cross-validated configuration score.** The scoring
criterion is therefore not something this design adds; it is what falls out, and
it is the same yardstick — variance-normalised per target, grouped by angle
level — that PCR's own sweep selects on. Search and fit ranking models by
different criteria would be a defect; they cannot here.

### The three genuine differences

**One rung, not three.** `ladder(n_configs, tier)` returns
`((n_configs, None),)` for a closed-form tier, where `None` means "no epoch
budget to inject". Successive halving over millisecond fits would buy nothing
while adding a second, noisier promotion criterion. TPE still asks and tells one
configuration at a time, so each draw sees the previous scores.

**No `epoch_key` injection.** Guarded by `epochs is not None`, so one loop body
serves both tiers.

**Cancellation between configurations** rather than between epochs.
`should_stop` is already checked after each trial, and PCR's fits are
milliseconds, so Stop stays responsive without touching the epoch callback.

### The predicate split

`is_iterative(tier)` currently gates six things at once. Searchable and
iterative are no longer the same property, so each call site moves to the one it
actually meant:

| Site | Predicate |
|---|---|
| Tuning toggle visibility, `btn_tune` | `is_searchable` |
| `searchable_specs`, `search_specs`, `quick_tune` guard | `is_searchable` |
| Cost probe unit, `suggest_next`, `progress_unit` | `is_iterative` — unchanged |

`is_iterative` keeps its exact current definition (`tier in TIER_ROLES`) and its
exact current meaning: *this tier trains by epochs*.

`is_searchable(tier)` is defined as membership in an explicit
`SEARCHABLE_TIERS = frozenset({PCR_TIER, HYBRID_TIER})`, validating the tier
through `specs_for` first so an unknown one raises as it does everywhere else.
An explicit table rather than deriving it from `searchable_specs` being
non-empty, which would be circular — `searchable_specs` guards on this
predicate. Both tiers are searchable today; the set exists so a future
single-parameter tier can opt out without the predicate lying about why.

`CLOSED_FORM_NOTE` in `model_panel.py` is **deleted**. It said PCR sweeps all
components on every train so no search is needed, which is no longer true.

### Cost estimate

`probe_rate` becomes tier-aware. For a closed-form tier it times one pinned-`k`
fit — which includes its five folds — and emits seconds **per configuration**.
The estimate is then `configs * sec_per_config`; there is no `* folds` factor,
because the cross-validation lives inside the fit.

On the default grid that is roughly `15 * 40 ms` ~ 0.6 s, comfortably under
`WARN_SECONDS = 60`, so PCR never arms the confirming second click. The arming
machinery stays: 80 configurations against a 2000-row grid is a different story.

### Two renames, and their cost

- `TuningResult.epoch_units` -> `units_run`, with a new `search_unit(tier)`
  returning `"epoch"` or `"config"` so the Studio's summary line reads
  `18 epochs` or `15 configs` correctly.
- `TrialRecord.epochs` / `epochs_run` **stay** — renaming them would churn the
  hybrid path for no gain. They carry `0` for PCR, and `format_trial` drops its
  `(N ep)` suffix when they are zero.

Existing tests reference `epoch_units` and are updated.

### Not built

The verdict banner's plateau-to-tune route. `assess_component_sweep` always
returns `"converged"`, so PCR has no plateau to advise from and `suggest_next`
correctly returns `None`. **The toggle is the only entrance to a search on this
tier.**

## 3. UI and persistence

### The panel

`_build_form` and `_add_range_row` are already schema-driven, so seven PCR rows
render with no new widget code. Four adjustments:

**Dependent rows.** `_refresh_dependencies()` greys `alpha` and `gamma` when
`head` does not call for them, hooked to the same `currentIndexChanged` that
already drives the parameter advisory.

**Rail height.** Seven manual rows fit the 280 px rail. Tuning mode does not:
seven two-line range rows plus the Configs field plus the button overflow, so
the form host goes inside a `QScrollArea`. Contained to `model_panel.py`; the
rail width is unchanged and the attempt table's `_fit_columns` is untouched.

**Ticks.** `spec.tier` already decides the default: `n_components`, `head` and
`alpha` start ticked; the tier-2 three do not. The engineer's own ticks survive
a rebuild in `_ticked`, as before.

**Estimate label** now paints for PCR, in place of the deleted note.

### A guard `can_search` lacks today

`narrow(spec, choices=())` already raises "choose at least one value", but
nothing checks it before the click, so a ticked parameter with every choice
unticked reports its error only after the search is requested. PCR is
choice-heavy — four of seven — so `can_search` gains that check and the button
disables with a reason instead. The NFR-4 field naming (`{name}_choices`) is
already in place.

### Persistence

`run_meta.json` needs no schema change. `search_space` and `configs` are already
recorded on tuned attempts, and `space_to_dict` already handles both choice and
range specs.

The attempt table renders one parameter per line, so a PCR row grows from one
line to seven. `add()` already calls `resizeRowsToContents()` and `_fit_columns`
already gives the column its natural width, so both handle it.

**Backward compatibility.** `validate_hyperparams` fills missing keys from
defaults, and the defaults reproduce today's model, so a `run_meta.json` written
before this change reloads as the same model it recorded.

## 4. Testing

Core first, per TDD.

**Schema** (`tests/test_hyperparams.py`)
- Defaults reproduce today's pipeline exactly.
- `depends_on` skips the draw in `suggest_config` and yields the spec default.
- `"auto"` never appears in a space returned by `searchable_specs` or
  `search_specs`, and `narrow` rejects it in a choice subset.
- `n_params` counts the kernel head as `n_train` and the poly-expanded feature
  block correctly.

**Model** (`tests/test_model_pcr.py`)
- Every head / scaler / whiten / degree combination fits and predicts on the
  default grid.
- `component_ceiling` stays capped at `MAX_COMPONENTS = 10`. It deliberately
  does **not** follow the expanded feature count: with `poly_degree=2` there
  are 65 features, and following that would make the sweep six times longer
  for components the flat CV surface cannot rank.
- A pinned `k` above what the rows support still clamps rather than raises.

**Tuning** (`tests/test_tuning.py`)
- `quick_tune` on PCR runs exactly `n_configs` trials in one rung.
- Every returned configuration passes `validate_hyperparams`.
- `should_stop` cancels between configurations.
- The same seed reproduces the same winner (NFR-2).
- The parameter ceiling prunes the degree-2 / k=10 corner without deadlocking.

**UI** (pytest-qt)
- The toggle renders range rows for PCR.
- Dependent rows grey with the head selection.
- `can_search` is False when a ticked choice parameter has nothing selected.
- `_on_tuned` closes the toggle and lands all seven values in value editors.

**One measurement, recorded in `CLAUDE.md` on completion:** tuned PCR against
default PCR on the standard 78-row grid — angle MAE and load MAE, across seeds.

**No test pins a particular winning configuration.** The cross-validated surface
is flatter than its own fold noise (the 2026-07-30 audit measured +/-52..94
against a best mean of 213..314), so a pinned winner would be a test of the fold
shuffle. The assertable properties are that the search completes, that its
winner validates, and that it is reproducible under a seed.

## Out of scope

Three items are open from the 2026-07-30 selection-hygiene audit. None is made
better or worse by this work, and none is addressed here:

- per-target `n_components`;
- the argmin sitting on a surface flatter than its own fold noise;
- the Studio's attempt history letting a test-set score choose among attempts.

Also unchanged: the hybrid tier's ladder, the strain stub (PRD M5), and the
`LOAD_REF` interpolation limitation.
