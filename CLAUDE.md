# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

F1–F4 core implemented (branch merged 2026-07-22). PySide6 native-Qt app with a
pure-Python science core, off-thread worker, and file-based per-run persistence.
765 tests are collected (2026-12-04; the "280" this line carried was long stale). See `docs/superpowers/specs/2026-07-22-autofork-design.md` (design)
and `docs/superpowers/plans/2026-07-22-autofork-f1-f4-core.md` (implementation plan).

Polish pass (2026-07-25): per-field input validation incl. non-finite rejection
(NFR-4), non-blocking small-grid advisory (R2), permanent PLACEHOLDER banner (R1
— **removed 2026-08-10**, see the UI copy cleanup below).
See `docs/superpowers/specs/2026-07-25-input-robustness-and-placeholder-ux-design.md`.

3D matrix cloud (2026-07-25): matplotlib Axes3D view (angle × load × chosen strain
channel) with the recommendation highlighted — PRD §10 row A / M6
(**replaced 2026-08-10** by the 3D front fork rig, see below). Lived in its own
non-modal window (`MatrixCloudDialog`), opened via the "3D Cloud →" button on the
recommendation hero (enabled once a matrix exists). Row B (PyVista fork mesh) remains
deferred (no CAD asset). See `docs/superpowers/specs/2026-07-25-3d-matrix-cloud-design.md`.

Training core (2026-07-26): `generate_strain()` is now a synthetic strain rosette
(angle and load both drive the readings), so the matrix carries learnable signal —
measured R² test moved from −0.75 to +0.95. Every tier reports progress through
an `on_epoch` callback; the *iterative* ones additionally share one validation
split, patience, and convergence verdict (`core/training.py` — the closed-form
PCR tier shares none of those, see below). Hyperparameters are declared per tier in
`core/hyperparams.py`. The hybrid tier trains in mini-batches (16.8 s → 2.3 s).
Phases A–B of `docs/superpowers/specs/2026-07-26-training-studio-design.md`.

Training Studio (2026-07-26): step 2 opens a non-modal cockpit window
(`TrainingStudioDialog`) running the workflow — model & hyperparameters →
training → evaluation — with a live loss curve, a Stop button, a
convergence verdict with baseline gate, and per-run attempt history in
`run_meta.json`. The strip is **status, not navigation**, so `STAGES` reads as
noun phrases; choosing the tier and setting its hyperparameters are one panel and
one decision, so they are one stage (three, not the original four). Stage 1 ticks
on a matrix arriving, not on the window opening — the panel always holds valid
defaults, so a tick at construction told the engineer nothing. Index
`stage_badges` off `len(STAGES)`, never a literal.

Auto-tune (2026-07-26, spec phase D): `core/tuning.py` runs a budgeted search —
Optuna's TPE sampler choosing configurations, our successive-halving ladder
spending the budget (12 configs × 25 epochs → 4 × 50 → 2 × 100 ≈ 700
epoch-units). Reached from the hyperparameter panel or from the verdict banner's
plateau advice; it fills stage 2 and reports its top configurations, then the
engineer presses Train, so the attempt is recorded with `source: "tuned"`. The
cost estimate multiplies the 700 epoch-units by a seconds-per-epoch measured on
this machine (a 5-epoch probe before the first attempt, that attempt afterwards);
only above 60 s does the row turn amber and ask for a confirming second click.
Optuna is driven through **ask-and-tell** — never `study.optimize()`, never a
pruner — so the epoch budget stays deterministic (NFR-2), knowable in advance for
the estimate, and cancellable through `on_epoch`.

Preload floor (2026-07-27): every term of `shape` used to carry `load_ratio` and
the noise was multiplicative, so `load = 0` collapsed a row to exact zero — on the
default envelope, 13 of 78 rows sharing one feature vector while carrying 13
different angle labels. `shape` now blends in an angle-dependent preload,
`preload + (1 - preload) * applied` with `PRELOAD_FRAC = 0.15`. The blend form (not
addition) is load-bearing: it keeps `shape` exactly 1.0 at the reference point, so
`SG_k ≈ target_k` still holds. `validate_target()` now also rejects a zero gauge
target, which produced an all-zero *column*. Angle at `load = 0` is still weakly
recoverable (MAE ~28°) because the preload is small next to readings at 100 kN;
closing that needs `LOAD_REF`, deliberately out of scope. See
`docs/superpowers/specs/2026-07-27-zero-strain-rows-design.md`.

Grid-aware evaluation (2026-07-28): `split_matrix` now holds out whole angle
levels (grouped holdout, seeded) instead of drawing rows at random — a random
split on a factorial grid leaves a held-out point's neighbours in training and
scores grid reproduction rather than interpolation. Grouping is by angle, never
load: with 6 load levels, load-grouping leaves `y_load` constant in most folds
and its R² degenerate. `diagnostics.compute_diagnostics()` gained per-target keys
`r2_angle`, `r2_load`, `max_err_angle`, `max_err_load` (aggregate `r2_test` kept —
three UI sites and every `run_meta.json` read it); angular error uses the
wrap-safe `atan2(sin Δ, cos Δ)` form. The baseline gate in `training_worker.py`
now requires beating the mean predictor on **both** targets, not aggregate R² —
load is nearly free (R² ~0.999) so an aggregate gate passed a model that learned
only load. **Known limitation:** predictions at load values *between* the swept
increments carry roughly 3× the reported `mae_load` (measured 1.19→3.84 kN under
load-grouping); the reported figure is at load levels the model has seen. Recorded
here, not computed per-run — while `generate_strain()` is a fixed stub the figure
cannot move. See
`docs/superpowers/specs/2026-07-28-grid-aware-evaluation-and-search-budget-design.md`.

Search budget and tiers (2026-07-28): Auto-tune now spends its budget on fewer
dimensions and scales to the data. `HyperparamSpec` carries a `tier` (1 = always
searched, 2 = secondary); `search_specs(tier, extended)` varies tier 1 only by
default — on ~15 configs, of which 4 are TPE's random startup, every extra
dimension thins the guided draws — and an "Extended search" checkbox opts into
tier 2 (`alpha`, `weight_decay`). `configs_for_rows(n)` scales the screening budget
15→30→50→80 by matrix size. `n_params(tier, hp)` powers a **parameter ceiling**
(`PARAMS_PER_ROW = 10`): in `quick_tune` it fails over-parameterised trials so TPE
avoids them, and the model panel shows a non-blocking amber advisory. The ceiling
is a **preference, never a mandate** — `budget_applies` disables the tuner filter
when no configuration in the tier's space fits (the default 78-row case: ceiling
620, cheapest config 914), else the search would deadlock on the app's own
defaults; the panel advisory carries the message instead. For `hybrid-mlp-cnn`
`_Net` was fixed-architecture so the count was constant — it advised and never
discriminated (no longer true; see 2026-08-06). Range fixes: `lr` ceiling 1e-1→1e-2 (Adam instability), `batch_size`
(16,32,64,128)→(8,16,32,64) for small grids, `weight_decay` reaches exact 0.0 via a
separate on/off branch in `suggest_config`. Optuna stays ask-and-tell, no pruner
(the epoch budget must be knowable in advance and cancellable). See
`docs/superpowers/specs/2026-07-28-grid-aware-evaluation-and-search-budget-design.md`.

Studio width and attempt history (2026-07-29): the Studio opened at a fixed
980×700, leaving the attempt table ~654 px where it needed ~990 — five of its six
columns sat at Qt's ~100 px default, so even `sklearn-placeholder` truncated, and
the joined hyperparameter string wanted 548 px alone. The dialog now sizes to
`min(1320, avail−40) × min(860, avail−60)` (the `main_window.py` clamp), and the
hyperparameters cell renders **one parameter per line**. The newline form is what makes
it fit; the width is what stops it crowding. Rows go from ~30 px to 79 px, and
letting stretch alone divide the height left the loss curve 163 px tall — axis
labels, ticks and legend cost a fixed ~110 px whatever the height, so the plot
area collapsed. `LiveLossChart` therefore sets a **minimum height** from its own
`figsize` (260 px); the 1 : 2 stretch now only distributes surplus. **Accepted
cost:** 2–3 attempts visible where ~10 were, and the table scrolls — a scrolling
table is still usable, a squeezed plot is not.
`add()` must call `resizeRowsToContents()`: Qt does not
grow a row for embedded newlines, and rows carry explicit heights that shift on
insert, so resizing row 0 alone would silently break.
Columns are `#, Model, Hyperparameters, R² test, MAE, RMSE, Verdict, Used`, with
`MAE`/`RMSE` carrying both targets on their own labelled line (`angle = 8.42°`
over `load = 1.19 kN`) and `—` for attempts predating those metrics. Widths are
**computed, not delegated**: `_fit_columns()` gives each column its natural width
plus an equal share of the
surplus (26 px each at 1320 px), because handing the surplus to one stretched
section made that column gape while the rest stayed cramped. It needs a
reentrancy guard — setting widths adds or drops a scrollbar, which resizes the
viewport, which lands back in `_fit_columns`. Address columns through the
`HYPERPARAMS`/`USED` constants, never a literal index; the order has moved once
already and broke two tests pinned to column 5. See
`docs/superpowers/specs/2026-07-29-training-studio-width-design.md`.

PCR replaces the sklearn placeholder (2026-07-29): the default tier is now
`pcr` — `StandardScaler → PCA → LinearRegression`, 38 parameters at its usual
setting against the MLP's 2,850. It fits in **one closed-form step**, so it has
no epoch loop: `fit()` sweeps `n_components = 1..min(n_train − 1, 10)` and
reports one `EpochUpdate` per candidate, and the Studio's chart plots
**components, not epochs**. Selection is by MSE over folds that group whole
angle levels — a random fold would rank component counts on grid reproduction,
the same leak `split_matrix` fixes. Every epoch-shaped surface keys off one
predicate, `is_iterative(tier)`, defined as `tier in TIER_ROLES`: PCR declares
no roles, so the cost probe, Auto-tune, the extended-search checkbox and
`suggest_next` all stand down for it, and `quick_tune`/`search_specs` raise
rather than fail obscurely. The verdict comes from `assess_component_sweep`,
never `assess_convergence` — the latter reads a sweep rising past its optimum
as "the step size is too large". **Accepted cost:** angle MAE roughly doubles
(9.6° → 16.5° on the default grid) while load MAE more than halves
(0.97 → 0.40 kN). Adding components does not recover it — k=10 is full rank
and scores no better than k=2 — so the limit is the linear head, not PCA
truncation, and `PLSRegression` would not help. **Never pin a test to a
particular `n_components`:** past k=2 the cross-validated surface is flat
(4–12% spread over k=2..10) and the winner moves with the fold shuffle,
measured across k=3..8 by seed. The assertable property is that k=1 loses, by
3.0–3.7×. See
`docs/superpowers/specs/2026-07-29-pcr-model-tier-design.md`.

PCR selection hygiene (2026-07-30): two ways the component sweep could pick `k`
for the wrong reason. **In-sample fallback:** a load-only sweep at a fixed
inclination gives `angle_folds` one level and nothing to group, and the old
fallback was the in-sample MSE — which for nested PCA subspaces never rises with
`k`, so it crowned `n_max` every time (verified: 21 rows, `k=10` of 10 at every
seed), choosing complexity by the one criterion that cannot penalise it.
`selection_folds()` now falls back to random `row_folds()`; random is sound
*because* there is one level, since the neighbour leak grouping exists to prevent
needs two. Below `CV_FOLDS + 1` rows the in-sample path remains, and remains
unreachable through the app (`MIN_ROWS = 10` in `training_worker.py`).
**Unit-dependent criterion:** the loss averaged raw squared error across both
target columns, mixing degrees² with kN², so the target with the larger numeric
range decided `k` — angle by accident today, and load if an engineer ever entered
newtons (measured: same matrix, same seed, `k=3` in kN against `k=10` in N).
`target_scales()` divides each target by its own variance; a constant column
scales by 1.0 rather than dividing by zero. Scales come from the **full training
set, once** — per-fold scales would make the folds incommensurable. The
normalised value is also what `EpochUpdate` reports, deliberately: the Studio's
curve must bottom out at the `k` the model keeps, and a test pins the chosen `k`
to the argmin of the *emitted* `val_loss`. On the default grid `k` is unchanged
(4, 8, 5, 5, 4 by seed), so the accuracy figures above still hold — this buys
unit-independence, not accuracy. Still open from the same audit, both entangled
with per-target `k`: the argmin sits on a surface flatter than its own fold noise
(±52–94 against a best mean of 213–314, which is why no test may pin a
particular `k`), and the Studio's attempt history lets a test-set score choose
among attempts.

Engineer-defined search space (2026-07-31): the **Tuning toggle** turns the
hyperparameter form into a search space — a checkbox per searchable parameter, a
range or choice subset each, and an explicit configuration count. The machinery
needed almost nothing: `suggest_config` reads `spec.low`/`high`/`choices` and
never consults the schema, so a **narrowed `HyperparamSpec` is already a search
space** (`narrow()` in `core/hyperparams.py`, on `dataclasses.replace` because
the schema instances are frozen module-level singletons). Ranges may only
**narrow** the schema: `quick_tune` ends by passing its winner through
`validate_hyperparams`, so a wider search could propose a configuration that then
fails validation, and the bounds encode findings (`lr` is capped at 1e-2 because
Adam went unstable above it). `search_specs(tier)` is now the *default* space
(tier 1) and `searchable_specs(tier)` the full list the panel renders; `spec.tier`
survives as the default tick, and "Extended search" is deleted — it was a coarse
proxy for exactly that tick. Three ordering rules are load-bearing: `_on_tuned` closes the toggle **before** filling the form
(while it is open the searched parameters carry range editors and the value
fields do not exist); `_start_tuning` validates **before** entering the training
state, so a rejected range leaves the dialog idle rather than wedged; and the
engineer's ticks live in `_ticked`, not in the checkboxes, which the toggle
deletes. A **closed toggle means the tier default**, the same thing
`quick_tune(specs=None)` means — returning an empty tuple would ask the ladder to
vary nothing. Configs is bounded 5..80: below five, every TPE draw is random
startup (`TPE_STARTUP_TRIALS = 4`) and the search is a random search wearing a
Bayesian label. **Bug fixed in passing:** `configs_for_rows()` had never run from
the UI — `dialog.py` pinned `tune_configs` to the constant 12 and the worker only
row-scaled when that value was falsy, so the documented 15/30/50/80 budget was
dead from the day it was written. The Configs field defaults to it, which is why
the Studio tests now set the field explicitly: an 80-row fixture would otherwise
run 22 trials. `run_meta.json` records `search_space` and `configs` on a tuned
attempt only. See
`docs/superpowers/specs/2026-07-31-tuning-search-space-design.md`.

PCR is tunable (2026-08-01): the default tier gained a real search space, so the
Tuning toggle is no longer hidden on it. `PCRRegressor` is now a configurable
pipeline — `[scaler] → [poly] → PCA(k, whiten) → [head]` — with seven
hyperparameters whose **defaults reproduce the previous fixed pipeline exactly**,
so a `run_meta.json` written before this change reloads as the same model.
`head` is the point: `CLAUDE.md` already recorded that k=10 scores no better
than k=2, so the limit was the linear head, not PCA truncation, and
`kernel-ridge` plus `poly_degree=2` are the two knobs that can move it.
**Measured:** angle MAE 15.31° → 8.92° (0.58×) and load MAE 0.48 → 0.48 kN
(0.99×) across five seeds on the default grid. `poly_degree=2` won at every
seed; the head did not settle (linear ×2, ridge ×2, kernel-ridge ×1), which is
the flat-surface finding again and the reason no test pins a winner.

Two `HyperparamSpec` fields carry it. `search_exclude=("auto",)` keeps the sweep
sentinel out of every search space — a configuration drawing `"auto"` would
re-run the inner sweep and hand TPE a score for a `k` it did not choose.
`depends_on=("head", (...))` declares that `alpha` and `gamma` belong to
specific heads: `suggest_config` holds them at their defaults otherwise, because
two models differing only in a value neither reads are not two trials, and on a
15-configuration budget that is a third of the search spent on duplicates. **The
parent must be declared before its dependent** — `suggest_config` resolves the
parent from the config it has built so far, and a test pins that ordering.

`is_iterative` no longer means "searchable". It keeps its exact definition
(`tier in TIER_ROLES`, i.e. trains by epochs) and still gates the cost probe's
unit, `suggest_next` and `progress_unit`; a new `is_searchable` gates the
toggle, `searchable_specs`, `search_specs` and `quick_tune`. **`searchable_specs`
used to raise for PCR** — it looked up `TIER_ROLES[tier]["epochs"]`
unconditionally — which is why the toggle could not simply be un-hidden.

`quick_tune` runs **one flat TPE rung** for a closed-form tier rather than the
25/50/100 ladder. The trial body needed no change: with `n_components` pinned,
one `PCRRegressor.fit()` reports the grouped-CV scaled MSE it selects on, so
**one fit is one cross-validated configuration score** and search and fit rank
models by the same yardstick. Halving would buy no wall clock over millisecond
fits while promoting on a fold score the 2026-07-30 audit measured as too noisy
to rank on. `TuningResult.epoch_units` is now `units_run`, with
`search_unit(tier)` naming it; `TrialRecord.epochs*` stay and carry 0.

`quick_tune` gained `fixed`: the parameters the engineer set but did not tick,
merged under the winner before validation. Without it a pinned `head = ridge`
came back as the schema default — a latent loss on the hybrid tier too, fixed
here. The parameter ceiling **goes live for the first time** on this tier
(`budget_applies("pcr", 62)` is True: 122 params against a 620 ceiling), and
prunes exactly the `poly_degree=2` at `k=10` corner at 672.

`MAX_COMPONENTS = 10` names the sweep cap that used to hide inside
`N_FEATURES`. `component_ceiling` deliberately does **not** follow the
polynomial expansion to 65 features: that would make the sweep six times longer
for components the flat CV surface cannot rank. An unticked searchable parameter
keeps an ordinary value editor, which is what makes `fixed_values()` readable at
all. `CLOSED_FORM_NOTE` is deleted; it said no search was needed. See
`docs/superpowers/specs/2026-08-01-pcr-hyperparameter-tuning-design.md`.

The tuning form fits the rail (2026-08-02): the PCR search space arrived needing
469 px of form against 250 px of rail, so it scrolled — and worse, silently
clipped. Measured, not guessed, and it was **two independent failures**.
*Horizontal:* `n_components` offers ten choices, which on one `QHBoxLayout` line
measure 460 px against a 252 px viewport — and the form's horizontal scrollbar is
deliberately off, so choices 6-10 were not offscreen but **unreachable**. A
ticked choice parameter now spans its own row with the boxes indented beneath in
`_FlowLayout`, the minimal wrapping layout Qt does not ship. Its two size methods
must differ: `sizeHint` sums the widths (one line if width were free) because Qt
asks `heightForWidth` at the *preferred* width, and `minimumSize` returns the
widest single item, because a wrapping layout always fits one column and
reporting the sum would re-impose the very 460 px floor. The host `QWidget` also
needs `sizePolicy().setHeightForWidth(True)` — a widget does not forward its
layout's `heightForWidth` without it, and the form then gives a wrapped row one
line's height and lets it overlap what follows. *Vertical:* every searchable
parameter cost two rows whether ticked or not; an unticked one is now a single
ordinary row with a checkbox in the label column, and a ticked *range* keeps that
one-row shape (its two fields take `QSizePolicy.Ignored` and a 60 px floor, since
a `QLineEdit`'s ~124 px content hint floored the row at 280 px and was what
switched the horizontal scrollbar on). Train/Stop went side by side, Configs and
"Run search" onto one line, and `dialog.py`'s trailing `rail.addStretch(1)` moved
onto the panel — a spacer hoarded surplus the form was the only thing able to use.
**Bug fixed in passing:** `_build_form` drained with `takeAt(0)`, which removes
the item but leaves the row, so rebuilds accumulated empty rows (measured 7 → 17 →
24 → 34 → 41 → 51 → 58 over six toggles) each still billing vertical spacing.
`takeRow(0)` plus `deleteLater` on `labelItem`/`fieldItem`; `deleteLater`, not
`delete`, because a tick rebuilds the form from inside the emitting checkbox's own
signal. Verified across both tiers × {toggle off, default ticks, all ticked, none
ticked}: at the default 860 px nothing scrolls and no row exceeds the viewport
width. Below ~700 px of dialog height PCR scrolls again — which is what the
`QScrollArea` is now for, a fallback rather than the normal state.

**A ticked range takes two lines after all (2026-08-09).** The one-row shape
above held while the widest label was PCR's; the hybrid tier's are longer, and
beside its tick a range row measured **271 px against the 252 px viewport** — a
~129 px label, two 60 px fields and their separator — so it was clipped 19 px
(286 px and 34 px before the tick was folded into the row). The suppressed
horizontal scrollbar is what turned that into the reported defect: the `high`
bound was **unreachable**, not merely offscreen. There is no field width that
fixes it — `0.0001` alone is 55 px, and the label plus two bounds do not share
one line at 252 px. A ticked range now spans its tick and indents the bounds
beneath, exactly the choice row's shape; each field goes from ~50 px to ~117 px.
**Accepted cost:** 13 default ticks cost ~13 more lines, so the form scrolls
further vertically — a visible scrollbar beats a hidden one. Verified across
both tiers × {default ticks, all ticked}: `horizontalScrollBar().maximum() == 0`
and every bound has ≥59 px of slack. **The test must build the real
`TrainingStudioDialog`, `show()` it, and apply `build_qss()`** — a standalone
`ModelPanel` takes whatever width it asks for (the 280 px rail exists only in the
dialog) and the unthemed font measures the label 129 px short of what clips;
without all three it passes against the unfixed widget.

The search budget is derived, not typed (2026-08-02): the Configs field is
deleted. It asked the engineer for a number they had no way to choose — answering
it well needed TPE's startup behaviour, how much of a space a given sample count
covers, and the knowledge that its own default (`configs_for_rows`) was scaled to
the *matrix*, so ticking four more parameters did not move it. `configs_for_space`
replaces it: **information content, not dimension count**. Each parameter
contributes `log2(len(choices))`, or `CONT_BITS = 4.0` for a range; the sum is
multiplied by `CONFIGS_PER_BIT = 2.25` and a row multiplier sharing `ROW_BUDGETS`'
own `(100, 500, 2000)` thresholds, then clamped to `MIN_CONFIGS`..`MAX_CONFIGS`
(5..80 — `MIN_CONFIGS` moved here from `model_panel.py`). Bits rather than a
per-dimension budget because ticking `whiten` (2 values) is not the work ticking
`n_components` (10) is; bits price them 1 against 3.3, and a per-dimension formula
overshoots PCR's full space to 56 where ~40 was the target. Not √(space size)
either: PCR's full space square-roots to 96 and saturates the ceiling everywhere.
Measured on the default 78-row grid: PCR default 20, PCR all-ticked 37,
`n_components` alone 7, hybrid default 14.

**A small all-choice space is enumerated, not sampled.** `enumerate_space` returns
every cell when each ticked parameter is a `choice` and the cell count fits the
budget; `quick_tune` draws rung 1 from it and reports `configs = len(cells)`, so
the promised count is the run count. This bypasses Optuna deliberately, and the
reason is `depends_on`, **not** a sampler limitation — measured on Optuna 4.9.0,
`GridSampler` and `BruteForceSampler` both cover every cell exactly once under
ask-and-tell (the `RuntimeError` from `study.stop()` fires on the final `tell`,
after the score is recorded). What rules them out is that a grid must be declared
up front as a flat dict of value lists while `suggest_config` draws
conditionally, so a grid would count `head=linear × alpha=1e-3` and
`head=linear × alpha=1e-2` as two cells when they are one model. That divergence
is latent today — both dependent parameters are `log_float`, so any space
containing one already goes to the sampler — but the condition that makes the
rule dead is `spec.kind`, which a future choice-valued dependent would change.
Enumeration replaces **rung 1 only**; the ladder is untouched, and the cells are
ceiling-filtered before they are counted, or "all 4 combinations" would be a
claim the search does not honour. That filter bites in practice: on an 80-row
matrix `poly_degree=2` is 672 parameters against a 640 ceiling, so a
`whiten`+`poly_degree` space enumerates to 2 cells, not 4 — a test wanting a
clean count should tick `whiten`+`scaler` (6 cells) instead. `panel.configs` is
also only meaningful **before** a search: `_on_tuned` closes the toggle, and a
closed toggle costs the tier default rather than the space just spent.
`configs_for_rows` stays as the worker's `n_configs=0` default (the non-UI path).
**Accepted cost:** no way to run 80 configurations over a small space out of
curiosity; restorable later as an advanced setting whose default is the derived
number. See
`docs/superpowers/specs/2026-08-02-automatic-search-budget-design.md`.

Search results pop out; the one-point curve becomes visible (2026-08-03): two
defects met in the same minute, unrelated in cause. *The report crowded the rail
out:* `_on_tuned` dropped a five-line block into `tune_status`, a word-wrapped
label in the 280 px rail, where it wrapped to nine lines — measured 16 px → 144 px,
taking `ModelPanel` from 514 px to 386 px. The rail has exactly one stretching
child, so every pixel came out of the form the 2026-08-02 width work spent a spec
fitting. `tune_status` now keeps **one line** and the detail moves behind a
`Search results…` button into `SearchResultsDialog` — 900 × 600, non-modal, built
lazily and reused, one row per trial rather than the old top three. Columns come
from `specs_for(tier)` **declaration order, never a union over rows**:
`suggest_config` writes a dependent parameter's key only on the branch that draws
it, so key order genuinely varies between trials of one search. `Rung`/`Epochs`
appear only for an iterative tier. The button and line survive Train and further
Trains — the engineer re-reads the search precisely while judging the attempt that
used it — and `reset()` clears both. **`setData(Qt.EditRole, float)` does not make
a `QTableWidget` column sort numerically**: `QTableWidgetItem.__lt__` compares
DisplayRole, so `NumericItem` overrides `__lt__` against a float in `Qt.UserRole`.
Its fallback compares `text()` and must **never** call `super().__lt__` — that
re-enters the Python override through PySide6's binding and kills the process with
an access violation. No `core/` module changed.

**`Loss` sits before the hyperparameters, at a fixed width.** It shipped last and
stretched, which made it unreadable two ways at once on a full PCR space (11
columns). *Position:* being last, its x depended on how many parameters were
ticked — measured at x=780 in a 584 px viewport, so the number the rows are
**ranked by** was the first to scroll away. *Width:* `stretchLastSection` gave it
the leftover, 76 px against 73 px of text, and `ResizeToContents` fits the values
one search happened to produce — a run of `0.0012` losses sizes the column so the
next run's `1.09648e-04` has 8 px of slack. `_widen_loss` sets that column `Fixed`
at `WIDEST_LOSS` + `LOSS_PADDING` (94 px), stable across searches and tiers.
**`stretchLastSection` does not only stretch.** Once the columns sum past the
viewport it **squeezes** the last section, which is where both the Loss width
above and its sequel came from: moving Loss to the front handed the squeeze to
`Polynomial`, 42 px for a 68 px header, and a `QHeaderView` elides **centred** —
so the header showed its own middle and read `yno`. It is now off, and the window
opens at `min(1200, avail−40)` rather than 900, because a full PCR space is
1147 px and scrolled on the very case the window exists for. Reaching a wide
column by scrolling to it whole beats being shown a squeezed one. (`set_result`
briefly grew the window to its own columns, `_widen_to_fit`, 2026-08-06;
**reverted 2026-08-09** — the hybrid tier's 25 columns need ~3400 px, so it hit
the screen clamp and still scrolled, buying nothing there while opening the
window full-screen-wide everywhere else. The size is a fixed
`min(1200, avail−40)` again.)

**A width assertion must show the dialog first, and dress it in `build_qss()`.**
An unlaid-out table reports a stretched 126 px that collapses to 76 px on screen,
and unthemed the PCR columns sum to 856 px in an 856 px viewport where nothing is
squeezed at all — the theme's larger header font is what pushes them to 1059 px.
Every width test here passed on the *unfixed* widget until each of those was
added, in turn.

*The chart drew nothing after a search:* not caused by searching. A search fills
the form with its winner, which **pins `n_components`**, and `PCRRegressor.fit()`
then evaluates one candidate and emits one `EpochUpdate` (verified: `"auto"` → 10,
`n_components=4` → 1). matplotlib's default `marker='None'` renders a one-element
series as a line with no segments — axes, ticks and legend all draw, the data is
invisible. Setting Components to 4 by hand reproduces it with no search involved.
`live_chart.py` now plots `marker="o"` at or below `MARKER_LIMIT = 30` points, and
`flush()` captions a finished one-point run. The caption keys off `self._unit`, so
only a closed-form tier can reach it — **a future third progress unit needs this
revisited** — and it is worded about what was plotted, not why, because a sweep the
engineer *stopped* after one candidate lands there too. That caption label is the
**second occupant of the 260 px chart floor** the 2026-07-29 width work established,
so it carries explicit size policies: a `FigureCanvasQTAgg` defaults to `Preferred`
(it will not claim surplus) and a word-wrapped `QLabel` to `Minimum` (it will), so
the caption grew with the dialog — 54 px to draw 16 px of text at 320 px, 160 px of
canvas lost at 420 px — while the plot stayed at its hint. `Fixed` on the label plus
`Expanding` on the canvas makes the caption a constant ~22 px strip. A test asserts
the cost at **two** heights, because one height cannot tell a fixed cost from a
proportional one. See
`docs/superpowers/specs/2026-08-03-search-results-window-and-one-point-chart-design.md`.

The hybrid tier becomes searchable (2026-08-06): `HybridMLPCNN` declared four
hyperparameters (`lr`, `epochs`, `batch_size`, `weight_decay`) and hard-coded its
architecture, so Auto-tune could only retune the learning rate of one fixed
network. It now declares **20**, and `_Net` is built from them. Measured on the
default 78-row grid at the schema defaults: angle MAE **11.54° → 5.64°**, load MAE
**1.679 → 0.452 kN** — from the defaults alone, before any search.

**Membership comes from conventional MLP/CNN practice and
`docs/mlp_cnn_hybrid_hyperparameters.md`, never from sweeps on this grid.** The
78-row matrix is a strain *stub*; its seed-to-seed spread is as wide as most of
the effects, so a knob dropped for "measuring worse" here would be an artefact of
the stub written permanently into the schema. Defaults are neutral (dropout 0.0,
no BatchNorm, no pooling, no projection) so that a default run is the plainest
network the space contains and every switch is something the search turns *on*.
Tier 1 (13, always searched): `lr`, `epochs`, `batch_size`, `optimizer`,
`weight_decay`, `n_conv_layers`, `conv_channels`, `kernel_size`, `mlp_n_layers`,
`mlp_units`, `mlp_dropout`, `fusion_hidden`, `fusion_dropout`. Tier 2 (7, ticked
by the engineer): `activation`, `scheduler`, `conv_batchnorm`, `conv_dropout`,
`pooling`, `mlp_batchnorm`, `branch_proj_dim`. Tier 3 stays out of the schema
entirely — `GRAD_CLIP`, `PLATEAU_FACTOR`, `SGD_MOMENTUM`, `MIN_MLP_UNITS`,
`MAX_CONV_CHANNELS` are constants in `model_hybrid.py`.

**Conv2d over a 2×5 grid became Conv1d over 10 positions.** Reshaping ten gauges
into an image asserted an adjacency between SG1 and SG6 that nothing on the bench
supports; the reference document assumes `(batch, 1, 10)` throughout. `padding="same"`
holds the length at 10 for every kernel, so no (kernel, depth) pair can produce a
zero-length tensor and crash a trial. **This breaks loading older hybrid models**:
their `state_dict` holds Conv2d weights with no route into a Conv1d net, so
`load()` fails by name ("retrain it to load it") rather than letting
`load_state_dict` raise a shape error no engineer can act on — the run folder's
matrix, `metrics.json` and `run_meta.json` stay readable. **Open caveat (M5):** the
conv branch assumes the ten channels are ordered by physical position on the fork.
Today that is whatever `generate_strain()` emits, so the inductive bias is assumed,
not established; the column order must be mapped to real gauge positions and fixed
once at load time when bench data arrives.

Three supporting changes. **`merge_defaults(tier, values)`** fills defaults and
rejects unknown keys but does *not* range-check, and it is what the model
constructors call: `quick_tune` hands rung budgets (25, 50 epochs) straight to
`make_regressor`, and those sit below the schema minimum **by design** — a rung is
a screening run, not a trained model. Validating in the constructor broke 11 of 13
hybrid tests before this existed. Range-checking belongs to the panel and the
worker, upstream. **`max_configs(tier)`** — the hybrid space derives 71 configs at
tier 1 and 98 with tier 2 ticked, both over the shared `MAX_CONFIGS = 80`, so
`TIER_MAX_CONFIGS[HYBRID_TIER] = 120` is the smallest cap that stops the clip;
per-tier so PCR's 5..80 contract is untouched. Pass the tier at every
`configs_for_space` call site or the clamp silently reverts. **`suggest_config`
handles `kind == "int"`** (it used to raise): log scale when `high >= 10 * low`,
which is `mlp_units` (16..256) and `epochs` (50..500) but not `n_conv_layers`.
`space_bits` prices an int as `min(CONT_BITS, log2(high - low + 1))`.

`LADDER_EPOCHS` went (25, 50, 100) → **(50, 100, 200)**: 25 epochs cannot
distinguish a converging configuration from a slow one, so rung 1 was promoting on
noise. `n_params` now varies with the architecture and is cached per arch tuple in
`_hybrid_param_counts` — the count is measured off a real `_Net`, not a closed
form, because the padding/pooling/depth combinations are easy to get wrong and a
wrong count silently mis-prunes. `budget_applies` tests the tier's **default**
configuration, not its cheapest: the hybrid floor is now a few hundred parameters
and would clear the 78-row ceiling of 780 while the 9,090-param default does not,
so a cheapest-fits test would switch the filter on and then fail nearly the whole
space. The filter therefore starts biting at 909 training rows, far above any
grid the app produces today.

**Verified:** 288 architecture corners forward-pass with matching parameter
counts; non-default save/load round-trips exactly; a real search ran 12 configs /
18 trials / 806 epoch-units in 17.5 s with a winner that validates.

Attempt history scrolls by pixel (2026-08-08): the table sat at Qt's default
`ScrollPerItem`, which quantises the scroll range to whole rows — so a row taller
than the viewport has a range of **zero** and the bottom of it is unreachable.
The hybrid tier made that the normal case: 20 hyperparameters at one per line is a
281 px row against the 187–296 px viewport the Studio gives the table. Measured at
187 px: per-item `maximum() = 0` with 94 px unreachable, per-pixel `maximum() = 94`
with none. Horizontal likewise — 1260 px of columns jumped one whole column at a
time. Both axes are now `ScrollPerPixel`. **A test asserting this must `show()` the
widget and apply `build_qss()`**: unlaid-out, the table reports a viewport the row
fits inside and the assertion passes against the unfixed widget (verified — it
fails `0 > 0` on the pre-fix code only once both are present). **Accepted cost:**
the wheel no longer snaps to row boundaries, so a row can sit half-visible; a
half-visible row you can finish scrolling beats a whole row you cannot reach.

The Use button names the attempt it adopts (2026-08-09): "Use this model" sat in
the footer meaning the most recent attempt, and nothing on screen said which one
that was — the engineer reported it as discomfort rather than a wrong result,
which is what an invisible referent feels like. `AttemptTable` was also
`NoSelection`, so an earlier attempt could be read and not chosen, and the
history exists to make exactly that comparison. The table is now the selector
(`SingleSelection` + `SelectRows`, signal `attempt_selected`), the footer button
reads `Use attempt #2 · hybrid-mlp-cnn · R² 0.883`, and the verdict banner
follows the selection using **that attempt's** tier for `progress_unit`, never
the panel's. No `core/` module changed.

`TrainingStudioDialog` keeps `_outcomes`/`_records` keyed by attempt number
instead of one overwritten `_last_outcome`; ten outcomes stay under a megabyte
(PCR is 38 parameters, the hybrid net ~9k floats, plus test-split arrays) and
`reset()` drops them with their matrix. **`last_attempt_record` is renamed
`selected_attempt_record`** — left alone it would have recorded attempt #4 as
chosen while the engineer adopted #2, so the run folder disagreed with memory.
Deleted, not aliased.

Three ordering rules. `add()` **selects row 0 explicitly**: Qt carries an
existing selection down with its row on insert, correct about the model and
wrong about intent. `_on_finished` fills `_records[n]` **before** calling
`attempts.add()`, because `add` selects, which reaches `_on_attempt_selected`,
which reads `_records` — that handler is what now fills the banner and the
button. `mark_chosen()` must call `_fit_columns()`: the `Used` column was sized
for an empty cell and `✓ IN USE` is far wider, the same clipping the
`Polynomial` header hit. Selection background (`#DBEAFE`, from the theme) means
"being looked at"; `IN_USE` text means "being used" — independent states, so
they may not share a channel.

The button carries three other states: `Use this model` disabled with no
attempts, `✓ Attempt #2 in use` disabled once adopted, and
`⚠ Use attempt #2 · below baseline` enabled and amber when
`verdict.beats_baseline` is false — **warns, never blocks**, and drops the tier
and R² there because a good number beside a warning softens it. Amber is a local
stylesheet, not `amber_style()` (which builds a bordered advisory box), and the
normal path **clears** the stylesheet or it shadows `QPushButton#Primary`
permanently. Disabling after adoption also closed a duplicate: `_on_use` reaches
`main_window`'s `append_attempt`, so two clicks wrote the same attempt twice.
Adopting #2, then #3, then #2 again slipped past that guard, so
`append_attempt` is now **keyed by attempt number** — replace, not append.

The loss curve is **not** replayed (that would mean storing every epoch series,
and the curve does not inform adoption). `LiveLossChart.set_viewing(n)` captions
it `Showing attempt #4 · selected attempt #2` instead. That caption label now
has **two writers** — the one-point sweep note and this one, both true at once
when a pinned-`k` attempt is not the selected one — so `_refresh_caption` joins
the notes in one place and neither writer sets the caption directly.

UI copy cleanup (2026-08-10): two kinds of text served the spec rather than the
engineer, and both are gone. **Requirement ids** left four panel titles
(`Envelope · F1` and its three siblings are now plain nouns). **The PLACEHOLDER
warning** appeared six times in one workflow — two banners of near-identical
wording, three amber pills, one metric-card caption, three of them citing
`PRD M5` — and is **removed entirely**, widgets and all, at the user's explicit
decision after being told what it guards. Nothing on screen now distinguishes a
synthetic result from a measured one; `generate_strain()` is still an invented
rosette, so a high R² still describes that formula rather than a real fork. That
is a deliberate accepted risk, not an oversight, and it ends when bench data
lands (M5).

Three consequences worth knowing. `amber_style()` in `ui/theme.py` is **deleted**
— design review assumed the small-grid (R2) and parameter-ceiling advisories
shared it, but both set `color: COLORS['amber']` on a plain `Eyebrow` label, so
the two banners were its only callers. `MetricCard.set_placeholder()` is deleted
too; it had **no production caller** and was already dead. And three offending
strings were built at *runtime*, so a sweep of `QLabel(...)` literals missed
them: the `Model adopted (metrics are PLACEHOLDER)` status and both hero pills
(`✓ In envelope · snapped · placeholder`). `matrix_subtitle` keeps its widget —
`_on_matrix_ready` refills it with that run's row count and id — and loses only
its opening text, which listed the columns the header shows anyway.

Every removal frees **height only**, so the computed-width machinery
(`_fit_columns`, the fixed Loss column, `_FlowLayout`, the 260 px chart floor)
is untouched. `PLACEHOLDER_NOTE` still goes into `metrics.json`: it is not UI,
and older run folders carry it, so dropping it would split two generations of
runs over something nobody sees. One test replaces the two deleted ones — it
walks every `QLabel` of all five windows against
`PLACEHOLDER|PRD|NFR|· F[1-4]`, so a relapse is caught wherever it lands. See
`docs/superpowers/specs/2026-08-10-ui-copy-cleanup-design.md`.

The 3D window shows the machine, not the data (2026-08-10): the matrix cloud
scatter is **replaced** by a schematic of the rig itself posed at the
recommendation — the fork/actuator arm rotated to α against a dashed reference
line, the actuator rod extended with load. `fork_rig_3d.py` supersedes
`matrix_cloud_3d.py` (deleted, not aliased; `rig`/`rig_dialog`/`btn_rig`
replace the `cloud` attributes). The scene is parametric boxes and cylinders —
no CAD asset, no new dependency — and `build_rig(alpha_deg, stroke_frac)` is
the seam a real mesh would replace. The widget consumes the **envelope and the
recommendation, never the matrix**: `_on_matrix_ready` pushes the same
`_read_envelope()` it stores with the run, because reading the form at render
time would pose the rig for edits made after Generate. Before Predict it shows
α = `angle_min` at stroke 0 with a "Run Predict" note; after, the **snapped**
`rec.angle` ("set the machine like this", so the settable value).

Three load-bearing details. **Stroke maps `rec.load` over `0..load_max`**, not
min..max — mapped from min, a recommendation at exactly `load_min` would show
an unloaded machine; `load_max <= 0` (single load level 0) guards to 0. Stroke
is displacement, not force, on a real bench, so the `kN` text label beside the
actuator is what keeps the rod length from being read as a displacement value —
do not drop it. And the pose tests measure the **mean of a part's vertices**:
every moving part is symmetric about the arm axis (cylinder rings, centred cap
fans, axis-centred boxes), so the vertex mean sits *on* the axis and its
`atan2` back to `PIVOT` equals α exactly — asymmetric geometry added to a
moving part breaks those tests by design, not by accident. Fork reach equals
the pivot height, so a 90° pose grazes the bed instead of stabbing through it.
**Accepted cost:** matplotlib's painter's algorithm depth-sorts per polygon and
can mis-order faces where solids meet at some view angles; camera presets
(Isometric / "Side (α view)" — the reference photo — / Top) replace the SG
channel combo, and `set_box_aspect` from the geometry extents is what keeps α
visually true. See
`docs/superpowers/specs/2026-08-10-3d-front-fork-rig-design.md`.

Matrix import (2026-08-10): the Matrix panel gains an `Import…` button beside
Export — enabled from app start, since import is how the first matrix can
arrive. One general path: any CSV/XLSX whose columns carry `angle`, `load`,
`SG1..SG10` (case-insensitive, trimmed; extras ignored and reported; first
sheet only) becomes the active matrix, so the app's own exports round-trip.
Parsing is pure (`core/matrix_import.py`) and runs off-thread
(`IterationWorker.import_matrix`), which emits `import_ready` **without
touching worker state** — adoption happens only after the modal
`ImportPreviewDialog` is accepted, through `adopt_matrix`, so a cancelled
preview leaves the active matrix and model alone. The envelope is **derived
from the file** (exact min/max; increment = median spacing between
gap-clustered centres, `CLUSTER_REL_TOL = 0.005` of span — clustering informs
the guess and nothing else) and the six fields are editable in the preview;
the accepted values fill the main form so `_read_envelope()`, the row estimate
and the rig stay consistent with the run. **Values are stored exactly as
read** (user decision over cluster-and-snap): jitter, rows below
`MIN_TRAIN_ROWS` (pinned equal to `training_worker.MIN_ROWS` by a test — core
cannot import the Qt worker), fewer than 4 angle levels, and non-uniform
spacing produce warnings, never modification. Cell errors collect in one pass
naming the spreadsheet row (header = row 1) and column;
`format_error_report` caps the joined message at 10 lines. `run_meta.json`
gains `source` (`{"kind": "generated"}` default, `{"kind": "imported", "file":
…}` on import; older runs lack the key and stay readable); an imported run
stores the form target only if it validates, else `[]` — Predict re-validates
its own form at click time. `parse_envelope_value` moved into
`core/envelope.py` so the preview dialog and `MainWindow._parse_float` share
one implementation. See
`docs/superpowers/specs/2026-08-10-matrix-import-design.md`.

App icon (2026-08-10): the app carries the Rotopower helmet+gear mark —
`autofork/assets/autofork.ico` (16–256 px, built from `build_support/logo.png`, the
original supplied logo). `apply_app_icon()` in `app.py` sets it once on the
`QApplication`, so every top-level window inherits it, and first calls
`SetCurrentProcessExplicitAppUserModelID("Rotopower.AutoFork")` — before any
window exists, or the Windows taskbar groups the app under python.exe and
shows Python's icon.

**The .ico is a faithful resize of the supplied logo and nothing else**
(user's explicit instruction, 2026-08-11: "jangan diganti apapun"). Rebuild it
by resizing `build_support/logo.png` (kept out of the package since 2026-12-05:
no code reads it, and everything under `autofork/` ships in the wheel) to 256/128/64/48/32/24/16 with LANCZOS — no alpha
keying, no crop to content, no re-padding. The first version did all three:
it keyed the white to alpha by luminance, cropped to the mark and padded ~7%,
which read as a cleaner taskbar icon but was **not the mark as supplied**.
The consequences of shipping it as-is are accepted, not overlooked: the white
background shows as a white tile on a dark taskbar, and the logo's own
generous margins leave the mark about half the tile, so it is small at 16 px.

**The icon must be sent twice** (`refresh_taskbar_icon`, 1.2 s after the window
shows). Setting it once is correct at the Win32 level and still loses: the
window reports the mark to `WM_GETICON` while the taskbar button draws the
generic Windows application icon, and it never recovers. The cause is **startup
duration, not anything imported** — bisected to a single variable by taking a
working app and adding `time.sleep(6)` before the first window, which
reproduces it exactly (a run importing `hyperparams` + `tuning` + `theme`
together stays correct; AutoFork's own ~5 s of torch/sklearn/matplotlib imports
is enough to fail). Windows settles the button on a placeholder when the first
window arrives that late and does not re-read the window icon; a second
assignment after the button exists replaces it. Verified end-to-end through
both `pythonw -m autofork` and `poetry run autofork`. Dropping the
AppUserModelID is not the alternative — without it the taskbar shows the
Python file icon regardless of timing.

Windows packaging (2026-08-11): `autofork.spec` builds a PyInstaller **onedir**
bundle, 688 MB (torch 361, Qt 92 after excluding WebEngine and friends).
Onefile was rejected: it unpacks the whole gigabyte to a temp directory on
every launch, on top of the seconds AutoFork already spends importing
torch/sklearn/matplotlib. `upx=False` — UPX corrupts Qt's DLLs. Build with
`AUTOFORK_CONSOLE=1` to keep stderr; the windowed build discards it, and a
missing hidden import is otherwise a silent exit.

**`default_run_root()` branches on `sys.frozen`.** A bundle's install
directory is read-only, so a frozen build writes runs to
`%LOCALAPPDATA%\AutoFork\runs` (`user_data_root()`, spelled out per-platform
rather than via `QStandardPaths`, which reads the app name off a
`QApplication` that tests do not have). Running from source keeps
`<repo>/runs` — NFR-3 documents it and the existing runs are there.

Two defects that exist **only when frozen**, both found by launching the exe,
neither catchable by the suite as it stood.

**The import-order guard defeats itself.** `import_bootstrap` exists because
Shiboken crashes inspecting six's synthetic importer, and it wins by importing
the six/dateutil chain before PySide6. A bundle destroys that ordering:
PyInstaller runs `pyi_rth_pyside6.py` before the program script, so PySide6 is
already loaded when `app.py` line 11 runs and the bootstrap crashes *inside
itself*. Fixed in two parts. `build_support/pyi_rth_preload.py` is a custom
runtime hook — `PyiModuleGraph.analyze_runtime_hooks` prepends custom hooks
ahead of the built-in ones, so it beats the PySide6 hook. It calls a new
`preload_six_consumers()`, deliberately narrower than
`preload_science_dependencies()`: it stops before matplotlib, which must not
be imported until `pyi_rth_mplconfig.py` has isolated `MPLCONFIGDIR`. Measured,
`six.moves` alone is **not** enough (dateutil reaches further in) while
six + dateutil leaves pandas and matplotlib safe to import afterwards.

The second part is the subtle one: **the idempotence guard on
`preload_six_consumers` is load-bearing, not an optimisation.** The hook runs
it, then `app.py` runs it again — and Shiboken wraps `__import__`, so it
re-inspects six's importer every time the `from six.moves import ...`
*statement* executes, even though the modules are already in `sys.modules`.
Caching the module does not help; the statement must not run twice. Adding the
hook without the guard changes nothing about the crash, which is what made
this look like the hook had not run at all.

**scipy.stats will not import from PyInstaller's frozen importer.** Its module
body ends with a `dir()` sweep that deletes its own `_doc_*` temporaries, then
`del obj`; under `pyimod02_importers.exec_module` that raises `NameError: name
'obj' is not defined`, and sklearn imports scipy.stats, so the app dies before
its first window. **Not our configuration** — reproduced with nothing but
`import scipy.stats` in a stock PyInstaller bundle (scipy 1.18.0, PyInstaller
6.22.0). Ruled out along the way: bytecode optimisation level (the module
execs fine at 0, 1 and 2), and bundling damage (the archived code object is
byte-identical to a fresh compile). A tracer shows `f_locals is f_globals`
differing between the frozen and source runs at exactly those lines. The fix
is `module_collection_mode={"scipy.stats": "py"}`, which collects it as real
`.py` files so Python's ordinary file importer runs it. The precise mechanism
is **not** root-caused; the escape hatch is.

**Verified:** the exe launches, the window opens with its title and icon, and
a second launch reaches the window in 9.5 s (the first takes minutes while
matplotlib builds its font cache once — startup, not a hang). **Not verified:**
Generate → Train → Predict has not been exercised inside a bundle, so torch's
runtime behaviour when frozen is still unproven. A build probe for it was
written and abandoned at the user's instruction (2026-08-11) because each
PyInstaller run costs 6–12 minutes on this machine.

`tests/test_app.py` guards the parts that can be guarded from source: the
frozen run-root branch, that `preload_six_consumers()` alone survives PySide6
loading first, that repeating it after PySide6 is a no-op, and that the spec
still registers the runtime hook. **macOS is untouched** — PyInstaller cannot
cross-compile and no part of the app has ever run on a Mac.

The core is a library (2026-12-04): `pip install autofork` now gives external
teams a typed API — `load_matrix`, `generate_matrix`, `train`, `tune`,
`finetune`, `recommend`, `save_model`, `load_model` — in `autofork/api.py`, a
thin layer over `core/` that reimplements nothing. The desktop app and the exe
are meant to behave exactly as before. **The library recommends; the caller's
system acts** — the two scope boundaries below apply to it unchanged. Version
0.2.0, Apache 2.0, user docs at `userdocs/` (the `docs/` folder is internal
and never published). **Those eight signatures are frozen**; change one only
through the deprecation policy in `CHANGELOG.md` (at least one minor version
of `DeprecationWarning`, via `api.deprecated()`), and ask first.

**Installs are layered, and imports follow.** The core needs numpy, pandas,
scipy, scikit-learn, joblib, openpyxl; torch is `[hybrid]`, optuna `[tune]`,
PySide6 + matplotlib `[gui]`. Before this, `core/model.py` imported
`model_hybrid` at the top, so nearly any core import loaded torch. Optional
imports are now inside functions as **literal `import` statements** — never
`importlib.import_module("…")`, which PyInstaller's bytecode scan cannot see —
and a missing one raises `MissingExtraError` naming the extra.
`autofork/__init__.py` exports through PEP 562 `__getattr__`, so `import
autofork` loads nothing, which is also what keeps the six/PySide6 import order
(`import_bootstrap`) intact. **Accepted cost:** plain `poetry install` now
*uninstalls* torch, optuna and Qt; development and the exe build need
`--all-extras`.

**The worker and the library train through one routine.** The validate →
split → fit → diagnose → verdict sequence and the both-target baseline gate
lived only in `TrainingWorker`. They moved to `core/pipeline.py`
(`fit_and_assess`, `assess_fitted`) and `core/training.beats_baseline`; the
worker calls them and keeps its own cancel handling, timing and signals.
`EnvelopeError`, `TargetError`, `HyperparamError` and `MatrixError` now share
the base `AutoForkError` while still being `ValueError`s, so existing `except
ValueError` sites did not move.

**Every matrix is `measured` or `synthetic`, and the flag travels.**
`load_matrix` says measured, `generate_matrix` synthetic; it lands in
`ModelMeta.data_source` and on `Recommendation.synthetic`, and training on
synthetic data emits `SyntheticDataWarning`. This is the library's answer to
the PLACEHOLDER labels the UI dropped on 2026-08-10. `Recommendation` also
gained `out_of_range`: the gauges whose target lies outside that gauge's
training min/max. Snapping is unchanged — the flag is extra information, not a
different result — and `run_meta.json` recommendations gain both keys.

**The data hash is over values at 9 significant digits, not bytes**
(`HASH_DIGITS`). pandas' default CSV parser is not round-trip exact — the same
matrix read from CSV and from XLSX differed by 1 ulp and hashed differently.
Nine digits is far below float64's ~16 and far above any gauge's resolution.

**Fine-tuning is accepted only when it wins.** `finetune` holds out whole
angle levels of the *new* data and keeps the result only if its unit-free
error there (`scaled_mse`) is lower than the base model's **and** it passes the
baseline gate on both targets; otherwise it returns the base model with
`accepted=False` and a message naming the failed condition. PCR has no
weights to continue from, so it refits on base + new rows and raises without
base data. The hybrid tier deep-copies the net, **keeps the base
`x_mean/x_std/y_mean/y_std`**, and trains at `lr × lr_scale` for a quarter of
the base epochs (minimum 20); `fit` and `finetune` share `_run_epochs`, so
`fit` stays bit-identical (NFR-2). `replay_fraction` is the share of the
*fine-tuning set* that is replayed base rows — `round(f/(1−f) × n_new_train)`,
capped at the base size — not a share of the base data. A model fine-tuned
from a synthetic parent **stays flagged synthetic** even on measured new data:
the flag means "some of what this model knows came from a formula", and
`lineage.base_data_source` records which part. Open for the user to overturn.

**Training data rides with a model only on request.** Every model stores the
hash; `save_model(..., include_training_data=True)` also writes
`training_matrix.csv` so a later `finetune` needs no `base_matrix`. Default
off because a model folder that silently carries a customer's bench data is a
leak, and the hash alone proves a supplied `base_matrix` is the right one.
Saving again without the flag **removes** an earlier copy.

**`load_model` reads desktop run folders.** A folder without
`model_meta.json` loads with metadata reconstructed from `run_meta.json`
(`lineage.kind == "reconstructed"`, source measured only when the run was
imported) and a `ModelVersionWarning`. It warns again when major.minor of
scikit-learn (PCR) or torch (hybrid) differs from the saved one. Hybrid weights
load with `weights_only=True`, stated rather than left to torch's default.

**Licence is Apache 2.0** (was MIT). `LICENSE` is the unmodified text — a test
pins its SHA-256 — and the copyright line lives in `NOTICE` as `RotoPower`
(the user's wording; `PT Rotopower` until 2026-12-11, when the user asked for
`RotoPower` everywhere — only the Windows AppUserModelID keeps the old casing). Every tracked `.py` starts with the two-line SPDX
header, also test-enforced, so **a new source file without it fails the
suite**. Both files ship in the wheel, the sdist and the bundle.

**CI exists for the first time.** `ci.yml` runs the full suite on Windows and
Ubuntu × Python 3.12/3.13, plus a core-only job (`pip install .`, no extras)
on `tests/library`. `release.yml` (named `build-windows.yml` until 2026-12-05) on a
`v*` tag additionally attaches the wheel and sdist, and uploads both to PyPI by
Trusted Publishing (job `pypi`, environment `pypi`) — only when the exe build
also succeeded, because a PyPI version number cannot be reused. **The file and
environment names are registered on pypi.org; renaming either breaks the
upload until the publisher there is updated.** **The docs are not deployed from Actions**: Cloudflare
Pages (`autofork-docs`) is connected to the repository, publishes `main` on
every push and previews every other branch (user's choice, 2026-12-04, over
the wrangler deploy this first shipped with — two deployers would have
published the site twice). Its build command is `pip install -r
docs-requirements.txt && zensical build`, output `site`; `docs.yml` runs that
same command on pull requests so a broken build shows there first, and
`docs-requirements.txt` must stay in step with the Poetry `docs` group.
**Accepted cost:** the site follows `main`, not release tags, so it can
describe a change no tagged release has yet. `tests/library`
must therefore never import an extra at module top — a test that needs one
asks with `pytest.importorskip`. The Quickstart's code blocks are executed by
a test, so the page cannot go stale silently.

**Not verified, recorded so nobody assumes otherwise.** The full suite was run
once, after phase 1 (581 passed, 2 h 52 min on this machine); every later
phase was checked with targeted files only, at the user's standing request,
and about 30 Studio search tests plus `tests/test_tuning.py` were not re-run
after the pipeline move. No workflow has run on GitHub. The GUI tests have
never run on Linux — the pixel-width tests are the likely casualties, since
they measure text in whatever font the runner has. The PyInstaller bundle has
not been rebuilt since `--all-extras`, the `model_hybrid` hidden import and the
`LICENSE`/`NOTICE` datas were added. The desktop app was not launched by hand.

A matrix carries its own strain columns (2026-12-11): the first real bench
export arrived as `load_angle, target_load, la1_max, la1_min, … la6_min` — 66
rows, 6 gauges, a cycle max and min each — and the library refused it three
ways: names, a count of exactly ten, and positive-only targets. The library now
reads it; **the desktop app deliberately does not yet** (user decision: library
first). `core/matrix.feature_columns(df)` is "every column that is not
`index/angle/load`", and everything that trained on or read `SG_COLUMNS` asks
it instead. `SG_COLUMNS` survives as the generated matrix's layout only.

**The layout switch lives in the importer.** `parse_frame` /
`load_matrix_file` take `layout="sg"` (default — the app's worker and every
older test, unchanged) or `layout="auto"` (what `api.py` passes). Under
`"auto"`: `angle`/`load` accept the aliases `load_angle`/`target_load` (exact
name wins); a file with all of SG1..SG10 is those ten; otherwise a strain
column is `<letters><number>` with optional `_max`/`_min`, minimum two. The
default being `"sg"` **is** the app's guard — its table and target form are
ten-wide — and a bench file there fails with a line naming the library.

**Shared gauges, never imputation** (user decision). Sets with different gauge
counts share physical positions, so they may train one model on the columns
every row has: under `"auto"` a strain column with empty cells is dropped with
a warning naming it and counting the rows. Text in a cell is still an error.
A complete SG1..SG10 file is exempt — an empty cell there stays an error, the
0.2 contract a library test pins — while SG1..SG9 is now a nine-gauge layout,
not a broken ten. There is no merge function: `pd.concat` then
`Matrix.from_dataframe`.

**The model's column list is `feature_range`'s keys.** `ModelMeta.features` is
a property over them (JSON keeps dict order; no range means SG1..SG10), so no
new stored field and `META_FORMAT` did not move. `recommend` takes a list or a
`{column: value}` mapping; a synthetic SG model keeps `validate_target` (ten
positive), anything measured goes through `validate_reading` (finite, any
sign). `_hash_matrix` mixes column names in **only** for a non-SG layout, so
every recorded SG hash still matches.

**The library's `recommend` no longer snaps** (user decision, 2026-12-11,
same day): `angle`/`load` are the regression rounded to the nearest whole
number (`round_half_up`, never Python's banker's `round`), and an answer
outside the envelope is returned as predicted with `in_envelope` False.
`snap=True` restores the grid; core `recommend` defaults to `snap=True`, which
is what keeps the desktop app unchanged. The reason is that `matrix.envelope`
on imported data is the *sweep* spacing (3 deg, 10), not the machine's
resolution, so snapping to it threw away precision the model has (MAE 1.75 deg
rounded to multiples of 3). A deliberate break of a frozen signature's
behaviour without a deprecation cycle, at the user's instruction.

**Width follows `X`.** `_Net(n_features=…)` is recorded in `model_arch.json`
(absent = `len(x_mean)`), pooling is skipped once the signal is one position
long (ten survive three pools; four would not), `n_params(..., n_features=)`
keys its cache on width, and `component_ceiling` is also bounded by the
feature count. `MAX_COMPONENTS` stays 10.

**`finetune` refuses new data missing a model column, for both tiers.** A PCR
refit on the shared columns was built first and removed: acceptance compares
against the base model on held-out new rows, and the base model cannot be
scored without the columns it reads. The route to fewer gauges is a new model
on the concatenated data.

**Measured on the real file** (PCR defaults, seed 0): MAE 1.75° and 3.5 load
units held out, and a training row recommends back to itself. `r2_angle` came
out **−0.58 on that same run** — with 11 angle levels the holdout is 2 levels,
and R² against the mean of two adjacent levels is degenerate. Read MAE on a
grid this small. Verified with `tests/library` plus the import, matrix,
model, recommend, worker and tuning files; **not** run:
`tests/test_training_studio*.py`, the widget tests, and the full suite. Version 0.3.0 (minor, for the `recommend` break). Not done: the
app's target form and table for other widths.

Data is validated before it loads (2026-12-11): `core/matrix_import.py` gained
content rules on top of the cell checks, and the library a ninth public
function, `validate_matrix(path_or_df) -> ValidationReport`, which returns the
findings `load_matrix` would raise. The eight frozen signatures did not move.
Released as part of 0.3.0, which had not been tagged or published (user
decision, same day). **Tiered by the user's decision**: what is certainly wrong
blocks, what is merely unusual warns. Blocking (`_check_content`, run only on
a table of clean numbers): `load < 0` (user's rule; angle stays free, the bench
sweeps -12..18), a row repeated value for value, `<gauge>_max < <gauge>_min`, a
strain column with one value throughout, plus a header typed twice and an
empty row between data rows. Warning (`_collect_advisories`): an angle x load
combination with no row, and strain beyond `OUTLIER_MADS = 6` robust sigmas of
its own column — scaled by the column's MAD rather than a fixed microstrain
figure, and a warning because strain legitimately swings with load. Both
layouts get all of it, so the desktop Import does too, with no UI change.

Four details that are easy to undo by accident. **`read_csv(skip_blank_lines=
False)`**: pandas dropped blank lines silently, which shifted every later row
number in a report; they now arrive as all-NaN rows, trailing ones trimmed and
interior ones reported once (`empty_row`) and passed to `_validate_cells` as
`skip` so one empty row is not twelve errors — and excluded from
`_drop_partial_gauges`, which otherwise "dropped" every gauge and blamed the
count. **A header typed twice** reaches the importer as `SG1` and `SG1.1`
(pandas renames it), so `_repeated_headers` looks for the mangled form, only
for columns the importer reads, and in the sg layout runs *before* the
missing-column report it usually explains. **`ImportIssue.check`** is a stable
code per rule and is public; renaming one is an API change. **Same (angle,
load) with different strain is still an info**, not a duplicate: a setting
measured twice is legitimate, and only a value-for-value repeat blocks.

**Accepted costs.** A matrix generated with `load_min < 0` can no longer be
re-imported (`Envelope.validate` does not forbid a negative load; aligning the
two was out of scope). A semicolon-separated CSV — what Excel writes under an
Indonesian locale — is diagnosed (`separator`), not read. Three fixtures in
`tests/test_matrix_import.py` held constant SG columns or exact repeats and
were given varying data; the checks were not loosened. **Not verified:** the
real 66-row bench export is not in the repository, so the new rules were run
against the fixture shaped like it (`tests/library/test_measured_layout.py`),
not the file. Targeted files only (280 passed); the full suite and the Studio
tests were not run.

## What AutoFork Is

**Analysis and recommendation** for a front-fork durability test bench. The
main deliverable is the **Python library on PyPI** (`pip install autofork`,
`autofork/api.py`); the PySide6 desktop app is an optional extra (`[gui]`) on the
same core. README, `userdocs/` and the package description are written in that
order — library first, app second (user decision, 2026-12-11). The README
follows scikit-learn's layout (one-line description, dependencies, install,
changelog, development, support) plus one short quickstart; it is also the PyPI
page, so its links are absolute and developer notes live in `CONTRIBUTING.md`.
In prose the GUI is always "the desktop app". The app
implements the PRD v2.0 **in-app training** flow — it generates its own training
data and trains a model per run:

1. **F1** — engineer enters the angle & load envelope (min/max/increment) — the sweep
   grid and the achievable settings the recommendation must respect.
2. **F2** — engineer enters the 10-point target strain vector (SG1–SG10, microstrain).
3. **F3** — three explicit buttons, each off the GUI thread:
   - **Generate Matrix** — sweep the angle × load grid; per node populate SG1–SG10 via
     `generate_strain()` (currently a random stub); assemble the matrix table.
   - **Train** — fit a regressor on the matrix (X = SG1–SG10, y = angle, load); produce
     metrics + diagnostic charts + a saved model artifact.
   - **Predict** — feed the F2 target vector to the trained model → optimum (angle, load).
4. **F4** — recommendation with envelope check / snap-to-increment + fit metrics.

> ⚠️ Strain is a **random stub** (no physical meaning) until real bench data replaces it
> (PRD M5). All metrics and recommendations are labeled **PLACEHOLDER** accordingly.
> This supersedes the earlier "import result files → closest-match" design.

## Scope Boundaries (hard constraints — do not cross)

Explicit project decisions (2026-07-16), not oversights:

- **NO hardware communication.** No `pymodbus`, `pyserial`, PLC register I/O, actuator
  commands, or live sensor readouts. No real-time monitoring, no in-app machine start/stop.
  See `memory/autofork-no-hardware-comm.md`.
- **NO calibration features.** No angle/load calibration studio, sample registration,
  regression fitting, or zero/span adjustment. Raw→engineering-unit conversion is owned by
  the PLC/conditioner hardware. See `memory/autofork-no-calibration-feature.md`.
- **NO auth screens, NO 3D visualization** in the current build (3D deferred to PRD M6).

## Architecture (as built)

```
autofork/
├── core/            # SCIENCE — pure Python, NO Qt imports (unit-testable)
│   ├── envelope.py      # F1: validation, grid enumeration, snap-to-increment
│   ├── strain.py        # F3.2: generate_strain() stub — SEAM #1 + target validation
│   ├── matrix.py        # F3.1/3.3: sweep grid → DataFrame (index,angle,load,SG1..SG10)
│   ├── matrix_import.py # CSV/XLSX import: parse + validate + envelope guess + issues
│   ├── model.py         # F3.4: Regressor protocol + split_matrix + tier registry/make_regressor — SEAM #2
│   ├── model_pcr.py     # F3.4: PCRRegressor ([scaler]→[poly]→PCA→[head]) — default tier
│   ├── model_hybrid.py  # F3.4/M6: HybridMLPCNN (PyTorch) — Conv1d(10)+MLP → (angle,load)
│   ├── training.py      # epoch contract (on_epoch), convergence verdict, baseline gate
│   ├── hyperparams.py   # per-tier hyperparameter schema + validation (NFR-4)
│   ├── tuning.py        # phase D: Optuna TPE + successive halving + cost estimate
│   ├── recommend.py     # F3.5/F4: predict, snap, envelope check
│   ├── diagnostics.py   # F4.2: metrics (R²/MAE/RMSE) + plot data
│   ├── pipeline.py      # split → fit → diagnose → verdict, shared by the worker and the library
│   └── errors.py        # AutoForkError, MissingExtraError, MatrixError
├── data/
│   └── run_store.py     # F3.6/NFR-3: per-run folder persistence
├── workers/
│   ├── iteration_worker.py  # NFR-1: sweep + predict
│   └── training_worker.py   # NFR-1: training, epoch streaming, cancellation
├── ui/
│   ├── theme.py         # DESIGN.md tokens → global QSS + matplotlib rc + BADGE_STATES
│   ├── widgets/
│   │   ├── fork_rig_3d.py            # PRD §10/M6: 3D rig posed at the recommendation + its pop-out window
│   │   ├── import_preview_dialog.py  # modal confirm for an imported matrix (editable envelope)
│   │   ├── metric_card.py            # training-summary metric tile (R²/MAE)
│   │   ├── training_charts.py        # matplotlib FigureCanvasQTAgg diagnostics
│   │   ├── training_report_dialog.py # pop-out training report (charts + metrics)
│   │   └── training_studio/          # PRD F3.4: 4-stage training cockpit
│   │       ├── dialog.py             # shell, stage strip, worker wiring
│   │       ├── model_panel.py        # stages 1-2: tier + schema-driven HP form
│   │       ├── live_chart.py         # stage 3: loss curve, one point per epoch
│   │       ├── verdict_banner.py     # stage 4: verdict + baseline gate
│   │       ├── attempt_table.py      # attempt history
│   │       └── search_results.py     # pop-out per-trial table for one search
│   └── main_window.py   # F1–F4 layout + worker wiring + CSV/Excel export
├── api.py               # PUBLIC LIBRARY API — load/generate/train/tune/finetune/recommend/save/load
├── __init__.py          # lazy (PEP 562) re-export of api.py; importing it loads nothing
├── app.py               # QApplication bootstrap
└── __main__.py          # entry point (poetry run autofork)
```

### Two swappable seams (keep isolated — ML-1, ML-2)

- **`core/strain.generate_strain(angle, load, target, rng)`** — random stub now; real bench
  measurements later (M5). Locked signature; only its body changes on swap.
- **`core/model.Regressor`** (fit/predict/save/load protocol) — two coexisting tiers behind
  `make_regressor(tier, seed, **hp)`: `PCRRegressor` (`[scaler] → [poly] → PCA → [head]`,
  default) and `HybridMLPCNN` (PyTorch, M6 — implemented). Tier chosen per run via the Studio's
  model dropdown; recorded in `run_meta.model_tier`.

Swapping either must NOT touch the sweep/matrix/worker/UI code.

### UI layout (as built)

`main_window.py` is a two-column workspace (see `DESIGN.md`):

- **Left input column** (scrolls) — order is Target Strain (F2) → Envelope (F1)
  with live row-estimate → the three actions as numbered step badges (1 Generate ·
  2 Train · 3 Predict) that gate on each other (Train enabled after a matrix,
  Predict after training). Seed + Reset live in the envelope status row.
- **Right results column** — Deep-Slate recommendation hero (F4: Angle/Load +
  in-envelope/snapped pill), full-width matrix table with **Export CSV / Excel**
  (Save-As dialog is the confirm step), and a training-summary card row with a
  pop-out training report dialog.

### Key design rules (NFRs)

- **NFR-1:** matrix sweep, `generate_strain()`, training, and prediction run **off the GUI
  thread** (an `IterationWorker` `QObject` on a `QThread`, invoked via queued signals).
- **NFR-2:** `generate_strain()` is seeded (numpy `Generator`); same envelope + target + seed
  reproduces the matrix, model, and recommendation. Seed recorded per run.
- **NFR-3:** each run is one folder under `<repo>/runs/<run_id>/` — `matrix.csv`,
  `model.joblib` (PCR) or `model.pt` + `model_arch.json` (hybrid), `metrics.json`,
  `diagnostics.png`, `run_meta.json`. A folder written by the library's `save_model`
  instead carries the model files plus `model_meta.json`.
- **NFR-4:** invalid envelope/target/hyperparameter reported with the offending field; the app
  never trains or predicts on broken input. `EnvelopeError.field` / `TargetError.field` /
  `HyperparamError.field` carry the culprit.

## Stack (Poetry, Python 3.12)

| Layer | Packages |
|---|---|
| GUI | `pyside6` (native Qt Widgets, no WebEngine) |
| Numerics | `numpy`, `pandas`, `scipy` |
| ML | `scikit-learn`, `joblib` (placeholder tier); `torch` (Hybrid MLP+CNN tier, M6); `optuna` (TPE sampler behind Auto-tune, phase D) |
| Charts | `matplotlib` (FigureCanvasQTAgg) |
| Export | `openpyxl` (Excel) |
| Dev | `pytest`, `pytest-qt`, `pyinstaller` |
| Docs | `zensical`, `mkdocstrings-python` (Poetry group `docs`) |

Dependencies install in layers (`pyproject.toml`): the **core** is numpy, pandas,
scipy, scikit-learn, joblib, openpyxl; `torch` is the `hybrid` extra, `optuna` the
`tune` extra, `pyside6` + `matplotlib` the `gui` extra. Core modules import an
extra **lazily, with a literal `import` statement** (PyInstaller's bytecode scan
must still see it) and raise `MissingExtraError` naming the extra
(`core/errors.py`).

Deferred (PRD M6+): `pyqtgraph`/`pyopengl`/`pyvista` (3D).
Fonts: Inter / JetBrains Mono (free fallbacks for DESIGN.md's Geist / Geist Mono).

### Commands

Use the **on-PATH `poetry`** (`/d/poetry/bin/poetry`, Poetry 2.4.1 — verified working
2026-07-26). `python -m poetry` fails for *every* subcommand with `No module named
poetry.__main__`, so do not use that form; an earlier note here recommending it, and
claiming the on-PATH binary was broken, was wrong.

- `poetry install --all-extras` — install deps. **Never plain `poetry install`**: it
  syncs to the core only and uninstalls torch, optuna, PySide6 and matplotlib.
- `poetry add <pkg>` — add a dependency (updates `pyproject.toml` and `poetry.lock`)
- `poetry run autofork` — launch the app
- `./.venv/Scripts/python.exe -m pytest` — run tests (single: `... -m pytest tests/test_x.py::test_name`)

> Call the venv interpreter directly for tests: it is the fastest path and avoids
> Poetry's environment resolution on every run.

### Testing note (Windows / PySide6 + pandas)

`autofork/import_bootstrap.py` preloads `six.moves`, `dateutil`, pandas, and matplotlib
**before** PySide6's shiboken signature hook activates. Both the production app bootstrap
and `conftest.py` use it; `conftest.py` then loads the matplotlib Qt backend. Without this
ordering, runtime startup and test collection crash with `'_SixMetaPathImporter' object has
no attribute '_path'`. Keep the bootstrap idempotent and do not move PySide6 imports ahead
of it.

## Data Model Reference

- **Matrix row** (F3.3): `index, angle, load, SG1…SG10` (pandas DataFrame; `MATRIX_COLUMNS`
  in `core/matrix.py`).
- **`run_meta.json`**: `run_id, created_at, envelope, target, seed, matrix_rows, model_tier,
  trained, metrics, recommendation, attempts`. `attempts` is the Studio's per-run training
  history; the chosen attempt also fills `metrics` and `model_tier`, so older runs stay readable.
- **Recommendation**: `angle, load` (snapped in the desktop app; the regression rounded to a whole number in the library unless `snap=True`), `raw_angle, raw_load` (the prediction), `in_envelope`.
- Envelope snap tie-break: on an exact tie between two increments, snap **down** (toward min).
