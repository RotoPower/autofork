# Design — Training Studio (guided ML training workflow)

**Date:** 2026-07-26
**Status:** Approved for planning
**PRD refs:** F3.4 (train), F4.2 (diagnostics), M5 (real strain), M6 (hybrid tier).

## Goal

Replace the one-shot **Train Model** button with a dedicated **Training Studio**
window that walks the engineer through the ML training workflow and supports the
iteration loop that training actually requires:

**1 Select model → 2 Set hyperparameters → 3 Train → 4 Evaluate**

From step 4 the engineer either accepts the model, returns to step 2 to retrain
with different hyperparameters, or runs a budgeted automatic search that fills
step 2 for them.

## Why this is more than a UI change

Two blockers make the current code unable to express "not converged → train
again". Both are fixed here.

### Blocker 1 — there is nothing to converge on

`core/strain.generate_strain()` ignores `angle` and `load` entirely; it returns
`rng.uniform(0, target[k])` per gauge. X (SG1–SG10) is therefore noise that is
statistically independent of y (angle, load). Measured on a typical 31 × 21 = 651
row grid:

| Tier | Fit time | R² test | Note |
|---|---|---|---|
| `sklearn-placeholder` | 2.12 s | **−0.7485** | hit `max_iter=1000`, `ConvergenceWarning` |
| `hybrid-mlp-cnn` | 16.81 s | **−0.3465** | 200 epochs |

Negative R² means *worse than predicting the mean* — the correct result for data
with no relationship. No hyperparameter can fix this. A "retrain until converged"
loop built on top of it would iterate forever over noise.

### Blocker 2 — the training loops waste work

- `HybridMLPCNN.fit()` performs **full-batch** gradient descent: one `opt.step()`
  per epoch, so `epochs=200` is 200 gradient updates total.
- `SklearnPlaceholder` sets `max_iter=1000` with `early_stopping` left at its
  default `False`, so it always burns the full iteration budget.
- Neither reports per-epoch loss, so convergence is unobservable and training is
  not cancellable.

## Scope boundaries

Unchanged from `CLAUDE.md`: no hardware communication, no calibration. Also
explicitly **not** in scope: MLflow / Weights & Biases / TensorBoard / SwanLab.
Each adds a service or a tracking store beside the existing `runs/` folder;
per-run attempt history (section 6) covers the stated need. Cross-run comparison,
if ever wanted, is a separate feature built on `run_meta.json`.

> **Amended 2026-07-26 (phase D).** Optuna was originally listed here too and is
> now in scope, by explicit project decision, as the sampler behind automatic
> tuning (section 3). It is a library, not a service: it adds no tracking store
> beside `runs/` and no process to run, which is what the rest of this list
> excludes. The exclusion of MLflow, W&B, TensorBoard, and SwanLab is unchanged.

---

## 1. Signal — `generate_strain()` becomes a synthetic rosette

SEAM #1's signature is unchanged; only the body is replaced, which is exactly what
the seam exists for. The 10 gauges are modelled as a strain rosette around the
tube: each has its own axial sensitivity, bending sensitivity, and angular phase.

```python
l       = load / LOAD_REF                 # LOAD_REF = 10.0 (kN)
theta   = radians(angle)
shape_k = (1 - b_k) * l  +  b_k * l * sin(theta + phi_k)
SG_k    = target[k] * shape_k * (1 + NOISE_FRAC * rng.standard_normal())
```

Module constants (deterministic tables, **not** rng-derived), for `k = 0..9`:

| Constant | Value | Purpose |
|---|---|---|
| `_GAUGE_BEND[k]` (`b_k`) | `0.15 + 0.30 * k / 9` → 0.15 … 0.45 | bending share, all `< 0.5` |
| `_GAUGE_PHASE[k]` (`phi_k`) | `2*pi * k / 10` | gauge position around the tube |
| `LOAD_REF` | `10.0` | reference load at which `l = 1` |
| `NOISE_FRAC` | `0.02` | measurement noise, 2 % |

Three properties, each deliberate:

- **`l` multiplies both terms** — no load, no strain. Physically right, and it
  makes `load` recoverable from the overall magnitude.
- **Distinct `phi_k`** — the 10 features are not collinear, and `angle` is
  recoverable from the *pattern across* gauges. Dividing any two gauge responses
  cancels `l` and leaves a function of `theta` alone, so the map
  (angle, load) → strain is invertible. This is why a regressor can genuinely
  converge here rather than merely appear to.
- **`b_k < 0.5` with `(1 - b_k) + b_k = 1`** — `shape_k >= 1 - 2*b_k > 0`, so
  values are always positive without clamping (clamping would destroy
  information), and `shape_k = 1` exactly when `l = 1` and `sin(theta + phi_k) = 1`.

**Target reachability.** Because the `phi_k` differ, the gauges do not peak at the
same angle, so the F2 target vector is **not exactly attainable at any single
node** — it sits *within the swept strain range*. This is correct rather than a
limitation: F4 asks for the best compromise (angle, load), not a lookup. Exact
attainability would make the recommendation trivial.

**When the envelope sits far below `LOAD_REF`.** `l < 1` across the whole sweep,
so every gauge reads below its target and the target vector sits *above* the swept
range. The recommendation then lands outside the envelope and F4 snaps it to the
edge with `in_envelope=False` — the existing, correct behaviour for "your target
is not achievable within this envelope". No new handling is needed; the case is
listed in section 7 so it is not mistaken for a bug during implementation.

**Invariants preserved:** the signature is untouched; `rng` drives only the noise,
so NFR-2 (same envelope + target + seed → same matrix) still holds; the output is
finite and non-negative, so `validate_target` and NFR-4 are unaffected. This
remains a **stub** and everything stays labelled PLACEHOLDER — it is invented
physics, not bench data. At M5 the body is replaced again with no other change.

## 2. Fast convergence — fix the loops

| Tier | Change |
|---|---|
| `hybrid-mlp-cnn` | mini-batch loop (default `batch_size=64`, see below) instead of full-batch; `ReduceLROnPlateau` scheduler; existing early stopping **reported** instead of silent |
| `sklearn-placeholder` | outer chunked loop replaces the `max_iter=1000` burn (see section 3) |

**Batch size default is 64, chosen by measurement, not intuition.** Mini-batching
makes each epoch *more* expensive (many small steps instead of one large one);
what pays for it is early stopping firing far sooner. Prototyped on the 651-row
grid with the section 1 strain function:

| `batch_size` | stopped at epoch | fit time | R² test |
|---|---|---|---|
| 16 | 70 | 7.67 s | +0.9622 |
| 32 | 85 | 4.74 s | +0.9656 |
| **64** | 80 | **2.28 s** | **+0.9644** |
| 128 | 80 | 1.26 s | +0.9616 |

Accuracy is flat across the range while wall clock varies 6×, so the default is
picked purely on speed. 64 rather than 128 keeps a margin of smaller, noisier
updates, which generalises better once real bench data arrives at M5.

**Early stopping is ours, uniformly, for both tiers.** We hold out a validation
fraction (0.15) before fitting, compute validation loss each epoch, and stop after
`patience=20` epochs without improvement, restoring the best weights. sklearn's
own `early_stopping=True` is deliberately **not** used: it re-splits and resets its
patience counter on every `fit()` call, which is meaningless under the chunked
warm-start loop section 3 needs for live progress. Owning the split also means one
validation series feeds `assess_convergence` for both tiers, rather than two
differently-defined notions of "converged".

**Acceptance criterion:** on the 31 × 21 = 651 row grid with the section 1 strain
function, `hybrid-mlp-cnn` at default hyperparameters reaches **R² test ≥ 0.9**
(measured 0.9644; baseline today −0.35) with a fit time **under 8 s** (measured
2.28 s; baseline today 16.8 s). The time ceiling is deliberately loose rather than
set at the measured 2.28 s: it is a regression guard against a return to
full-batch, and a tight bound would turn into a flaky failure on slower hardware.
R² is the criterion that must hold precisely.

## 3. Core contract — per-epoch callback

One protocol change unlocks the live curve, the Stop button, and the tuning
ladder, because all three need the same thing: visibility into the epoch loop.

```python
class Regressor(Protocol):
    def fit(self, X, y, on_epoch: Callable[[EpochUpdate], bool] | None = None) -> None
    def predict(self, X) -> np.ndarray
```

`on_epoch` returning `False` stops training and keeps the best weights so far.
`on_epoch=None` preserves today's behaviour, so existing callers and tests keep
working.

Implementation per tier:

- **`hybrid-mlp-cnn`** — the loop is ours already; call `on_epoch` each epoch.
- **`sklearn-placeholder`** — construct with `warm_start=True`,
  `early_stopping=False`, and a small `max_iter` chunk (5 epochs), then call
  `.fit()` repeatedly on the training split. Each call resumes from the current
  weights, so sklearn keeps its own Adam and mini-batching while we own the outer
  loop, the held-out validation split, and the patience counter.

`core/training.py` defines `EpochUpdate`, so `core/model.py` imports from it. The
dependency runs one way only — `training.py` imports nothing from `model.py` (its
baseline uses `sklearn.dummy` directly), so there is no cycle.

### New — `autofork/core/training.py`

Pure Python, no Qt, no model internals.

```python
@dataclass(frozen=True)
class EpochUpdate:
    epoch: int
    train_loss: float
    val_loss: float | None
    lr: float

@dataclass(frozen=True)
class ConvergenceVerdict:
    state: Literal["converged", "plateau", "still_improving", "diverging"]
    stopped_epoch: int
    beats_baseline: bool
    reason: str          # one sentence, shown verbatim in the UI
```

`assess_convergence(history, max_epochs, beats_baseline) -> ConvergenceVerdict`
is a pure function over the `EpochUpdate` list, so every verdict is unit-testable
without training anything. Rules, evaluated in order against the validation-loss
series (falling back to train loss when there is no validation split):

| Order | State | Rule |
|---|---|---|
| 1 | `diverging` | any non-finite loss, **or** final loss > 1.5 × minimum loss |
| 2 | `converged` | stopped early **and** best loss ≤ 0.5 × first-epoch loss |
| 3 | `plateau` | stopped early **and** best loss > 0.5 × first-epoch loss |
| 4 | `still_improving` | ran to the limit **and** trailing-window improvement ≥ 1 % |
| 5 | `plateau` | ran to the limit **and** trailing-window improvement < 1 % |

"Stopped early" means `history[-1].epoch < max_epochs` — compared on the **epoch
number**, not on `len(history)`, because the sklearn tier reports once per 5-epoch
chunk (section 3) and so has fewer entries than epochs. The trailing window is the
last 20 % of history entries.

`baseline_scores(X_train, y_train, X_test, y_test) -> dict` fits
`DummyRegressor(strategy="mean")` and returns its R² / MAE. `beats_baseline` is
the model's R² test exceeding it.

The baseline gate is what keeps the loop honest: if the model cannot beat guessing
the mean, the Studio reports **"no learnable signal in this matrix"** instead of
inviting another round of tuning. It guards against a regression in the section 1 strain
function today, and against genuinely noisy bench data at M5.

### New — `autofork/core/hyperparams.py`

Declarative hyperparameter schema per tier, so the UI form renders generically and
adding a future tier touches no UI code.

```python
@dataclass(frozen=True)
class HyperparamSpec:
    name: str
    label: str
    kind: Literal["int", "float", "log_float", "choice"]
    default: Any
    low: Any = None
    high: Any = None
    choices: tuple = ()
    help: str = ""

HYPERPARAM_SCHEMA: dict[str, tuple[HyperparamSpec, ...]]
```

| Tier | Hyperparameters |
|---|---|
| `sklearn-placeholder` | `hidden_layer_sizes` (choice: 32×16, 64×32, 128×64), `learning_rate_init` (log 1e-4 … 1e-1, default 1e-3), `alpha` (log 1e-5 … 1e-1, default 1e-4), `max_iter` (int 200 … 2000, default 1000) |
| `hybrid-mlp-cnn` | `lr` (log 1e-4 … 1e-1, default 1e-2), `epochs` (int 50 … 500, default 200), `batch_size` (choice 16/32/64/128, default 64), `weight_decay` (log 1e-6 … 1e-2, default 1e-5) |

Values are validated against the schema before reaching `make_regressor`, so an
out-of-range entry is reported per field in the Studio (NFR-4 style) rather than
raising inside the worker.

### New — `autofork/core/tuning.py`

Budgeted **successive halving over an Optuna TPE sampler**, reusing the same
epoch loop. `HalvingRandomSearchCV` still cannot be used — `HybridMLPCNN` is not
an sklearn estimator — so the ladder is ours; what Optuna supplies is the
*sampler* that chooses each configuration.

**Amended 2026-07-26 (phase D).** This section originally specified uniform
random sampling with no new dependency. Optuna is now used, by explicit project
decision, through its **ask-and-tell** API rather than `study.optimize()`:

- Our loop keeps ownership of the epoch budget, so the ladder still runs exactly
  700 epoch-units and the cost estimate below stays computable in advance. An
  Optuna pruner would make the spend data-dependent and the estimate unknowable.
- Our loop keeps ownership of cancellation, so Stop still works through
  `on_epoch` and the existing `threading.Event`.
- `TPESampler(seed=seed)` keeps NFR-2: the same seed reproduces the search.

Rung 1 asks and tells one trial at a time, so each configuration is chosen in
light of the previous ones' scores; `n_startup_trials` is lowered to 4 so that
8 of the 12 are TPE-guided rather than the default 2. Rungs 2 and 3 promote
existing configurations and therefore tell the study nothing — a re-scored
duplicate would distort the model TPE builds.

```python
SEARCH_SPACES: dict[str, tuple[HyperparamSpec, ...]]   # subset of HYPERPARAM_SCHEMA

def quick_tune(tier, X, y, seed, n_configs=12,
               on_trial=None, should_stop=None) -> TuningResult
```

Ladder (default `n_configs=12`). Each rung ranks survivors by validation loss and
carries forward the count named in the next row — the table is authoritative, not
a fixed fraction:

```
rung 1   12 configs ×  25 epochs = 300
rung 2    4 configs ×  50 epochs = 200
rung 3    2 configs × 100 epochs = 200
                        total    ≈ 700 epoch-units ≈ 3.5 × one full 200-epoch run
```

Configurations are sampled from a `numpy.default_rng(seed)`, so the same seed
reproduces the same search (NFR-2). `TuningResult` carries the winning
hyperparameters and every trial's record; it **proposes** hyperparameters and does
not itself become the accepted model — the engineer still runs step 3.

### Cost estimate and the long-run warning

The Studio measures **seconds per epoch from the engineer's own last attempt**,
multiplies by the 700 epoch-unit ladder, and shows the estimate on the button row
before anything starts: `12 configs · ≈ 14 s`. With no attempt yet, a 5-epoch
probe supplies the rate first.

A fixed "this may take a while" warning is deliberately rejected: on a 651-row
grid the ladder takes roughly 10–15 s, and a warning that fires on a 12-second
job trains engineers to ignore it — including when it matters. Instead, when the
estimate exceeds **60 s** (e.g. a 100 × 100 = 10 000 row envelope) the row turns
into an amber advisory and the button requires a confirmation click. This reuses
the low-row advisory pattern already in `main_window.py:521`, so the visual
language is consistent.

While running: per-trial progress (`trial 5 / 12`) and a Stop button, cancelled
through the same `on_epoch` path as ordinary training.

## 4. Threading

`IterationWorker` currently owns generate + train + predict. Training now streams,
cancels, and can run a search — too much for one class.

- **New `autofork/workers/training_worker.py`** — `TrainingWorker(QObject)` on its
  own `QThread`, owned by the Studio. Signals: `epoch(EpochUpdate)`,
  `finished(model, metrics, diagnostics, verdict)`, `trial(index, total, record)`,
  `tuned(TuningResult)`, `failed(str, str)`.
- **`IterationWorker`** loses `train()` and gains `set_model(model)` so Predict
  still works from the model the Studio hands back.

**Cancellation uses a `threading.Event`, not a queued signal.** While `fit()` is
blocking the worker thread, that thread's event loop is not processing signals, so
a queued Stop would never arrive. The event is set from the GUI thread and read
inside `on_epoch`.

NFR-1 still holds: no science runs on the GUI thread.

## 5. UI — cockpit with a stage strip

`main_window.py` is already large, so the Studio is its own package with one
responsibility per file:

```
autofork/ui/widgets/training_studio/
├── dialog.py          # TrainingStudioDialog — cockpit shell, stage strip, worker wiring
├── model_panel.py     # stage 1 tier picker + stage 2 schema-driven hyperparameter form
├── live_chart.py      # loss curve canvas, appends one point per epoch
├── verdict_banner.py  # convergence verdict + baseline pill + suggested next action
└── attempt_table.py   # attempt history + "Use this model"
```

### Layout

A persistent cockpit, not a wizard. The workflow is a **loop**, and a wizard hides
the previous attempt's curve at exactly the moment it is needed for comparison.
Left rail: model + hyperparameters + actions. Right: verdict banner, live loss
curve, attempt history. Footer: `Close` / `Use this model`.

The **stage strip** in the header — `1 Select model · 2 Set hyperparameters ·
3 Train · 4 Evaluate` — is **status, not navigation**. It marks progress and gates
buttons, matching the numbered-badge idiom and `BADGE_STATES` already in
`ui/theme.py`, but never forces the engineer to step back and forth. On first open
the chart area shows a guiding empty state; after the first attempt it is a
workspace.

### The loop

"Retrain" returns focus to **stage 2** with the last attempt's values prefilled —
changing the learning rate is far more often the answer than changing
architecture. Returning to stage 1 is allowed but is not the default path.

Automatic tuning has **two entry points and one implementation**: a secondary
action in the hyperparameter panel (its job is to *fill in* hyperparameters), and
a suggested next step in the verdict banner when a result is poor. It is not a
fifth stage — it is a shortcut for stage 2.

### Verdict → suggested action

This mapping is the UX payoff: the engineer is told what to do next, not left to
guess which knob to turn.

| Verdict | Banner | Suggested action (prefills stage 2) |
|---|---|---|
| `still_improving` | "Still improving at the epoch limit." | **Increase epochs** — prefill `epochs × 2` |
| `plateau` | "Stopped improving before converging." | **Lower learning rate** — prefill `lr ÷ 3`, or Auto-tune |
| `diverging` | "Loss increased — the step size is too large." | **Lower learning rate** — prefill `lr ÷ 10` |
| `converged`, beats baseline | "Converged at epoch N." | **Use this model** (primary) |
| `converged`, below baseline | "No learnable signal in this matrix." | Explain; de-emphasise tuning |

The last row matters: below baseline, more tuning is the wrong advice, and the
Studio says so.

### Changes to `main_window.py`

- Step-2 button becomes **"Open Training Studio →"**.
- `tier_combo`, `hp_row_widget`, `_on_tier_changed`, `_read_hyperparams`, and
  `_on_train` are removed from the left column; `request_train` moves to the Studio.
- On **Use this model**: `IterationWorker.set_model(model)`, badge 2 → ✓, Predict
  enabled, metric cards and `TrainingReportDialog` populated exactly as today.
- `_on_reset()` closes the Studio and clears its state.

The Studio is the only path to training, per the accepted design.

## 6. Persistence

`run_meta.json` gains an `attempts` array; the chosen attempt continues to
populate the existing `metrics` and `model_tier` fields, so older runs stay
readable and `list_runs()` is unaffected.

```json
"attempts": [
  {"n": 1, "tier": "hybrid-mlp-cnn", "hyperparams": {"lr": 0.1, "epochs": 50},
   "metrics": {"r2_test": 0.204},
   "verdict": {"state": "diverging", "stopped_epoch": 50, "beats_baseline": false},
   "epochs_run": 50, "duration_s": 1.2, "source": "manual", "chosen": false}
]
```

`source` is `"manual"` or `"tuned"`. `RunStore` gains `append_attempt(run_id,
record)` and `set_chosen_attempt(run_id, n)`. The model artifact is written only
for the chosen attempt, so `save_training()` is unchanged.

## 7. Error handling and edge cases

- **No matrix** — the Studio button stays disabled, as the Train button does today.
- **Invalid hyperparameter** — validated against the schema before dispatch; the
  offending field is named in the panel and training never starts (NFR-4).
- **Stop pressed** — training ends at the current epoch keeping the best weights;
  the attempt is recorded with `state` from `assess_convergence` and a
  `"stopped by user"` reason. Not an error.
- **Envelope load far below `LOAD_REF`** — the target is unreachable within the
  sweep; the recommendation snaps to the envelope edge with `in_envelope=False`,
  which the hero already reports. Expected behaviour, not an error (see section 1).
- **Degenerate matrix** (fewer rows than a split allows) — `split_matrix` already
  handles small inputs; below 5 rows the Studio refuses with a clear message
  rather than training on a 1-row test set.
- **Non-finite loss** — caught as `diverging`; the run ends cleanly with the
  banner explaining it, no exception surfaces to the UI.
- **Studio closed mid-training** — `closeEvent` sets the cancel event and waits for
  the thread to finish before returning.
- **PLACEHOLDER** — the Studio carries the same amber banner as the training
  report; the strain function is still invented physics.

## 8. Testing

The heavy logic is pure Python and tested without Qt:

- `test_strain.py` — determinism under a fixed seed; positivity; `angle` and
  `load` both materially affect the output; target vector lies within the swept
  range; a fitted model reaches R² > 0.8 (proves signal exists).
- `test_training.py` — `assess_convergence` returns each of the four states for
  hand-built histories; `baseline_scores` matches a mean predictor.
- `test_model.py` — `on_epoch` fires once per epoch for both tiers; returning
  `False` stops early and keeps the best weights; `on_epoch=None` still works.
- `test_tuning.py` — `quick_tune` respects the ladder's epoch budget, is
  reproducible under a seed, and honours `should_stop`.
- `test_performance.py` — the section 2 acceptance criterion, as a regression guard.
- `test_training_studio.py` (pytest-qt, Agg backend from `conftest.py`) — stage
  strip gating, the chart gaining one point per `epoch` signal, Stop leaving the
  window responsive, and "Use this model" enabling Predict in the main window.

## 9. Implementation phases

The full scope is accepted; these are ordering constraints for the implementation
plan, not a reduction. Each phase leaves the app working and independently
verifiable.

| Phase | Contents | Verifiable by |
|---|---|---|
| A | Section 1 synthetic strain | R² turns positive with the *existing* Train button — no UI work needed to see it |
| B | Section 2 fast loops + section 3 `on_epoch`, `core/training.py`, `core/hyperparams.py` | the section 2 acceptance criterion and the pure-core tests |
| C | Section 4 `TrainingWorker` + section 5 Studio (manual loop only) | the four stages, retrain, and Stop all work end to end |
| D | Section 3 `core/tuning.py` + the tuning entry points and cost estimate | tuning tests, then the amber advisory above 60 s |
| E | Section 6 attempt persistence | `run_meta.json` round-trip |

Phase A is worth landing first on its own: it is a single function body, and it is
what makes every later phase observable.

## 10. Non-goals (YAGNI)

- No cross-run experiment comparison, leaderboard, or external tracking service.
- ~~No Bayesian optimisation; successive halving is enough at this data scale.~~
  **Reversed 2026-07-26 (phase D)** by explicit project decision: Optuna's TPE
  sampler chooses the configurations, and successive halving remains the budget
  ladder around it (section 3). The original reasoning still describes the
  trade-off honestly — at 651 rows and 12 configurations the sampler's advantage
  over uniform random sampling is modest — so the measure of whether it earned
  its place is the search quality on real bench data at M5.
- No model export beyond the existing per-run artifact.
- No "continue training from the previous attempt" — a fresh run at adjusted
  hyperparameters is cheap once section 2 lands, and warm-restart semantics would
  complicate the attempt record for little gain.

## 11. Dependencies

Phases A–C and E add none. **Phase D adds `optuna`** (section 3), by explicit
project decision on 2026-07-26; `pyproject.toml` is unchanged for every other
phase. Optuna is used as a library only — no study storage, no dashboard, no
service — so `runs/` remains the single record of what happened.
