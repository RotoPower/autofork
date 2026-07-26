# Training Studio — Automatic Hyperparameter Tuning (Phase D) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the Studio a budgeted automatic search that fills in stage 2, so an engineer facing a plateau has something better to do than guess which knob to turn.

**Architecture:** A new pure-core module `core/tuning.py` runs **random search with successive halving** — the multi-fidelity family the `model-hyperparameter-tuning` skill calls Hyperband — over the epoch loop phases A–B already established. Rung 1 is the skill's "start with random search for initial exploration"; each later rung is the halving step that spends the saved budget on the survivors. Configurations are sampled from the existing `HYPERPARAM_SCHEMA`, trained for a rung-sized epoch budget through `Regressor.fit(..., on_epoch=...)`, and ranked by validation loss. `TrainingWorker` gains a `tune` slot that streams one signal per trial and cancels through the same `threading.Event` as ordinary training. The Studio grows two entry points onto that one implementation — a secondary action in the hyperparameter panel and a suggested action in the verdict banner — plus a cost estimate measured from the engineer's own machine and a top-configurations summary so the search reports what it tried, not just what it picked.

**Tech Stack:** Python 3.12, numpy, scikit-learn, PyTorch, **Optuna 4.9**, PySide6 (Qt Widgets), pytest + pytest-qt.

## Global Constraints

- **Source of truth:** `docs/superpowers/specs/2026-07-26-training-studio-design.md`. Section numbers below refer to it.
- **Method, per the `model-hyperparameter-tuning` skill.** The skill's method list maps onto this feature as follows, and the mapping is a constraint, not a suggestion:

  | Skill method | Here | Why |
  |---|---|---|
  | Bayesian optimisation (Optuna TPE) | **adopted** — chooses every rung-1 configuration | Project decision of 2026-07-26, which reverses spec section 10; the spec records both the reversal and the original trade-off. Used through **ask-and-tell**, never `study.optimize()`. |
  | Hyperband / multi-fidelity | **adopted** — the 25 → 50 → 100 epoch ladder | Screening cheaply and promoting survivors is what keeps the whole search at ~3.5 full runs. Ours, not Optuna's pruner — see the constraint below. |
  | Random search | **adopted as TPE's warm-up** — the first 4 trials | TPE has nothing to model until some trials have scores; `n_startup_trials=4` samples those at random and leaves 8 of 12 TPE-guided. |
  | Grid search | rejected | 3 tiers of choices × 2 log ranges is either coarse or enormous. |
  | Evolutionary / population-based | rejected | Both need far more trials than a desktop run affords. |

- **Optuna drives the sampler, never the loop.** Use `study.ask()` / `study.tell()`; do **not** call `study.optimize()`, and do **not** use `HyperbandPruner` or `SuccessiveHalvingPruner`. Three requirements depend on our loop keeping control:
  - the cost estimate must be computable *before* the search starts, which a pruner's data-dependent spend makes impossible;
  - Stop must cancel through `on_epoch` and the existing `threading.Event`;
  - NFR-2 needs the epoch budget itself to be deterministic, not only the sampler.
- **Only rung 1 tells the study.** Rungs 2 and 3 re-score configurations that already have a trial; telling those again would feed TPE duplicate parameters at different budgets and distort the model it builds.
- **Optuna's logging is off** (`optuna.logging.set_verbosity(optuna.logging.WARNING)`): at default verbosity it prints a line per trial to stderr, which in a desktop app is noise nobody reads.
- **Follow the skill's search-space and reporting practices:** scale continuous parameters logarithmically (`suggest_float(..., log=True)`); report metrics for the *top* configurations, not only the winner (`top_trials`, Task 2, surfaced in Task 6); and prefer a measured cost signal over a fixed warning.
- **One new dependency, `optuna`, and no more.** It is **already installed** — `poetry add optuna` was run on 2026-07-26, landing `optuna 4.9.0` in `pyproject.toml` and `poetry.lock`, so no task below touches either file. Resolution also relabelled `torch 2.13.0+cpu → 2.13.0`, which is a **metadata change only** — the installed Windows wheel is still the CPU build (`torch.version.cuda is None`, no bundled CUDA libraries, 487 MB against 2–3 GB for a CUDA wheel), so the app still runs on laptops with no GPU. On Windows the PyPI wheel *is* the CPU build; only a Linux install would pull a CUDA-bundling wheel, and this is a Windows desktop app. Still **no MLflow, Weights & Biases, TensorBoard, or SwanLab** — the spec's scope boundary rejects each by name, and each adds a store or a service beside `runs/`. Optuna is admitted as a library: no study storage, no dashboard, no process. `HalvingRandomSearchCV` remains unusable: `HybridMLPCNN` is not an sklearn estimator.
- **`core/` imports no Qt.** The ladder, the sampling, and the cost arithmetic are all pure and unit-testable without a `QApplication`.
- **The rung table is authoritative** (spec section 3): 12 configs × 25 epochs → 4 × 50 → 2 × 100, about 700 epoch-units. It is a table, not a fixed fraction.
- **Rung epoch budgets never pass through `validate_hyperparams`.** 25/50/100 sit below the schema minimum for both tiers (hybrid `epochs` ≥ 50, sklearn `max_iter` ≥ 200) because a rung is a screening run, not a trained model. The ladder hands them straight to `make_regressor`; only the *returned* proposal is validated.
- **NFR-1:** no training on the GUI thread. Tuning runs on the Studio's existing worker thread.
- **NFR-2:** seeded and reproducible — the same seed reproduces the same search.
- **NFR-4:** invalid input is reported against its field and never reaches the worker.
- **Cancellation uses `threading.Event`, never a queued signal.** While `fit()` blocks the worker thread, that thread's event loop is not running, so a queued Stop would never arrive.
- **The 60 s rule** (spec section 3): a fixed "this may take a while" warning is rejected. Above a **measured** 60 s estimate the row turns amber and the button requires a confirmation click, reusing the low-row advisory idiom at `autofork/ui/main_window.py:492`.
- **Tuning proposes, it does not accept.** `TuningResult` fills stage 2; the engineer still runs stage 3. The resulting attempt is recorded with `source="tuned"` (spec section 6).
- **PLACEHOLDER labelling stays.** Strain is invented physics.
- **Test command:** `./.venv/Scripts/python.exe -m pytest`. The `python -m poetry run pytest` form is broken in this environment.
- **Baseline:** 208 tests pass before this plan starts (`main` at the phase C/E merge).
- **Import order:** never add a PySide6 import ahead of `autofork/import_bootstrap.py`.

---

## File Structure

| File | Responsibility | Task |
|---|---|---|
| `autofork/core/tuning.py` | create — search spaces, ladder shape, cost arithmetic | 1 |
| `autofork/core/tuning.py` | extend — `quick_tune`, `TrialRecord`, `TuningResult` | 2 |
| `autofork/workers/training_worker.py` | modify — `tune` and `probe_rate` slots, `trial`/`tuned`/`rate` signals | 3 |
| `autofork/ui/widgets/training_studio/model_panel.py` | modify — Auto-tune action, cost estimate, amber confirm | 4 |
| `autofork/ui/widgets/training_studio/verdict_banner.py` | modify — Auto-tune as the second suggested action on a plateau | 5 |
| `autofork/ui/widgets/training_studio/dialog.py` | modify — wire both entry points, trial progress, `source="tuned"` | 6 |
| `autofork/ui/main_window.py` | modify — persist the attempt record the Studio built | 6 |
| `tests/test_tuning.py` | create | 1, 2 |
| `tests/test_training_worker.py` | extend | 3 |
| `tests/test_training_studio_widgets.py` | extend | 4, 5 |
| `tests/test_training_studio.py` | extend | 6 |

`core/tuning.py` imports from `core/hyperparams.py` and `core/model.py`; nothing
imports back from it, so the dependency stays acyclic. Task 1 must land before
Task 2, and Task 2 before Task 3.

---

### Task 1: Search spaces, ladder shape, cost arithmetic

Everything in this task is pure arithmetic over the existing schema — no
training — so it is fast to test and pins the spec's table down before any
model is fitted against it.

**Files:**
- Create: `autofork/core/tuning.py`
- Test: `tests/test_tuning.py`

**Interfaces:**
- Consumes: `HYPERPARAM_SCHEMA`, `TIER_ROLES`, `HyperparamSpec` from
  `core/hyperparams.py`.
- Produces: `LADDER_EPOCHS: tuple[int, ...]`, `LADDER_DIVISORS: tuple[int, ...]`,
  `WARN_SECONDS: float`, `TUNE_CONFIGS: int`, `TPE_STARTUP_TRIALS: int`,
  `SEARCH_SPACES: dict[str, tuple[HyperparamSpec, ...]]`,
  `ladder(n_configs=TUNE_CONFIGS) -> tuple[tuple[int, int], ...]`,
  `ladder_epoch_units(n_configs=TUNE_CONFIGS) -> int`,
  `estimate_seconds(seconds_per_epoch, n_configs=TUNE_CONFIGS) -> float`,
  `make_study(seed) -> optuna.Study`, `suggest_config(tier, trial) -> dict`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_tuning.py`:

```python
"""Budgeted hyperparameter search (spec section 3)."""
import numpy as np
import pytest

from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    TIER_ROLES,
    validate_hyperparams,
)
from autofork.core.tuning import (
    TPE_STARTUP_TRIALS,
    TUNE_CONFIGS,
    WARN_SECONDS,
    SEARCH_SPACES,
    estimate_seconds,
    ladder,
    ladder_epoch_units,
    make_study,
    suggest_config,
)


def one_config(tier, seed=0):
    """Draw a single configuration through a throwaway study."""
    study = make_study(seed)
    trial = study.ask()
    config = suggest_config(tier, trial)
    study.tell(trial, 1.0)
    return config


def draw_many(tier, seed, count):
    """Draw `count` configurations, telling each a distinct score so TPE learns."""
    study = make_study(seed)
    drawn = []
    for step in range(count):
        trial = study.ask()
        drawn.append(suggest_config(tier, trial))
        study.tell(trial, float(step))
    return drawn


def test_search_spaces_cover_every_tier():
    assert set(SEARCH_SPACES) == set(HYPERPARAM_SCHEMA)


def test_the_epoch_parameter_is_never_searched():
    """The ladder sets epochs per rung; searching that parameter would fight it."""
    for tier, specs in SEARCH_SPACES.items():
        assert TIER_ROLES[tier]["epochs"] not in {spec.name for spec in specs}


def test_search_space_is_the_rest_of_the_schema():
    for tier, specs in HYPERPARAM_SCHEMA.items():
        searched = {spec.name for spec in SEARCH_SPACES[tier]}
        assert searched == {spec.name for spec in specs} - {TIER_ROLES[tier]["epochs"]}


def test_the_default_ladder_matches_the_spec_table():
    assert TUNE_CONFIGS == 12
    assert ladder(12) == ((12, 25), (4, 50), (2, 100))


def test_the_default_ladder_is_seven_hundred_epoch_units():
    assert ladder_epoch_units(12) == 700


def test_the_ladder_never_drops_below_one_config():
    assert [size for size, _ in ladder(1)] == [1, 1, 1]


def test_sampling_is_reproducible_under_a_seed():
    """NFR-2: the TPE sampler is seeded, so the same seed repeats the search."""
    assert draw_many("hybrid-mlp-cnn", 5, 6) == draw_many("hybrid-mlp-cnn", 5, 6)


def test_a_different_seed_searches_differently():
    assert draw_many("hybrid-mlp-cnn", 5, 6) != draw_many("hybrid-mlp-cnn", 6, 6)


def test_sampling_covers_exactly_the_searched_parameters():
    assert set(one_config("hybrid-mlp-cnn")) == {"lr", "batch_size", "weight_decay"}


def test_sampled_values_stay_inside_the_schema_range():
    for config in draw_many("hybrid-mlp-cnn", 0, 30):
        assert 1e-4 <= config["lr"] <= 1e-1
        assert 1e-6 <= config["weight_decay"] <= 1e-2
        assert config["batch_size"] in (16, 32, 64, 128)


def test_continuous_parameters_are_searched_on_a_log_scale():
    """The skill's practice, asserted on the distribution Optuna recorded, not
    on a sample count that a concentrating sampler could make flaky."""
    study = make_study(0)
    trial = study.ask()
    suggest_config("hybrid-mlp-cnn", trial)
    study.tell(trial, 1.0)
    distributions = study.trials[0].distributions
    assert distributions["lr"].log is True
    assert distributions["weight_decay"].log is True


def test_the_sampler_warms_up_on_only_four_random_trials():
    """Optuna's default of 10 would leave just 2 of 12 configurations guided."""
    assert TPE_STARTUP_TRIALS == 4
    assert TPE_STARTUP_TRIALS < TUNE_CONFIGS


def test_a_sampled_config_always_passes_validation():
    for tier in SEARCH_SPACES:
        for config in draw_many(tier, 3, 6):
            values = validate_hyperparams(tier, config)
            assert validate_hyperparams(tier, values) == values


def test_tuple_choices_survive_the_round_trip_through_optuna():
    """Optuna categoricals must be JSON primitives, so tuple choices are
    suggested by index and mapped back."""
    for config in draw_many("sklearn-placeholder", 1, 6):
        assert config["hidden_layer_sizes"] in ((32, 16), (64, 32), (128, 64))


def test_the_estimate_scales_with_the_measured_rate():
    """700 epoch-units at 20 ms each is the spec's '12 configs, about 14 s'."""
    assert estimate_seconds(0.02, 12) == pytest.approx(14.0)
    assert estimate_seconds(0.0) == 0.0


def test_the_warning_threshold_is_one_minute():
    assert WARN_SECONDS == 60.0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'autofork.core.tuning'`.

- [ ] **Step 3: Create the module**

Create `autofork/core/tuning.py`:

```python
"""Budgeted hyperparameter search (spec section 3).

Optuna's TPE sampler chooses the configurations; the successive-halving ladder
and the epoch loop are ours. Optuna is driven through **ask-and-tell**, never
`study.optimize()` and never a pruner, because three requirements depend on this
module owning the loop: the cost estimate must be computable before the search
starts, Stop must cancel through `on_epoch`, and NFR-2 needs the epoch budget
itself to be deterministic — not only the sampler.

`HalvingRandomSearchCV` remains unusable: `HybridMLPCNN` is not an sklearn
estimator, so one manual ladder serves both tiers.
"""
from __future__ import annotations

import math

import optuna
from optuna.samplers import TPESampler

from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    TIER_ROLES,
    HyperparamSpec,
)

# Configurations the first rung screens, unless the caller says otherwise.
TUNE_CONFIGS = 12
# Random trials TPE draws before it starts modelling. Optuna's default is 10,
# which on a 12-configuration rung would leave only two of them guided.
TPE_STARTUP_TRIALS = 4
# Epoch budget per rung. Deliberately below the schema's epoch minimum: a rung
# is a screening run, not a trained model, so these never pass through
# validate_hyperparams — the ladder hands them straight to make_regressor.
LADDER_EPOCHS = (25, 50, 100)
# Survivors per rung, as a divisor of n_configs. 12 -> 12, 4, 2, which is the
# table the spec fixes.
LADDER_DIVISORS = (1, 3, 6)
# Above this estimate the Studio turns amber and asks for a second click.
WARN_SECONDS = 60.0

# Every tier's schema minus its epoch parameter, which the ladder owns. Derived
# rather than hand-listed, so a future tier is searchable the moment it declares
# its schema and its roles.
SEARCH_SPACES: dict[str, tuple[HyperparamSpec, ...]] = {
    tier: tuple(spec for spec in specs if spec.name != TIER_ROLES[tier]["epochs"])
    for tier, specs in HYPERPARAM_SCHEMA.items()
}


def ladder(n_configs: int = TUNE_CONFIGS) -> tuple[tuple[int, int], ...]:
    """Return ((configs, epochs), ...) per rung — widest and cheapest first."""
    return tuple(
        (max(1, n_configs // divisor), epochs)
        for divisor, epochs in zip(LADDER_DIVISORS, LADDER_EPOCHS)
    )


def ladder_epoch_units(n_configs: int = TUNE_CONFIGS) -> int:
    """Total epochs the ladder runs — the unit the cost estimate multiplies."""
    return sum(size * epochs for size, epochs in ladder(n_configs))


def estimate_seconds(
    seconds_per_epoch: float, n_configs: int = TUNE_CONFIGS
) -> float:
    """Wall clock the ladder should take on this machine, from a measured rate."""
    return float(seconds_per_epoch) * ladder_epoch_units(n_configs)


def make_study(seed: int) -> optuna.Study:
    """A seeded TPE study, minimising validation loss.

    Verbosity is turned down because Optuna logs a line per trial to stderr by
    default, which in a desktop app is noise nobody reads.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(
        direction="minimize",
        sampler=TPESampler(seed=seed, n_startup_trials=TPE_STARTUP_TRIALS),
    )


def suggest_config(tier: str, trial: optuna.Trial) -> dict:
    """Ask the sampler for one configuration of `tier`'s searched parameters."""
    config: dict = {}
    for spec in SEARCH_SPACES[tier]:
        if spec.kind == "choice":
            # Optuna categoricals must be JSON primitives and several of ours
            # are tuples like (64, 32), so suggest the index and map it back.
            index = trial.suggest_categorical(
                spec.name, list(range(len(spec.choices)))
            )
            config[spec.name] = spec.choices[index]
        elif spec.kind in ("log_float", "float"):
            # log=True or a uniform draw would spend 90% of its samples in the
            # top decade of a range that spans three.
            config[spec.name] = trial.suggest_float(
                spec.name, spec.low, spec.high, log=spec.kind == "log_float"
            )
        else:
            # "int" is unreachable today: the only int parameters are the epoch
            # counts, which the ladder owns. Fail loudly rather than guess.
            raise ValueError(f"{tier}.{spec.name}: cannot sample kind {spec.kind!r}")
    return config
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -q`
Expected: PASS, 16 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/tuning.py tests/test_tuning.py
git commit -m "feat(core): Optuna TPE sampler and ladder arithmetic for auto-tuning

SEARCH_SPACES is derived from HYPERPARAM_SCHEMA minus each tier's epoch
parameter, because the ladder sets epochs per rung and its budgets sit
below the schema minimum on purpose - a rung screens, it does not train a
model the engineer keeps.

The sampler is Optuna's TPE, seeded so NFR-2 still holds, with
n_startup_trials lowered to 4: at Optuna's default of 10 only two of a
twelve-configuration rung would actually be guided. Tuple choices like
(64, 32) are suggested by index, since Optuna categoricals must be JSON
primitives, and continuous parameters are searched with log=True."
```

---

### Task 2: The ladder itself — `quick_tune`

**Files:**
- Modify: `autofork/core/tuning.py`
- Test: `tests/test_tuning.py`

**Interfaces:**
- Consumes: `ladder`, `make_study`, `suggest_config`, `TIER_ROLES` (Task 1);
  `make_regressor` from `core/model.py`; `validate_hyperparams` from
  `core/hyperparams.py`.
- Produces: `TrialRecord(index, rung, hyperparams, epochs, epochs_run, score)`;
  `TuningResult(tier, hyperparams, score, trials, epoch_units, cancelled)`;
  `quick_tune(tier, X, y, seed, n_configs=TUNE_CONFIGS, on_trial=None,
  should_stop=None) -> TuningResult`;
  `top_trials(result, n=3) -> tuple[TrialRecord, ...]`;
  `format_trial(record) -> str`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_tuning.py`:

```python
from autofork.core.tuning import TrialRecord, TuningResult, quick_tune


def small_xy(n=60):
    """A learnable relationship, so trials differ in score rather than by luck."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 100, size=(n, 10))
    y = np.column_stack([X[:, 0] * 1.5 + 10, X[:, 1] * 0.8 + 5])
    return X, y


def test_quick_tune_returns_a_schema_valid_proposal():
    X, y = small_xy()
    result = quick_tune("hybrid-mlp-cnn", X, y, seed=42, n_configs=2)
    assert isinstance(result, TuningResult)
    assert result.tier == "hybrid-mlp-cnn"
    assert validate_hyperparams("hybrid-mlp-cnn", result.hyperparams) == (
        result.hyperparams
    )
    assert result.cancelled is False


def test_quick_tune_walks_every_rung():
    X, y = small_xy()
    result = quick_tune("hybrid-mlp-cnn", X, y, seed=42, n_configs=2)
    assert [trial.rung for trial in result.trials] == [1, 1, 2, 3]
    assert [trial.epochs for trial in result.trials] == [25, 25, 50, 100]
    assert all(isinstance(trial, TrialRecord) for trial in result.trials)


def test_quick_tune_reports_each_trial_with_the_running_total():
    X, y = small_xy()
    seen = []
    quick_tune(
        "hybrid-mlp-cnn", X, y, seed=42, n_configs=2,
        on_trial=lambda index, total, record: seen.append((index, total)),
    )
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_quick_tune_is_reproducible_under_the_same_seed():
    X, y = small_xy()
    a = quick_tune("hybrid-mlp-cnn", X, y, seed=7, n_configs=2)
    b = quick_tune("hybrid-mlp-cnn", X, y, seed=7, n_configs=2)
    assert a.hyperparams == b.hyperparams
    assert [t.score for t in a.trials] == [t.score for t in b.trials]


def test_should_stop_ends_the_ladder_and_marks_the_result():
    X, y = small_xy()
    result = quick_tune(
        "hybrid-mlp-cnn", X, y, seed=42, n_configs=4, should_stop=lambda: True
    )
    assert result.cancelled is True
    assert len(result.trials) == 1
    # A cancelled search still proposes the best it saw.
    assert validate_hyperparams("hybrid-mlp-cnn", result.hyperparams) == (
        result.hyperparams
    )


def test_no_trial_exceeds_its_rung_budget():
    X, y = small_xy()
    result = quick_tune("hybrid-mlp-cnn", X, y, seed=42, n_configs=2)
    for trial in result.trials:
        assert 0 < trial.epochs_run <= trial.epochs
    assert result.epoch_units <= ladder_epoch_units(2)


def test_the_proposal_carries_an_epoch_count_the_ladder_never_searched():
    X, y = small_xy()
    result = quick_tune("hybrid-mlp-cnn", X, y, seed=42, n_configs=2)
    for trial in result.trials:
        assert "epochs" not in trial.hyperparams
    assert result.hyperparams["epochs"] == 200  # the schema default


def test_the_winning_score_is_the_best_score_seen():
    X, y = small_xy()
    result = quick_tune("hybrid-mlp-cnn", X, y, seed=42, n_configs=2)
    assert result.score == min(trial.score for trial in result.trials)


def test_the_sklearn_tier_tunes_too():
    X, y = small_xy()
    result = quick_tune("sklearn-placeholder", X, y, seed=42, n_configs=2)
    assert set(result.hyperparams) == {
        "hidden_layer_sizes", "learning_rate_init", "alpha", "max_iter"
    }
    assert result.hyperparams["max_iter"] == 1000


def test_a_config_count_below_one_is_rejected():
    X, y = small_xy()
    with pytest.raises(ValueError):
        quick_tune("hybrid-mlp-cnn", X, y, seed=1, n_configs=0)


def test_top_trials_are_ranked_best_first():
    """The skill's deliverable is metrics for the top configurations, not just
    the winner: one good score means nothing without the spread beside it."""
    X, y = small_xy()
    result = quick_tune("hybrid-mlp-cnn", X, y, seed=42, n_configs=2)
    top = top_trials(result, n=3)
    assert len(top) == 3
    assert [t.score for t in top] == sorted(t.score for t in top)
    assert top[0].score == result.score


def test_top_trials_never_asks_for_more_than_it_has():
    X, y = small_xy()
    result = quick_tune("hybrid-mlp-cnn", X, y, seed=42, n_configs=2)
    assert len(top_trials(result, n=99)) == len(result.trials)


def test_a_trial_formats_as_one_readable_line():
    X, y = small_xy()
    result = quick_tune("hybrid-mlp-cnn", X, y, seed=42, n_configs=2)
    line = format_trial(result.trials[0])
    assert "lr=" in line
    assert "loss" in line
    # Log-scaled values need their exponent, not eight leading zeros.
    assert "e-" in line or "0." in line
```

Extend the import added at the start of this task:

```python
from autofork.core.tuning import (
    TrialRecord,
    TuningResult,
    format_trial,
    quick_tune,
    top_trials,
)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -q`
Expected: FAIL — `ImportError: cannot import name 'quick_tune'`.

- [ ] **Step 3: Implement the ladder**

Add to the imports at the top of `autofork/core/tuning.py`:

```python
from dataclasses import dataclass

from autofork.core.hyperparams import validate_hyperparams
from autofork.core.model import make_regressor
```

> `import optuna` is already there from Task 1; `optuna.trial.TrialState` needs
> no further import.

Append to `autofork/core/tuning.py`:

```python
@dataclass(frozen=True)
class TrialRecord:
    """One configuration run for one rung's budget."""

    index: int          # 1-based, across the whole ladder
    rung: int           # 1-based rung number
    hyperparams: dict   # the searched parameters only
    epochs: int         # the rung's budget
    epochs_run: int     # what early stopping actually used
    score: float        # best monitored loss; lower is better


@dataclass(frozen=True)
class TuningResult:
    """What one search proposes, and everything it tried on the way."""

    tier: str
    hyperparams: dict   # complete and schema-valid — ready for stage 2
    score: float
    trials: tuple[TrialRecord, ...]
    epoch_units: int    # epochs actually run, for reporting against the estimate
    cancelled: bool


def quick_tune(
    tier: str,
    X,
    y,
    seed: int,
    n_configs: int = TUNE_CONFIGS,
    on_trial=None,
    should_stop=None,
) -> TuningResult:
    """Successive halving over `n_configs` sampled configurations.

    Each trial is scored on the best loss its own epoch history reported —
    validation loss, since both tiers hold a split out. Every trial uses the
    same `seed`, so every trial holds out the same rows and the scores are
    comparable.

    A single held-out split rather than the cross-validation the tuning
    literature prefers: k-fold would multiply an already 700-epoch budget by k,
    and the ladder's own promotion step re-tests survivors at a longer budget,
    which is where a lucky split gets caught.

    Returns a proposal, never a model: the engineer still runs stage 3.
    """
    if n_configs < 1:
        raise ValueError("n_configs must be at least 1")

    study = make_study(seed)
    rungs = ladder(n_configs)
    total = sum(size for size, _ in rungs)
    epoch_key = TIER_ROLES[tier]["epochs"]

    trials: list[TrialRecord] = []
    survivors: list[dict] = []
    epoch_units = 0
    index = 0
    cancelled = False

    for rung_number, (size, epochs) in enumerate(rungs, start=1):
        scored: list[tuple[float, dict]] = []
        for position in range(min(size, n_configs if rung_number == 1 else len(survivors))):
            if rung_number == 1:
                # Ask and tell one at a time, so each configuration is chosen
                # in light of the previous ones' scores. Asking for all twelve
                # up front would leave TPE nothing to model.
                ask = study.ask()
                config = suggest_config(tier, ask)
            else:
                # Later rungs promote configurations that already have a trial.
                # Telling those again would feed TPE duplicate parameters at a
                # different budget and distort the model it builds.
                ask = None
                config = survivors[position]

            index += 1
            history: list = []

            def on_epoch(update, _history=history) -> bool:
                _history.append(update)
                return not (should_stop is not None and should_stop())

            # The rung budget goes straight to the constructor: it is below the
            # schema minimum by design, so validate_hyperparams would reject it.
            model = make_regressor(tier, seed=seed, **{**config, epoch_key: epochs})
            model.fit(X, y, on_epoch=on_epoch)

            score = min((update.loss for update in history), default=math.inf)
            epochs_run = history[-1].epoch if history else 0
            epoch_units += epochs_run

            if ask is not None:
                if math.isfinite(score):
                    study.tell(ask, score)
                else:
                    # A diverged trial has no usable number; recording it as a
                    # failure keeps TPE from modelling an infinity.
                    study.tell(ask, state=optuna.trial.TrialState.FAIL)

            record = TrialRecord(
                index=index,
                rung=rung_number,
                hyperparams=dict(config),
                epochs=epochs,
                epochs_run=epochs_run,
                score=score,
            )
            trials.append(record)
            scored.append((score, config))
            if on_trial is not None:
                on_trial(index, total, record)
            if should_stop is not None and should_stop():
                cancelled = True
                break
        if cancelled:
            break
        # Rank on score alone; the configs themselves are unorderable dicts.
        scored.sort(key=lambda pair: pair[0])
        survivors = [config for _, config in scored]

    # Best across all rungs rather than only the deepest: a deeper rung almost
    # always wins on loss anyway, and this still proposes something sensible
    # when the search was cancelled before reaching one.
    winner = min(trials, key=lambda record: record.score)
    return TuningResult(
        tier=tier,
        hyperparams=validate_hyperparams(tier, winner.hyperparams),
        score=winner.score,
        trials=tuple(trials),
        epoch_units=epoch_units,
        cancelled=cancelled,
    )


def top_trials(result: TuningResult, n: int = 3) -> tuple[TrialRecord, ...]:
    """The `n` best trials, best first.

    Reporting the top configurations rather than only the winner is what turns
    a search into evidence: a winning loss says nothing on its own, and the
    spread beside it tells the engineer whether the parameter mattered at all.
    """
    ranked = sorted(result.trials, key=lambda record: record.score)
    return tuple(ranked[:n])


def format_trial(record: TrialRecord) -> str:
    """One readable line per trial, for the Studio's search summary."""
    parts = []
    for key, value in record.hyperparams.items():
        # :g keeps a log-scaled 3.7e-05 legible instead of 0.000037.
        parts.append(f"{key}={value:g}" if isinstance(value, float) else f"{key}={value}")
    return f"{' · '.join(parts)} → loss {record.score:.4g} ({record.epochs_run} ep)"
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -q`
Expected: PASS, 29 tests. The training ones take a few seconds each.

- [ ] **Step 5: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: PASS. Nothing calls `quick_tune` yet; the app is unchanged.

- [ ] **Step 6: Commit**

```bash
git add autofork/core/tuning.py tests/test_tuning.py
git commit -m "feat(core): successive halving over an Optuna TPE sampler

quick_tune screens 12 configurations for 25 epochs, carries 4 to 50 and 2
to 100 - about 700 epoch-units, roughly 3.5 full runs. Each trial is
scored on the best loss its own epoch history reported, and every trial
shares the seed, so all trials hold out the same rows and their scores
are comparable. A single held-out split rather than k-fold: cross
validation would multiply the budget by k, and the promotion step already
re-tests survivors at a longer budget, which is where a lucky split gets
caught.

Rung 1 asks and tells one trial at a time so TPE chooses each
configuration in light of the previous ones' scores; later rungs promote
existing configurations and tell the study nothing, since a re-scored
duplicate at a different budget would distort the model TPE builds.

top_trials reports the best few rather than only the winner, because a
winning loss says nothing without the spread beside it.

It proposes and never accepts: the winner is validated against the schema
and handed back for the engineer to run as an ordinary attempt."
```

---

### Task 3: `TrainingWorker` runs the search off-thread

**Files:**
- Modify: `autofork/workers/training_worker.py`
- Test: `tests/test_training_worker.py`

**Interfaces:**
- Consumes: `quick_tune`, `TuningResult`, `TUNE_CONFIGS` (Tasks 1–2);
  the existing `MIN_ROWS`, `self._cancel`, `split_matrix`, `make_regressor`.
- Produces: signals `trial(int, int, object)`, `tuned(object)`, `rate(float)`;
  slots `tune(df, tier, seed, n_configs)` and `probe_rate(df, tier, seed)`;
  module constant `PROBE_EPOCHS = 5`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training_worker.py`:

```python
from autofork.core.tuning import TuningResult


def collect_tuning(worker):
    trials, results, failures = [], [], []
    worker.trial.connect(lambda index, total, record: trials.append((index, total)))
    worker.tuned.connect(results.append)
    worker.failed.connect(lambda message, field: failures.append((message, field)))
    return trials, results, failures


def test_tune_streams_trials_then_a_result(qtbot):
    worker = TrainingWorker()
    trials, results, failures = collect_tuning(worker)
    worker.tune(fake_matrix(), "hybrid-mlp-cnn", 42, 2)
    assert not failures
    assert trials == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert len(results) == 1
    assert isinstance(results[0], TuningResult)
    assert results[0].cancelled is False


def test_tuning_a_matrix_too_small_to_split_fails_clearly(qtbot):
    worker = TrainingWorker()
    _, results, failures = collect_tuning(worker)
    worker.tune(fake_matrix(4), "hybrid-mlp-cnn", 42, 2)
    assert not results
    assert failures[0][1] == "matrix"


def test_cancel_stops_the_ladder(qtbot):
    worker = TrainingWorker()
    trials, results, failures = collect_tuning(worker)
    worker.trial.connect(lambda *_: worker.cancel())
    worker.tune(fake_matrix(), "hybrid-mlp-cnn", 42, 4)
    assert not failures
    assert len(results) == 1
    assert results[0].cancelled is True
    assert len(results[0].trials) == 1


def test_a_cancel_left_over_does_not_stop_the_next_search(qtbot):
    worker = TrainingWorker()
    worker.cancel()
    trials, results, _ = collect_tuning(worker)
    worker.tune(fake_matrix(), "hybrid-mlp-cnn", 42, 2)
    assert results[0].cancelled is False
    assert len(trials) == 4


def test_probe_reports_a_positive_rate(qtbot):
    worker = TrainingWorker()
    rates = []
    worker.rate.connect(rates.append)
    worker.probe_rate(fake_matrix(), "hybrid-mlp-cnn", 42)
    assert len(rates) == 1
    assert rates[0] > 0.0


def test_probe_on_a_tiny_matrix_reports_nothing_and_does_not_fail(qtbot):
    """No matrix yet is the normal state on open, not an error worth a dialog."""
    worker = TrainingWorker()
    rates, failures = [], []
    worker.rate.connect(rates.append)
    worker.failed.connect(lambda message, field: failures.append((message, field)))
    worker.probe_rate(fake_matrix(4), "hybrid-mlp-cnn", 42)
    assert rates == []
    assert failures == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_worker.py -q`
Expected: FAIL — `AttributeError: 'TrainingWorker' object has no attribute 'trial'`.

- [ ] **Step 3: Implement**

In `autofork/workers/training_worker.py`, extend the imports:

```python
from autofork.core.hyperparams import (
    HyperparamError,
    TIER_ROLES,
    validate_hyperparams,
)
from autofork.core.tuning import TUNE_CONFIGS, quick_tune
```

Add the constant beside `MIN_ROWS`:

```python
# Epochs timed to get a seconds-per-epoch rate before the first real attempt.
PROBE_EPOCHS = 5
```

Add the three signals to the class, beside the existing ones:

```python
    trial = Signal(int, int, object)   # index, total, TrialRecord
    tuned = Signal(object)             # TuningResult
    rate = Signal(float)               # measured seconds per epoch
```

Append the two slots to the class:

```python
    def _training_split(self, df, seed: int):
        """Split, or emit the shared too-few-rows failure and return None."""
        if df is None or len(df) < MIN_ROWS:
            self.failed.emit(
                f"Need at least {MIN_ROWS} matrix rows to train. "
                "Widen the envelope or reduce the increment.",
                "matrix",
            )
            return None
        return split_matrix(df, seed=seed)

    @Slot(object, str, int, int)
    def tune(self, df, tier: str, seed: int, n_configs: int = TUNE_CONFIGS) -> None:
        """Run the search ladder, streaming one signal per trial."""
        try:
            self._cancel.clear()
            split = self._training_split(df, seed)
            if split is None:
                return
            X_train, _, y_train, _ = split
            result = quick_tune(
                tier,
                X_train,
                y_train,
                seed=seed,
                n_configs=n_configs,
                on_trial=lambda index, total, record: self.trial.emit(
                    index, total, record
                ),
                should_stop=self._cancel.is_set,
            )
            self.tuned.emit(result)
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            self.failed.emit(str(exc), "")

    @Slot(object, str, int)
    def probe_rate(self, df, tier: str, seed: int) -> None:
        """Time a short fit so the cost estimate has a rate before attempt one.

        Stays silent on a matrix too small to train: the Studio probes as soon
        as it has a matrix, and "not enough rows yet" is an ordinary state
        there, not something worth a failure dialog.
        """
        try:
            if df is None or len(df) < MIN_ROWS:
                return
            X_train, _, y_train, _ = split_matrix(df, seed=seed)
            history: list = []
            model = make_regressor(
                tier, seed=seed, **{TIER_ROLES[tier]["epochs"]: PROBE_EPOCHS}
            )
            started = time.perf_counter()
            model.fit(
                X_train, y_train,
                on_epoch=lambda update: (history.append(update), True)[1],
            )
            elapsed = time.perf_counter() - started
            epochs = history[-1].epoch if history else PROBE_EPOCHS
            self.rate.emit(elapsed / max(1, epochs))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc), "")
```

Then replace the row check inside the existing `train` slot with the shared
helper, so the two paths cannot drift apart:

```python
            split = self._training_split(df, seed)
            if split is None:
                return
            X_train, X_test, y_train, y_test = split
```

(That replaces the `if df is None or len(df) < MIN_ROWS:` block and the
`X_train, X_test, y_train, y_test = split_matrix(df, seed=seed)` line. The
`hp = validate_hyperparams(...)` call stays where it is, before the check.)

- [ ] **Step 4: Run the worker tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_worker.py -q`
Expected: PASS, 13 tests.

- [ ] **Step 5: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: PASS. The Studio has no tuning button yet, so the app is unchanged.

- [ ] **Step 6: Commit**

```bash
git add autofork/workers/training_worker.py tests/test_training_worker.py
git commit -m "feat(workers): off-thread tuning and a rate probe

tune() runs the ladder on the worker thread and emits one trial signal per
configuration, cancelled through the same threading.Event as ordinary
training. probe_rate() times a 5-epoch fit so the cost estimate has a
measured seconds-per-epoch before the engineer's first real attempt.

The too-few-rows check moves into one helper both slots call, so the two
paths cannot drift apart."
```

---

### Task 4: The panel's Auto-tune action and cost estimate

Entry point one (spec section 5): tuning's job here is to *fill in* stage 2, so
it lives in the hyperparameter panel as a secondary action.

**Files:**
- Modify: `autofork/ui/widgets/training_studio/model_panel.py`
- Test: `tests/test_training_studio_widgets.py`

**Interfaces:**
- Consumes: `TUNE_CONFIGS`, `WARN_SECONDS`, `estimate_seconds` (Task 1).
- Produces: `ModelPanel.tune_requested` signal; widgets `btn_tune`,
  `estimate_label`; methods `set_rate(seconds_per_epoch | None)`,
  `tune_armed` (read-only bool). `set_enabled_inputs` also gates `btn_tune`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training_studio_widgets.py`:

```python
def test_the_panel_offers_tuning_with_no_estimate_yet(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.btn_tune.text() == "Auto-tune"
    assert "12 configs" in panel.estimate_label.text()


def test_a_measured_rate_becomes_a_seconds_estimate(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rate(0.02)  # 700 epoch-units -> about 14 s
    assert "14 s" in panel.estimate_label.text()
    assert "12 configs" in panel.estimate_label.text()


def test_a_short_estimate_starts_tuning_on_the_first_click(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rate(0.02)
    requested = []
    panel.tune_requested.connect(lambda: requested.append(1))
    panel.btn_tune.click()
    assert requested == [1]
    assert panel.tune_armed is False


def test_a_long_estimate_needs_a_second_click(qtbot):
    """Spec section 3: no fixed 'this may take a while' - only a measured one."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rate(0.5)  # 700 epoch-units -> 350 s
    requested = []
    panel.tune_requested.connect(lambda: requested.append(1))

    panel.btn_tune.click()
    assert requested == []
    assert panel.tune_armed is True
    assert "confirm" in panel.btn_tune.text().lower()

    panel.btn_tune.click()
    assert requested == [1]
    assert panel.tune_armed is False
    assert panel.btn_tune.text() == "Auto-tune"


def test_a_long_estimate_is_shown_in_amber(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rate(0.5)
    assert COLORS["amber"] in panel.estimate_label.styleSheet()
    panel.set_rate(0.02)
    assert COLORS["amber"] not in panel.estimate_label.styleSheet()


def test_a_new_rate_disarms_a_pending_confirmation(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rate(0.5)
    panel.btn_tune.click()
    assert panel.tune_armed is True
    panel.set_rate(0.02)
    assert panel.tune_armed is False


def test_disabling_the_inputs_disables_tuning_too(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_enabled_inputs(False)
    assert panel.btn_tune.isEnabled() is False
    panel.set_enabled_inputs(True)
    assert panel.btn_tune.isEnabled() is True
```

Extend the import at the top of the file:

```python
from autofork.ui.theme import COLORS
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: FAIL — `AttributeError: 'ModelPanel' object has no attribute 'btn_tune'`.

- [ ] **Step 3: Implement**

In `autofork/ui/widgets/training_studio/model_panel.py`, extend the imports:

```python
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from autofork.core.tuning import TUNE_CONFIGS, WARN_SECONDS, estimate_seconds
```

In `__init__`, after `self.error_label` is created and before the layout is
assembled, add:

```python
        self._rate: float | None = None
        self._armed = False

        self.btn_tune = QPushButton("Auto-tune")
        self.btn_tune.clicked.connect(self._on_tune_clicked)
        self.estimate_label = QLabel("")
        self.estimate_label.setObjectName("Eyebrow")
        self.estimate_label.setWordWrap(True)
```

Add both to the layout, directly after `self.form_host` and before
`self.error_label`:

```python
        layout.addWidget(self.form_host)
        layout.addWidget(self.btn_tune)
        layout.addWidget(self.estimate_label)
        layout.addWidget(self.error_label)
```

At the end of `__init__`, after `self._build_form()`, add:

```python
        self._refresh_estimate()
```

Add the signal beside `tier_changed`:

```python
    tune_requested = Signal()
```

Append these methods to the class:

```python
    @property
    def tune_armed(self) -> bool:
        """True when a long search is waiting for its confirming second click."""
        return self._armed

    def set_rate(self, seconds_per_epoch: float | None) -> None:
        """Record a measured seconds-per-epoch and redraw the cost estimate."""
        self._rate = seconds_per_epoch
        self._disarm()
        self._refresh_estimate()

    def _disarm(self) -> None:
        self._armed = False
        self.btn_tune.setText("Auto-tune")

    def _refresh_estimate(self) -> None:
        if self._rate is None:
            self.estimate_label.setText(f"{TUNE_CONFIGS} configs · estimating…")
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
            return
        seconds = estimate_seconds(self._rate, TUNE_CONFIGS)
        text = f"{TUNE_CONFIGS} configs · ≈ {seconds:.0f} s"
        if seconds > WARN_SECONDS:
            # A warning that fires on a 12-second job trains engineers to
            # ignore it, so it only appears once the measured cost earns it.
            self.estimate_label.setText(f"{text} · long run, click twice")
            self.estimate_label.setStyleSheet(f"color:{COLORS['amber']};")
        else:
            self.estimate_label.setText(text)
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")

    def _on_tune_clicked(self) -> None:
        long_run = (
            self._rate is not None
            and estimate_seconds(self._rate, TUNE_CONFIGS) > WARN_SECONDS
        )
        if long_run and not self._armed:
            self._armed = True
            self.btn_tune.setText("Auto-tune — confirm")
            return
        self._disarm()
        self.tune_requested.emit()
```

Extend `set_enabled_inputs` so tuning is gated with the rest of stage 2:

```python
    def set_enabled_inputs(self, enabled: bool) -> None:
        self.tier_combo.setEnabled(enabled)
        self.form_host.setEnabled(enabled)
        self.btn_tune.setEnabled(enabled)
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: PASS, 30 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/training_studio/model_panel.py tests/test_training_studio_widgets.py
git commit -m "feat(ui): Auto-tune action with a measured cost estimate

The estimate multiplies the ladder's 700 epoch-units by a seconds-per-epoch
measured on this machine, so the number shown is this engineer's cost and
not a guess. Only above a measured 60 s does the row turn amber and the
button ask for a second click: a fixed warning that fires on a 12-second
job teaches people to click through warnings that matter."
```

---

### Task 5: Auto-tune as the banner's second suggested action

Entry point two (spec section 5). The verdict table offers it on a plateau —
the state where "lower the learning rate" is a guess and a search is not.
Below the baseline it stays hidden: no hyperparameter recovers a signal the
data does not contain.

**Files:**
- Modify: `autofork/ui/widgets/training_studio/verdict_banner.py`
- Test: `tests/test_training_studio_widgets.py`

**Interfaces:**
- Consumes: `ConvergenceVerdict`, `Suggestion` (unchanged).
- Produces: `VerdictBanner.tune_requested` signal; widget `btn_tune`;
  read-only `tune_visible`. `set_verdict` and `clear` keep their signatures.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training_studio_widgets.py`:

```python
def test_a_plateau_offers_tuning_beside_the_suggestion(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, True, "Stopped improving."),
        Suggestion("Lower learning rate", {"lr": 0.003}),
    )
    assert banner.tune_visible is True
    assert banner.suggestion_visible is True


def test_a_converged_run_does_not_offer_tuning(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("converged", 63, True, "Converged at epoch 63."), None
    )
    assert banner.tune_visible is False


def test_a_diverging_run_does_not_offer_tuning(qtbot):
    """Divergence has one known cause and one known fix - search would waste time."""
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("diverging", 40, True, "Loss increased."),
        Suggestion("Lower learning rate", {"lr": 0.001}),
    )
    assert banner.tune_visible is False


def test_below_the_baseline_tuning_is_not_offered(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, False, "Stopped improving."),
        Suggestion("Lower learning rate", {"lr": 0.003}),
    )
    assert banner.tune_visible is False


def test_clicking_banner_tuning_emits_the_request(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, True, "Stopped improving."),
        Suggestion("Lower learning rate", {"lr": 0.003}),
    )
    requested = []
    banner.tune_requested.connect(lambda: requested.append(1))
    banner.btn_tune.click()
    assert requested == [1]


def test_clear_hides_the_tuning_action_too(qtbot):
    banner = VerdictBanner()
    qtbot.addWidget(banner)
    banner.set_verdict(
        ConvergenceVerdict("plateau", 200, True, "Stopped improving."),
        Suggestion("Lower learning rate", {"lr": 0.003}),
    )
    banner.clear()
    assert banner.tune_visible is False
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: FAIL — `AttributeError: 'VerdictBanner' object has no attribute 'tune_visible'`.

- [ ] **Step 3: Implement**

In `autofork/ui/widgets/training_studio/verdict_banner.py`, add the constant
under `_TONE`:

```python
# Verdicts where a search beats a guess. Not divergence: that has one known
# cause and one known fix, so a ladder would burn 700 epochs to rediscover it.
_TUNABLE_STATES = frozenset({"plateau"})
```

Add the signal beside `suggestion_accepted`:

```python
    tune_requested = Signal()
```

In `__init__`, after `self.button` is created, add:

```python
        self.btn_tune = QPushButton("Auto-tune")
        self.btn_tune.clicked.connect(self.tune_requested.emit)
        self.btn_tune.setVisible(False)
```

and add it to the row, after the suggestion button:

```python
        row.addWidget(self.button)
        row.addWidget(self.btn_tune)
```

Add the property beside `suggestion_visible`:

```python
    @property
    def tune_visible(self) -> bool:
        # isHidden(), not isVisible(): the latter is False whenever the parent
        # window is not on screen, which says nothing about this button.
        return not self.btn_tune.isHidden()
```

In `set_verdict`, hide it on the below-baseline path — add the line beside the
existing `self.button.setVisible(False)` in that branch:

```python
            self.button.setVisible(False)
            self.btn_tune.setVisible(False)
            return
```

and set it on the normal path, directly before the `if suggestion is None:` block:

```python
        self.btn_tune.setVisible(verdict.state in _TUNABLE_STATES)
```

In `clear`, add:

```python
        self.btn_tune.setVisible(False)
```

- [ ] **Step 4: Run the tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: PASS, 36 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/training_studio/verdict_banner.py tests/test_training_studio_widgets.py
git commit -m "feat(ui): offer Auto-tune from the verdict banner on a plateau

A plateau is the one verdict where 'lower the learning rate' is a guess,
so the search earns its place beside it. Divergence is excluded - it has a
known cause and a known fix - and so is anything below the baseline, where
no hyperparameter recovers a signal the data does not contain."
```

---

### Task 6: Wire tuning into the Studio, and record tuned attempts

**Files:**
- Modify: `autofork/ui/widgets/training_studio/dialog.py`
- Modify: `autofork/ui/main_window.py`
- Test: `tests/test_training_studio.py`

**Interfaces:**
- Consumes: `ModelPanel.tune_requested`, `VerdictBanner.tune_requested`
  (Tasks 4–5); `TrainingWorker.tune` / `probe_rate` / `trial` / `tuned` / `rate`
  (Task 3); `TUNE_CONFIGS` (Task 1); `AttemptRecord` (phase C).
- Produces: `TrainingStudioDialog.request_tune`, `.request_probe` signals;
  `.tune_status` label; `.last_attempt_record` property; `_start_tuning(direct=False)`.
  `MainWindow._on_model_accepted` persists `studio.last_attempt_record` instead
  of building its own.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training_studio.py`:

First, extend the existing `studio` fixture so its searches are small. A full
12-config ladder is 700 epoch-units and would put minutes into the suite; the
ladder's shape is already covered by `tests/test_tuning.py`, so what these tests
need from it is only that it runs and reports. Add one line to the fixture:

```python
@pytest.fixture
def studio(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    dialog.set_matrix(fake_matrix(), seed=42)
    dialog.model_panel.set_tier("hybrid-mlp-cnn")
    dialog.model_panel.set_values({"epochs": 50})
    dialog.tune_configs = 2  # ladder(2) -> 2 + 1 + 1 = 4 trials
    return dialog
```

Then append:

```python
def tune_once(dialog):
    """Run one search on this thread, bypassing the queued signal."""
    dialog._start_tuning(direct=True)


def test_a_search_prefills_the_form(studio):
    proposals = []
    studio.worker.tuned.connect(proposals.append)
    tune_once(studio)
    assert studio.model_panel.values() == proposals[0].hyperparams


def test_a_search_reports_its_trials(studio):
    tune_once(studio)
    assert "4" in studio.tune_status.text()


def test_a_search_reports_its_best_configurations(studio):
    """The skill's deliverable: metrics for the top configurations, not just
    the one that won."""
    tune_once(studio)
    text = studio.tune_status.text()
    assert "Best configurations:" in text
    assert text.count("loss") >= 3
    assert "lr=" in text


def test_a_search_does_not_count_as_an_attempt(studio):
    """Tuning proposes; the engineer still runs stage 3 (spec section 3)."""
    tune_once(studio)
    assert studio.attempt_count == 0
    assert studio.attempts.table.rowCount() == 0
    assert studio.btn_use.isEnabled() is False


def test_an_attempt_after_a_search_is_recorded_as_tuned(studio):
    tune_once(studio)
    train_once(studio)
    assert studio.last_attempt_record.source == "tuned"


def test_the_attempt_after_that_is_manual_again(studio):
    tune_once(studio)
    train_once(studio)
    train_once(studio)
    assert studio.last_attempt_record.source == "manual"


def test_an_attempt_without_tuning_is_manual(studio):
    train_once(studio)
    assert studio.last_attempt_record.source == "manual"


def test_the_banner_entry_point_reaches_the_search(studio, monkeypatch):
    """Both entry points are one implementation (spec section 5)."""
    calls = []
    monkeypatch.setattr(studio, "_start_tuning", lambda *a, **k: calls.append("banner"))
    studio.banner.tune_requested.emit()
    assert calls == ["banner"]


def test_the_panel_entry_point_reaches_the_same_search(studio, monkeypatch):
    calls = []
    monkeypatch.setattr(studio, "_start_tuning", lambda *a, **k: calls.append("panel"))
    studio.model_panel.tune_requested.emit()
    assert calls == ["panel"]


def test_tuning_without_a_matrix_does_nothing(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    proposals = []
    dialog.worker.tuned.connect(proposals.append)
    dialog._start_tuning(direct=True)
    assert proposals == []
    assert dialog.tune_status.text() == ""


def test_a_finished_attempt_updates_the_cost_estimate(studio):
    """The engineer's own last run is a better rate than any probe."""
    assert "estimating" in studio.model_panel.estimate_label.text()
    train_once(studio)
    assert "estimating" not in studio.model_panel.estimate_label.text()


def test_no_probe_runs_while_the_window_is_unshown(studio):
    """Probing on show, not on set_matrix, keeps the tests thread-free."""
    assert studio.thread.isRunning() is False


def test_reset_clears_the_tuning_status(studio):
    tune_once(studio)
    studio.reset()
    assert studio.tune_status.text() == ""
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio.py -q`
Expected: FAIL — `AttributeError: 'TrainingStudioDialog' object has no attribute '_start_tuning'`.

- [ ] **Step 3: Wire the dialog**

In `autofork/ui/widgets/training_studio/dialog.py`, extend the imports:

```python
from autofork.core.tuning import TUNE_CONFIGS, format_trial, top_trials
```

Add the two signals beside the existing ones:

```python
    request_tune = Signal(object, str, int, int)
    request_probe = Signal(object, str, int)
```

In `__init__`, beside the other state fields, add:

```python
        self._next_source = "manual"
        self._last_record = None
        self._probed = False
        # Instance-level so tests can shrink the ladder; the ladder's own shape
        # is covered by tests/test_tuning.py, not by driving the whole window.
        self.tune_configs = TUNE_CONFIGS
```

In `_build_ui`, create the status label after `self.btn_stop` and add it to the
left rail:

```python
        self.tune_status = QLabel("")
        self.tune_status.setObjectName("Eyebrow")
        self.tune_status.setWordWrap(True)
```

```python
        rail.addWidget(self.btn_train)
        rail.addWidget(self.btn_stop)
        rail.addWidget(self.tune_status)
        rail.addStretch(1)
```

Connect both entry points, beside the existing `banner.suggestion_accepted`
connection:

```python
        self.banner.suggestion_accepted.connect(self._on_suggestion)
        self.banner.tune_requested.connect(lambda: self._start_tuning())
        self.model_panel.tune_requested.connect(lambda: self._start_tuning())
```

In `_start_worker`, add the new connections:

```python
        self.request_tune.connect(self.worker.tune)
        self.request_probe.connect(self.worker.probe_rate)
        self.worker.trial.connect(self._on_trial)
        self.worker.tuned.connect(self._on_tuned)
        self.worker.rate.connect(self._on_rate)
```

Add the public accessor beside `attempt_count`:

```python
    @property
    def last_attempt_record(self):
        """The AttemptRecord for the most recent attempt, or None."""
        return self._last_record
```

Extend `set_matrix` so a new matrix invalidates the rate, and probe from
`showEvent` rather than here. Epoch cost scales with the matrix, so a rate
measured on the previous one is worthless; and probing on show keeps the
thread out of every test that merely constructs a Studio:

```python
    def set_matrix(self, df, seed: int) -> None:
        self._matrix = df
        self._seed = seed
        self.btn_train.setEnabled(df is not None)
        # Epoch cost scales with the row count, so the old rate no longer holds.
        self._probed = False
        self.model_panel.set_rate(None)
        self._maybe_probe()
        self._refresh_stages()

    def _maybe_probe(self) -> None:
        """Measure seconds-per-epoch once per matrix, on the worker thread."""
        if self._matrix is None or self._probed or not self.thread.isRunning():
            return
        self._probed = True
        self.request_probe.emit(self._matrix, self.model_panel.tier, self._seed)

    def showEvent(self, event) -> None:
        """Start the worker and get an estimate on screen before anything runs."""
        super().showEvent(event)
        if not self.thread.isRunning():
            self.thread.start()
        self._maybe_probe()
```

Extend `reset`:

```python
    def reset(self) -> None:
        self._attempt_count = 0
        self._last_outcome = None
        self._last_record = None
        self._next_source = "manual"
        self.attempts.clear()
        self.chart.clear()
        self.banner.clear()
        self.tune_status.setText("")
        self.btn_use.setEnabled(False)
        self._refresh_stages()
```

Add the tuning action beside `_start_attempt`:

```python
    def _start_tuning(self, direct: bool = False) -> None:
        """Begin one search. `direct=True` runs it on this thread, for tests."""
        if self._matrix is None or self._training:
            return
        self.model_panel.clear_error()
        self._set_training(True)
        # No total yet: the ladder runs more trials than n_configs (12 -> 4 -> 2
        # is 18), and the worker's first trial signal carries the real figure.
        self.tune_status.setText("Searching · starting…")
        tier = self.model_panel.tier
        if direct:
            self.worker.tune(self._matrix, tier, self._seed, self.tune_configs)
        else:
            if not self.thread.isRunning():
                self.thread.start()
            self.request_tune.emit(
                self._matrix, tier, self._seed, self.tune_configs
            )
```

Add the three handlers beside `_on_finished`:

```python
    def _on_trial(self, index: int, total: int, record) -> None:
        self.tune_status.setText(f"Searching · trial {index} / {total}")

    def _on_tuned(self, result) -> None:
        """Fill stage 2 with the proposal. Tuning never accepts a model itself."""
        self.model_panel.set_values(result.hyperparams)
        self._next_source = "tuned"
        ending = "stopped early" if result.cancelled else "done"
        # The top configurations, not just the winner: a winning loss says
        # nothing without the runners-up beside it to show the spread.
        lines = [
            f"Search {ending} · {len(result.trials)} trials · "
            f"{result.epoch_units} epochs · press Train to use it",
            "Best configurations:",
        ]
        lines += [f"  {index}. {format_trial(record)}"
                  for index, record in enumerate(top_trials(result), start=1)]
        self.tune_status.setText("\n".join(lines))
        self._set_training(False)

    def _on_rate(self, seconds_per_epoch: float) -> None:
        self.model_panel.set_rate(seconds_per_epoch)
```

In `_on_finished`, keep the record and stamp its source. Replace the record
line and add the rate update:

```python
        record = AttemptRecord.from_outcome(
            self._attempt_count, outcome, source=self._next_source
        )
        self._last_record = record
        self._next_source = "manual"
        self.attempts.add(record)

        if outcome.epochs_run:
            # The engineer's own run beats the probe as a rate measurement.
            self.model_panel.set_rate(outcome.duration_s / outcome.epochs_run)
```

- [ ] **Step 4: Persist the record the Studio already built**

In `autofork/ui/main_window.py`, `_on_model_accepted` currently constructs its
own `AttemptRecord`, which would lose the `source` the Studio just stamped.
Replace that construction with the Studio's record:

```python
        if self.current_run_id:
            record = self.studio.last_attempt_record
            if record is not None:
                self.store.append_attempt(self.current_run_id, record)
                self.store.set_chosen_attempt(self.current_run_id, record.n)
            self.store.save_training(
                self.current_run_id, outcome.model, metrics,
                self.report_dialog.charts.to_png_bytes(),
            )
```

The `from autofork.core.training import AttemptRecord` import is now unused in
`main_window.py` — remove it.

- [ ] **Step 5: Run the Studio tests**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio.py -q`
Expected: PASS, 25 tests.

- [ ] **Step 6: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: PASS. Record the printed test count — Step 7 needs the real number.

- [ ] **Step 7: Update `CLAUDE.md`**

Replace the last sentence of the "Training Studio (2026-07-26)" paragraph:

```markdown
Automatic hyperparameter tuning (spec phase D) is still deferred.
```

with:

```markdown
Auto-tune (spec phase D) runs a budgeted random search with successive halving
(`core/tuning.py`: 12 configs × 25 epochs → 4 × 50 → 2 × 100) from either the
hyperparameter panel or the verdict banner's plateau advice; it fills stage 2
and the engineer still presses Train, so the attempt is recorded with
`source: "tuned"`. It reports its top configurations, not only the winner. The
cost estimate multiplies the ladder's 700 epoch-units by a seconds-per-epoch
measured on this machine, and only above 60 s does the row turn amber and ask
for a confirming second click. Bayesian optimisation and external tuning
services stay out by spec decision (sections 10 and Scope boundaries).
```

Update the architecture tree, adding the module beside `hyperparams.py`:

```
│   ├── tuning.py        # phase D: successive-halving search + cost estimate
```

Update the test count in the Status section's first paragraph to the number
from Step 6.

- [ ] **Step 8: Commit**

```bash
git add autofork/ui/widgets/training_studio/dialog.py autofork/ui/main_window.py \
        tests/test_training_studio.py CLAUDE.md
git commit -m "feat(ui): wire Auto-tune into the Training Studio

Both entry points - the panel's secondary action and the banner's plateau
advice - reach one implementation. A search fills stage 2 and stops there:
it is not an attempt, does not enable 'Use this model', and leaves the
engineer to press Train, which is what makes the tuned run comparable with
every other row in the history.

That run is recorded with source 'tuned' and the next one reverts to
'manual'. The Studio now owns attempt-record construction and the main
window persists what it built, so the source cannot be lost on the way to
run_meta.json."
```

---

## What this plan does not cover

Phase D is the last phase in the spec, so nothing further is deferred by it.
Two things it deliberately leaves alone:

- **Optuna's pruners, storage, and dashboard.** Only the sampler is used. A
  pruner would take the epoch budget out of this module's hands and make the
  cost estimate unknowable in advance; storage and the dashboard are the
  "service beside `runs/`" the spec's scope boundary still rejects.
- **Cross-run comparison.** `attempts` lives per run. A leaderboard across runs
  is a separate feature built on `run_meta.json`, and section 10 rejects
  external tracking services for it.

The strain function remains a stub, so every metric a search optimises is still
PLACEHOLDER. Auto-tune finds the best hyperparameters for invented physics; it
becomes meaningful at M5, when real bench measurements replace `generate_strain()`.
