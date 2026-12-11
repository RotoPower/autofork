# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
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

import itertools
import math
from dataclasses import dataclass

from typing import TYPE_CHECKING

import numpy as np

from autofork.core.errors import missing_extra
from autofork.core.hyperparams import (
    HYBRID_TIER,
    HYPERPARAM_SCHEMA,
    PARAMS_PER_ROW,
    TIER_ROLES,
    HyperparamSpec,
    is_iterative,
    is_searchable,
    n_params,
    searchable_specs,
    validate_hyperparams,
)
from autofork.core.model import make_regressor

if TYPE_CHECKING:
    import optuna


def _optuna():
    """Import Optuna on first use — it is the `tune` extra, not a core dependency.

    Everything else in this module (budgets, ladders, the search-space helpers
    the model panel reads) works without it; only a search itself needs the
    sampler. A literal `import` statement, so PyInstaller still collects it.
    """
    try:
        import optuna
    except ModuleNotFoundError as exc:
        raise missing_extra(
            exc, "optuna", "tune", "Hyperparameter search"
        ) from exc
    return optuna


# Configurations the first rung screens, unless the caller says otherwise.
TUNE_CONFIGS = 12
# Configurations to screen, by matrix size. A full-size search against a small
# grid overfits the search itself, and the wider configurations would carry more
# parameters than there are training rows.
ROW_BUDGETS = ((100, 15), (500, 30), (2000, 50))
MAX_CONFIGS = 80
# Per-tier override. The hybrid's full space (tier 1 + every tier-2 tick) prices
# at 97 configurations, so the shared 80 clipped exactly the case a wide space
# exists for; 120 is the smallest ceiling at which the clamp stops biting, and
# anything above it changes nothing because the tickable list ends at 19
# parameters. Per-tier rather than a higher global: PCR is closed-form, its full
# space prices at 37, and 80 never binds on it -- raising the shared constant
# would alter the contract of a tier that asked for nothing.
TIER_MAX_CONFIGS = {HYBRID_TIER: 120}
# Below five, every TPE draw is random startup (TPE_STARTUP_TRIALS = 4) and the
# search is a random search wearing a Bayesian label. Lived in model_panel.py
# while the engineer typed the number; it belongs beside the formula that
# applies it now that nobody types it.
MIN_CONFIGS = 5

# The derived budget: information content, not dimension count. Each parameter
# contributes the bits it adds to the space; the total is multiplied by a
# configurations-per-bit constant and a row multiplier.
#
# Bits rather than one budget per ticked parameter, because ticking `whiten`
# (2 values) is not the amount of extra work ticking `n_components` (10) is.
# Bits price them at 1 and 3.3, which is the ratio of the work actually added;
# a per-dimension formula prices them the same and overshoots PCR's full space.
CONFIGS_PER_BIT = 2.25
# A continuous range has no cell count to measure. Four bits is worth ~16
# samples, about what a log-scaled range over three decades needs before TPE has
# anything to model.
CONT_BITS = 4.0
# Deliberately the same thresholds as ROW_BUDGETS: rows scale the budget rather
# than setting it, so the reason `configs_for_rows` exists (a full-size search
# against a small grid overfits the search itself) applies here as a cap on
# ambition, not as the source of the number.
ROW_MULTIPLIERS = ((100, 1.0), (500, 1.5), (2000, 2.0))
TOP_MULTIPLIER = 2.5


def configs_for_rows(n_rows: int) -> int:
    """Screening budget for a matrix of `n_rows`.

    Superseded in the UI by `configs_for_space`, which prices the parameters the
    engineer actually ticked. It stays as the worker's default for
    `n_configs=0` — the non-UI path, which has no ticked space to price.
    """
    for limit, configs in ROW_BUDGETS:
        if n_rows < limit:
            return configs
    return MAX_CONFIGS


def max_configs(tier: str | None = None) -> int:
    """The screening ceiling for `tier`, or the shared one when unknown."""
    return TIER_MAX_CONFIGS.get(tier, MAX_CONFIGS)


def space_bits(specs: tuple[HyperparamSpec, ...]) -> float:
    """Information a search space carries, in bits.

    A choice contributes log2 of the values it offers; a range contributes
    CONT_BITS, because a continuous parameter has no cell count to measure --
    except a small integer range, which does: `n_conv_layers` over 1..2 is
    exactly one bit of work, and pricing it at four would buy four times the
    budget for a coin flip.
    """
    total = 0.0
    for spec in specs:
        if spec.kind == "choice":
            total += math.log2(len(spec.choices))
        elif spec.kind == "int" and spec.low is not None and spec.high is not None:
            total += min(CONT_BITS, math.log2(int(spec.high) - int(spec.low) + 1))
        else:
            total += CONT_BITS
    return total


def _row_multiplier(n_rows: int | None) -> float:
    """How much ambition the matrix size affords. Unknown reads as the smallest."""
    if not n_rows:
        return ROW_MULTIPLIERS[0][1]
    for limit, multiplier in ROW_MULTIPLIERS:
        if n_rows < limit:
            return multiplier
    return TOP_MULTIPLIER


def configs_for_space(
    specs: tuple[HyperparamSpec, ...], n_rows: int | None, tier: str | None = None
) -> int:
    """Screening budget for the space the engineer ticked, on a matrix of n_rows.

    This is what replaced the manual Configs field. The engineer had no way to
    choose that number: answering it well needed TPE's startup behaviour and how
    much of a space a given sample count covers, and the default it carried was
    scaled to the *matrix*, so ticking four more parameters did not move it.
    """
    raw = CONFIGS_PER_BIT * space_bits(specs) * _row_multiplier(n_rows)
    return max(MIN_CONFIGS, min(max_configs(tier), round(raw)))


# Random trials TPE draws before it starts modelling. Optuna's default is 10,
# which on a 12-configuration rung would leave only two of them guided.
TPE_STARTUP_TRIALS = 4
# Lower bound for the positive branch of a zero-reachable log parameter, when the
# spec's own low is 0.0 (which a log draw cannot represent).
LOG_FLOOR = 1e-6
# An int range at least this many times its low is drawn on a log scale.
INT_LOG_SPAN = 10
# Epoch budget per rung. Deliberately below the schema's epoch minimum: a rung
# is a screening run, not a trained model, so these never pass through
# validate_hyperparams — the ladder hands them straight to make_regressor.
#
# Raised from (25, 50, 100) when dropout entered tier 1: a heavily regularised
# configuration needs more epochs before its value shows, and a 25-epoch first
# rung eliminated it before it had learned anything.
LADDER_EPOCHS = (50, 100, 200)
# Survivors per rung, as a divisor of n_configs. 12 -> 12, 4, 2, which is the
# table the spec fixes.
LADDER_DIVISORS = (1, 3, 6)
# Above this estimate the Studio turns amber and asks for a second click.
WARN_SECONDS = 60.0

def _require_searchable(tier: str) -> None:
    """A search needs a space to vary."""
    if not is_searchable(tier):
        raise ValueError(f"{tier!r} has no hyperparameter space to search")


def search_specs(tier: str) -> tuple[HyperparamSpec, ...]:
    """The **default** space: the tier-1 parameters, in declaration order.

    Two exclusions. The epoch parameter belongs to the ladder, which sets it per
    rung — a closed-form tier has none. And tier-2 parameters start held at their
    defaults: on a budget of ~15 configurations, of which the first few are TPE's
    random startup, every extra dimension thins the guided draws that remain.

    This is only the default. The engineer ticks whichever parameters they want
    searched in the model panel, and `hyperparams.searchable_specs` is the full
    list that panel renders.
    """
    _require_searchable(tier)
    return tuple(spec for spec in searchable_specs(tier) if spec.tier <= 1)


def space_to_dict(specs: tuple[HyperparamSpec, ...]) -> dict:
    """JSON-ready description of a search space, for run_meta.json."""
    described: dict = {}
    for spec in specs:
        if spec.kind == "choice":
            described[spec.name] = {"choices": list(spec.choices)}
        else:
            described[spec.name] = {"low": spec.low, "high": spec.high}
    return described


def _count(tier, config, n_train, n_features) -> int:
    """`n_params`, at the caller's feature width when it has one."""
    if n_features is None:
        return n_params(tier, config, n_train=n_train)
    return n_params(tier, config, n_train=n_train, n_features=n_features)


def budget_applies(tier: str, n_train: int, n_features: int | None = None) -> bool:
    """True when the tier's *default* configuration fits the parameter ceiling.

    When it does not, the filter is disabled rather than rejecting the entire
    search space, and the model panel's advisory carries the message instead.
    Get it wrong and Auto-tune deadlocks on the app's own defaults.

    The default, deliberately, and not the smallest configuration the space can
    reach. Now that `_Net` is configured rather than fixed, the hybrid tier's
    floor is around 470 parameters — under the 780-parameter ceiling of the
    default 78-row grid, so a cheapest-fits test would switch the filter on and
    then fail all but a corner of the space, the app's own 9,090-parameter
    default among them. A tier is filtered only once its ordinary setting fits.
    """
    return _count(tier, {}, None, n_features) <= PARAMS_PER_ROW * n_train


def ladder(
    n_configs: int = TUNE_CONFIGS, tier: str = HYBRID_TIER
) -> tuple[tuple[int, int | None], ...]:
    """Return ((configs, epochs), ...) per rung — widest and cheapest first.

    A closed-form tier gets one flat rung with no epoch budget: `None` means
    "inject nothing". Successive halving over millisecond fits would buy no wall
    clock while adding a second, noisier promotion criterion — and a fold score
    is exactly the criterion the selection-hygiene audit measured as too noisy
    to rank on (+/-52..94 against a best mean of 213..314).
    """
    if not is_iterative(tier):
        return ((max(1, int(n_configs)), None),)
    return tuple(
        (max(1, n_configs // divisor), epochs)
        for divisor, epochs in zip(LADDER_DIVISORS, LADDER_EPOCHS)
    )


def ladder_units(n_configs: int = TUNE_CONFIGS, tier: str = HYBRID_TIER) -> int:
    """Total resource the ladder spends — the unit the cost estimate multiplies.

    Epochs for an iterative tier, whole configurations for a closed-form one.
    `search_unit(tier)` is the word for it.
    """
    return sum(
        size * (1 if epochs is None else epochs)
        for size, epochs in ladder(n_configs, tier)
    )


def estimate_seconds(
    seconds_per_unit: float, n_configs: int = TUNE_CONFIGS, tier: str = HYBRID_TIER
) -> float:
    """Wall clock the ladder should take on this machine, from a measured rate."""
    return float(seconds_per_unit) * ladder_units(n_configs, tier)


def make_study(seed: int) -> optuna.Study:
    """A seeded TPE study, minimising validation loss.

    Verbosity is turned down because Optuna logs a line per trial to stderr by
    default, which in a desktop app is noise nobody reads.
    """
    optuna = _optuna()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=seed, n_startup_trials=TPE_STARTUP_TRIALS
        ),
    )


def _default_of(name: str):
    """The schema default for `name`, from whichever tier declares it.

    Parameter names are unique across tiers today. A dependency resolved against
    neither a searched value nor a form value falls back here, which is the same
    thing `validate_hyperparams` would do with the key missing.
    """
    for specs in HYPERPARAM_SCHEMA.values():
        for spec in specs:
            if spec.name == name:
                return spec.default
    raise ValueError(f"unknown hyperparameter: {name!r}")


def suggest_config(
    specs: tuple[HyperparamSpec, ...],
    trial: optuna.Trial,
    fixed: dict | None = None,
) -> dict:
    """Ask the sampler for one configuration of the given searched parameters.

    `fixed` carries the parameters the engineer set but did not tick, so a
    dependency can be resolved against a parent that is not itself being
    searched. It is read, never returned: the caller owns merging it back in.

    A dependent parameter whose parent does not call for it is held at its
    schema default rather than drawn. Sampling it anyway would make two models
    that differ only in a value neither of them reads look like two distinct
    trials to TPE, and on a 15-configuration budget that is a third of the
    search spent on duplicates.
    """
    fixed = fixed or {}
    config: dict = {}
    for spec in specs:
        if spec.depends_on is not None:
            parent, wanted = spec.depends_on
            # Declaration order guarantees a searched parent is already in
            # `config`; otherwise it is a form value, or the schema default.
            parent_value = config.get(parent, fixed.get(parent, _default_of(parent)))
            if parent_value not in wanted:
                config[spec.name] = spec.default
                continue
        if spec.kind == "choice":
            # Optuna categoricals must be JSON primitives and several of ours
            # are tuples like (64, 32), so suggest the index and map it back.
            index = trial.suggest_categorical(
                spec.name, list(range(len(spec.choices)))
            )
            config[spec.name] = spec.choices[index]
        elif spec.kind in ("log_float", "float"):
            if spec.kind == "log_float" and spec.low == 0.0:
                # A log range cannot contain 0, but "no regularisation at all" is
                # a distinct hypothesis the search must be able to reach. Model it
                # as a separate on/off branch (the reference document's flag): off
                # is exact zero; on is a log draw over the positive range.
                if trial.suggest_categorical(f"{spec.name}_on", (False, True)):
                    config[spec.name] = trial.suggest_float(
                        spec.name, LOG_FLOOR, spec.high, log=True
                    )
                else:
                    config[spec.name] = 0.0
            else:
                # log=True or a uniform draw would spend 90% of its samples in the
                # top decade of a range that spans three.
                config[spec.name] = trial.suggest_float(
                    spec.name, spec.low, spec.high, log=spec.kind == "log_float"
                )
        elif spec.kind == "int":
            # Log-scaled once the range spans more than a decade: `mlp_units`
            # runs 16..256, where a uniform draw would put most samples above
            # 128 and never resolve the small end.
            config[spec.name] = trial.suggest_int(
                spec.name, int(spec.low), int(spec.high),
                log=spec.high >= INT_LOG_SPAN * spec.low,
            )
        else:
            raise ValueError(f"{spec.name}: cannot sample kind {spec.kind!r}")
    return config


def enumerate_space(
    specs: tuple[HyperparamSpec, ...],
    n_configs: int,
    fixed: dict | None = None,
    tier: str | None = None,
    n_train: int | None = None,
    n_features: int | None = None,
) -> tuple[dict, ...] | None:
    """Every distinct configuration, when the space is finite and small enough.

    `None` when it is not — any continuous parameter, an empty space, or a cell
    count over `n_configs`. The caller then samples exactly as before.

    When every ticked parameter is a choice and the whole space fits inside the
    budget, sampling it would be strictly worse: TPE would draw duplicates, and
    "Trying 5 configurations" over a space with 2 possibilities reads as a bug.

    This path deliberately bypasses Optuna, and the reason is `depends_on`, not
    a limitation of the samplers. `GridSampler` and `BruteForceSampler` both do
    cover every cell exactly once under ask-and-tell. What rules them out is
    that a grid must be declared up front as a flat dict of value lists, while
    `suggest_config` draws conditionally: a grid would count
    `head=linear × alpha=1e-3` and `head=linear × alpha=1e-2` as two cells when
    they are one model — the exact duplication `depends_on` exists to prevent —
    so the promised count and the run count would diverge. Enumerating here
    reuses the rule `suggest_config` already implements, so the count shown is
    the count run.

    `tier` and `n_train` apply the parameter ceiling for the same reason: a cell
    over it is skipped by `quick_tune`, so counting it would overstate the run.
    """
    if not specs or any(spec.kind != "choice" for spec in specs):
        return None

    fixed = fixed or {}
    ceiling = (
        PARAMS_PER_ROW * n_train
        if tier is not None and n_train
        and budget_applies(tier, n_train, n_features)
        else None
    )
    cells: list[dict] = []
    seen: set[tuple] = set()
    for values in itertools.product(*(spec.choices for spec in specs)):
        config: dict = {}
        for spec, value in zip(specs, values):
            if spec.depends_on is not None:
                parent, wanted = spec.depends_on
                # Declaration order guarantees a searched parent is already in
                # `config`; otherwise it is a form value, or the schema default.
                parent_value = config.get(
                    parent, fixed.get(parent, _default_of(parent))
                )
                if parent_value not in wanted:
                    config[spec.name] = spec.default
                    continue
            config[spec.name] = value
        key = tuple(config[spec.name] for spec in specs)
        if key in seen:
            # Two draws differing only in a value neither model reads.
            continue
        seen.add(key)
        if (
            ceiling is not None
            and _count(tier, config, n_train, n_features) > ceiling
        ):
            continue
        cells.append(config)
        if len(cells) > n_configs:
            # Bigger than the budget: there is no exhaustive run to promise.
            return None
    return tuple(cells)


@dataclass(frozen=True)
class TrialRecord:
    """One configuration tried by a search.

    Attributes:
        index: Position of the trial in the search, starting at 1.
        rung: The round of the search the trial belongs to, starting at 1.
            The hybrid tier screens in several rounds of growing epoch
            budget; PCR uses one.
        hyperparams: The searched hyperparameters only, not the full
            configuration.
        epochs: The epoch budget the trial was given (0 for PCR).
        epochs_run: The epochs it actually used before stopping (0 for PCR).
        score: Its validation loss; lower is better.
    """

    index: int          # 1-based, across the whole ladder
    rung: int           # 1-based rung number
    hyperparams: dict   # the searched parameters only
    epochs: int         # the rung's budget
    epochs_run: int     # what early stopping actually used
    score: float        # best monitored loss; lower is better


@dataclass(frozen=True)
class TuningResult:
    """What one search proposes, and everything it tried on the way.

    Returned by ``autofork.tune``. It is a proposal, not a model: pass
    ``hyperparams`` to ``autofork.train``.

    Attributes:
        tier: The tier that was searched.
        hyperparams: The winning configuration, complete and valid: every
            hyperparameter of the tier, searched or not.
        score: The winner's validation loss; lower is better.
        trials: Every trial, in the order it ran.
        units_run: Work actually done: epochs for the hybrid tier,
            configurations for PCR.
        cancelled: True when ``should_stop`` ended the search early. The
            best configuration found so far is still returned.
        search_space: The hyperparameters the search was allowed to vary,
            with their ranges or choices.
        configs: The number of configurations the search was asked to
            screen.
    """

    tier: str
    hyperparams: dict   # complete and schema-valid — ready for stage 2
    score: float
    trials: tuple[TrialRecord, ...]
    units_run: int      # epochs or configurations actually run, against the estimate
    cancelled: bool
    # What it was allowed to vary. An NFR-2 input once the engineer defines it:
    # the same envelope, target and seed no longer pin the result on their own.
    search_space: dict
    configs: int        # the screening budget it was given


def quick_tune(
    tier: str,
    X,
    y,
    seed: int,
    n_configs: int = TUNE_CONFIGS,
    on_trial=None,
    should_stop=None,
    specs: tuple[HyperparamSpec, ...] | None = None,
    n_train: int | None = None,
    fixed: dict | None = None,
) -> TuningResult:
    """Successive halving over `n_configs` TPE-sampled configurations, or — on a
    closed-form tier — one flat rung of them.

    Each trial is scored on the best loss its own epoch history reported. For
    the iterative tier that is validation loss over an epoch loop. For PCR the
    history is a single point: with `n_components` pinned, `fit()` reports the
    grouped-CV scaled MSE it selected on, so **one fit call is one
    cross-validated configuration score**. Search and fit therefore rank models
    by the same yardstick, which is not an addition here — it is what falls out.

    Every trial uses the same `seed`, so every trial holds out the same rows and
    the scores are comparable.

    A single held-out split rather than the cross-validation the tuning
    literature prefers: k-fold would multiply an already 700-epoch budget by k,
    and the ladder's own promotion step re-tests survivors at a longer budget,
    which is where a lucky split gets caught.

    `fixed` carries the parameters the engineer set but did not tick. They are
    merged into the winner so a manual setting is not silently replaced by the
    schema default.

    Returns a proposal, never a model: the engineer still runs stage 3.
    """
    _require_searchable(tier)
    if n_configs < 1:
        raise ValueError("n_configs must be at least 1")

    optuna = _optuna()
    study = make_study(seed)
    # The parameter ceiling is priced at the width of the matrix being searched.
    n_features = int(np.asarray(X).shape[1])
    # A caller-supplied space is already narrowed and validated by `narrow`;
    # None means the tier's default. Either way these are plain HyperparamSpec
    # objects, which is why suggest_config below needs no change at all.
    specs = search_specs(tier) if specs is None else specs
    # A preference, not a mandate: only prune over-parameterised configurations
    # when the tier has at least one that fits, else the filter would starve the
    # search (see budget_applies).
    ceiling = (
        PARAMS_PER_ROW * n_train
        if n_train is not None and budget_applies(tier, n_train, n_features)
        else None
    )
    # A finite all-choice space small enough to run whole: every cell runs once
    # and nothing is sampled. `cells` is already ceiling-filtered, so its length
    # is the count the search honours — and the count reported back.
    cells = enumerate_space(
        specs, n_configs, fixed=fixed, tier=tier, n_train=n_train,
        n_features=n_features,
    )
    if cells is not None:
        n_configs = len(cells)
    rungs = ladder(n_configs, tier)
    total = sum(size for size, _ in rungs)
    epoch_key = TIER_ROLES[tier]["epochs"] if is_iterative(tier) else None

    trials: list[TrialRecord] = []
    survivors: list[dict] = []
    units_run = 0
    index = 0
    cancelled = False

    for rung_number, (size, epochs) in enumerate(rungs, start=1):
        scored: list[tuple[float, dict]] = []
        available = n_configs if rung_number == 1 else len(survivors)
        for position in range(min(size, available)):
            if rung_number == 1 and cells is not None:
                # Enumerated: the cell is already chosen and already known to
                # fit the ceiling, so there is no sampler to ask and nothing to
                # tell. When every cell will be tried, there is nothing left to
                # model.
                ask = None
                config = cells[position]
            elif rung_number == 1:
                # Ask and tell one at a time, so each configuration is chosen
                # in light of the previous ones' scores. Asking for all twelve
                # up front would leave TPE nothing to model.
                ask = study.ask()
                config = suggest_config(specs, ask, fixed)
                if (
                    ceiling is not None
                    and _count(tier, config, n_train, n_features) > ceiling
                ):
                    # Tell TPE to avoid this region, and spend no rung on it.
                    study.tell(ask, state=optuna.trial.TrialState.FAIL)
                    continue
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
            # A closed-form tier has none to inject.
            settings = dict(config)
            if epoch_key is not None:
                settings[epoch_key] = epochs
            model = make_regressor(tier, seed=seed, **settings)
            model.fit(X, y, on_epoch=on_epoch)

            score = min((update.loss for update in history), default=math.inf)
            epochs_run = history[-1].epoch if history else 0
            if epochs is None:
                # One whole configuration, whatever its history reported: the
                # inner number is a component count, not a budget spent. Both
                # are recorded as 0 in a local, never by rebinding `epochs` —
                # that is the rung's budget and every later pass reads it.
                units_run += 1
                budget, epochs_run = 0, 0
            else:
                units_run += epochs_run
                budget = epochs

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
                epochs=budget,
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
        hyperparams=validate_hyperparams(
            tier, {**(fixed or {}), **winner.hyperparams}
        ),
        score=winner.score,
        trials=tuple(trials),
        units_run=units_run,
        cancelled=cancelled,
        search_space=space_to_dict(specs),
        configs=n_configs,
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
        parts.append(
            f"{key}={value:g}" if isinstance(value, float) else f"{key}={value}"
        )
    joined = " · ".join(parts)
    if not record.epochs_run:
        # A closed-form trial spends no epochs; "(0 ep)" would read as a failure.
        return f"{joined} → loss {record.score:.4g}"
    return f"{joined} → loss {record.score:.4g} ({record.epochs_run} ep)"
