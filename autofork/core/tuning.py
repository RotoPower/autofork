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
