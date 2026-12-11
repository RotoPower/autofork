# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""Declarative per-tier hyperparameter schema (spec section 3).

The Training Studio renders its form from this table, so adding a model tier
later touches no UI code. Values are validated here, before they reach
`make_regressor`, so a bad entry is reported against its field (NFR-4) instead
of raising somewhere inside the worker thread.
"""
from __future__ import annotations

import numbers
from dataclasses import dataclass, replace
from typing import Any, Literal

from autofork.core.errors import AutoForkError

PCR_TIER = "pcr"
HYBRID_TIER = "hybrid-mlp-cnn"

Kind = Literal["int", "float", "log_float", "choice"]


class HyperparamError(AutoForkError, ValueError):
    """Validation error carrying the offending field (NFR-4)."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


@dataclass(frozen=True)
class HyperparamSpec:
    name: str
    label: str
    kind: Kind
    default: Any
    low: Any = None
    high: Any = None
    choices: tuple = ()
    help: str = ""
    # 1 = always searched; 2 = searched only in extended mode; 3 = never searched.
    # Tier 3 parameters are not declared here at all -- they are constants in the
    # model classes -- so only 1 and 2 appear.
    tier: int = 1
    # Choices offered manually but never to a search. `n_components="auto"` means
    # "run the inner sweep", and an outer search pins k itself -- a configuration
    # that drew the sentinel would silently re-choose k, so TPE would be told a
    # score for a k it did not select. Declared here rather than inferred from a
    # sentinel value, because `hyperparams.py` importing `model_pcr.AUTO` would
    # invert the dependency direction the schema deliberately keeps.
    search_exclude: tuple = ()
    # (parent_name, values_that_call_for_this) -- the parameter is live only when
    # the parent takes one of those values. `alpha` is meaningless for a linear
    # head, `gamma` for anything but kernel ridge. One declaration serves two
    # consumers: `suggest_config` skips the draw (so two configurations differing
    # only in a dead `alpha` are not distinct trials burning two slots), and the
    # manual form greys the row.
    depends_on: tuple | None = None


HYPERPARAM_SCHEMA: dict[str, tuple[HyperparamSpec, ...]] = {
    PCR_TIER: (
        HyperparamSpec(
            "n_components", "Components", "choice", "auto",
            choices=("auto", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
            search_exclude=("auto",),
            help="Principal components retained. 'auto' sweeps 1..N and keeps "
                 "the best; N is capped by the training rows.",
        ),
        HyperparamSpec(
            "head", "Head", "choice", "linear",
            choices=("linear", "ridge", "kernel-ridge"),
            help="The regression fitted on the components. Kernel ridge is the "
                 "only non-linear option.",
        ),
        HyperparamSpec(
            "alpha", "Penalty", "log_float", 1e-3, low=1e-4, high=1e2,
            depends_on=("head", ("ridge", "kernel-ridge")),
            help="Ridge penalty. Ignored by the linear head.",
        ),
        HyperparamSpec(
            "gamma", "Kernel width", "log_float", 0.1, low=1e-3, high=1e1,
            depends_on=("head", ("kernel-ridge",)),
            help="RBF kernel width. Only kernel ridge reads it.", tier=2,
        ),
        HyperparamSpec(
            "scaler", "Scaler", "choice", "standard",
            choices=("standard", "robust", "minmax"),
            help="How the gauge readings are scaled before PCA ranks them.",
            tier=2,
        ),
        HyperparamSpec(
            "whiten", "Whiten", "choice", False,
            choices=(False, True),
            help="Rescale the components to unit variance. A no-op for the "
                 "linear head; it bites only where there is a penalty or a "
                 "distance.",
            tier=2,
        ),
        HyperparamSpec(
            "poly_degree", "Polynomial", "choice", 1,
            choices=(1, 2),
            help="Degree 2 adds squared and interaction terms before PCA -- the "
                 "one knob that can move a linear head off its ceiling.",
            tier=2,
        ),
    ),
    # Membership, ranges and tiers come from conventional MLP/CNN tuning
    # practice and docs/mlp_cnn_hybrid_hyperparameters.md -- deliberately NOT
    # from measuring candidates on the current matrix. That grid is 60 training
    # rows of synthetic strain whose seed-to-seed spread is as wide as most of
    # the effects being ranked, so admitting only the knobs that improved on it
    # would write an artefact of the stub into the schema, where it would still
    # be wrong after the stub is replaced at M5. Defaults are neutral
    # (regularisation off, library-standard values); the *values* are the
    # search's job, and it re-chooses them when the bench data arrives.
    HYBRID_TIER: (
        # -- shared training ------------------------------------------------
        HyperparamSpec(
            "lr", "Learning rate", "log_float", 1e-3, low=1e-4, high=1e-2,
            help="The optimizer's step size. Capped at 1e-2 because Adam went "
                 "unstable above it.",
        ),
        HyperparamSpec(
            "epochs", "Max epochs", "int", 300, low=50, high=500,
            help="Upper bound; early stopping usually fires first.",
        ),
        HyperparamSpec(
            "batch_size", "Batch size", "choice", 16,
            choices=(8, 16, 32, 64),
            help="Training folds are only a few dozen rows, so 32 is already "
                 "near full-batch and 64 is one step.",
        ),
        HyperparamSpec(
            "optimizer", "Optimizer", "choice", "adam",
            choices=("adam", "adamw", "sgd"),
            help="AdamW decouples weight decay from the gradient; SGD uses "
                 "momentum 0.9.",
        ),
        HyperparamSpec(
            "weight_decay", "Weight decay", "log_float", 0.0,
            low=0.0, high=1e-2,
            help="L2 regularisation. Tier 1 alongside the optimizer, because "
                 "the two choices are only distinguishable together.",
        ),
        HyperparamSpec(
            "activation", "Activation", "choice", "relu",
            choices=("relu", "gelu", "tanh"),
            help="Shared by both branches. tanh is a genuine contender on a "
                 "small smooth regression problem.",
            tier=2,
        ),
        HyperparamSpec(
            "scheduler", "LR schedule", "choice", "plateau",
            choices=("none", "cosine", "plateau"),
            help="How the learning rate decays. Plateau halves it after 10 "
                 "stagnant epochs.",
            tier=2,
        ),
        # -- conv branch ------------------------------------------------------
        HyperparamSpec(
            "n_conv_layers", "Conv layers", "int", 1, low=1, high=2,
            help="The signal is 10 gauges long; a third layer sees a receptive "
                 "field wider than the input.",
        ),
        HyperparamSpec(
            "conv_channels", "Conv channels", "choice", 16,
            choices=(8, 16, 32),
            help="First layer's channel count. A second layer doubles it, "
                 "capped at 32.",
        ),
        HyperparamSpec(
            "kernel_size", "Kernel size", "choice", 3,
            choices=(2, 3, 5),
            help="How many neighbouring gauges one filter spans. Padding keeps "
                 "the length at 10.",
        ),
        HyperparamSpec(
            "conv_batchnorm", "Conv BatchNorm", "choice", False,
            choices=(False, True),
            help="With batch size 8 the statistics come from 8 samples: it can "
                 "help or badly destabilize.",
            tier=2,
        ),
        HyperparamSpec(
            "conv_dropout", "Conv dropout", "float", 0.0, low=0.0, high=0.3,
            help="Channel-wise (Dropout1d). Dropping single positions on a "
                 "length-10 signal is close to deleting gauges.",
            tier=2,
        ),
        HyperparamSpec(
            "pooling", "Pooling", "choice", "none",
            choices=("none", "max2", "avg2"),
            help="Halves the length and shrinks the flatten dim, which "
                 "regularises -- and throws away half the resolution.",
            tier=2,
        ),
        # -- dense branch -----------------------------------------------------
        HyperparamSpec(
            "mlp_n_layers", "Dense layers", "int", 2, low=1, high=3,
            help="One layer makes the branch a learned linear projection; "
                 "three is already deep for 10 inputs.",
        ),
        HyperparamSpec(
            "mlp_units", "Dense width", "int", 64, low=16, high=256,
            help="First layer's width. Later layers halve it (floor 16), which "
                 "rules out funnel-then-widen shapes.",
        ),
        HyperparamSpec(
            "mlp_dropout", "Dense dropout", "float", 0.0, low=0.0, high=0.4,
            help="The dense branch's main regularizer. Capped at 0.4 because it "
                 "stacks with the fusion dropout.",
        ),
        HyperparamSpec(
            "mlp_batchnorm", "Dense BatchNorm", "choice", False,
            choices=(False, True),
            help="Same small-batch caveat as the conv branch.",
            tier=2,
        ),
        # -- fusion head ------------------------------------------------------
        HyperparamSpec(
            "branch_proj_dim", "Branch projection", "choice", 0,
            choices=(0, 16, 32),
            help="0 concatenates raw, which lets the wider conv flatten "
                 "dominate the fusion weights by dimension alone.",
            tier=2,
        ),
        HyperparamSpec(
            "fusion_hidden", "Fusion width", "choice", 32,
            choices=(0, 16, 32, 64),
            help="0 sends the concatenation straight to the output layer -- the "
                 "cheapest way to learn whether the head does anything.",
        ),
        HyperparamSpec(
            "fusion_dropout", "Fusion dropout", "float", 0.0, low=0.0, high=0.3,
            help="Applied after concatenation, where the model has the most "
                 "parameters and the most opportunity to memorize.",
        ),
    ),
}


def specs_for(tier: str) -> tuple[HyperparamSpec, ...]:
    try:
        return HYPERPARAM_SCHEMA[tier]
    except KeyError:
        raise ValueError(f"unknown model tier: {tier!r}") from None


# The reference document's rule of thumb: trainable parameters should stay within
# ten times the training row count.
PARAMS_PER_ROW = 10

# Feature count of a generated matrix (SG1..SG10) and the default wherever a
# caller has no matrix in hand; a measured matrix passes its own width.
_N_INPUTS = 10
_N_OUTPUTS = 2

_hybrid_param_counts: dict[tuple, int] = {}

# Largest k any search or sweep considers; mirrors model_pcr.MAX_COMPONENTS.
# Duplicated rather than imported, for the reason search_exclude exists: the
# schema module stays free of model imports. The literal "auto" below is
# duplicated from model_pcr.AUTO on the same grounds, and already was.
MAX_COMPONENTS = 10


def _expanded_features(poly_degree: int, n_features: int = _N_INPUTS) -> int:
    """Feature count after PolynomialFeatures(degree, include_bias=False).

    Degree 2 adds every square and every pairwise product: n(n+1)/2 terms on top
    of the n originals, so 10 channels become 65.
    """
    if int(poly_degree) <= 1:
        return n_features
    return n_features + n_features * (n_features + 1) // 2


def n_params(
    tier: str,
    hyperparams: dict,
    n_train: int | None = None,
    n_features: int = _N_INPUTS,
) -> int:
    """Trainable parameter count for a configuration on `n_features` inputs.

    For PCR it is the PCA loadings plus the head's coefficients and intercepts,
    so it varies with `n_components` and the polynomial degree -- except for the
    kernel head, whose complexity is one dual coefficient per training row.

    For the hybrid tier it is counted off a real `_Net`, built from the
    configuration. Building the network is what the reference document asks for
    (line 70): the padding/pooling/depth combinations make the closed form easy
    to get wrong, and a wrong count silently mis-prunes the search. Results are
    cached per architecture, since `quick_tune` asks before every trial.

    `n_train` is optional because `budget_applies` asks the question with no data
    in hand. Without it a kernel head reports the feature-side count, which is
    wrong in kind but honest in magnitude -- better than inventing a row count.
    """
    if tier == PCR_TIER:
        merged = validate_hyperparams(tier, hyperparams)
        if merged["head"] == "kernel-ridge" and n_train is not None:
            return int(n_train)
        expanded = _expanded_features(merged["poly_degree"], int(n_features))
        components = merged["n_components"]
        # "auto" is reported at the worst case the sweep can reach, so the
        # advisory never understates the model it might end up fitting.
        k = MAX_COMPONENTS if components == "auto" else int(components)
        # The fit clamps k to the matrix's own width (component_ceiling).
        k = min(k, int(n_features))
        return expanded * k + k * _N_OUTPUTS + _N_OUTPUTS

    if tier == HYBRID_TIER:
        from autofork.core.model_hybrid import _Net, arch_of

        # merge_defaults, not validate: callers ask about ladder configurations
        # whose epoch count is below the schema minimum, and `epochs` is not an
        # architecture key anyway.
        arch = arch_of(merge_defaults(tier, hyperparams))
        key = (int(n_features), *sorted(arch.items()))
        if key not in _hybrid_param_counts:
            _hybrid_param_counts[key] = sum(
                p.numel()
                for p in _Net(n_features=int(n_features), **arch).parameters()
            )
        return _hybrid_param_counts[key]

    raise ValueError(f"unknown model tier: {tier!r}")


def defaults_for(tier: str) -> dict:
    return {spec.name: spec.default for spec in specs_for(tier)}


def _coerce(spec: HyperparamSpec, value: Any) -> Any:
    if spec.kind == "choice":
        candidate = tuple(value) if isinstance(value, (list, tuple)) else value
        if candidate not in spec.choices:
            allowed = ", ".join(str(choice) for choice in spec.choices)
            raise HyperparamError(spec.name, f"{spec.label} must be one of: {allowed}")
        return candidate

    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise HyperparamError(spec.name, f"{spec.label} must be a number")
    number = int(value) if spec.kind == "int" else float(value)
    if spec.low is not None and number < spec.low:
        raise HyperparamError(spec.name, f"{spec.label} must be at least {spec.low}")
    if spec.high is not None and number > spec.high:
        raise HyperparamError(spec.name, f"{spec.label} must be at most {spec.high}")
    return number


def merge_defaults(tier: str, values: dict) -> dict:
    """Complete `values` with the tier's defaults, **without range-checking**.

    What a model constructor needs, and deliberately not `validate_hyperparams`.
    The successive-halving ladder hands its rung budget straight to
    `make_regressor` — 50/100/200 epochs, below the schema's own minimum,
    because a rung is a screening run and not a trained model. Range-checking
    here would reject the ladder's own budget.

    Unknown keys are still an error: silently dropping one would train a
    different model than the caller asked for. The user-facing guard is
    `validate_hyperparams`, which the panel and the worker apply before anything
    reaches a constructor.
    """
    specs = specs_for(tier)
    known = {spec.name for spec in specs}
    for name in values:
        if name not in known:
            raise HyperparamError(name, f"unknown hyperparameter: {name}")
    return {
        spec.name: values.get(spec.name, spec.default) for spec in specs
    }


def validate_hyperparams(tier: str, values: dict) -> dict:
    """Return a complete, coerced hyperparameter dict for `tier`.

    Missing keys fall back to defaults; unknown keys are an error, because
    silently dropping one would train a different model than the engineer asked
    for.
    """
    specs = specs_for(tier)
    known = {spec.name: spec for spec in specs}
    for name in values:
        if name not in known:
            raise HyperparamError(name, f"unknown hyperparameter: {name}")
    return {
        spec.name: _coerce(spec, values[spec.name])
        if spec.name in values
        else spec.default
        for spec in specs
    }


# Which hyperparameter plays which role per tier, so suggest_next() can adjust
# "the learning rate" without knowing each tier's naming.
TIER_ROLES: dict[str, dict[str, str]] = {
    HYBRID_TIER: {"lr": "lr", "epochs": "epochs"},
}


def is_iterative(tier: str) -> bool:
    """True when the tier trains by epochs.

    A closed-form tier declares no roles, and that absence is the marker — the
    same table `suggest_next` reads to find "the learning rate" is what says
    whether one exists. Unknown tiers raise, as everywhere else.
    """
    specs_for(tier)
    return tier in TIER_ROLES


# Tiers with a hyperparameter space worth varying. An explicit table rather than
# "searchable_specs is non-empty", which would be circular — searchable_specs
# guards on this predicate. Both tiers qualify today; the set exists so a future
# single-parameter tier can opt out without the predicate lying about why.
SEARCHABLE_TIERS = frozenset({PCR_TIER, HYBRID_TIER})


def is_searchable(tier: str) -> bool:
    """True when a search has something to vary on this tier.

    Deliberately not the same question as `is_iterative`. PCR has a space but no
    epoch loop; the two properties were one predicate only while the closed-form
    tier had a single hyperparameter its own fit already swept.
    """
    specs_for(tier)
    return tier in SEARCHABLE_TIERS


def search_unit(tier: str) -> str:
    """The resource one search trial spends — the word the Studio reports in.

    An iterative tier spends epochs on a successive-halving ladder; a closed-form
    tier spends one whole configuration per trial, so the budget is counted in
    configurations.
    """
    return "epoch" if is_iterative(tier) else "config"


def progress_unit(tier: str) -> str:
    """The word for one reported step — the chart's x-axis and the verdict line."""
    return "epoch" if is_iterative(tier) else "component"


def narrow(
    spec: HyperparamSpec, low=None, high=None, choices=None
) -> HyperparamSpec:
    """A sub-range of `spec`, for a search the engineer has bounded themselves.

    The schema stays the hard guard: a search may only narrow it. `quick_tune`
    ends by passing its winner through `validate_hyperparams`, so a wider search
    could propose a configuration that then fails validation — and the bounds
    encode findings, not guesses (`lr` is capped at 1e-2 because Adam went
    unstable above it).

    `replace` rather than mutation because HyperparamSpec is frozen and the
    schema instances are module-level singletons shared by every caller.

    Fields are suffixed (`lr_low`, `lr_high`, `batch_size_choices`) because a
    range row owns two editors and NFR-4 must name the offending one.
    """
    if choices is not None:
        if not choices:
            raise HyperparamError(
                f"{spec.name}_choices", f"{spec.label}: choose at least one value"
            )
        if any(value in spec.search_exclude for value in choices):
            excluded = ", ".join(str(value) for value in spec.search_exclude)
            raise HyperparamError(
                f"{spec.name}_choices",
                f"{spec.label} cannot be searched at: {excluded}",
            )
        if any(value not in spec.choices for value in choices):
            allowed = ", ".join(str(choice) for choice in spec.choices)
            raise HyperparamError(
                f"{spec.name}_choices",
                f"{spec.label} must be chosen from: {allowed}",
            )
        return replace(spec, choices=tuple(choices))

    new_low = spec.low if low is None else low
    new_high = spec.high if high is None else high
    if spec.low is not None and new_low < spec.low:
        raise HyperparamError(
            f"{spec.name}_low", f"{spec.label} low must be at least {spec.low}"
        )
    if spec.high is not None and new_high > spec.high:
        raise HyperparamError(
            f"{spec.name}_high", f"{spec.label} high must be at most {spec.high}"
        )
    if new_low > new_high:
        raise HyperparamError(
            f"{spec.name}_low", f"{spec.label} low must not exceed its high"
        )
    return replace(spec, low=new_low, high=new_high)


def _search_form(spec: HyperparamSpec) -> HyperparamSpec:
    """`spec` with its search-excluded choices removed."""
    if spec.kind == "choice" and spec.search_exclude:
        return replace(
            spec,
            choices=tuple(
                value for value in spec.choices if value not in spec.search_exclude
            ),
        )
    return spec


def searchable_specs(tier: str) -> tuple[HyperparamSpec, ...]:
    """Every parameter the panel may offer to search, in declaration order.

    The epoch parameter is excluded where one exists: the successive-halving
    ladder sets it per rung (25/50/100), so it is not the engineer's to vary. A
    closed-form tier has none to exclude. `spec.tier` is not filtered here — it
    only decides whether a checkbox starts ticked.
    """
    if not is_searchable(tier):
        raise ValueError(f"{tier!r} has no hyperparameter space to search")
    excluded = {TIER_ROLES[tier]["epochs"]} if is_iterative(tier) else set()
    return tuple(
        _search_form(spec) for spec in specs_for(tier) if spec.name not in excluded
    )


# Verdict -> adjustment. Values are (role, multiplier, label).
_ADJUSTMENTS: dict[str, tuple[str, float, str]] = {
    "still_improving": ("epochs", 2.0, "Increase epochs"),
    "plateau": ("lr", 1 / 3, "Lower learning rate"),
    "diverging": ("lr", 0.1, "Lower learning rate"),
}


@dataclass(frozen=True)
class Suggestion:
    """A one-click adjustment offered after a disappointing run."""

    label: str
    values: dict


def suggest_next(verdict, tier: str, hyperparams: dict) -> Suggestion | None:
    """Propose hyperparameters to retry with, or None when retrying is not the answer.

    A converged run needs no suggestion: either it beat the baseline and the
    engineer should accept it, or it did not and no hyperparameter will help —
    that is a data problem, and the banner says so.
    """
    if not is_iterative(tier):
        # Nothing to adjust: a closed-form tier has no learning rate and no
        # epoch count, and its own fit already swept what it does have.
        return None

    adjustment = _ADJUSTMENTS.get(verdict.state)
    if adjustment is None:
        return None
    role, multiplier, label = adjustment

    name = TIER_ROLES[tier][role]
    spec = {s.name: s for s in specs_for(tier)}[name]
    current = dict(validate_hyperparams(tier, hyperparams))

    scaled = current[name] * multiplier
    if spec.kind == "int":
        scaled = int(round(scaled))
    if spec.low is not None:
        scaled = max(spec.low, scaled)
    if spec.high is not None:
        scaled = min(spec.high, scaled)

    current[name] = int(scaled) if spec.kind == "int" else float(scaled)
    return Suggestion(label=label, values=current)
