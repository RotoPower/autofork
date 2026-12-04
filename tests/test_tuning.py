# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Budgeted hyperparameter search (spec section 3)."""
import numpy as np
import pytest

from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    TIER_ROLES,
    defaults_for,
    is_iterative,
    narrow,
    searchable_specs,
    validate_hyperparams,
)
from autofork.core.tuning import (
    TPE_STARTUP_TRIALS,
    TUNE_CONFIGS,
    WARN_SECONDS,
    TrialRecord,
    TuningResult,
    estimate_seconds,
    format_trial,
    ladder,
    ladder_units,
    make_study,
    quick_tune,
    search_specs,
    suggest_config,
    top_trials,
)


def searchable_tiers():
    """The tiers a search can touch. Both, since PCR gained a space."""
    from autofork.core.hyperparams import is_searchable

    return [tier for tier in HYPERPARAM_SCHEMA if is_searchable(tier)]


def one_config(tier, seed=0):
    """Draw a single configuration through a throwaway study.

    Drawn over the full searchable space (both tiers of parameters), matching
    the coverage these tests pin.
    """
    study = make_study(seed)
    trial = study.ask()
    config = suggest_config(searchable_specs(tier), trial)
    study.tell(trial, 1.0)
    return config


def draw_many(tier, seed, count):
    """Draw `count` configurations, telling each a distinct score so TPE learns."""
    specs = searchable_specs(tier)
    study = make_study(seed)
    drawn = []
    for step in range(count):
        trial = study.ask()
        drawn.append(suggest_config(specs, trial))
        study.tell(trial, float(step))
    return drawn


def test_search_spaces_cover_every_searchable_tier():
    assert searchable_tiers()
    assert all(search_specs(tier) for tier in searchable_tiers())


def test_the_epoch_parameter_is_never_searched():
    """The ladder sets epochs per rung; searching that parameter would fight it.
    A closed-form tier has none to exclude."""
    for tier in searchable_tiers():
        if not is_iterative(tier):
            continue
        specs = searchable_specs(tier)
        assert TIER_ROLES[tier]["epochs"] not in {spec.name for spec in specs}


def test_search_space_is_the_rest_of_the_schema():
    """Everything the panel can offer is the schema minus the ladder's epoch."""
    for tier in searchable_tiers():
        excluded = {TIER_ROLES[tier]["epochs"]} if is_iterative(tier) else set()
        searched = {spec.name for spec in searchable_specs(tier)}
        assert searched == {
            spec.name for spec in HYPERPARAM_SCHEMA[tier]
        } - excluded


def test_the_default_ladder_matches_the_spec_table():
    assert TUNE_CONFIGS == 12
    assert ladder(12) == ((12, 50), (4, 100), (2, 200))


def test_the_default_ladder_is_fourteen_hundred_epoch_units():
    """Rung 1 went 25 -> 50 epochs: 25 cannot tell a converging configuration
    from a merely slow one, so the first rung was promoting on noise."""
    assert ladder_units(12) == 1400


def test_the_ladder_never_drops_below_one_config():
    assert [size for size, _ in ladder(1)] == [1, 1, 1]


def test_sampling_is_reproducible_under_a_seed():
    """NFR-2: the TPE sampler is seeded, so the same seed repeats the search."""
    assert draw_many("hybrid-mlp-cnn", 5, 6) == draw_many("hybrid-mlp-cnn", 5, 6)


def test_a_different_seed_searches_differently():
    assert draw_many("hybrid-mlp-cnn", 5, 6) != draw_many("hybrid-mlp-cnn", 6, 6)


def test_sampling_covers_exactly_the_searched_parameters():
    # The config dict carries the hyperparameters themselves; the zero/positive
    # branch flag for weight_decay is an Optuna param, not a config key.
    assert set(one_config("hybrid-mlp-cnn")) == {
        spec.name for spec in searchable_specs("hybrid-mlp-cnn")
    }


def test_sampled_values_stay_inside_the_schema_range():
    for config in draw_many("hybrid-mlp-cnn", 0, 30):
        assert 1e-4 <= config["lr"] <= 1e-2
        assert config["weight_decay"] == 0.0 or 1e-6 <= config["weight_decay"] <= 1e-2
        assert config["batch_size"] in (8, 16, 32, 64)


def test_continuous_parameters_are_searched_on_a_log_scale():
    """The skill's practice, asserted on the distribution Optuna recorded, not
    on a sample count that a concentrating sampler could make flaky.

    weight_decay is zero-reachable, so its log range only registers on trials
    that took the positive branch; scan a handful until one does."""
    specs = searchable_specs("hybrid-mlp-cnn")
    study = make_study(0)
    saw_wd_log = False
    for _ in range(20):
        trial = study.ask()
        suggest_config(specs, trial)
        study.tell(trial, 1.0)
        assert trial.distributions["lr"].log is True
        if "weight_decay" in trial.distributions:
            assert trial.distributions["weight_decay"].log is True
            saw_wd_log = True
    assert saw_wd_log


def test_the_sampler_warms_up_on_only_four_random_trials():
    """Optuna's default of 10 would leave just 2 of 12 configurations guided."""
    assert TPE_STARTUP_TRIALS == 4
    assert TPE_STARTUP_TRIALS < TUNE_CONFIGS


def test_a_sampled_config_always_passes_validation():
    for tier in searchable_tiers():
        for config in draw_many(tier, 3, 6):
            values = validate_hyperparams(tier, config)
            assert validate_hyperparams(tier, values) == values


def test_the_auto_sentinel_never_reaches_a_search_space():
    """A configuration that drew 'auto' would re-run the inner sweep and hand
    TPE a score for a k it did not choose."""
    for specs in (searchable_specs("pcr"), search_specs("pcr")):
        components = {spec.name: spec for spec in specs}["n_components"]
        assert "auto" not in components.choices
        assert components.choices == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)


def test_the_pcr_default_space_is_its_tier_one_parameters():
    assert {spec.name for spec in search_specs("pcr")} == {
        "n_components", "head", "alpha",
    }


def test_the_estimate_scales_with_the_measured_rate():
    """1,400 epoch-units at 20 ms each, the ladder's cost at 12 configs."""
    assert estimate_seconds(0.02, 12) == pytest.approx(28.0)
    assert estimate_seconds(0.0) == 0.0


def test_the_warning_threshold_is_one_minute():
    assert WARN_SECONDS == 60.0


def small_xy(n=60):
    """A learnable relationship, so trials differ in score rather than by luck."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 100, size=(n, 10))
    y = np.column_stack([X[:, 0] * 1.5 + 10, X[:, 1] * 0.8 + 5])
    return X, y


@pytest.fixture(scope="module")
def shared_search():
    """One hybrid search, run once for every test that only reads its result.

    Each of these tests used to repeat the identical call (seed 42, two
    configurations: 400 epochs of training apiece). Nothing below mutates the
    result, so one run serves them all. `seen` is what `on_trial` reported.
    """
    X, y = small_xy()
    seen = []
    result = quick_tune(
        "hybrid-mlp-cnn", X, y, seed=42, n_configs=2,
        on_trial=lambda index, total, record: seen.append((index, total)),
    )
    return result, seen


@pytest.fixture(scope="module")
def tuned(shared_search):
    return shared_search[0]


def _narrowed_lr(low=1e-4, high=3e-4):
    """The lr spec alone, tightened — a one-dimensional search space."""
    lr = {s.name: s for s in searchable_specs("hybrid-mlp-cnn")}["lr"]
    return (narrow(lr, low=low, high=high),)


@pytest.fixture(scope="module")
def narrowed_search():
    """One search over the tightened lr range alone, shared the same way."""
    X, y = small_xy()
    return quick_tune(
        "hybrid-mlp-cnn", X, y, seed=0, n_configs=4, specs=_narrowed_lr()
    )


def test_quick_tune_returns_a_schema_valid_proposal(tuned):
    result = tuned
    assert isinstance(result, TuningResult)
    assert result.tier == "hybrid-mlp-cnn"
    assert validate_hyperparams("hybrid-mlp-cnn", result.hyperparams) == (
        result.hyperparams
    )
    assert result.cancelled is False


def test_quick_tune_walks_every_rung(tuned):
    result = tuned
    assert [trial.rung for trial in result.trials] == [1, 1, 2, 3]
    assert [trial.epochs for trial in result.trials] == [50, 50, 100, 200]
    assert all(isinstance(trial, TrialRecord) for trial in result.trials)


def test_quick_tune_reports_each_trial_with_the_running_total(shared_search):
    _, seen = shared_search
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_quick_tune_is_reproducible_under_the_same_seed(tuned):
    """A second, independent run against the shared one: same seed, same data."""
    X, y = small_xy()
    a = tuned
    b = quick_tune("hybrid-mlp-cnn", X, y, seed=42, n_configs=2)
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


def test_no_trial_exceeds_its_rung_budget(tuned):
    result = tuned
    for trial in result.trials:
        assert 0 < trial.epochs_run <= trial.epochs
    assert result.units_run <= ladder_units(2)


def test_the_proposal_carries_an_epoch_count_the_ladder_never_searched(tuned):
    result = tuned
    for trial in result.trials:
        assert "epochs" not in trial.hyperparams
    assert result.hyperparams["epochs"] == defaults_for("hybrid-mlp-cnn")["epochs"]


def test_the_winning_score_is_the_best_score_seen(tuned):
    result = tuned
    assert result.score == min(trial.score for trial in result.trials)


def test_a_config_count_below_one_is_rejected():
    X, y = small_xy()
    with pytest.raises(ValueError):
        quick_tune("hybrid-mlp-cnn", X, y, seed=1, n_configs=0)


def test_top_trials_are_ranked_best_first(tuned):
    """The skill's deliverable is metrics for the top configurations, not just
    the winner: one good score means nothing without the spread beside it."""
    result = tuned
    top = top_trials(result, n=3)
    assert len(top) == 3
    assert [t.score for t in top] == sorted(t.score for t in top)
    assert top[0].score == result.score


def test_top_trials_never_asks_for_more_than_it_has(tuned):
    result = tuned
    assert len(top_trials(result, n=99)) == len(result.trials)


def test_a_trial_formats_as_one_readable_line(tuned):
    result = tuned
    line = format_trial(result.trials[0])
    assert "lr=" in line
    assert "loss" in line
    # Log-scaled values need their exponent, not eight leading zeros.
    assert "e-" in line or "0." in line


def test_default_search_covers_tier_one_only():
    """Tier 1 is what a practitioner tunes first; tier 2 is theirs to tick."""
    from autofork.core.tuning import search_specs
    names = {s.name for s in search_specs("hybrid-mlp-cnn")}
    assert names == {
        "lr", "batch_size", "optimizer", "weight_decay",
        "n_conv_layers", "conv_channels", "kernel_size",
        "mlp_n_layers", "mlp_units", "mlp_dropout",
        "fusion_hidden", "fusion_dropout",
    }
    # `epochs` is tier 1 in the schema but the ladder owns it, so it is never
    # in a search space.
    assert "epochs" not in names


def test_tier_two_is_searchable_but_not_default():
    """`Extended search` is gone; the panel's per-parameter checkbox replaced it."""
    default = {s.name for s in search_specs("hybrid-mlp-cnn")}
    searchable = {s.name for s in searchable_specs("hybrid-mlp-cnn")}
    for name in ("activation", "scheduler", "conv_batchnorm", "pooling"):
        assert name in searchable
        assert name not in default


def test_a_given_space_bounds_every_proposal(narrowed_search):
    result = narrowed_search
    for record in result.trials:
        assert 1e-4 <= record.hyperparams["lr"] <= 3e-4


def test_a_given_space_fixes_every_parameter_it_omits(narrowed_search):
    """Parameters left out of `specs` are not searched at all."""
    result = narrowed_search
    for record in result.trials:
        assert set(record.hyperparams) == {"lr"}


def test_no_space_means_the_default_space():
    """Regression guard: every existing caller passes nothing."""
    X, y = small_xy()
    result = quick_tune("hybrid-mlp-cnn", X, y, seed=0, n_configs=4)
    searched = {name for record in result.trials for name in record.hyperparams}
    assert searched == {spec.name for spec in search_specs("hybrid-mlp-cnn")}


def test_the_result_records_the_space_it_searched(narrowed_search):
    """NFR-2: the space is an input now, so it has to be reproducible."""
    result = narrowed_search
    assert result.search_space == {"lr": {"low": 1e-4, "high": 3e-4}}
    assert result.configs == 4


def test_the_recorded_space_lists_choices_for_choice_parameters():
    X, y = small_xy()
    batch = {s.name: s for s in searchable_specs("hybrid-mlp-cnn")}["batch_size"]
    result = quick_tune(
        "hybrid-mlp-cnn", X, y, seed=0, n_configs=2,
        specs=(narrow(batch, choices=(8, 16)),),
    )
    assert result.search_space == {"batch_size": {"choices": [8, 16]}}


def test_epochs_are_never_searched():
    """The ladder owns the epoch budget, in the default space and the full one."""
    from autofork.core.tuning import search_specs
    for tier in ("hybrid-mlp-cnn",):
        for space in (search_specs(tier), searchable_specs(tier)):
            names = {s.name for s in space}
            assert "epochs" not in names and "max_iter" not in names


def test_budget_scales_with_matrix_rows():
    """A full-size search against a 78-row grid overfits the search itself."""
    from autofork.core.tuning import configs_for_rows
    assert configs_for_rows(78) == 15
    assert configs_for_rows(250) == 30
    assert configs_for_rows(1000) == 50
    assert configs_for_rows(5000) == 80


def test_budget_filter_is_skipped_until_the_default_config_fits():
    """A hard filter would leave the tuner nothing to run.

    The test is the tier's *default* configuration, not the cheapest its space
    can reach: `_Net` is now configured, so the hybrid floor is a few hundred
    parameters and would clear a 78-row ceiling -- switching the filter on and
    then failing nearly the whole space, the app's own default among it.
    """
    from autofork.core.hyperparams import n_params
    from autofork.core.tuning import PARAMS_PER_ROW, budget_applies

    rows = -(-n_params("hybrid-mlp-cnn", {}) // PARAMS_PER_ROW)
    assert budget_applies("hybrid-mlp-cnn", n_train=rows - 1) is False
    assert budget_applies("hybrid-mlp-cnn", n_train=rows) is True
    # The default 78-row grid is far below it, so the search stays unfiltered.
    assert budget_applies("hybrid-mlp-cnn", n_train=62) is False


def test_a_dependent_parameter_is_not_drawn_when_its_parent_says_no():
    """A linear head ignores alpha, so drawing one would make two identical
    models look like two distinct trials and burn a slot on each."""
    specs = searchable_specs("pcr")
    study = make_study(0)
    seen_alpha = set()
    for step in range(24):
        trial = study.ask()
        config = suggest_config(specs, trial)
        if config["head"] == "linear":
            # Held at the schema default, never sampled.
            seen_alpha.add(config["alpha"])
        study.tell(trial, float(step))
    assert seen_alpha == {1e-3}


def test_a_dependent_parameter_is_drawn_when_its_parent_calls_for_it():
    specs = searchable_specs("pcr")
    study = make_study(1)
    drawn = []
    for step in range(40):
        trial = study.ask()
        config = suggest_config(specs, trial)
        if config["head"] == "kernel-ridge":
            drawn.append(config["gamma"])
        study.tell(trial, float(step))
    assert drawn, "40 draws produced no kernel-ridge configuration"
    assert len(set(drawn)) > 1


def test_a_fixed_parent_decides_a_dependent_that_is_searched_alone():
    """head pinned to ridge in the form, only alpha ticked: alpha must be drawn
    even though head is not in the space."""
    specs = tuple(
        spec for spec in searchable_specs("pcr") if spec.name == "alpha"
    )
    study = make_study(0)
    drawn = set()
    for step in range(8):
        trial = study.ask()
        drawn.add(suggest_config(specs, trial, fixed={"head": "ridge"})["alpha"])
        study.tell(trial, float(step))
    assert len(drawn) > 1


def test_a_fixed_parent_can_also_switch_a_dependent_off():
    specs = tuple(
        spec for spec in searchable_specs("pcr") if spec.name == "alpha"
    )
    study = make_study(0)
    trial = study.ask()
    config = suggest_config(specs, trial, fixed={"head": "linear"})
    assert config["alpha"] == 1e-3


def test_a_parent_is_declared_before_its_dependents():
    """suggest_config resolves a parent from the config it has built so far, so
    declaration order is load-bearing, not cosmetic."""
    from autofork.core.hyperparams import HYPERPARAM_SCHEMA

    for specs in HYPERPARAM_SCHEMA.values():
        position = {spec.name: index for index, spec in enumerate(specs)}
        for spec in specs:
            if spec.depends_on is None:
                continue
            parent, _ = spec.depends_on
            assert position[parent] < position[spec.name], spec.name


def grid_xy(seed: int = 42):
    """The default envelope -- 13 angle levels x 6 load levels = 78 rows."""
    from autofork.core.envelope import Envelope
    from autofork.core.matrix import build_matrix

    df = build_matrix(Envelope(30, 150, 10, 0, 100, 20), [100.0] * 10, seed=seed)
    X = df[[f"SG{k}" for k in range(1, 11)]].to_numpy(dtype=float)
    y = df[["angle", "load"]].to_numpy(dtype=float)
    return X, y


def test_a_closed_form_tier_gets_one_flat_rung():
    """No successive halving: a PCR fit is milliseconds, so halving would buy
    nothing while adding a second, noisier promotion criterion."""
    assert ladder(15, "pcr") == ((15, None),)
    assert ladder_units(15, "pcr") == 15


def test_the_iterative_ladder_is_untouched():
    assert ladder(12, "hybrid-mlp-cnn") == ((12, 50), (4, 100), (2, 200))
    assert ladder_units(12, "hybrid-mlp-cnn") == 1400


def test_a_pcr_search_runs_exactly_the_configurations_it_was_given():
    X, y = grid_xy()
    result = quick_tune("pcr", X, y, seed=0, n_configs=6)
    assert len(result.trials) == 6
    assert result.units_run == 6
    assert all(record.rung == 1 for record in result.trials)


def test_every_pcr_winner_passes_validation():
    X, y = grid_xy()
    result = quick_tune("pcr", X, y, seed=0, n_configs=6)
    assert validate_hyperparams("pcr", result.hyperparams) == result.hyperparams
    assert result.hyperparams["n_components"] != "auto"


def test_a_pcr_search_is_reproducible_under_a_seed():
    """NFR-2. Pins reproducibility, never a particular winner: the CV surface is
    flatter than its own fold noise."""
    X, y = grid_xy()
    first = quick_tune("pcr", X, y, seed=3, n_configs=6)
    second = quick_tune("pcr", X, y, seed=3, n_configs=6)
    assert first.hyperparams == second.hyperparams
    assert first.score == second.score


def test_a_pcr_search_can_be_cancelled_between_configurations():
    X, y = grid_xy()
    seen = []
    result = quick_tune(
        "pcr", X, y, seed=0, n_configs=10,
        on_trial=lambda index, total, record: seen.append(index),
        should_stop=lambda: len(seen) >= 3,
    )
    assert result.cancelled is True
    assert len(result.trials) == 3


def test_a_pcr_search_records_the_space_it_searched():
    X, y = grid_xy()
    result = quick_tune("pcr", X, y, seed=0, n_configs=6)
    assert set(result.search_space) == {"n_components", "head", "alpha"}
    assert result.configs == 6


def test_the_parameter_ceiling_prunes_the_widest_pcr_corner():
    """62 training rows -> a 620 ceiling. Degree 2 at k=10 costs 672 and is
    failed so TPE avoids the region; the cheapest config costs 14, so the filter
    can never starve the search."""
    from autofork.core.hyperparams import n_params
    from autofork.core.tuning import budget_applies

    assert budget_applies("pcr", 62) is True
    assert n_params("pcr", {"n_components": 10, "poly_degree": 2}) > 620
    assert n_params("pcr", {"n_components": 1, "poly_degree": 1}) < 620

    X, y = grid_xy()
    specs = searchable_specs("pcr")
    result = quick_tune("pcr", X, y, seed=0, n_configs=10, specs=specs, n_train=62)
    for record in result.trials:
        assert n_params("pcr", record.hyperparams, n_train=62) <= 620


def test_a_fixed_value_survives_the_search():
    """An engineer who pins the head and searches only alpha must get their head
    back in the winner, not the schema default."""
    X, y = grid_xy()
    specs = tuple(
        spec for spec in searchable_specs("pcr") if spec.name == "alpha"
    )
    result = quick_tune(
        "pcr", X, y, seed=0, n_configs=5, specs=specs, fixed={"head": "ridge"}
    )
    assert result.hyperparams["head"] == "ridge"


def test_a_closed_form_trial_reports_no_epochs():
    X, y = grid_xy()
    result = quick_tune("pcr", X, y, seed=0, n_configs=3)
    for record in result.trials:
        assert record.epochs == 0
        assert record.epochs_run == 0
        assert " ep)" not in format_trial(record)


def test_bits_price_a_choice_by_how_many_values_it_offers():
    """Ticking `whiten` (2 values) is not the work `n_components` (10) is."""
    from autofork.core.tuning import space_bits

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    assert space_bits((specs["whiten"],)) == pytest.approx(1.0)
    assert space_bits((specs["head"],)) == pytest.approx(1.585, abs=1e-3)
    assert space_bits((specs["n_components"],)) == pytest.approx(3.322, abs=1e-3)


def test_a_continuous_range_is_worth_a_fixed_number_of_bits():
    """A range has no cell count, so it is priced at ~16 samples (CONT_BITS)."""
    from autofork.core.tuning import CONT_BITS, space_bits

    alpha = next(s for s in searchable_specs("pcr") if s.name == "alpha")
    assert space_bits((alpha,)) == pytest.approx(CONT_BITS)


def test_bits_add_across_the_ticked_parameters():
    from autofork.core.tuning import space_bits

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    assert space_bits((specs["whiten"], specs["poly_degree"])) == pytest.approx(2.0)
    assert space_bits(()) == 0.0


def test_the_budget_is_derived_from_the_space_the_engineer_ticked():
    """The numbers the design records against the real schema, at 78 rows."""
    from autofork.core.tuning import configs_for_space

    assert configs_for_space(search_specs("pcr"), 78) == 20
    assert configs_for_space(searchable_specs("pcr"), 78) == 37
    # The hybrid tier's tier-1 space went from 4 parameters to 13, so its
    # derived budget rose with it -- and it clears MAX_CONFIGS, which is why
    # `max_configs` is per tier.
    assert configs_for_space(search_specs("hybrid-mlp-cnn"), 78) == 71
    assert configs_for_space(
        searchable_specs("hybrid-mlp-cnn"), 78, "hybrid-mlp-cnn"
    ) == 98


def test_ticking_another_parameter_raises_the_budget():
    """The complaint the field could not answer: four more ticks changed nothing."""
    from autofork.core.tuning import configs_for_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    narrow_space = (specs["n_components"],)
    wide_space = (specs["n_components"], specs["head"], specs["alpha"])
    assert configs_for_space(wide_space, 78) > configs_for_space(narrow_space, 78)


def test_rows_scale_the_budget_rather_than_setting_it():
    """Same space, more rows, more ambition -- but the space is still the source."""
    from autofork.core.tuning import configs_for_space

    space = searchable_specs("pcr")
    assert configs_for_space(space, 78) == 37
    assert configs_for_space(space, 250) < configs_for_space(space, 1000)
    assert configs_for_space(space, 1000) < configs_for_space(space, 5000)


def test_the_budget_is_clamped_at_both_ends():
    """Below MIN_CONFIGS every TPE draw is random startup; MAX_CONFIGS is the
    ceiling configs_for_rows already topped out at."""
    from autofork.core.tuning import MAX_CONFIGS, MIN_CONFIGS, configs_for_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    assert configs_for_space((specs["whiten"],), 78) == MIN_CONFIGS
    assert configs_for_space(searchable_specs("pcr"), 100_000) == MAX_CONFIGS
    assert configs_for_space((), 78) == MIN_CONFIGS


def test_an_unknown_row_count_still_gives_a_budget():
    """The panel draws its estimate before a matrix ever arrives."""
    from autofork.core.tuning import configs_for_space

    assert configs_for_space(search_specs("hybrid-mlp-cnn"), None) == 71


def test_a_small_all_choice_space_is_enumerated_whole():
    """Sampling 5 draws over a 4-cell space would draw duplicates, and
    "Trying 5 configurations" over 4 possibilities reads as a bug."""
    from autofork.core.tuning import enumerate_space

    batch = next(
        s for s in searchable_specs("hybrid-mlp-cnn") if s.name == "batch_size"
    )
    cells = enumerate_space((batch,), n_configs=5)
    assert cells is not None
    assert len(cells) == len(batch.choices)
    assert {cell["batch_size"] for cell in cells} == set(batch.choices)


def test_enumeration_covers_the_cross_product():
    from autofork.core.tuning import enumerate_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    cells = enumerate_space((specs["whiten"], specs["poly_degree"]), n_configs=5)
    assert len(cells) == 4
    assert len({(c["whiten"], c["poly_degree"]) for c in cells}) == 4


def test_a_space_larger_than_its_budget_is_sampled_not_enumerated():
    """10 components against a budget of 7: nothing exhaustive to promise."""
    from autofork.core.tuning import configs_for_space, enumerate_space

    k = next(s for s in searchable_specs("pcr") if s.name == "n_components")
    budget = configs_for_space((k,), 78)
    assert enumerate_space((k,), n_configs=budget) is None


def test_a_continuous_parameter_makes_the_space_unenumerable():
    from autofork.core.tuning import enumerate_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    assert enumerate_space((specs["whiten"], specs["alpha"]), n_configs=80) is None


def test_an_empty_space_is_not_enumerable():
    """Nothing ticked is not "one empty configuration" -- can_search rejects it."""
    from autofork.core.tuning import enumerate_space

    assert enumerate_space((), n_configs=5) is None


def test_enumeration_applies_the_depends_on_rule_and_collapses_duplicates():
    """Two models differing only in a value neither reads are not two trials.

    No space reaches this path with a dependent today -- `alpha` and `gamma` are
    both log_float, so their presence already sends the space to the sampler.
    The rule is implemented and tested anyway, because the condition that makes
    it dead is `spec.kind`, which a future choice-valued dependent would change.
    """
    from dataclasses import replace

    from autofork.core.tuning import enumerate_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    head = specs["head"]
    penalty = replace(specs["alpha"], kind="choice", choices=(0.1, 1.0), default=0.1)
    cells = enumerate_space((head, penalty), n_configs=80)
    # 3 heads x 2 penalties = 6 raw cells, but the linear head reads no penalty,
    # so its two collapse to one: 5 distinct models.
    assert len(cells) == 5
    linear = [cell for cell in cells if cell["head"] == "linear"]
    assert len(linear) == 1
    assert linear[0]["alpha"] == penalty.default


def test_enumeration_skips_cells_over_the_parameter_ceiling():
    """The count shown must be the cells that will actually run."""
    from autofork.core.hyperparams import PARAMS_PER_ROW, n_params
    from autofork.core.tuning import enumerate_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    space = (specs["n_components"], specs["poly_degree"])
    # 62 training rows -> a 620-parameter ceiling; poly_degree=2 at k=10 is 672.
    kept = enumerate_space(space, n_configs=80, tier="pcr", n_train=62)
    unfiltered = enumerate_space(space, n_configs=80)
    assert kept is not None and len(kept) < len(unfiltered)
    assert all(
        n_params("pcr", cell, n_train=62) <= PARAMS_PER_ROW * 62 for cell in kept
    )


def enumerable_matrix(n=60):
    """Rows and targets in the shape quick_tune expects, small enough to be fast."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 100, size=(n, 10))
    y = np.column_stack([X[:, 0] * 1.5 + 10, X[:, 1] * 0.8 + 5])
    return X, y


def test_an_enumerated_search_runs_every_cell_exactly_once():
    """"All 4 combinations" is a promise, so each must run and none twice."""
    X, y = enumerable_matrix()
    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    space = (specs["whiten"], specs["poly_degree"])

    result = quick_tune("pcr", X, y, seed=0, n_configs=20, specs=space)

    seen = [
        (record.hyperparams["whiten"], record.hyperparams["poly_degree"])
        for record in result.trials
    ]
    assert len(seen) == 4
    assert len(set(seen)) == 4


def test_an_enumerated_search_reports_the_count_it_ran():
    """The budget was 20; the space has 4 cells, so 4 is the honest number."""
    X, y = enumerable_matrix()
    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    space = (specs["whiten"], specs["poly_degree"])

    result = quick_tune("pcr", X, y, seed=0, n_configs=20, specs=space)
    assert result.configs == 4


def test_a_sampled_search_keeps_its_budget_and_its_draws():
    """The sampled path is unchanged."""
    X, y = enumerable_matrix()
    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    space = (specs["n_components"], specs["alpha"])

    result = quick_tune("pcr", X, y, seed=0, n_configs=6, specs=space)
    assert result.configs == 6
    assert len(result.trials) == 6


def test_enumeration_replaces_the_first_rung_only():
    """The ladder is untouched: 4 cells on an iterative tier still promote."""
    assert ladder(4, "hybrid-mlp-cnn") == ((4, 50), (1, 100), (1, 200))
