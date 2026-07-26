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
