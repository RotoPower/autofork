import pytest

from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    TIER_ROLES,
    HyperparamError,
    Suggestion,
    defaults_for,
    suggest_next,
    validate_hyperparams,
)
from autofork.core.training import ConvergenceVerdict


def test_schema_covers_exactly_the_registered_tiers():
    """Guards the literals in hyperparams.py against drift from the registry.

    hyperparams.py cannot import model.py (that would be a cycle), so the two
    lists of tier names are pinned together here instead.
    """
    from autofork.core.model import MODEL_TIERS

    assert set(HYPERPARAM_SCHEMA) == set(MODEL_TIERS)


def test_hybrid_defaults_match_the_spec():
    values = defaults_for("hybrid-mlp-cnn")
    assert values["lr"] == 0.01
    assert values["epochs"] == 200
    assert values["batch_size"] == 64
    assert values["weight_decay"] == 1e-5


def test_sklearn_defaults_match_the_spec():
    values = defaults_for("sklearn-placeholder")
    assert values["hidden_layer_sizes"] == (64, 32)
    assert values["learning_rate_init"] == 0.001
    assert values["max_iter"] == 1000


def test_defaults_for_unknown_tier_raises():
    with pytest.raises(ValueError):
        defaults_for("nope")


def test_validate_fills_missing_values_with_defaults():
    values = validate_hyperparams("hybrid-mlp-cnn", {"lr": 0.05})
    assert values["lr"] == 0.05
    assert values["epochs"] == 200


def test_validate_rejects_out_of_range_with_the_field_name():
    with pytest.raises(HyperparamError) as excinfo:
        validate_hyperparams("hybrid-mlp-cnn", {"lr": 10.0})
    assert excinfo.value.field == "lr"


def test_validate_rejects_a_bad_choice_with_the_field_name():
    with pytest.raises(HyperparamError) as excinfo:
        validate_hyperparams("hybrid-mlp-cnn", {"batch_size": 7})
    assert excinfo.value.field == "batch_size"


def test_validate_rejects_a_non_numeric_value():
    with pytest.raises(HyperparamError) as excinfo:
        validate_hyperparams("hybrid-mlp-cnn", {"epochs": "many"})
    assert excinfo.value.field == "epochs"


def test_validate_rejects_an_unknown_key():
    with pytest.raises(HyperparamError) as excinfo:
        validate_hyperparams("hybrid-mlp-cnn", {"momentum": 0.9})
    assert excinfo.value.field == "momentum"


def test_validate_coerces_int_and_normalises_list_choices():
    """run_meta.json round-trips tuples as lists, so both must be accepted."""
    values = validate_hyperparams("hybrid-mlp-cnn", {"epochs": 120.0})
    assert values["epochs"] == 120 and isinstance(values["epochs"], int)
    values = validate_hyperparams(
        "sklearn-placeholder", {"hidden_layer_sizes": [64, 32]}
    )
    assert values["hidden_layer_sizes"] == (64, 32)


def test_every_default_passes_its_own_validation():
    for tier in HYPERPARAM_SCHEMA:
        assert validate_hyperparams(tier, defaults_for(tier)) == defaults_for(tier)


def verdict(state, beats_baseline=True):
    return ConvergenceVerdict(state, 50, beats_baseline, "reason")


def test_still_improving_suggests_more_epochs():
    current = {"lr": 0.01, "epochs": 100, "batch_size": 64, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("still_improving"), "hybrid-mlp-cnn", current)
    assert isinstance(suggestion, Suggestion)
    assert suggestion.values["epochs"] == 200
    assert suggestion.values["lr"] == 0.01
    assert "epoch" in suggestion.label.lower()


def test_more_epochs_is_clamped_to_the_schema_maximum():
    current = {"lr": 0.01, "epochs": 400, "batch_size": 64, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("still_improving"), "hybrid-mlp-cnn", current)
    assert suggestion.values["epochs"] == 500


def test_plateau_suggests_a_lower_learning_rate():
    current = {"lr": 0.03, "epochs": 200, "batch_size": 64, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("plateau"), "hybrid-mlp-cnn", current)
    assert suggestion.values["lr"] == pytest.approx(0.01)


def test_diverging_suggests_a_much_lower_learning_rate():
    current = {"lr": 0.05, "epochs": 200, "batch_size": 64, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("diverging"), "hybrid-mlp-cnn", current)
    assert suggestion.values["lr"] == pytest.approx(0.005)


def test_learning_rate_is_clamped_to_the_schema_minimum():
    current = {"lr": 0.0002, "epochs": 200, "batch_size": 64, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("diverging"), "hybrid-mlp-cnn", current)
    assert suggestion.values["lr"] == 1e-4


def test_converged_and_beating_the_baseline_suggests_nothing():
    current = defaults_for("hybrid-mlp-cnn")
    assert suggest_next(verdict("converged"), "hybrid-mlp-cnn", current) is None


def test_converged_below_the_baseline_suggests_nothing():
    """No hyperparameter fixes an absent signal — the banner says so instead."""
    current = defaults_for("hybrid-mlp-cnn")
    assert suggest_next(
        verdict("converged", beats_baseline=False), "hybrid-mlp-cnn", current
    ) is None


def test_sklearn_tier_uses_its_own_hyperparameter_names():
    current = defaults_for("sklearn-placeholder")
    suggestion = suggest_next(
        verdict("still_improving"), "sklearn-placeholder", current
    )
    assert suggestion.values["max_iter"] == 2000
    suggestion = suggest_next(verdict("plateau"), "sklearn-placeholder", current)
    assert suggestion.values["learning_rate_init"] == pytest.approx(1e-3 / 3)


def test_suggested_values_always_pass_validation():
    for tier in HYPERPARAM_SCHEMA:
        for state in ("still_improving", "plateau", "diverging"):
            suggestion = suggest_next(verdict(state), tier, defaults_for(tier))
            assert validate_hyperparams(tier, suggestion.values) == suggestion.values


def test_every_tier_declares_its_lr_and_epoch_roles():
    for tier, specs in HYPERPARAM_SCHEMA.items():
        names = {spec.name for spec in specs}
        assert TIER_ROLES[tier]["lr"] in names
        assert TIER_ROLES[tier]["epochs"] in names


def test_param_counts_are_exact():
    from autofork.core.hyperparams import n_params
    assert n_params("sklearn-placeholder", {"hidden_layer_sizes": (32, 16)}) == 914
    assert n_params("sklearn-placeholder", {"hidden_layer_sizes": (64, 32)}) == 2850
    assert n_params("hybrid-mlp-cnn", {"lr": 1e-3}) == 7178


def test_hybrid_param_count_ignores_searched_hyperparams():
    """_Net's architecture is fixed, so the ceiling can only advise for this
    tier -- never discriminate between its configurations."""
    from autofork.core.hyperparams import n_params
    a = n_params("hybrid-mlp-cnn", {"lr": 1e-4, "batch_size": 8})
    b = n_params("hybrid-mlp-cnn", {"lr": 1e-2, "batch_size": 64})
    assert a == b
