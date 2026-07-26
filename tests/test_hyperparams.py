import pytest

from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    HyperparamError,
    defaults_for,
    validate_hyperparams,
)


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
