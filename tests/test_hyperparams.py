# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
import pytest

from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    TIER_ROLES,
    HyperparamError,
    Suggestion,
    defaults_for,
    narrow,
    searchable_specs,
    specs_for,
    suggest_next,
    validate_hyperparams,
)
from autofork.core.training import ConvergenceVerdict


def _spec(name: str, tier: str = "hybrid-mlp-cnn"):
    return {spec.name: spec for spec in specs_for(tier)}[name]


def test_schema_covers_exactly_the_registered_tiers():
    """Guards the literals in hyperparams.py against drift from the registry.

    hyperparams.py cannot import model.py (that would be a cycle), so the two
    lists of tier names are pinned together here instead.
    """
    from autofork.core.model import MODEL_TIERS

    assert set(HYPERPARAM_SCHEMA) == set(MODEL_TIERS)


def test_hybrid_defaults_match_the_spec():
    values = defaults_for("hybrid-mlp-cnn")
    assert values["lr"] == 0.001
    # Neutral defaults: the plainest network the space contains, so every
    # switch is something the search turns on rather than off.
    assert values["epochs"] == 300
    assert values["batch_size"] == 16
    assert values["weight_decay"] == 0.0
    assert values["mlp_dropout"] == 0.0
    assert values["conv_batchnorm"] is False
    assert values["pooling"] == "none"
    assert values["branch_proj_dim"] == 0


def test_defaults_for_unknown_tier_raises():
    with pytest.raises(ValueError):
        defaults_for("nope")


def test_validate_fills_missing_values_with_defaults():
    values = validate_hyperparams("hybrid-mlp-cnn", {"lr": 0.005})
    assert values["lr"] == 0.005
    assert values["epochs"] == 300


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
    values = validate_hyperparams("hybrid-mlp-cnn", {"batch_size": 32})
    assert values["batch_size"] == 32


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
    current = {"lr": 0.009, "epochs": 200, "batch_size": 32, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("plateau"), "hybrid-mlp-cnn", current)
    assert suggestion.values["lr"] == pytest.approx(0.003)


def test_diverging_suggests_a_much_lower_learning_rate():
    current = {"lr": 0.01, "epochs": 200, "batch_size": 32, "weight_decay": 1e-5}
    suggestion = suggest_next(verdict("diverging"), "hybrid-mlp-cnn", current)
    assert suggestion.values["lr"] == pytest.approx(0.001)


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


def test_suggested_values_always_pass_validation():
    from autofork.core.hyperparams import is_iterative

    for tier in HYPERPARAM_SCHEMA:
        if not is_iterative(tier):
            continue
        for state in ("still_improving", "plateau", "diverging"):
            suggestion = suggest_next(verdict(state), tier, defaults_for(tier))
            assert validate_hyperparams(tier, suggestion.values) == suggestion.values


def test_every_iterative_tier_declares_its_lr_and_epoch_roles():
    """Closed-form tiers declare no roles — that absence is what marks them."""
    from autofork.core.hyperparams import is_iterative

    for tier, specs in HYPERPARAM_SCHEMA.items():
        if not is_iterative(tier):
            continue
        names = {spec.name for spec in specs}
        assert TIER_ROLES[tier]["lr"] in names
        assert TIER_ROLES[tier]["epochs"] in names


def test_pcr_schema_offers_a_real_search_space():
    """Seven parameters, so a search has something to vary beyond the component
    count the inner sweep already finds for itself."""
    specs = {spec.name: spec for spec in HYPERPARAM_SCHEMA["pcr"]}
    assert set(specs) == {
        "n_components", "head", "alpha", "gamma", "scaler", "whiten", "poly_degree",
    }
    assert specs["n_components"].choices == ("auto", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    # The sentinel means "run the inner sweep", which is exactly what an outer
    # search must not do -- it pins k itself.
    assert specs["n_components"].search_exclude == ("auto",)
    assert specs["head"].choices == ("linear", "ridge", "kernel-ridge")
    assert specs["alpha"].depends_on == ("head", ("ridge", "kernel-ridge"))
    assert specs["gamma"].depends_on == ("head", ("kernel-ridge",))


def test_pcr_defaults_reproduce_todays_model():
    """An unmodified form is the previous fixed pipeline exactly."""
    assert validate_hyperparams("pcr", {}) == {
        "n_components": "auto",
        "head": "linear",
        "alpha": 1e-3,
        "gamma": 0.1,
        "scaler": "standard",
        "whiten": False,
        "poly_degree": 1,
    }


def test_an_old_run_meta_still_validates():
    """A run recorded before the widening carries one key; the rest default."""
    values = validate_hyperparams("pcr", {"n_components": 4})
    assert values["n_components"] == 4
    assert values["head"] == "linear"
    assert values["poly_degree"] == 1


def test_pcr_tier_one_parameters_are_the_ones_that_matter():
    """Ticked by default: the component count, the head, and the head's penalty.
    The rest are opt-in, so a default search spends its draws on three dimensions
    rather than seven."""
    specs = {spec.name: spec for spec in HYPERPARAM_SCHEMA["pcr"]}
    assert {name for name, spec in specs.items() if spec.tier == 1} == {
        "n_components", "head", "alpha",
    }


def test_the_hybrid_schema_declares_no_dependencies_or_exclusions():
    """The new fields default to inert, so the iterative tier is unchanged."""
    for spec in HYPERPARAM_SCHEMA["hybrid-mlp-cnn"]:
        assert spec.search_exclude == ()
        assert spec.depends_on is None


def test_pcr_rejects_a_component_count_outside_its_choices():
    with pytest.raises(HyperparamError) as excinfo:
        validate_hyperparams("pcr", {"n_components": 11})
    assert excinfo.value.field == "n_components"


def test_is_iterative_marks_the_closed_form_tier():
    from autofork.core.hyperparams import is_iterative

    assert is_iterative("hybrid-mlp-cnn") is True
    assert is_iterative("pcr") is False
    with pytest.raises(ValueError):
        is_iterative("nope")


def test_progress_unit_names_what_one_report_is():
    from autofork.core.hyperparams import progress_unit

    assert progress_unit("hybrid-mlp-cnn") == "epoch"
    assert progress_unit("pcr") == "component"


def test_pcr_param_count_is_loadings_plus_coefficients():
    from autofork.core.hyperparams import n_params

    # 10 loadings per component, plus 2 coefficients per component, plus 2
    # intercepts.
    assert n_params("pcr", {"n_components": 3}) == 38
    assert n_params("pcr", {"n_components": 10}) == 122
    # "auto" is reported at the worst case the sweep can reach.
    assert n_params("pcr", {"n_components": "auto"}) == 122


def test_a_closed_form_tier_gets_no_retry_suggestion():
    """PCR has one knob and the sweep already tried every setting of it."""
    for state in ("still_improving", "plateau", "diverging"):
        assert suggest_next(verdict(state), "pcr", defaults_for("pcr")) is None


def test_param_counts_are_exact():
    from autofork.core.hyperparams import n_params
    assert n_params("hybrid-mlp-cnn", {"lr": 1e-3}) == 9090


def test_hybrid_param_count_follows_the_architecture():
    """_Net is configured, not fixed, so the ceiling can now discriminate.

    It could only advise while the architecture was hard-coded. The training
    knobs still leave the count alone -- they configure the loop, not the graph.
    """
    from autofork.core.hyperparams import n_params
    loop_only = n_params("hybrid-mlp-cnn", {"lr": 1e-4, "batch_size": 8})
    assert loop_only == n_params("hybrid-mlp-cnn", {"lr": 1e-2, "batch_size": 32})
    assert n_params("hybrid-mlp-cnn", {"mlp_units": 256}) > loop_only
    assert n_params("hybrid-mlp-cnn", {"mlp_units": 16}) < loop_only


def test_lr_ceiling_stops_at_adam_instability():
    """1e-2 is where Adam destabilises on standardised inputs. The old ceiling of
    1e-1 let the ladder spend rungs on configurations known to diverge."""
    spec = {s.name: s for s in specs_for("hybrid-mlp-cnn")}["lr"]
    assert spec.high == 1e-2
    assert spec.default < spec.high   # a default on the boundary is a bad default


def test_batch_size_floor_suits_a_small_grid():
    """At 62 training rows, 128 is a single full-batch step."""
    spec = {s.name: s for s in specs_for("hybrid-mlp-cnn")}["batch_size"]
    assert spec.choices == (8, 16, 32, 64)


def test_weight_decay_can_reach_exact_zero():
    """Without this the search can never conclude that no L2 is needed."""
    assert validate_hyperparams("hybrid-mlp-cnn", {"weight_decay": 0.0})["weight_decay"] == 0.0


def test_narrow_returns_a_spec_with_the_new_bounds():
    tightened = narrow(_spec("lr"), low=1e-4, high=1e-3)
    assert tightened.low == 1e-4
    assert tightened.high == 1e-3
    assert tightened.name == "lr"
    assert tightened.kind == "log_float"


def test_narrow_leaves_the_original_untouched():
    """HyperparamSpec is frozen and shared from the module-level schema."""
    original = _spec("lr")
    narrow(original, low=1e-4, high=1e-3)
    assert original.high == 1e-2


def test_narrow_rejects_a_range_wider_than_the_schema():
    with pytest.raises(HyperparamError) as excinfo:
        narrow(_spec("lr"), low=1e-4, high=0.5)
    assert excinfo.value.field == "lr_high"


def test_narrow_rejects_a_low_below_the_schema():
    with pytest.raises(HyperparamError) as excinfo:
        narrow(_spec("lr"), low=1e-9, high=1e-3)
    assert excinfo.value.field == "lr_low"


def test_narrow_rejects_an_inverted_range():
    with pytest.raises(HyperparamError) as excinfo:
        narrow(_spec("lr"), low=1e-3, high=1e-4)
    assert excinfo.value.field == "lr_low"


def test_narrow_accepts_a_subset_of_choices():
    tightened = narrow(_spec("batch_size"), choices=(8, 16))
    assert tightened.choices == (8, 16)


def test_narrow_rejects_an_empty_choice_set():
    with pytest.raises(HyperparamError) as excinfo:
        narrow(_spec("batch_size"), choices=())
    assert excinfo.value.field == "batch_size_choices"


def test_narrow_rejects_choices_outside_the_schema():
    with pytest.raises(HyperparamError) as excinfo:
        narrow(_spec("batch_size"), choices=(8, 4096))
    assert excinfo.value.field == "batch_size_choices"


def test_searchable_specs_exclude_the_epoch_parameter():
    """The ladder sets epochs per rung, so it is never the engineer's to search."""
    names = [spec.name for spec in searchable_specs("hybrid-mlp-cnn")]
    assert "epochs" not in names
    # Every other declared parameter is the engineer's to tick.
    declared = [spec.name for spec in specs_for("hybrid-mlp-cnn")]
    assert names == [name for name in declared if name != "epochs"]


def test_searchable_specs_include_tier_two():
    """The panel renders every searchable parameter; spec.tier only decides
    whether its checkbox starts ticked."""
    names = [spec.name for spec in searchable_specs("hybrid-mlp-cnn")]
    assert "weight_decay" in names


def test_searchable_specs_reject_a_tier_with_no_space():
    """PCR now has one. An unknown tier still raises, as everywhere else."""
    assert searchable_specs("pcr")
    with pytest.raises(ValueError):
        searchable_specs("nope")


def test_is_searchable_covers_both_tiers_today():
    """Searchable and iterative are different properties: PCR has a space to
    vary but no epoch loop."""
    from autofork.core.hyperparams import is_iterative, is_searchable

    assert is_searchable("pcr") is True
    assert is_searchable("hybrid-mlp-cnn") is True
    assert is_iterative("pcr") is False
    with pytest.raises(ValueError):
        is_searchable("nope")


def test_search_unit_names_what_one_trial_spends():
    """A closed-form tier spends configurations; an iterative one spends epochs."""
    from autofork.core.hyperparams import search_unit

    assert search_unit("hybrid-mlp-cnn") == "epoch"
    assert search_unit("pcr") == "config"
    with pytest.raises(ValueError):
        search_unit("nope")


def test_the_polynomial_expansion_widens_the_parameter_count():
    from autofork.core.hyperparams import n_params

    # Degree 2 expands 10 channels to 10 + 10*11/2 = 65 terms.
    # 65 loadings per component, 2 coefficients per component, 2 intercepts.
    assert n_params("pcr", {"n_components": 10, "poly_degree": 2}) == 672
    assert n_params("pcr", {"n_components": 1, "poly_degree": 2}) == 69


def test_a_kernel_head_is_counted_in_training_rows():
    """A kernel model carries one dual coefficient per training row, so its
    complexity scales with the data rather than the features."""
    from autofork.core.hyperparams import n_params

    kernel = {"n_components": 4, "head": "kernel-ridge"}
    assert n_params("pcr", kernel, n_train=62) == 62
    assert n_params("pcr", kernel, n_train=500) == 500


def test_a_kernel_head_without_a_row_count_falls_back_to_the_linear_count():
    """budget_applies calls n_params with no rows. Reporting a made-up number
    would be worse than reporting the feature-side count."""
    from autofork.core.hyperparams import n_params

    kernel = {"n_components": 4, "head": "kernel-ridge"}
    assert n_params("pcr", kernel) == n_params("pcr", {"n_components": 4})


def test_the_default_configuration_still_counts_as_it_did():
    """The advisory must not start firing on a model that never tripped it."""
    from autofork.core.hyperparams import n_params

    assert n_params("pcr", {"n_components": 3}) == 38
    assert n_params("pcr", {"n_components": 10}) == 122
    assert n_params("pcr", {"n_components": "auto"}) == 122


def test_narrow_refuses_an_excluded_choice():
    """Even against the raw schema spec, where 'auto' is still in choices."""
    from autofork.core.hyperparams import narrow

    spec = {s.name: s for s in HYPERPARAM_SCHEMA["pcr"]}["n_components"]
    with pytest.raises(HyperparamError) as excinfo:
        narrow(spec, choices=("auto", 3))
    assert excinfo.value.field == "n_components_choices"
