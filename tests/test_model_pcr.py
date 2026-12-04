# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""PCR tier — the component sweep replaces the epoch loop."""
import numpy as np
import pytest

from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix
from autofork.core.model_pcr import (
    AUTO,
    PCR_TIER,
    PCRRegressor,
    angle_folds,
    component_ceiling,
    selection_folds,
)
from autofork.core.training import EpochUpdate


def grid_xy(seed: int = 42):
    """The default envelope -- 13 angle levels x 6 load levels = 78 rows."""
    df = build_matrix(Envelope(30, 150, 10, 0, 100, 20), [100.0] * 10, seed=seed)
    X = df[[f"SG{k}" for k in range(1, 11)]].to_numpy(dtype=float)
    y = df[["angle", "load"]].to_numpy(dtype=float)
    return X, y


def tiny_xy(n_rows: int, n_levels: int = 3, seed: int = 0):
    """A small matrix with a controlled row count and angle-level count."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 100, size=(n_rows, 10))
    angle = np.array([float(30 + 10 * (i % n_levels)) for i in range(n_rows)])
    load = X[:, 1] * 0.8 + 5
    return X, np.column_stack([angle, load])


def one_level_xy(n_rows: int = 20, seed: int = 0):
    """A load-only sweep at a fixed inclination: one angle level, ten channels
    driven by a single shared factor plus per-channel jitter, and a noisy load.

    One component carries the factor; the rest can only fit jitter, so held-out
    error bottoms out well below the ceiling while in-sample error keeps falling.
    Both details are load-bearing. The channels cannot be separated by variance,
    because `StandardScaler` gives every one of them unit variance before PCA
    sees it, so the structure has to be shared direction versus independent
    jitter -- as it is in the real rosette. And the load has to carry noise: with
    a noiseless target the extra components genuinely do sharpen the estimate of
    the factor, and the largest k is then the honest choice.
    """
    rng = np.random.default_rng(seed)
    factor = rng.uniform(0, 100, size=(n_rows, 1))
    X = factor + rng.normal(0, 8, size=(n_rows, 10))
    load = factor[:, 0] * 0.8 + 5.0 + rng.normal(0, 10, n_rows)
    return X, np.column_stack([np.full(n_rows, 90.0), load])


def test_component_ceiling_is_bounded_by_rows_and_features():
    assert component_ceiling(60) == 10   # feature count binds
    assert component_ceiling(11) == 10
    assert component_ceiling(10) == 9    # sample count binds
    assert component_ceiling(6) == 5
    assert component_ceiling(1) == 1     # never returns 0


def test_angle_folds_never_split_a_level():
    _, y = grid_xy()
    for held in angle_folds(y, seed=0):
        held_levels = set(y[held][:, 0])
        train_levels = set(y[~held][:, 0])
        assert held_levels & train_levels == set()


def test_angle_folds_are_seeded_and_cover_every_row():
    _, y = grid_xy()
    a = angle_folds(y, seed=3)
    b = angle_folds(y, seed=3)
    assert [mask.tolist() for mask in a] == [mask.tolist() for mask in b]
    assert np.sum(a, axis=0).tolist() == [1] * len(y)


def test_angle_folds_degenerate_below_two_levels():
    _, y = tiny_xy(8, n_levels=1)
    assert angle_folds(y, seed=0) == []


def test_auto_sweeps_every_candidate_component():
    X, y = grid_xy()
    seen: list[EpochUpdate] = []
    model = PCRRegressor(seed=42)
    model.fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
    assert [u.epoch for u in seen] == list(range(1, 11))
    assert all(isinstance(u, EpochUpdate) for u in seen)
    assert all(u.val_loss is not None for u in seen)
    assert all(u.lr == 0.0 for u in seen)


def test_the_sweep_stops_at_the_row_ceiling():
    X, y = tiny_xy(6, n_levels=3)
    seen: list[EpochUpdate] = []
    PCRRegressor(seed=0).fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
    assert [u.epoch for u in seen] == [1, 2, 3, 4, 5]


def test_the_chosen_k_is_the_argmin_of_validation_loss():
    X, y = grid_xy()
    seen: list[EpochUpdate] = []
    model = PCRRegressor(seed=42)
    model.fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
    best = min(seen, key=lambda u: u.val_loss)
    assert model.n_components_ == best.epoch
    assert model.n_max_ == 10
    assert model.clamped_ is False


def test_a_single_component_is_never_chosen_on_the_default_grid():
    """One component cannot separate load from angle -- the reference document's
    underfitting case, and the only clear step in this curve.

    Nothing tighter is assertable. Past k=2 the cross-validated surface is flat
    (4-12% between the best and worst of k=2..10), so which k wins moves with the
    fold draw: measured winners span k=3..8 across seeds, on both the full 78-row
    grid and the 60-row training split the app actually fits. k=1, by contrast,
    costs 3.0-3.7x the best loss at every seed. A test pinning a particular k
    would be asserting the fold shuffle, not the model.
    """
    X, y = grid_xy()
    for seed in (0, 1, 5, 7, 42):
        seen: list[EpochUpdate] = []
        model = PCRRegressor(seed=seed)
        model.fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
        assert model.n_components_ >= 2
        losses = [update.val_loss for update in seen]
        assert losses[0] >= 2.0 * min(losses)


def test_a_tie_keeps_the_smaller_k():
    """Ten identical channels make every k past the first equivalent, so the
    sweep must not creep upward on a numerically equal score."""
    rng = np.random.default_rng(0)
    column = rng.uniform(0, 100, size=(40, 1))
    X = np.repeat(column, 10, axis=1)
    angle = np.array([float(30 + 10 * (i % 4)) for i in range(40)])
    y = np.column_stack([angle, column[:, 0] * 0.8 + 5])
    model = PCRRegressor(seed=0)
    model.fit(X, y)
    assert model.n_components_ == 1


def test_stopping_mid_sweep_keeps_the_best_so_far():
    X, y = grid_xy()
    seen: list[EpochUpdate] = []

    def stop_after_three(update):
        seen.append(update)
        return len(seen) < 3

    model = PCRRegressor(seed=42)
    model.fit(X, y, on_epoch=stop_after_three)
    assert len(seen) == 3
    assert model.n_components_ <= 3
    assert model.predict(X[:5]).shape == (5, 2)


def test_a_pinned_component_count_emits_one_point():
    X, y = grid_xy()
    seen: list[EpochUpdate] = []
    model = PCRRegressor(seed=42, n_components=4)
    model.fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
    assert [u.epoch for u in seen] == [4]
    assert model.n_components_ == 4
    assert model.clamped_ is False


def test_a_pinned_count_above_the_ceiling_is_clamped_and_flagged():
    X, y = tiny_xy(7, n_levels=3)
    model = PCRRegressor(seed=0, n_components=10)
    model.fit(X, y)
    assert model.n_max_ == 6
    assert model.n_components_ == 6
    assert model.clamped_ is True


def test_too_few_rows_to_cross_validate_falls_back_to_training_loss():
    X, y = tiny_xy(5, n_levels=2)
    seen: list[EpochUpdate] = []
    PCRRegressor(seed=0).fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
    assert seen
    assert all(u.val_loss is None for u in seen)


def test_one_angle_level_still_selects_on_held_out_rows():
    """A load-only sweep cannot group folds by angle, but in-sample MSE never
    rises with k, so falling back to it would always crown the largest k.

    With one level there are no neighbouring levels to leak, so plain random
    folds are legitimate here -- the reason grouping exists does not apply.
    """
    for seed in range(6):
        X, y = one_level_xy(seed=seed)
        seen: list[EpochUpdate] = []
        model = PCRRegressor(seed=seed)
        model.fit(X, y, on_epoch=lambda u: (seen.append(u), True)[1])
        assert all(u.val_loss is not None for u in seen)

        # The in-sample curve never rises, so selecting on it would crown n_max.
        in_sample = [u.train_loss for u in seen]
        assert in_sample == sorted(in_sample, reverse=True)
        assert model.n_max_ == 10
        assert model.n_components_ < model.n_max_


def test_the_fallback_folds_are_a_seeded_partition_of_the_rows():
    X, y = one_level_xy()
    a = selection_folds(y, seed=3)
    b = selection_folds(y, seed=3)
    assert [mask.tolist() for mask in a] == [mask.tolist() for mask in b]
    assert np.sum(a, axis=0).tolist() == [1] * len(y)


def test_the_component_choice_does_not_depend_on_the_load_unit():
    """The criterion averaged raw squared error across both target columns, mixing
    degrees squared with kilonewtons squared -- so whichever target carried the
    larger numeric range decided k. Load in newtons must choose as kN does.
    """
    X, y = grid_xy()
    in_kn = PCRRegressor(seed=42)
    in_kn.fit(X, y)
    rescaled = y.copy()
    rescaled[:, 1] *= 1000.0
    in_newtons = PCRRegressor(seed=42)
    in_newtons.fit(X, rescaled)
    assert in_newtons.n_components_ == in_kn.n_components_


def test_predict_returns_two_columns():
    X, y = grid_xy()
    model = PCRRegressor(seed=42)
    model.fit(X, y)
    assert model.predict(X).shape == (len(X), 2)
    assert model.predict(X[:1]).shape == (1, 2)


def test_fit_without_a_callback_still_works():
    X, y = grid_xy()
    model = PCRRegressor(seed=42)
    model.fit(X, y)
    assert model.n_components_ is not None


def test_fit_is_reproducible_under_the_same_seed():
    """NFR-2."""
    X, y = grid_xy()
    a = PCRRegressor(seed=5); a.fit(X, y)
    b = PCRRegressor(seed=5); b.fit(X, y)
    np.testing.assert_allclose(a.predict(X[:5]), b.predict(X[:5]))


def test_save_load_round_trip(tmp_path):
    X, y = grid_xy()
    model = PCRRegressor(seed=42)
    model.fit(X, y)
    model.save(tmp_path)
    assert (tmp_path / "model.joblib").exists()
    reloaded = PCRRegressor.load(tmp_path)
    np.testing.assert_allclose(model.predict(X[:5]), reloaded.predict(X[:5]))
    assert reloaded.n_components_ == model.n_components_


def test_the_tier_constant():
    assert PCR_TIER == "pcr"
    assert PCRRegressor(seed=0).tier == "pcr"


def test_unknown_keyword_hyperparameters_are_ignored():
    """make_regressor forwards whatever the schema holds; extras must not raise."""
    model = PCRRegressor(seed=1, epochs=5, lr=0.02)
    assert model.n_components == AUTO


def test_the_defaults_reproduce_todays_pipeline():
    """Every new parameter defaults to what the fixed pipeline already did:
    standard scaler, no polynomial expansion, no whitening, a linear head."""
    from autofork.core.model_pcr import HEAD_LINEAR

    model = PCRRegressor(seed=0)
    assert model.head == HEAD_LINEAR
    assert model.scaler == "standard"
    assert model.whiten is False
    assert model.poly_degree == 1

    steps = dict(model._pipeline(3).named_steps)
    assert list(steps) == ["scaler", "pca", "head"]
    assert type(steps["scaler"]).__name__ == "StandardScaler"
    assert type(steps["head"]).__name__ == "LinearRegression"
    assert steps["pca"].whiten is False


def test_every_head_fits_and_predicts():
    from autofork.core.model_pcr import HEADS

    X, y = grid_xy()
    for head in HEADS:
        model = PCRRegressor(seed=0, n_components=4, head=head, alpha=0.1, gamma=0.05)
        model.fit(X, y)
        predicted = model.predict(X)
        assert predicted.shape == (len(X), 2)
        assert np.all(np.isfinite(predicted))


def test_every_scaler_fits_and_predicts():
    from autofork.core.model_pcr import SCALERS

    X, y = grid_xy()
    for scaler in SCALERS:
        model = PCRRegressor(seed=0, n_components=4, scaler=scaler)
        model.fit(X, y)
        assert np.all(np.isfinite(model.predict(X)))


def test_whitening_and_polynomial_expansion_fit_and_predict():
    X, y = grid_xy()
    model = PCRRegressor(seed=0, n_components=4, whiten=True, poly_degree=2)
    model.fit(X, y)
    assert np.all(np.isfinite(model.predict(X)))


def test_the_polynomial_block_is_rescaled_before_pca():
    """PCA ranks by variance and squared terms carry a variance the linear ones
    do not, so without a second scaler the quadratic block owns every early
    component."""
    model = PCRRegressor(seed=0, n_components=3, poly_degree=2)
    assert list(model._pipeline(3).named_steps) == [
        "scaler", "poly", "poly_scaler", "pca", "head",
    ]


def test_an_unknown_head_is_rejected_at_construction():
    with pytest.raises(ValueError):
        PCRRegressor(seed=0, head="magic")


def test_an_unknown_scaler_is_rejected_at_construction():
    with pytest.raises(ValueError):
        PCRRegressor(seed=0, scaler="magic")


def test_the_sweep_is_capped_at_ten_components():
    """MAX_COMPONENTS is the largest value the schema offers. The polynomial
    expansion raises the feature count to 65 but must not widen the sweep."""
    from autofork.core.model_pcr import MAX_COMPONENTS

    assert MAX_COMPONENTS == 10
    assert component_ceiling(500) == MAX_COMPONENTS
