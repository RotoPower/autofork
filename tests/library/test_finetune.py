# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""Fine-tuning: adapt a trained model to new data, keep it only if it is better."""
import warnings

import numpy as np
import pandas as pd
import pytest

import autofork
from autofork.core.matrix import SG_COLUMNS

TARGET = [100.0 + 10.0 * k for k in range(10)]
# The base model sees half the angle range; the new data covers all of it, so
# a model that learns from the new data must do better on its held-out levels.
NARROW = autofork.Envelope(0.0, 30.0, 5.0, 0.0, 10.0, 2.0)
WIDE = autofork.Envelope(0.0, 60.0, 5.0, 0.0, 10.0, 2.0)

HYBRID = "hybrid-mlp-cnn"


@pytest.fixture(scope="module")
def base_matrix():
    return autofork.generate_matrix(NARROW, TARGET, seed=0)


@pytest.fixture(scope="module")
def new_file(tmp_path_factory):
    """Bench data on disk: a small measured file is the headline input."""
    path = tmp_path_factory.mktemp("bench") / "measured.csv"
    autofork.generate_matrix(WIDE, TARGET, seed=1).data.to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def new_matrix(new_file):
    return autofork.load_matrix(new_file)


@pytest.fixture(scope="module")
def noise_matrix():
    """Labels unrelated to the strain: nothing can be learned from it."""
    rng = np.random.default_rng(0)
    angles = np.repeat(np.arange(0.0, 60.0, 5.0), 6)
    frame = pd.DataFrame(rng.uniform(50, 500, (len(angles), 10)), columns=SG_COLUMNS)
    frame.insert(0, "load", rng.uniform(0, 10, len(angles)))
    frame.insert(0, "angle", angles)
    return autofork.Matrix.from_dataframe(frame, source="measured")


def pretrain(matrix, tier):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", autofork.SyntheticDataWarning)
        return autofork.train(matrix, tier, seed=0).model


@pytest.fixture(scope="module")
def pcr_base(base_matrix):
    return pretrain(base_matrix, "pcr")


@pytest.fixture(scope="module")
def hybrid_base(base_matrix):
    pytest.importorskip("torch")
    return pretrain(base_matrix, HYBRID)


def assert_accepted(result, base, new_matrix):
    assert result.accepted is True, result.message
    assert result.model is not base
    assert result.metrics["holdout_loss"] < result.metrics["base_holdout_loss"]
    assert result.verdict.beats_baseline is True
    assert "accepted" in result.message

    meta = result.model.meta
    assert meta.parent_model_id == base.meta.model_id
    assert meta.model_id != base.meta.model_id
    assert meta.tier == base.meta.tier
    assert meta.created_at
    lineage = meta.lineage
    assert lineage["base_data_hash"] == base.meta.data_hash
    assert lineage["new_data_hash"] == new_matrix.data_hash
    assert lineage["base_data_source"] == "synthetic"
    assert lineage["new_data_source"] == "measured"


def assert_rejected(result, base):
    assert result.accepted is False
    assert result.model is base
    assert result.verdict.beats_baseline is False
    assert "rejected" in result.message and "mean predictor" in result.message
    assert result.data_source == base.meta.data_source


# --- PCR -------------------------------------------------------------------- #

def test_pcr_finetune_is_accepted_when_it_improves(pcr_base, new_matrix):
    result = autofork.finetune(pcr_base, new_matrix)

    assert_accepted(result, pcr_base, new_matrix)
    # Refitted on base + new rows, with the base model's hyperparameters.
    assert result.model.meta.hyperparameters == pcr_base.meta.hyperparameters
    assert result.model.meta.n_rows == pcr_base.meta.n_rows + len(new_matrix)


def test_pcr_finetune_is_rejected_on_data_it_cannot_learn(pcr_base, noise_matrix):
    assert_rejected(autofork.finetune(pcr_base, noise_matrix), pcr_base)


def test_pcr_finetune_needs_its_base_data(tmp_path, pcr_base, new_matrix):
    loaded = autofork.load_model(autofork.save_model(pcr_base, tmp_path))
    assert loaded.training_data is None

    with pytest.raises(autofork.AutoForkError, match="base_matrix"):
        autofork.finetune(loaded, new_matrix)


def test_a_supplied_base_matrix_stands_in_for_the_stored_one(
    tmp_path, pcr_base, base_matrix, new_matrix
):
    loaded = autofork.load_model(autofork.save_model(pcr_base, tmp_path))
    result = autofork.finetune(loaded, new_matrix, base_matrix)
    assert_accepted(result, loaded, new_matrix)


def test_the_wrong_base_matrix_is_refused(pcr_base, new_matrix):
    with pytest.raises(autofork.AutoForkError, match="not the data"):
        autofork.finetune(pcr_base, new_matrix, base_matrix=new_matrix)


def test_finetuning_never_modifies_the_base_model(pcr_base, new_matrix):
    probe = np.asarray([TARGET])
    before = pcr_base.predict(probe).copy()
    meta_before = pcr_base.meta

    autofork.finetune(pcr_base, new_matrix)

    np.testing.assert_array_equal(pcr_base.predict(probe), before)
    assert pcr_base.meta == meta_before


def test_finetuning_is_reproducible(pcr_base, new_matrix):
    probe = np.asarray([TARGET])
    first = autofork.finetune(pcr_base, new_matrix)
    again = autofork.finetune(pcr_base, new_matrix)
    np.testing.assert_allclose(first.model.predict(probe), again.model.predict(probe))


# --- data source ------------------------------------------------------------ #

def test_a_synthetic_parent_keeps_the_result_flagged_synthetic(pcr_base, new_matrix):
    """Measured new data does not launder a synthetic base."""
    tuned = autofork.finetune(pcr_base, new_matrix).model
    assert tuned.meta.data_source == "synthetic"
    assert autofork.recommend(tuned, TARGET, WIDE).synthetic is True


def test_measured_on_measured_stays_measured(new_matrix):
    half = len(new_matrix) // 2
    older = autofork.Matrix.from_dataframe(
        new_matrix.data.iloc[:half], source="measured"
    )
    base = autofork.train(older, seed=0).model

    result = autofork.finetune(base, new_matrix)

    assert result.accepted, result.message
    assert result.model.meta.data_source == "measured"
    assert result.data_source == "measured"


def test_finetuning_on_synthetic_data_warns(pcr_base):
    more = autofork.generate_matrix(WIDE, TARGET, seed=2)
    with pytest.warns(autofork.SyntheticDataWarning):
        autofork.finetune(pcr_base, more)


# --- training data travelling with the model -------------------------------- #

def test_training_data_is_not_saved_unless_asked(tmp_path, pcr_base):
    folder = autofork.save_model(pcr_base, tmp_path)
    assert not (folder / "training_matrix.csv").exists()


def test_saved_training_data_makes_base_matrix_unnecessary(
    tmp_path, pcr_base, base_matrix, new_matrix
):
    folder = autofork.save_model(pcr_base, tmp_path, include_training_data=True)
    assert (folder / "training_matrix.csv").is_file()

    loaded = autofork.load_model(folder)
    assert loaded.training_data.data_hash == base_matrix.data_hash
    assert loaded.training_data.source == "synthetic"
    assert_accepted(autofork.finetune(loaded, new_matrix), loaded, new_matrix)


def test_a_finetuned_model_can_be_saved_and_finetuned_again(
    tmp_path, pcr_base, new_matrix
):
    tuned = autofork.finetune(pcr_base, new_matrix).model
    folder = autofork.save_model(tuned, tmp_path, include_training_data=True)
    loaded = autofork.load_model(folder)

    assert loaded.meta == tuned.meta
    assert loaded.training_data.data_hash == tuned.meta.data_hash
    again = autofork.finetune(loaded, new_matrix)
    if again.accepted:
        assert again.model.meta.parent_model_id == tuned.meta.model_id


def test_tampered_training_data_is_ignored_with_a_warning(tmp_path, pcr_base):
    folder = autofork.save_model(pcr_base, tmp_path, include_training_data=True)
    path = folder / "training_matrix.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "SG1"] += 50.0
    frame.to_csv(path, index=False)

    with pytest.warns(autofork.ModelVersionWarning, match="hash mismatch"):
        loaded = autofork.load_model(folder)
    assert loaded.training_data is None


def test_resaving_without_the_data_removes_an_earlier_copy(tmp_path, pcr_base):
    folder = autofork.save_model(pcr_base, tmp_path, include_training_data=True)
    autofork.save_model(pcr_base, folder)
    assert not (folder / "training_matrix.csv").exists()


def test_including_data_a_model_does_not_carry_is_an_error(tmp_path, pcr_base):
    loaded = autofork.load_model(autofork.save_model(pcr_base, tmp_path / "a"))
    with pytest.raises(autofork.AutoForkError, match="does not carry"):
        autofork.save_model(loaded, tmp_path / "b", include_training_data=True)


# --- arguments -------------------------------------------------------------- #

@pytest.mark.parametrize("fraction", [-0.1, 1.0, 2.0])
def test_replay_fraction_is_range_checked(pcr_base, new_matrix, fraction):
    with pytest.raises(ValueError, match="replay_fraction"):
        autofork.finetune(pcr_base, new_matrix, replay_fraction=fraction)


def test_too_little_new_data_raises_matrix_error(pcr_base, new_matrix):
    tiny = autofork.Matrix.from_dataframe(new_matrix.data.head(6), source="measured")
    with pytest.raises(autofork.MatrixError, match="at least"):
        autofork.finetune(pcr_base, tiny)


# --- hybrid ----------------------------------------------------------------- #

@pytest.mark.slow
def test_hybrid_finetune_is_accepted_when_it_improves(hybrid_base, new_matrix):
    seen = []
    result = autofork.finetune(hybrid_base, new_matrix, on_epoch=seen.append)

    assert_accepted(result, hybrid_base, new_matrix)
    options = result.model.meta.lineage["options"]
    assert options["lr_scale"] == 0.1 and options["freeze_conv"] is False
    assert options["replay_rows"] > 0
    # Fewer epochs than the base run, at a reduced rate.
    assert 0 < len(seen) <= options["epochs"] < hybrid_base.meta.hyperparameters["epochs"]
    assert seen[0].lr == pytest.approx(hybrid_base.meta.hyperparameters["lr"] * 0.1)


@pytest.mark.slow
def test_hybrid_finetune_is_rejected_on_data_it_cannot_learn(
    hybrid_base, noise_matrix
):
    assert_rejected(autofork.finetune(hybrid_base, noise_matrix), hybrid_base)


@pytest.mark.slow
def test_hybrid_finetune_keeps_the_base_scaling(hybrid_base, new_matrix):
    """New data must be read on the scale the weights were trained at."""
    base = hybrid_base.regressor
    scaling = [a.copy() for a in (base._x_mean, base._x_std, base._y_mean, base._y_std)]
    weights = {k: v.clone() for k, v in base._net.state_dict().items()}

    tuned = autofork.finetune(hybrid_base, new_matrix).model.regressor

    for kept, original in zip(
        (tuned._x_mean, tuned._x_std, tuned._y_mean, tuned._y_std), scaling
    ):
        np.testing.assert_array_equal(kept, original)
    # ...and the base network itself was copied, not trained in place.
    for key, value in base._net.state_dict().items():
        assert bool((value == weights[key]).all()), key
    assert tuned.hp == base.hp


@pytest.mark.slow
def test_freeze_conv_holds_the_conv_branch_fixed(hybrid_base, new_matrix):
    base = hybrid_base.regressor
    tuned = base.finetune(
        new_matrix.data[SG_COLUMNS].to_numpy(dtype=float),
        new_matrix.data[["angle", "load"]].to_numpy(dtype=float),
        epochs=5,
        freeze_conv=True,
    )

    before, after = base._net.state_dict(), tuned._net.state_dict()
    conv = [key for key in before if key.startswith("cnn.")]
    rest = [key for key in before if not key.startswith("cnn.")]
    assert conv and rest
    assert all(bool((before[key] == after[key]).all()) for key in conv)
    assert any(not bool((before[key] == after[key]).all()) for key in rest)
    # Left trainable again, so the copy can be fine-tuned further unfrozen.
    assert all(parameter.requires_grad for parameter in tuned._net.parameters())


@pytest.mark.slow
def test_hybrid_finetunes_without_base_data(tmp_path, hybrid_base, new_matrix):
    """Unlike PCR, the weights carry what the base data taught."""
    loaded = autofork.load_model(autofork.save_model(hybrid_base, tmp_path))
    assert loaded.training_data is None

    result = autofork.finetune(loaded, new_matrix, epochs=30)

    assert result.epochs_run <= 30
    if result.accepted:
        lineage = result.model.meta.lineage
        assert lineage["base_data_used"] is False
        assert lineage["options"]["replay_rows"] == 0


@pytest.mark.slow
def test_hybrid_fit_is_still_reproducible(base_matrix):
    """The epoch loop moved into a shared method; a fit must not have moved."""
    pytest.importorskip("torch")
    probe = np.asarray([TARGET])
    first = pretrain(base_matrix, HYBRID).predict(probe)
    again = pretrain(base_matrix, HYBRID).predict(probe)
    np.testing.assert_array_equal(first, again)


# --- the headline workflow -------------------------------------------------- #

def test_pretrain_on_synthetic_then_finetune_on_a_measured_file(tmp_path, new_file):
    synthetic = autofork.generate_matrix(NARROW, TARGET, seed=0)
    with pytest.warns(autofork.SyntheticDataWarning):
        pretrained = autofork.train(synthetic).model
    folder = autofork.save_model(
        pretrained, tmp_path / "pretrained", include_training_data=True
    )

    # Later, on the bench: a measured file arrives.
    measured = autofork.load_matrix(new_file)
    result = autofork.finetune(autofork.load_model(folder), measured)

    assert result.accepted, result.message
    tuned = autofork.load_model(autofork.save_model(result.model, tmp_path / "tuned"))
    assert tuned.meta.parent_model_id == pretrained.meta.model_id
    assert tuned.meta.lineage["new_data_source"] == "measured"
    rec = autofork.recommend(tuned, TARGET, measured.envelope)
    assert rec.angle == float(int(rec.angle)) and abs(rec.angle - rec.raw_angle) <= 0.5
