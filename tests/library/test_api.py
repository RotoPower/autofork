# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""The public API: load / generate -> train -> recommend -> save / load."""
import json
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import autofork
from autofork.core.matrix import MATRIX_COLUMNS, SG_COLUMNS
from tests.library.blocked import REPO_ROOT

TARGET = [100.0 + 10.0 * k for k in range(10)]
ENVELOPE = autofork.Envelope(0.0, 60.0, 5.0, 0.0, 10.0, 2.0)


@pytest.fixture(scope="module")
def synthetic():
    return autofork.generate_matrix(ENVELOPE, TARGET, seed=0)


@pytest.fixture(scope="module")
def measured_file(tmp_path_factory, synthetic):
    """The same rows written to disk: a file is `measured` by definition."""
    path = tmp_path_factory.mktemp("bench") / "bench.csv"
    synthetic.data.to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def measured(measured_file):
    return autofork.load_matrix(measured_file)


@pytest.fixture(scope="module")
def result(measured):
    return autofork.train(measured, seed=0)


# --- importing -------------------------------------------------------------- #

def test_importing_autofork_has_no_side_effects():
    """`import autofork` must not get ahead of the app's import bootstrap."""
    code = (
        "import sys, autofork\n"
        "heavy = [m for m in ('numpy', 'pandas', 'sklearn', 'torch', 'optuna',"
        " 'PySide6', 'matplotlib', 'six') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
        "assert 'train' in dir(autofork)\n"
        "print('CLEAN')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=False, cwd=REPO_ROOT,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "CLEAN"


def test_every_exported_name_resolves():
    for name in autofork.__all__:
        assert getattr(autofork, name) is not None, name


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError):
        autofork.no_such_function


# --- matrices --------------------------------------------------------------- #

def test_generated_matrix_is_flagged_synthetic(synthetic):
    assert synthetic.source == "synthetic"
    assert list(synthetic.data.columns) == MATRIX_COLUMNS
    assert len(synthetic) == ENVELOPE.row_count()
    assert synthetic.envelope == ENVELOPE


def test_generation_is_reproducible():
    again = autofork.generate_matrix(ENVELOPE, TARGET, seed=0)
    other = autofork.generate_matrix(ENVELOPE, TARGET, seed=1)
    first = autofork.generate_matrix(ENVELOPE, TARGET, seed=0)
    assert again.data_hash == first.data_hash
    assert other.data_hash != first.data_hash


def test_loaded_matrix_is_flagged_measured(measured, synthetic):
    assert measured.source == "measured"
    assert len(measured) == len(synthetic)
    assert measured.envelope is not None


def test_hash_ignores_the_file_format(tmp_path, synthetic, measured):
    xlsx = tmp_path / "bench.xlsx"
    synthetic.data.to_excel(xlsx, index=False)
    assert autofork.load_matrix(xlsx).data_hash == measured.data_hash


def test_broken_file_raises_matrix_error_naming_the_cell(tmp_path, synthetic):
    frame = synthetic.data.astype(object)
    frame.loc[3, "SG4"] = "oops"
    path = tmp_path / "broken.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(autofork.MatrixError) as caught:
        autofork.load_matrix(path)

    assert "SG4" in str(caught.value)
    assert caught.value.issues and caught.value.issues[0].column == "SG4"
    assert isinstance(caught.value, ValueError)


def test_missing_column_raises_matrix_error(tmp_path, synthetic):
    path = tmp_path / "short.csv"
    synthetic.data.drop(columns=["load"]).to_csv(path, index=False)
    with pytest.raises(autofork.MatrixError, match="load"):
        autofork.load_matrix(path)


def test_nine_gauges_are_a_layout_of_their_own(tmp_path, synthetic):
    # Benches carry five to ten gauges; a file without SG10 is nine gauges,
    # not a broken ten.
    path = tmp_path / "nine.csv"
    synthetic.data.drop(columns=["SG10"]).to_csv(path, index=False)
    nine = autofork.load_matrix(path)
    assert list(nine.features) == [f"SG{k}" for k in range(1, 10)]


def test_file_warnings_are_returned_not_raised(tmp_path, synthetic):
    path = tmp_path / "tiny.csv"
    synthetic.data.head(6).to_csv(path, index=False)
    tiny = autofork.load_matrix(path)
    assert any("rows" in message for message in tiny.warnings)


def test_from_dataframe_requires_a_declared_source(synthetic):
    frame = synthetic.data.drop(columns=["index"])
    wrapped = autofork.Matrix.from_dataframe(frame, source="measured")
    assert wrapped.source == "measured"
    assert wrapped.data_hash == synthetic.data_hash
    with pytest.raises(TypeError):
        autofork.Matrix.from_dataframe(frame)
    with pytest.raises(ValueError):
        autofork.Matrix.from_dataframe(frame, source="guessed")


def test_from_dataframe_validates_like_a_file(synthetic):
    frame = synthetic.data.copy()
    frame.loc[0, "SG1"] = np.nan
    with pytest.raises(autofork.MatrixError, match="SG1"):
        autofork.Matrix.from_dataframe(frame, source="measured")


# --- training --------------------------------------------------------------- #

def test_train_returns_a_scored_model(result, measured):
    assert result.accepted is True
    assert result.data_source == "measured"
    assert result.verdict.beats_baseline is True
    for key in ("r2_angle", "r2_load", "mae_angle", "mae_load"):
        assert key in result.metrics and key in result.baseline
    assert result.metrics["r2_load"] > result.baseline["r2_load"]
    assert result.model.tier == "pcr"
    assert result.model.meta.n_rows == len(measured)
    assert result.model.meta.data_hash == measured.data_hash


def test_training_is_reproducible(measured, result):
    again = autofork.train(measured, seed=0)
    probe = measured.data[SG_COLUMNS].to_numpy()[:5]
    np.testing.assert_allclose(
        again.model.predict(probe), result.model.predict(probe)
    )
    assert again.model.meta.model_id != result.model.meta.model_id


def test_synthetic_data_warns_and_measured_does_not(synthetic, measured):
    with pytest.warns(autofork.SyntheticDataWarning):
        autofork.train(synthetic, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", autofork.SyntheticDataWarning)
        autofork.train(measured, seed=0)


def test_train_rejects_a_bare_dataframe(synthetic):
    with pytest.raises(TypeError, match="autofork.Matrix"):
        autofork.train(synthetic.data)


def test_bad_hyperparameter_names_its_field(measured):
    with pytest.raises(autofork.HyperparamError) as caught:
        autofork.train(measured, poly_degree=99)
    assert caught.value.field == "poly_degree"


def test_too_few_rows_raises_matrix_error(synthetic):
    tiny = autofork.Matrix.from_dataframe(
        synthetic.data.head(6), source="measured"
    )
    with pytest.raises(autofork.MatrixError, match="at least"):
        autofork.train(tiny)


def test_on_epoch_reports_progress_without_qt(measured):
    seen = []
    autofork.train(measured, seed=0, on_epoch=seen.append)
    assert seen and all(isinstance(u, autofork.EpochUpdate) for u in seen)
    # k = 1 must lose: the one property of the sweep that is stable across seeds.
    assert seen[0].loss > min(update.loss for update in seen)


def test_a_model_that_learned_nothing_fails_the_gate():
    """Noise in, noise out: the both-target gate must say so."""
    rng = np.random.default_rng(0)
    angles = np.repeat(np.arange(0.0, 60.0, 5.0), 6)
    frame = pd.DataFrame(rng.uniform(50, 500, (len(angles), 10)), columns=SG_COLUMNS)
    frame.insert(0, "load", rng.uniform(0, 10, len(angles)))
    frame.insert(0, "angle", angles)
    noise = autofork.Matrix.from_dataframe(frame, source="measured")

    outcome = autofork.train(noise, seed=0)

    assert outcome.verdict.beats_baseline is False
    assert "mean predictor" in outcome.message


# --- recommending ----------------------------------------------------------- #

@pytest.fixture(scope="module")
def seen_target(measured):
    """A strain vector the model was trained on: in range on every gauge.

    TARGET is not one — it anchors the generator at a reference point the
    default grid does not contain, so several gauges never reach it.
    """
    row = measured.data.iloc[len(measured) // 2]
    return [float(row[name]) for name in SG_COLUMNS]


def test_recommendation_is_the_regression_rounded_to_whole_numbers(
    result, seen_target
):
    rec = autofork.recommend(result.model, seen_target, ENVELOPE)
    assert rec.angle == np.floor(rec.raw_angle + 0.5)
    assert rec.load == np.floor(rec.raw_load + 0.5)
    assert abs(rec.angle - rec.raw_angle) <= 0.5
    assert abs(rec.load - rec.raw_load) <= 0.5
    assert rec.out_of_range == []
    assert rec.synthetic is False


def test_a_half_rounds_up_not_to_even():
    from autofork.core.recommend import round_half_up

    assert [round_half_up(v) for v in (2.5, 3.5, -2.5, 13.57, -0.4)] == [
        3.0, 4.0, -2.0, 14.0, 0.0,
    ]


def test_snapping_to_the_envelope_is_still_available(result, seen_target):
    rec = autofork.recommend(result.model, seen_target, ENVELOPE, snap=True)
    assert rec.angle in ENVELOPE.axis_values("angle")
    assert rec.load in ENVELOPE.axis_values("load")
    assert rec.out_of_range == []
    assert rec.synthetic is False


def test_out_of_range_gauges_are_named_not_hidden(result, seen_target):
    target = list(seen_target)
    target[2] = 1e6       # SG3, far above anything in the training data
    target[7] = 1e-6      # SG8, far below

    rec = autofork.recommend(result.model, target, ENVELOPE)

    assert rec.out_of_range == ["SG3", "SG8"]
    # Flagged, not replaced: the model's answer is still returned.
    assert rec.angle == np.floor(rec.raw_angle + 0.5)


def test_synthetic_flag_reaches_the_recommendation(synthetic):
    with pytest.warns(autofork.SyntheticDataWarning):
        trained = autofork.train(synthetic, seed=0)
    assert trained.data_source == "synthetic"
    assert trained.model.meta.data_source == "synthetic"
    assert autofork.recommend(trained.model, TARGET, ENVELOPE).synthetic is True


def test_recommend_validates_its_inputs(result):
    with pytest.raises(autofork.TargetError):
        autofork.recommend(result.model, TARGET[:9], ENVELOPE)
    with pytest.raises(autofork.EnvelopeError):
        autofork.recommend(
            result.model, TARGET, autofork.Envelope(0, 60, 0, 0, 10, 2)
        )
    with pytest.raises(TypeError, match="autofork.Model"):
        autofork.recommend(result.model.regressor, TARGET, ENVELOPE)


# --- saving ----------------------------------------------------------------- #

def test_save_and_load_round_trip(tmp_path, result):
    folder = autofork.save_model(result.model, tmp_path / "model")

    assert (folder / "model.joblib").is_file()
    stored = json.loads((folder / "model_meta.json").read_text(encoding="utf-8"))
    assert stored["tier"] == "pcr" and stored["data_source"] == "measured"

    loaded = autofork.load_model(folder)
    assert loaded.meta == result.model.meta
    probe = np.asarray([TARGET])
    np.testing.assert_allclose(loaded.predict(probe), result.model.predict(probe))
    assert autofork.recommend(loaded, TARGET, ENVELOPE) == autofork.recommend(
        result.model, TARGET, ENVELOPE
    )


def test_synthetic_flag_survives_save_and_load(tmp_path, synthetic):
    with pytest.warns(autofork.SyntheticDataWarning):
        trained = autofork.train(synthetic, seed=0)
    loaded = autofork.load_model(autofork.save_model(trained.model, tmp_path))
    assert loaded.synthetic is True
    assert autofork.recommend(loaded, TARGET, ENVELOPE).synthetic is True


# --- extras ----------------------------------------------------------------- #

def test_tune_proposes_hyperparameters_that_train(measured):
    pytest.importorskip("optuna")
    seen = []
    tuned = autofork.tune(
        measured, "pcr", seed=0, n_configs=5,
        on_trial=lambda index, total, record: seen.append(index),
    )
    assert seen and tuned.tier == "pcr"
    assert autofork.train(measured, "pcr", seed=0, **tuned.hyperparams).accepted


def test_hybrid_tier_trains_and_stops_on_request(measured, tmp_path):
    pytest.importorskip("torch")
    seen = []

    def stop_after_three(update):
        seen.append(update)
        return len(seen) < 3

    trained = autofork.train(
        measured, "hybrid-mlp-cnn", seed=0, on_epoch=stop_after_three, epochs=50
    )

    assert len(seen) == 3 and trained.epochs_run == 3
    folder = autofork.save_model(trained.model, tmp_path)
    assert (folder / "model.pt").is_file()
    loaded = autofork.load_model(folder)
    probe = np.asarray([TARGET])
    np.testing.assert_allclose(
        loaded.predict(probe), trained.model.predict(probe), rtol=1e-5
    )


def test_every_library_error_shares_one_base():
    """One `except autofork.AutoForkError` must catch every error the API raises."""
    for name in (
        "EnvelopeError", "HyperparamError", "MatrixError",
        "MissingExtraError", "TargetError",
    ):
        assert issubclass(getattr(autofork, name), autofork.AutoForkError), name
    # Validation errors stay ValueErrors, so existing handlers keep working.
    for name in ("EnvelopeError", "HyperparamError", "MatrixError", "TargetError"):
        assert issubclass(getattr(autofork, name), ValueError), name
