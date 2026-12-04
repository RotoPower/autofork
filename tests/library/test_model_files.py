# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Model folders: metadata, version checks, and folders written without any."""
import json
import warnings

import numpy as np
import pytest

import autofork
from autofork.core.model import make_regressor, split_matrix
from autofork.data.run_store import RunStore

TARGET = [100.0 + 10.0 * k for k in range(10)]
ENVELOPE = autofork.Envelope(0.0, 60.0, 5.0, 0.0, 10.0, 2.0)
HYBRID = "hybrid-mlp-cnn"
PROBE = np.asarray([TARGET])


@pytest.fixture(scope="module")
def matrix(tmp_path_factory):
    path = tmp_path_factory.mktemp("bench") / "bench.csv"
    autofork.generate_matrix(ENVELOPE, TARGET, seed=0).data.to_csv(path, index=False)
    return autofork.load_matrix(path)


@pytest.fixture(scope="module")
def pcr_model(matrix):
    return autofork.train(matrix, seed=3, poly_degree=2).model


@pytest.fixture(scope="module")
def hybrid_model(matrix):
    pytest.importorskip("torch")
    return autofork.train(matrix, HYBRID, seed=3, epochs=50).model


def edit_meta(folder, change):
    path = folder / "model_meta.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def run_folder(tmp_path, tier, source=None, **hyperparams):
    """A run folder exactly as the desktop app writes one: no model_meta.json."""
    frame = autofork.generate_matrix(ENVELOPE, TARGET, seed=0).data
    store = RunStore(tmp_path)
    folder = store.create_run(
        "2026-08-01T10-00-00_abc123", {}, TARGET, 7, frame, source=source
    )
    X_train, _, y_train, _ = split_matrix(frame, seed=7)
    model = make_regressor(tier, seed=7, **hyperparams)
    model.fit(X_train, y_train)
    store.save_training("2026-08-01T10-00-00_abc123", model, {"model_tier": tier})
    assert not (folder / "model_meta.json").exists()
    return folder, model, frame


# --- model_meta.json -------------------------------------------------------- #

def test_meta_records_what_the_model_is(tmp_path, pcr_model, matrix):
    folder = autofork.save_model(pcr_model, tmp_path)
    stored = json.loads((folder / "model_meta.json").read_text(encoding="utf-8"))

    assert stored["format"] == 1
    assert stored["model_id"] == pcr_model.meta.model_id
    assert stored["tier"] == "pcr"
    assert stored["hyperparameters"]["poly_degree"] == 2
    assert stored["seed"] == 3
    assert stored["data_source"] == "measured"
    assert stored["data_hash"] == matrix.data_hash
    assert stored["parent_model_id"] is None
    assert stored["created_at"]
    assert set(stored["feature_range"]) == {f"SG{k}" for k in range(1, 11)}
    for package in ("autofork", "scikit-learn", "numpy", "torch"):
        assert package in stored["versions"]
    assert stored["versions"]["scikit-learn"] and stored["versions"]["numpy"]


def test_pcr_meta_round_trips(tmp_path, pcr_model):
    loaded = autofork.load_model(autofork.save_model(pcr_model, tmp_path))
    assert loaded.meta == pcr_model.meta
    np.testing.assert_allclose(loaded.predict(PROBE), pcr_model.predict(PROBE))


@pytest.mark.slow
def test_hybrid_meta_round_trips(tmp_path, hybrid_model):
    folder = autofork.save_model(hybrid_model, tmp_path)
    assert (folder / "model.pt").is_file() and (folder / "model_arch.json").is_file()

    loaded = autofork.load_model(folder)

    assert loaded.meta == hybrid_model.meta
    assert loaded.meta.versions["torch"]
    np.testing.assert_allclose(
        loaded.predict(PROBE), hybrid_model.predict(PROBE), rtol=1e-5
    )


def test_unknown_meta_keys_are_ignored(tmp_path, pcr_model):
    """A file written by a later version must still load in this one."""
    folder = autofork.save_model(pcr_model, tmp_path)
    edit_meta(folder, lambda payload: payload.update(added_later={"x": 1}))
    assert autofork.load_model(folder).meta == pcr_model.meta


def test_an_empty_folder_is_not_a_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="no model"):
        autofork.load_model(tmp_path)


# --- version drift ---------------------------------------------------------- #

def test_same_versions_load_silently(tmp_path, pcr_model):
    folder = autofork.save_model(pcr_model, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", autofork.ModelVersionWarning)
        autofork.load_model(folder)


def test_a_different_minor_sklearn_warns(tmp_path, pcr_model):
    folder = autofork.save_model(pcr_model, tmp_path)
    edit_meta(
        folder, lambda payload: payload["versions"].update({"scikit-learn": "0.1.9"})
    )
    with pytest.warns(autofork.ModelVersionWarning, match="scikit-learn 0.1.9"):
        loaded = autofork.load_model(folder)
    # A warning, not a refusal.
    np.testing.assert_allclose(loaded.predict(PROBE), pcr_model.predict(PROBE))


def test_a_patch_difference_does_not_warn(tmp_path, pcr_model):
    folder = autofork.save_model(pcr_model, tmp_path)

    def bump_patch(payload):
        major, minor, *_ = payload["versions"]["scikit-learn"].split(".")
        payload["versions"]["scikit-learn"] = f"{major}.{minor}.999"

    edit_meta(folder, bump_patch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", autofork.ModelVersionWarning)
        autofork.load_model(folder)


def test_torch_drift_does_not_concern_a_pcr_model(tmp_path, pcr_model):
    folder = autofork.save_model(pcr_model, tmp_path)
    edit_meta(folder, lambda payload: payload["versions"].update({"torch": "0.1.0"}))
    with warnings.catch_warnings():
        warnings.simplefilter("error", autofork.ModelVersionWarning)
        autofork.load_model(folder)


@pytest.mark.slow
def test_a_different_minor_torch_warns_for_a_hybrid_model(tmp_path, hybrid_model):
    folder = autofork.save_model(hybrid_model, tmp_path)
    edit_meta(folder, lambda payload: payload["versions"].update({"torch": "0.1.0"}))
    with pytest.warns(autofork.ModelVersionWarning, match="torch 0.1.0"):
        autofork.load_model(folder)


# --- folders the desktop app wrote ------------------------------------------ #

def test_a_pcr_run_folder_loads_with_a_warning(tmp_path):
    folder, model, frame = run_folder(tmp_path, "pcr", head="ridge")

    with pytest.warns(autofork.ModelVersionWarning, match="no model_meta.json"):
        loaded = autofork.load_model(folder)

    np.testing.assert_allclose(loaded.predict(PROBE), model.predict(PROBE))
    meta = loaded.meta
    assert meta.tier == "pcr"
    assert meta.lineage == {"kind": "reconstructed"}
    assert meta.seed == 7
    assert meta.hyperparameters["head"] == "ridge"
    assert meta.versions == {}
    # A generated run is synthetic, and the recommendation says so.
    assert meta.data_source == "synthetic"
    # matrix.csv beside the model recovers the range and the hash.
    assert meta.n_rows == len(frame)
    assert meta.data_hash == autofork.Matrix.from_dataframe(
        frame, source="synthetic"
    ).data_hash
    with warnings.catch_warnings():
        warnings.simplefilter("error", autofork.ModelVersionWarning)
        rec = autofork.recommend(loaded, TARGET, ENVELOPE)
    assert rec.synthetic is True


def test_an_imported_run_folder_is_measured(tmp_path):
    folder, _, _ = run_folder(
        tmp_path, "pcr", source={"kind": "imported", "file": "bench.csv"}
    )
    with pytest.warns(autofork.ModelVersionWarning):
        assert autofork.load_model(folder).meta.data_source == "measured"


def test_a_bare_model_file_loads_and_says_what_it_cannot_check(tmp_path):
    """No run_meta.json, no matrix.csv: only the pickle."""
    _, model, _ = run_folder(tmp_path / "run", "pcr")
    bare = tmp_path / "bare"
    bare.mkdir()
    model.save(bare)

    with pytest.warns(autofork.ModelVersionWarning, match="training range"):
        loaded = autofork.load_model(bare)

    assert loaded.meta.feature_range is None and loaded.meta.data_hash == ""
    assert loaded.meta.data_source == "synthetic"
    # Not checked is not the same as in range: recommend says so.
    with pytest.warns(autofork.ModelVersionWarning, match="not checked"):
        rec = autofork.recommend(loaded, TARGET, ENVELOPE)
    assert rec.out_of_range == []


def test_resaving_a_run_folder_model_gives_it_metadata(tmp_path):
    folder, _, _ = run_folder(tmp_path / "run", "pcr")
    with pytest.warns(autofork.ModelVersionWarning):
        loaded = autofork.load_model(folder)

    saved = autofork.save_model(loaded, tmp_path / "saved")

    # Versions stay empty: nobody knows what it was trained with.
    with warnings.catch_warnings():
        warnings.simplefilter("error", autofork.ModelVersionWarning)
        again = autofork.load_model(saved)
    assert again.meta == loaded.meta


@pytest.mark.slow
def test_a_hybrid_run_folder_loads_with_a_warning(tmp_path):
    pytest.importorskip("torch")
    folder, model, _ = run_folder(tmp_path, HYBRID, epochs=50, mlp_units=32)

    with pytest.warns(autofork.ModelVersionWarning, match="no model_meta.json"):
        loaded = autofork.load_model(folder)

    assert loaded.tier == HYBRID
    assert loaded.meta.hyperparameters["mlp_units"] == 32
    np.testing.assert_allclose(loaded.predict(PROBE), model.predict(PROBE), rtol=1e-5)


@pytest.mark.slow
def test_a_pre_conv1d_hybrid_folder_still_says_retrain(tmp_path):
    pytest.importorskip("torch")
    folder, _, _ = run_folder(tmp_path, HYBRID, epochs=50)
    arch = folder / "model_arch.json"
    payload = json.loads(arch.read_text(encoding="utf-8"))
    payload["grid_shape"] = [2, 5]
    arch.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="retrain it"):
        autofork.load_model(folder)


@pytest.mark.slow
def test_a_hybrid_weights_file_cannot_smuggle_a_pickle(tmp_path, hybrid_model):
    """weights_only: the loader refuses anything but tensors."""
    import pickle

    import torch

    folder = autofork.save_model(hybrid_model, tmp_path)

    class Payload:
        def __reduce__(self):
            return (print, ("executed",))

    torch.save({"cnn.0.weight": Payload()}, folder / "model.pt")
    with pytest.raises(pickle.UnpicklingError):
        autofork.load_model(folder)


def test_an_unreadable_pickle_says_retrain(tmp_path, pcr_model):
    """A model written by code that no longer exists (the old sklearn tier)."""
    import joblib

    folder = autofork.save_model(pcr_model, tmp_path)

    class Gone:
        pass

    Gone.__module__ = "autofork.core.model_that_was_removed"
    Gone.__qualname__ = "Gone"
    import sys
    import types

    module = types.ModuleType(Gone.__module__)
    module.Gone = Gone
    sys.modules[Gone.__module__] = module
    try:
        joblib.dump(Gone(), folder / "model.joblib")
    finally:
        del sys.modules[Gone.__module__]

    with pytest.raises(autofork.AutoForkError, match="Retrain it"):
        autofork.load_model(folder)
