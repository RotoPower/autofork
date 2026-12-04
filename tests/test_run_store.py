# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
import json
import numpy as np
import pandas as pd
import pytest
from autofork.core.recommend import Recommendation
from autofork.core.training import AttemptRecord, ConvergenceVerdict
from autofork.data.run_store import RunStore


class DummyModel:
    """Module-level; save writes a sentinel joblib file (delegation target)."""

    def save(self, folder):
        (folder / "model.joblib").write_bytes(b"MODEL")


class DummyTorchModel:
    def save(self, folder):
        (folder / "model.pt").write_bytes(b"PT")
        (folder / "model_arch.json").write_text("{}")


def matrix():
    return pd.DataFrame(
        {"index": [0, 1], "angle": [30, 40], "load": [0, 20],
         **{f"SG{k}": [1.0, 2.0] for k in range(1, 11)}}
    )


def test_create_run_writes_matrix_and_meta(tmp_path):
    store = RunStore(tmp_path)
    run_id = "2026-07-22T14-30-05_abc123"
    folder = store.create_run(
        run_id, {"angle": [30, 40, 10], "load": [0, 20, 20]},
        [100.0] * 10, seed=42, matrix_df=matrix(),
    )
    assert (folder / "matrix.csv").exists()
    meta = json.loads((folder / "run_meta.json").read_text())
    assert meta["run_id"] == run_id
    assert meta["seed"] == 42
    assert meta["trained"] is False
    assert meta["recommendation"] is None
    assert meta["matrix_rows"] == 2


def test_create_run_records_generated_source_by_default(tmp_path):
    store = RunStore(tmp_path)
    store.create_run("r1", {}, [1.0] * 10, 42, matrix())
    meta = json.loads((tmp_path / "r1" / "run_meta.json").read_text())
    assert meta["source"] == {"kind": "generated"}


def test_create_run_records_an_imported_source(tmp_path):
    store = RunStore(tmp_path)
    store.create_run(
        "r1", {}, [1.0] * 10, 42, matrix(),
        source={"kind": "imported", "file": "bench_sweep.xlsx"},
    )
    meta = json.loads((tmp_path / "r1" / "run_meta.json").read_text())
    assert meta["source"] == {"kind": "imported", "file": "bench_sweep.xlsx"}


def test_save_training_updates_meta_and_artifacts(tmp_path):
    store = RunStore(tmp_path)
    run_id = "run1"
    store.create_run(run_id, {"angle": [30, 40, 10], "load": [0, 20, 20]},
                    [100.0] * 10, 1, matrix())

    store.save_training(run_id, DummyModel(), {"r2_test": 0.9}, b"PNGBYTES")
    folder = tmp_path / run_id
    assert (folder / "model.joblib").exists()
    assert (folder / "diagnostics.png").read_bytes() == b"PNGBYTES"
    meta = json.loads((folder / "run_meta.json").read_text())
    assert meta["trained"] is True
    assert meta["metrics"]["r2_test"] == 0.9


def test_save_training_delegates_to_model_save(tmp_path):
    store = RunStore(tmp_path)
    store.create_run("runT", {"angle": [30, 40, 10], "load": [0, 20, 20]},
                    [100.0] * 10, 1, matrix())
    store.save_training("runT", DummyTorchModel(),
                        {"r2_test": 0.5, "model_tier": "hybrid-mlp-cnn"}, b"PNG")
    folder = tmp_path / "runT"
    assert (folder / "model.pt").exists()
    assert (folder / "model_arch.json").exists()
    assert (folder / "diagnostics.png").read_bytes() == b"PNG"


def test_save_recommendation_updates_meta(tmp_path):
    store = RunStore(tmp_path)
    run_id = "run2"
    store.create_run(run_id, {"angle": [30, 40, 10], "load": [0, 20, 20]},
                    [100.0] * 10, 1, matrix())
    rec = Recommendation(angle=60, load=60, raw_angle=63, raw_load=51, in_envelope=True)
    store.save_recommendation(run_id, rec)
    meta = json.loads((tmp_path / run_id / "run_meta.json").read_text())
    assert meta["recommendation"]["angle"] == 60
    assert meta["recommendation"]["in_envelope"] is True


def test_list_runs_and_load_matrix(tmp_path):
    store = RunStore(tmp_path)
    store.create_run("run_a", {"angle": [30, 40, 10], "load": [0, 20, 20]},
                    [100.0] * 10, 1, matrix())
    runs = store.list_runs()
    assert len(runs) == 1
    df = store.load_matrix("run_a")
    assert len(df) == 2


def test_make_run_id_is_deterministic(tmp_path):
    store = RunStore(tmp_path)
    rid = store.make_run_id("2026-07-22T14:30:05", "abc123")
    assert rid == "2026-07-22T14-30-05_abc123"


def make_record(n, r2=0.9, chosen=False):
    return AttemptRecord(
        n=n,
        tier="hybrid-mlp-cnn",
        hyperparams={"lr": 0.01, "epochs": 200},
        metrics={"r2_test": r2, "model_tier": "hybrid-mlp-cnn"},
        verdict=ConvergenceVerdict("converged", 63, True, "Converged at epoch 63."),
        epochs_run=63,
        duration_s=2.3,
        chosen=chosen,
    )


def test_create_run_starts_with_an_empty_attempt_list(tmp_path):
    store = RunStore(tmp_path)
    store.create_run("r1", {}, [1.0] * 10, 42, matrix())
    meta = json.loads((tmp_path / "r1" / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["attempts"] == []


def test_attempts_append_in_order(tmp_path):
    store = RunStore(tmp_path)
    store.create_run("r1", {}, [1.0] * 10, 42, matrix())
    store.append_attempt("r1", make_record(1, r2=0.2))
    store.append_attempt("r1", make_record(2, r2=0.9))
    meta = json.loads((tmp_path / "r1" / "run_meta.json").read_text(encoding="utf-8"))
    assert [a["n"] for a in meta["attempts"]] == [1, 2]
    assert meta["attempts"][1]["metrics"]["r2_test"] == 0.9
    assert meta["attempts"][0]["verdict"]["state"] == "converged"


def test_re_adopting_an_attempt_replaces_its_entry(tmp_path):
    """The Studio lets an engineer adopt 2, then 1, then 2 again."""
    store = RunStore(tmp_path)
    store.create_run("r1", {}, [1.0] * 10, 42, matrix())
    store.append_attempt("r1", make_record(1, r2=0.2))
    store.append_attempt("r1", make_record(2, r2=0.9))
    store.append_attempt("r1", make_record(1, r2=0.2))
    meta = json.loads((tmp_path / "r1" / "run_meta.json").read_text(encoding="utf-8"))
    assert [a["n"] for a in meta["attempts"]] == [1, 2]


def test_set_chosen_marks_exactly_one_attempt(tmp_path):
    store = RunStore(tmp_path)
    store.create_run("r1", {}, [1.0] * 10, 42, matrix())
    store.append_attempt("r1", make_record(1))
    store.append_attempt("r1", make_record(2))
    store.set_chosen_attempt("r1", 2)
    store.set_chosen_attempt("r1", 1)
    meta = json.loads((tmp_path / "r1" / "run_meta.json").read_text(encoding="utf-8"))
    assert [a["chosen"] for a in meta["attempts"]] == [True, False]


def test_appending_to_a_run_written_before_attempts_existed(tmp_path):
    """Older run_meta.json files have no attempts key and must still work."""
    store = RunStore(tmp_path)
    store.create_run("r1", {}, [1.0] * 10, 42, matrix())
    path = tmp_path / "r1" / "run_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    del meta["attempts"]
    path.write_text(json.dumps(meta), encoding="utf-8")

    store.append_attempt("r1", make_record(1))
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert len(reloaded["attempts"]) == 1
