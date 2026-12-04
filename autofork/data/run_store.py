# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""F3.6 / NFR-3 — per-run file persistence: one folder per run."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd


class RunStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def make_run_id(self, now_iso: str, short: str) -> str:
        safe = now_iso.replace(":", "-")
        return f"{safe}_{short}"

    def _folder(self, run_id: str) -> Path:
        return self.root / run_id

    def _meta_path(self, run_id: str) -> Path:
        return self._folder(run_id) / "run_meta.json"

    def _read_meta(self, run_id: str) -> dict:
        return json.loads(self._meta_path(run_id).read_text(encoding="utf-8"))

    def _write_meta(self, run_id: str, meta: dict) -> None:
        self._meta_path(run_id).write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    def create_run(
        self,
        run_id: str,
        envelope_dict: dict,
        target: list[float],
        seed: int,
        matrix_df: pd.DataFrame,
        source: dict | None = None,
    ) -> Path:
        folder = self._folder(run_id)
        folder.mkdir(parents=True, exist_ok=True)
        matrix_df.to_csv(folder / "matrix.csv", index=False)
        meta = {
            "run_id": run_id,
            "created_at": run_id.split("_")[0],
            "envelope": envelope_dict,
            "target": list(target),
            "seed": seed,
            "matrix_rows": int(len(matrix_df)),
            # Provenance for when bench data lands (M5): where this matrix
            # came from. Runs written before this key stay readable.
            "source": source or {"kind": "generated"},
            "attempts": [],
            "model_tier": None,
            "trained": False,
            "metrics": None,
            "recommendation": None,
        }
        self._write_meta(run_id, meta)
        return folder

    def save_training(
        self,
        run_id: str,
        model,
        metrics: dict,
        diagnostics_png_bytes: bytes | None = None,
    ) -> None:
        folder = self._folder(run_id)
        model.save(folder)
        (folder / "metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        if diagnostics_png_bytes is not None:
            (folder / "diagnostics.png").write_bytes(diagnostics_png_bytes)
        meta = self._read_meta(run_id)
        meta["trained"] = True
        meta["metrics"] = metrics
        meta["model_tier"] = metrics.get("model_tier")
        self._write_meta(run_id, meta)

    def append_attempt(self, run_id: str, record) -> None:
        """Add one training attempt to the run's history, keyed by its number.

        Idempotent per attempt: the Studio lets an engineer adopt attempt 2,
        then 3, then 2 again, and each adoption lands here. An attempt number is
        unique within a run, so re-adopting replaces rather than duplicates.
        """
        meta = self._read_meta(run_id)
        # .setdefault keeps runs written before attempts existed readable.
        attempts = meta.setdefault("attempts", [])
        entry = record.to_dict()
        for index, existing in enumerate(attempts):
            if existing.get("n") == record.n:
                attempts[index] = entry
                break
        else:
            attempts.append(entry)
        self._write_meta(run_id, meta)

    def set_chosen_attempt(self, run_id: str, n: int) -> None:
        """Mark attempt `n` as the one whose model the run uses. Exactly one wins."""
        meta = self._read_meta(run_id)
        for attempt in meta.setdefault("attempts", []):
            attempt["chosen"] = attempt["n"] == n
        self._write_meta(run_id, meta)

    def save_recommendation(self, run_id: str, rec) -> None:
        meta = self._read_meta(run_id)
        meta["recommendation"] = asdict(rec)
        self._write_meta(run_id, meta)

    def load_matrix(self, run_id: str) -> pd.DataFrame:
        return pd.read_csv(self._folder(run_id) / "matrix.csv")

    def list_runs(self) -> list[dict]:
        runs: list[dict] = []
        for meta_file in self.root.glob("*/run_meta.json"):
            try:
                runs.append(json.loads(meta_file.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
        runs.sort(key=lambda m: m.get("run_id", ""), reverse=True)
        return runs
