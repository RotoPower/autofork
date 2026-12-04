# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""NFR-1 — off-thread orchestration of the sweep and prediction.

This is the only science-orchestrating class that imports Qt. It holds no
science logic itself; it calls core/ functions and emits signals. In the app it
is moved to a QThread; the slots are invoked via queued connections.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from autofork.core.envelope import Envelope, EnvelopeError
from autofork.core.matrix import build_matrix
from autofork.core.matrix_import import format_error_report, load_matrix_file
from autofork.core.recommend import feature_range_of, recommend
from autofork.core.strain import TargetError


class IterationWorker(QObject):
    progress = Signal(int, str)
    matrix_ready = Signal(object)
    # A parsed file the engineer has not yet accepted: carries the ImportResult
    # to the preview dialog. Parsing must not touch this worker's state — a
    # cancelled preview keeps the active matrix and model.
    import_ready = Signal(object)
    # An accepted import: the matrix and envelope are now this worker's state.
    matrix_adopted = Signal(object)
    predicted = Signal(object)
    failed = Signal(str, str)

    def __init__(self) -> None:
        super().__init__()
        self._matrix = None
        self._model = None
        self._diagnostics = None
        self._envelope: Envelope | None = None
        # Whether the active matrix came from generate_strain() rather than a
        # file. Recorded on the recommendation; nothing on screen reads it.
        self._synthetic = False

    @Slot(object, object, int)
    def generate_matrix(self, envelope: Envelope, target: list, seed: int) -> None:
        try:
            self.progress.emit(10, "Sweeping grid…")
            df = build_matrix(envelope, target, seed)
            self._matrix = df
            self._envelope = envelope
            self._synthetic = True
            self._model = None
            self._diagnostics = None
            self.progress.emit(100, "Matrix ready")
            self.matrix_ready.emit(df)
        except EnvelopeError as exc:
            self.failed.emit(str(exc), exc.field)
        except TargetError as exc:
            self.failed.emit(str(exc), exc.field)
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            self.failed.emit(str(exc), "")

    @Slot(str)
    def import_matrix(self, path: str) -> None:
        """Parse a CSV/XLSX file off-thread. Adoption is a separate step."""
        try:
            self.progress.emit(10, "Reading file…")
            result = load_matrix_file(Path(path))
            if result.errors:
                self.failed.emit(format_error_report(result.issues), "")
                return
            self.progress.emit(100, "File parsed")
            self.import_ready.emit(result)
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            self.failed.emit(str(exc), "")

    @Slot(object, object)
    def adopt_matrix(self, df, envelope: Envelope) -> None:
        """Make an accepted import this worker's matrix, like a fresh sweep."""
        self._matrix = df
        self._envelope = envelope
        self._synthetic = False
        self._model = None
        self._diagnostics = None
        self.matrix_adopted.emit(df)

    @Slot(object)
    def set_model(self, model) -> None:
        """Adopt the model the Training Studio produced, so Predict can run."""
        self._model = model

    @Slot(object)
    def predict(self, target: list) -> None:
        try:
            if self._model is None:
                self.failed.emit("Train the model before predicting.", "model")
                return
            if self._envelope is None:
                self.failed.emit("No envelope available.", "envelope")
                return
            rec = recommend(
                self._model,
                target,
                self._envelope,
                synthetic=self._synthetic,
                feature_range=(
                    feature_range_of(self._matrix)
                    if self._matrix is not None else None
                ),
            )
            self.predicted.emit(rec)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc), "")

    # Accessors for the UI to persist artifacts after signals.
    @property
    def model(self):
        return self._model

    @property
    def matrix(self):
        return self._matrix

    @property
    def diagnostics(self):
        return self._diagnostics
