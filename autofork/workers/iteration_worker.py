"""NFR-1 — off-thread orchestration of the F3 pipeline.

This is the only science-orchestrating class that imports Qt. It holds no
science logic itself; it calls core/ functions and emits signals. In the app it
is moved to a QThread; the slots are invoked via queued connections.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal, Slot

from autofork.core.diagnostics import compute_diagnostics
from autofork.core.envelope import Envelope, EnvelopeError
from autofork.core.matrix import build_matrix
from autofork.core.model import make_regressor, split_matrix
from autofork.core.recommend import recommend
from autofork.core.strain import TargetError


class IterationWorker(QObject):
    progress = Signal(int, str)
    matrix_ready = Signal(object)
    trained = Signal(dict, object)
    predicted = Signal(object)
    failed = Signal(str, str)

    def __init__(self) -> None:
        super().__init__()
        self._matrix = None
        self._model = None
        self._diagnostics = None
        self._envelope: Envelope | None = None

    @Slot(object, object, int)
    def generate_matrix(self, envelope: Envelope, target: list, seed: int) -> None:
        try:
            self.progress.emit(10, "Sweeping grid…")
            df = build_matrix(envelope, target, seed)
            self._matrix = df
            self._envelope = envelope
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

    @Slot(object)
    def set_model(self, model) -> None:
        """Adopt the model the Training Studio produced, so Predict can run."""
        self._model = model

    @Slot(str, int, object)
    def train(self, tier: str, seed: int, hyperparams: dict) -> None:
        try:
            if self._matrix is None:
                self.failed.emit("Generate the matrix before training.", "matrix")
                return
            self.progress.emit(20, "Splitting matrix…")
            X_train, X_test, y_train, y_test = split_matrix(self._matrix, seed=seed)
            self.progress.emit(40, "Training model…")
            model = make_regressor(tier, seed=seed, **hyperparams)
            model.fit(X_train, y_train)
            self.progress.emit(80, "Computing diagnostics…")
            diagnostics = compute_diagnostics(model, X_train, X_test, y_train, y_test)
            metrics = dict(diagnostics.metrics)
            metrics["model_tier"] = tier
            metrics["note"] = "PLACEHOLDER — strain stubbed, metrics have no physical meaning"
            self._model = model
            self._diagnostics = diagnostics
            self.progress.emit(100, "Trained")
            self.trained.emit(metrics, diagnostics)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc), "")

    @Slot(object)
    def predict(self, target: list) -> None:
        try:
            if self._model is None:
                self.failed.emit("Train the model before predicting.", "model")
                return
            if self._envelope is None:
                self.failed.emit("No envelope available.", "envelope")
                return
            rec = recommend(self._model, target, self._envelope)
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
