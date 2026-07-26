"""NFR-1 — off-thread training for the Training Studio.

Holds no science of its own: it calls core/ functions and emits signals. The
dialog moves it to a QThread and invokes `train` through a queued connection.
"""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QObject, Signal, Slot

from autofork.core.diagnostics import compute_diagnostics
from autofork.core.hyperparams import HyperparamError, validate_hyperparams
from autofork.core.model import make_regressor, split_matrix
from autofork.core.training import (
    ConvergenceVerdict,
    TrainingOutcome,
    assess_convergence,
    baseline_scores,
)

# Rows below this cannot produce a meaningful train/test split.
MIN_ROWS = 10

PLACEHOLDER_NOTE = (
    "PLACEHOLDER — strain is a synthetic stub, metrics have no physical meaning"
)


class TrainingWorker(QObject):
    epoch = Signal(object)      # EpochUpdate, one per reported epoch
    finished = Signal(object)   # TrainingOutcome
    failed = Signal(str, str)   # message, field

    def __init__(self) -> None:
        super().__init__()
        # Read inside the epoch callback. A queued signal would never arrive:
        # while fit() blocks this worker's thread, its event loop is not running.
        self._cancel = threading.Event()

    def cancel(self) -> None:
        """Safe to call from the GUI thread while training runs."""
        self._cancel.set()

    def reset_cancel(self) -> None:
        self._cancel.clear()

    @Slot(object, str, int, object)
    def train(self, df, tier: str, seed: int, hyperparams: dict) -> None:
        try:
            self._cancel.clear()
            hp = validate_hyperparams(tier, hyperparams)

            if df is None or len(df) < MIN_ROWS:
                self.failed.emit(
                    f"Need at least {MIN_ROWS} matrix rows to train. "
                    "Widen the envelope or reduce the increment.",
                    "matrix",
                )
                return

            X_train, X_test, y_train, y_test = split_matrix(df, seed=seed)
            history: list = []

            def on_epoch(update) -> bool:
                history.append(update)
                self.epoch.emit(update)
                return not self._cancel.is_set()

            model = make_regressor(tier, seed=seed, **hp)
            started = time.perf_counter()
            model.fit(X_train, y_train, on_epoch=on_epoch)
            duration = time.perf_counter() - started

            diagnostics = compute_diagnostics(model, X_train, X_test, y_train, y_test)
            metrics = dict(diagnostics.metrics)
            metrics["model_tier"] = tier
            metrics["note"] = PLACEHOLDER_NOTE

            baseline = baseline_scores(X_train, y_train, X_test, y_test)
            beats = metrics["r2_test"] > baseline["r2_test"]
            max_epochs = hp.get("epochs", hp.get("max_iter", 0))
            verdict = assess_convergence(history, max_epochs, beats)

            cancelled = self._cancel.is_set()
            if cancelled:
                verdict = ConvergenceVerdict(
                    verdict.state,
                    verdict.stopped_epoch,
                    verdict.beats_baseline,
                    f"Stopped by you at epoch {verdict.stopped_epoch}.",
                )

            self.finished.emit(
                TrainingOutcome(
                    model=model,
                    metrics=metrics,
                    diagnostics=diagnostics,
                    verdict=verdict,
                    tier=tier,
                    hyperparams=hp,
                    epochs_run=history[-1].epoch if history else 0,
                    duration_s=duration,
                    cancelled=cancelled,
                    baseline=baseline,
                )
            )
        except HyperparamError as exc:
            self.failed.emit(str(exc), exc.field)
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            self.failed.emit(str(exc), "")
