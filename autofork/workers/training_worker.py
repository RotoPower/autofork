"""NFR-1 — off-thread training for the Training Studio.

Holds no science of its own: it calls core/ functions and emits signals. The
dialog moves it to a QThread and invokes `train` through a queued connection.
"""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QObject, Signal, Slot

from autofork.core.diagnostics import compute_diagnostics
from autofork.core.hyperparams import (
    TIER_ROLES,
    HyperparamError,
    is_iterative,
    is_searchable,
    progress_unit,
    validate_hyperparams,
)
from autofork.core.model import make_regressor, split_matrix
from autofork.core.model_pcr import component_ceiling
from autofork.core.training import (
    ConvergenceVerdict,
    TrainingOutcome,
    assess_component_sweep,
    assess_convergence,
    baseline_scores,
)
from autofork.core.tuning import configs_for_rows, quick_tune

# Rows below this cannot produce a meaningful train/test split.
MIN_ROWS = 10
# Epochs timed to get a seconds-per-epoch rate before the first real attempt.
PROBE_EPOCHS = 5

PLACEHOLDER_NOTE = (
    "PLACEHOLDER — strain is a synthetic stub, metrics have no physical meaning"
)


class TrainingWorker(QObject):
    epoch = Signal(object)      # EpochUpdate, one per reported epoch
    finished = Signal(object)   # TrainingOutcome
    failed = Signal(str, str)   # message, field
    trial = Signal(int, int, object)   # index, total, TrialRecord
    tuned = Signal(object)             # TuningResult
    rate = Signal(float)               # measured seconds per epoch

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

    def _training_split(self, df, seed: int):
        """Split, or emit the shared too-few-rows failure and return None."""
        if df is None or len(df) < MIN_ROWS:
            self.failed.emit(
                f"Need at least {MIN_ROWS} matrix rows to train. "
                "Widen the envelope or reduce the increment.",
                "matrix",
            )
            return None
        return split_matrix(df, seed=seed)

    @Slot(object, str, int, int, object, object)
    def tune(
        self, df, tier: str, seed: int, n_configs: int = 0, specs=None, fixed=None,
    ) -> None:
        """Run the search, streaming one signal per trial.

        `n_configs=0` means "scale to the matrix" — the default the app uses.
        Tests pass an explicit small value to keep the search short.

        `specs=None` means the tier's default space; the Studio passes the
        engineer's narrowed specs instead. `fixed` carries the parameters they
        set but did not tick, so a manual setting survives the search.
        """
        try:
            self._cancel.clear()
            split = self._training_split(df, seed)
            if split is None:
                return
            X_train, _, y_train, _ = split
            if not n_configs:
                n_configs = configs_for_rows(len(df))
            result = quick_tune(
                tier,
                X_train,
                y_train,
                seed=seed,
                n_configs=n_configs,
                on_trial=lambda index, total, record: self.trial.emit(
                    index, total, record
                ),
                should_stop=self._cancel.is_set,
                specs=specs,
                n_train=len(X_train),
                fixed=fixed,
            )
            self.tuned.emit(result)
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            self.failed.emit(str(exc), "")

    @Slot(object, str, int)
    def probe_rate(self, df, tier: str, seed: int) -> None:
        """Time a short fit so the cost estimate has a rate before attempt one.

        The unit follows the tier. An iterative tier is timed over PROBE_EPOCHS
        epochs and reports seconds per epoch; a closed-form tier is timed over
        one pinned-`k` fit — which includes its own cross-validation — and
        reports seconds per configuration.

        The closed-form probe uses the schema defaults with `k` pinned to the
        ceiling, so it measures a mid-cost configuration. A kernel head or a
        degree-2 expansion costs more, which makes the estimate a lower bound —
        acceptable because a PCR search is sub-second on any realistic grid and
        never reaches WARN_SECONDS.

        Stays silent on a matrix too small to train: the Studio probes as soon
        as it has a matrix, and "not enough rows yet" is an ordinary state
        there, not something worth a failure dialog.
        """
        try:
            if not is_searchable(tier):
                return
            if df is None or len(df) < MIN_ROWS:
                return
            X_train, _, y_train, _ = split_matrix(df, seed=seed)
            history: list = []
            if is_iterative(tier):
                settings = {TIER_ROLES[tier]["epochs"]: PROBE_EPOCHS}
            else:
                settings = {"n_components": component_ceiling(len(X_train))}
            model = make_regressor(tier, seed=seed, **settings)
            started = time.perf_counter()
            model.fit(
                X_train, y_train,
                on_epoch=lambda update: (history.append(update), True)[1],
            )
            elapsed = time.perf_counter() - started
            if not is_iterative(tier):
                # One whole configuration, however many components it reported.
                self.rate.emit(elapsed)
                return
            epochs = history[-1].epoch if history else PROBE_EPOCHS
            self.rate.emit(elapsed / max(1, epochs))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc), "")

    @Slot(object, str, int, object)
    def train(self, df, tier: str, seed: int, hyperparams: dict) -> None:
        try:
            self._cancel.clear()
            hp = validate_hyperparams(tier, hyperparams)

            split = self._training_split(df, seed)
            if split is None:
                return
            X_train, X_test, y_train, y_test = split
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
            # Both targets, not the aggregate. Load reaches R2 ~0.999 on this
            # data while angle is the hard target, so an aggregate gate passes a
            # model that learned load and nothing else.
            beats = (
                metrics["r2_angle"] > baseline["r2_angle"]
                and metrics["r2_load"] > baseline["r2_load"]
            )
            if is_iterative(tier):
                max_epochs = hp.get("epochs", hp.get("max_iter", 0))
                verdict = assess_convergence(history, max_epochs, beats)
            else:
                verdict = assess_component_sweep(
                    history,
                    chosen_k=model.n_components_,
                    n_max=model.n_max_,
                    beats_baseline=beats,
                    clamped_from=(
                        model.n_components if model.clamped_ else None
                    ),
                )

            cancelled = self._cancel.is_set()
            if cancelled:
                verdict = ConvergenceVerdict(
                    verdict.state,
                    verdict.stopped_epoch,
                    verdict.beats_baseline,
                    f"Stopped by you at {progress_unit(tier)} "
                    f"{verdict.stopped_epoch}.",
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
