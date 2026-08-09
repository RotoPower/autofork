"""Training Studio — the cockpit for the 4-stage training workflow.

Stages are shown as status, not navigation: the strip marks progress and gates
buttons, but never forces the engineer to step back and forth. The workflow is
a loop, and a wizard would hide the previous attempt exactly when it is needed
for comparison.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from autofork.core.hyperparams import (
    HyperparamError,
    is_iterative,
    is_searchable,
    progress_unit,
    suggest_next,
)
from autofork.core.training import AttemptRecord
from autofork.ui.theme import BADGE_STATES, COLORS, amber_style
from autofork.ui.widgets.training_studio.attempt_table import AttemptTable
from autofork.ui.widgets.training_studio.live_chart import LiveLossChart
from autofork.ui.widgets.training_studio.model_panel import ModelPanel
from autofork.ui.widgets.training_studio.search_results import SearchResultsDialog
from autofork.ui.widgets.training_studio.verdict_banner import VerdictBanner
from autofork.workers.training_worker import TrainingWorker

# Noun phrases, not imperatives: the strip reports what has happened, so a ticked
# "Training" reads as training being done. Choosing the tier and setting its
# hyperparameters are one panel and one decision, so they are one stage.
STAGES = ("Model & hyperparameters", "Training", "Evaluation")

# What the adopt button says with nothing to adopt yet. Every other state names
# the attempt it means, which is the whole point of the button.
USE_IDLE = "Use this model"


def _badge(text: str) -> QLabel:
    badge = QLabel(text)
    badge.setObjectName("StepBadge")
    badge.setFixedSize(24, 24)
    badge.setAlignment(Qt.AlignCenter)
    badge.setStyleSheet(BADGE_STATES["idle"])
    return badge


class TrainingStudioDialog(QDialog):
    request_train = Signal(object, str, int, object)
    request_tune = Signal(object, str, int, int, object, object)
    request_probe = Signal(object, str, int)
    model_accepted = Signal(object)  # TrainingOutcome

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AutoFork — Training Studio")
        # Wide enough for the attempt table to show its columns untruncated, and
        # clamped to the screen the way the main window is.
        avail = self.screen().availableGeometry()
        self.resize(min(1320, avail.width() - 40), min(860, avail.height() - 60))

        self._matrix = None
        self._seed = 42
        self._attempt_count = 0
        # Every attempt of this matrix, by number. Kept rather than overwritten
        # so an earlier attempt can still be adopted: one TrainingOutcome is a
        # fitted model (38 parameters for PCR, ~9k floats for the hybrid net)
        # plus test-split-length arrays, so ten of them stay under a megabyte.
        # `reset()` drops them with the matrix they belong to.
        self._outcomes: dict[int, object] = {}
        self._records: dict[int, AttemptRecord] = {}
        self._selected = None
        self._in_use = None
        self._training = False
        self._next_source = "manual"
        self._last_tuning = None
        self._results_window = None
        self._probed = False
        self._build_ui()
        self._start_worker()
        self._refresh_stages()

    # ---- construction ----------------------------------------------------
    def _build_ui(self) -> None:
        self.stage_badges: list[QLabel] = []
        strip = QHBoxLayout()
        for position, name in enumerate(STAGES, start=1):
            badge = _badge(str(position))
            label = QLabel(name)
            label.setObjectName("Eyebrow")
            self.stage_badges.append(badge)
            strip.addWidget(badge)
            strip.addWidget(label)
            if position < len(STAGES):
                strip.addWidget(QLabel("→"))
        strip.addStretch(1)

        self.model_panel = ModelPanel()
        self.btn_train = QPushButton("Train")
        self.btn_train.setObjectName("Primary")
        self.btn_train.setEnabled(False)
        # Wrapped: clicked() would otherwise pass its `checked` bool straight
        # into `direct`, making the test-only path depend on Qt's argument.
        self.btn_train.clicked.connect(lambda: self._start_attempt())
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop)

        # One line, and it stays one line. The five-line report this replaced
        # wrapped to nine in a 280 px rail and took 128 px straight out of the
        # hyperparameter form, the rail's only stretching child.
        self.tune_status = QLabel("")
        self.tune_status.setObjectName("Eyebrow")
        self.tune_status.setWordWrap(True)

        self.btn_results = QPushButton("Search results…")
        self.btn_results.setVisible(False)
        self.btn_results.clicked.connect(self._show_results)

        # Side by side, not stacked: they are one pair — start and interrupt —
        # and stacking spent 45 px of rail height that the hyperparameter form
        # needs more than these two buttons need width.
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.addWidget(self.btn_train, 1)
        actions.addWidget(self.btn_stop, 1)

        rail = QVBoxLayout()
        # Stretch on the panel, not on a trailing spacer: the surplus belongs to
        # the hyperparameter form, which is the only thing in the rail that can
        # use it. A spacer would hold it and leave the form scrolling.
        rail.addWidget(self.model_panel, 1)
        rail.addLayout(actions)
        rail.addWidget(self.tune_status)
        rail.addWidget(self.btn_results)
        rail_host = QWidget()
        rail_host.setLayout(rail)
        rail_host.setFixedWidth(280)

        self.banner = VerdictBanner()
        self.banner.suggestion_accepted.connect(self._on_suggestion)
        self.banner.tune_requested.connect(
            lambda: self._start_tuning(from_banner=True)
        )
        self.model_panel.tune_requested.connect(lambda: self._start_tuning())
        # A ticked parameter carries a range, so the form stops describing a
        # configuration and Train has nothing to fit. Run search is the button
        # that applies until the toggle closes.
        self.model_panel.trainable_changed.connect(self._on_trainable_changed)
        self.chart = LiveLossChart()
        self.chart.set_progress_unit(progress_unit(self.model_panel.tier))
        self.model_panel.tier_changed.connect(self._on_tier_changed)
        self.attempts = AttemptTable()
        self.attempts.attempt_selected.connect(self._on_attempt_selected)

        right = QVBoxLayout()
        right.addWidget(self.banner)
        right.addWidget(self.chart, 1)
        history_label = QLabel("ATTEMPT HISTORY")
        history_label.setObjectName("Eyebrow")
        right.addWidget(history_label)
        # Twice the chart's share: attempt rows are one line per hyperparameter
        # and so about three times as tall as they used to be. The chart has no
        # minimum height and matters most while a run is in flight, when the
        # table is empty anyway.
        right.addWidget(self.attempts, 2)
        right_host = QWidget()
        right_host.setLayout(right)

        body = QHBoxLayout()
        body.addWidget(rail_host)
        body.addWidget(right_host, 1)

        note = QLabel(
            "⚠ PLACEHOLDER — strain is a synthetic stub (PRD M5). Metrics describe "
            "the stub's structure, not the physical bench."
        )
        note.setWordWrap(True)
        note.setStyleSheet(amber_style())

        self.btn_use = QPushButton(USE_IDLE)
        self.btn_use.setObjectName("Primary")
        self.btn_use.setEnabled(False)
        self.btn_use.clicked.connect(self._on_use)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)
        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(close_button)
        footer.addWidget(self.btn_use)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 20, 20, 20)
        outer.setSpacing(12)
        outer.addLayout(strip)
        outer.addWidget(self._divider())
        outer.addLayout(body, 1)
        outer.addWidget(note)
        outer.addLayout(footer)

    @staticmethod
    def _divider() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Plain)
        return line

    def _start_worker(self) -> None:
        """Build the worker and its thread. The thread starts on first dispatch.

        Starting it here instead would leave a running QThread attached to every
        Studio ever constructed, and Qt aborts the process when such a thread is
        destroyed still running — which is what happens whenever the window is
        dropped without being closed.
        """
        self.thread = QThread(self)
        self.worker = TrainingWorker()
        self.worker.moveToThread(self.thread)
        self.request_train.connect(self.worker.train)
        self.request_tune.connect(self.worker.tune)
        self.request_probe.connect(self.worker.probe_rate)
        self.worker.epoch.connect(self._on_epoch)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.trial.connect(self._on_trial)
        self.worker.tuned.connect(self._on_tuned)
        self.worker.rate.connect(self._on_rate)

    # ---- public API ------------------------------------------------------
    @property
    def attempt_count(self) -> int:
        return self._attempt_count

    @property
    def selected_attempt_record(self):
        """The AttemptRecord the adopt button means, or None.

        Not "the most recent": the engineer can select an earlier attempt, and
        the run folder must record the one they adopted.
        """
        return self._records.get(self._selected)

    @property
    def last_tuning_result(self):
        """The TuningResult of the most recent search, or None."""
        return self._last_tuning

    def set_matrix(self, df, seed: int) -> None:
        self._matrix = df
        self._seed = seed
        self.btn_train.setEnabled(df is not None and self.model_panel.trainable)
        self.model_panel.set_rows(len(df) if df is not None else None)
        # Epoch cost scales with the row count, so the old rate no longer holds.
        self._probed = False
        self.model_panel.set_rate(None)
        self._maybe_probe()
        self._refresh_stages()

    def _on_tier_changed(self, tier: str) -> None:
        self.chart.set_progress_unit(progress_unit(tier))
        # A component and an epoch are not the same unit, so a rate measured
        # under the previous tier says nothing about this one.
        self._probed = False
        self.model_panel.set_rate(None)
        self._maybe_probe()

    def _on_trainable_changed(self, trainable: bool) -> None:
        self.btn_train.setEnabled(
            trainable and not self._training and self._matrix is not None
        )
        self.btn_train.setToolTip(
            ""
            if trainable
            else "Close Tuning, or untick a parameter, to train one configuration."
        )

    def _maybe_probe(self) -> None:
        """Measure the cost of one search unit once per matrix, off-thread."""
        if self._matrix is None or self._probed or not self.thread.isRunning():
            return
        if not is_searchable(self.model_panel.tier):
            return
        self._probed = True
        self.request_probe.emit(self._matrix, self.model_panel.tier, self._seed)

    def showEvent(self, event) -> None:
        """Start the worker and get an estimate on screen before anything runs."""
        super().showEvent(event)
        if not self.thread.isRunning():
            self.thread.start()
        self._maybe_probe()

    def reset(self) -> None:
        self._attempt_count = 0
        self._outcomes = {}
        self._records = {}
        self._selected = None
        self._in_use = None
        self._last_tuning = None
        self._next_source = "manual"
        self.attempts.clear()
        self.chart.clear()
        self.banner.clear()
        self.tune_status.setText("")
        # The button goes with the result it opens. The window itself is kept
        # and refilled by the next search, rather than rebuilt.
        self.btn_results.setVisible(False)
        if self._results_window is not None:
            self._results_window.close()
        self._refresh_use_button()
        self._refresh_stages()

    # ---- actions ---------------------------------------------------------
    def _start_attempt(self, direct: bool = False) -> None:
        """Begin one training attempt.

        `direct=True` runs the worker slot on this thread — used by tests so
        there is no thread to wait on.
        """
        if self._matrix is None or self._training:
            return
        self.model_panel.clear_error()
        try:
            hyperparams = self.model_panel.values()
        except HyperparamError as exc:
            self.model_panel.set_error(exc.field, str(exc))
            return

        self._set_training(True)
        self.chart.start_attempt(self._attempt_count + 1)
        self.banner.clear()
        tier = self.model_panel.tier
        if direct:
            self.worker.train(self._matrix, tier, self._seed, hyperparams)
        else:
            if not self.thread.isRunning():
                self.thread.start()
            self.request_train.emit(self._matrix, tier, self._seed, hyperparams)

    def _start_tuning(self, direct: bool = False, from_banner: bool = False) -> None:
        """Begin one search. `direct=True` runs it on this thread, for tests."""
        if self._matrix is None or self._training:
            return
        self.model_panel.clear_error()
        tier = self.model_panel.tier
        # The banner's plateau advice is one click and arrives with the toggle
        # off, which would read as an empty space. Open it first, and leave it
        # open: the engineer should see which space their click just spent.
        if from_banner and not self.model_panel.tuning:
            self.model_panel.set_tuning(True)
        # Validated before the training state is entered, so a rejected range
        # reports its field and leaves the dialog idle rather than wedged.
        try:
            specs = self.model_panel.search_space()
        except HyperparamError as exc:
            self.model_panel.set_error(exc.field, str(exc))
            return
        n_configs = self.model_panel.configs
        # Read before the form is disabled, and forwarded so a parameter the
        # engineer set but did not tick reaches the winner rather than being
        # silently replaced by the schema default.
        fixed = self.model_panel.fixed_values()
        self._set_training(True)
        # No total yet: an iterative ladder runs more trials than n_configs
        # (12 -> 4 -> 2 is 18), and the worker's first trial signal carries the
        # real figure.
        self.tune_status.setText("Searching · starting…")
        if direct:
            self.worker.tune(self._matrix, tier, self._seed, n_configs, specs, fixed)
        else:
            if not self.thread.isRunning():
                self.thread.start()
            self.request_tune.emit(
                self._matrix, tier, self._seed, n_configs, specs, fixed
            )

    def _on_stop(self) -> None:
        self.worker.cancel()
        self.btn_stop.setEnabled(False)

    def _on_use(self) -> None:
        outcome = self._outcomes.get(self._selected)
        if outcome is None:
            return
        self._in_use = self._selected
        self.attempts.mark_chosen(self._in_use)
        self._refresh_use_button()
        self.model_accepted.emit(outcome)

    def _on_suggestion(self, suggestion) -> None:
        self.model_panel.set_values(suggestion.values)

    def _on_attempt_selected(self, n: int) -> None:
        """Point the footer button, the banner and the chart caption at `n`."""
        if n not in self._records:
            return
        self._selected = n
        record = self._records[n]
        # The tier of *this* attempt, not the panel's: attempts may differ in
        # tier, and the unit word ("epoch" vs "component") comes with it.
        self.banner.set_verdict(
            record.verdict,
            suggest_next(record.verdict, record.tier, record.hyperparams),
            progress_unit(record.tier),
        )
        self.chart.set_viewing(n)
        self._refresh_use_button()

    def _refresh_use_button(self) -> None:
        """Name the attempt the button adopts, and say when it is already in use.

        Disabling after adoption is not only feedback: `_on_use` reaches
        `main_window`'s `append_attempt`, so a second click would write the same
        attempt into `run_meta.json` twice.
        """
        record = self._records.get(self._selected)
        if record is None:
            self.btn_use.setText(USE_IDLE)
            self.btn_use.setEnabled(False)
            self.btn_use.setStyleSheet("")
            return
        if self._selected == self._in_use:
            self.btn_use.setText(f"✓ Attempt #{record.n} in use")
            self.btn_use.setEnabled(False)
            self.btn_use.setStyleSheet("")
            return
        self.btn_use.setEnabled(True)
        if not record.verdict.beats_baseline:
            # No tier and no R²: a good-looking number beside a warning softens
            # it, and the warning is the message. Amber is set locally rather
            # than through amber_style(), which builds a bordered advisory box.
            self.btn_use.setText(f"⚠ Use attempt #{record.n} · below baseline")
            self.btn_use.setStyleSheet(
                f"background:{COLORS['amber']}; color:#FFFFFF; border:none;"
            )
            return
        r2 = record.metrics.get("r2_test")
        score = "" if r2 is None else f" · R² {r2:.3f}"
        self.btn_use.setText(f"Use attempt #{record.n} · {record.tier}{score}")
        # Cleared, not overwritten: a stylesheet left in place shadows the
        # global QPushButton#Primary rule and the button never looks primary
        # again.
        self.btn_use.setStyleSheet("")

    # ---- worker signals --------------------------------------------------
    def _on_epoch(self, update) -> None:
        self.chart.append(update)

    def _on_finished(self, outcome) -> None:
        self.chart.flush()
        self._attempt_count += 1
        self._outcomes[self._attempt_count] = outcome

        # The space belongs to the search that proposed this configuration, so
        # it is recorded only on the attempt that actually used it.
        tuned = self._next_source == "tuned" and self._last_tuning is not None
        record = AttemptRecord.from_outcome(
            self._attempt_count,
            outcome,
            source=self._next_source,
            search_space=self._last_tuning.search_space if tuned else None,
            configs=self._last_tuning.configs if tuned else None,
        )
        self._records[record.n] = record
        self._next_source = "manual"
        # Filled before the row exists: `add` selects the new row, which lands
        # in `_on_attempt_selected`, which reads `_records`. That handler is
        # what fills the banner and the footer button for this attempt.
        self.attempts.add(record)

        if outcome.epochs_run and is_iterative(outcome.tier):
            # The engineer's own run beats the probe as a rate measurement.
            self.model_panel.set_rate(outcome.duration_s / outcome.epochs_run)

        self._set_training(False)
        self._refresh_stages()

    def _on_trial(self, index: int, total: int, record) -> None:
        self.tune_status.setText(f"Searching · trial {index} / {total}")

    def _on_tuned(self, result) -> None:
        """Fill stage 2 with the proposal. Tuning never accepts a model itself."""
        self._last_tuning = result
        # Close the toggle *before* filling the form: the winner belongs in the
        # ordinary value fields, and while the toggle is open those fields do
        # not exist -- the searched parameters carry range editors instead.
        # Train then always reads single values and never has to ask what mode
        # the panel is in. The panel keeps the ranges, so toggling back on
        # restores the space for a second, narrower search.
        self.model_panel.set_tuning(False)
        self.model_panel.set_values(result.hyperparams)
        self._next_source = "tuned"
        ending = "stopped" if result.cancelled else "done"
        # Short enough to stay on one line, measured rather than eyeballed: the
        # rail gives this label 223 px, and "Search done · 148 trials" is 182 px
        # while the old "· 700 epochs · press Train to use it" form was 456 px
        # and wrapped to three. The spent-units figure and the call to press
        # Train both moved -- the first into the window's own summary, the
        # second into the button and the enabled Train beside it.
        self.tune_status.setText(
            f"Search {ending} · {len(result.trials)} trials"
        )
        # The per-trial detail lives behind this button. It survives Train and
        # further Trains: the engineer is judging the attempt that used the
        # search precisely when they most want to re-read it.
        self.btn_results.setVisible(True)
        if self._results_window is not None:
            self._results_window.set_result(result)
        self._set_training(False)

    def _show_results(self) -> None:
        """Open the detail window, building it on first use.

        Lazily, and reused thereafter -- the same shape as `MatrixCloudDialog`
        and `TrainingReportDialog`. A Studio the engineer never searches with
        never pays for the table.
        """
        if self._last_tuning is None:
            return
        if self._results_window is None:
            self._results_window = SearchResultsDialog(self)
            self._results_window.set_result(self._last_tuning)
        self._results_window.show()
        self._results_window.raise_()
        self._results_window.activateWindow()

    def _on_rate(self, seconds_per_epoch: float) -> None:
        self.model_panel.set_rate(seconds_per_epoch)

    def _on_failed(self, message: str, field: str) -> None:
        self._set_training(False)
        self.model_panel.set_error(field, message)
        self._refresh_stages()

    # ---- state -----------------------------------------------------------
    def _set_training(self, training: bool) -> None:
        self._training = training
        self.btn_train.setEnabled(
            not training
            and self._matrix is not None
            and self.model_panel.trainable
        )
        self.btn_stop.setEnabled(training)
        self.model_panel.set_enabled_inputs(not training)
        self._refresh_stages()

    def _refresh_stages(self) -> None:
        trained = self._attempt_count > 0
        states = (
            # The panel always holds valid defaults, so what this stage really
            # reports is "configured against data" -- which needs a matrix. The
            # old first stage ticked itself the moment the window opened, which
            # told the engineer nothing.
            "done" if self._matrix is not None else "idle",
            "active" if self._training else ("done" if trained else "idle"),
            "done" if trained else "idle",
        )
        for index, (badge, state) in enumerate(zip(self.stage_badges, states)):
            badge.setStyleSheet(BADGE_STATES[state])
            badge.setText("✓" if state == "done" else str(index + 1))

    def shutdown(self) -> None:
        """Cancel any run in flight and join the worker thread. Idempotent.

        The owner calls this too: a Studio destroyed with its thread still
        running aborts the process, and closeEvent alone does not fire when the
        parent window is torn down.
        """
        self.worker.cancel()
        if self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(5000)

    def closeEvent(self, event) -> None:
        """Stop any run in flight and join the thread before the window goes.

        The results window goes with it. A non-modal child is not closed by its
        parent closing, and a table of trials left on screen over a shut Studio
        reads as a live view of a search that is no longer there -- the same
        reason `main_window` closes its own two pop-outs.
        """
        if self._results_window is not None:
            self._results_window.close()
        self.shutdown()
        super().closeEvent(event)
