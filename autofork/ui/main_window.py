# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""MainWindow — two-column workspace, wired to the off-thread IterationWorker."""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from autofork.core.envelope import (
    Envelope,
    EnvelopeError,
    LOW_ROW_ADVISORY,
    parse_envelope_value,
)
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.strain import TargetError, validate_target
from autofork.data.run_store import RunStore
from autofork.ui.theme import BADGE_STATES, COLORS
from autofork.ui.widgets.fork_rig_3d import ForkRigDialog
from autofork.ui.widgets.import_preview_dialog import (
    ENV_FIELDS,
    ImportPreviewDialog,
)
from autofork.ui.widgets.metric_card import MetricCard
from autofork.ui.widgets.training_report_dialog import TrainingReportDialog
from autofork.ui.widgets.training_studio.dialog import TrainingStudioDialog
from autofork.workers.iteration_worker import IterationWorker

# Extra UI-only column (not part of the science-layer MATRIX_COLUMNS) —
# every row is "Saved" once the matrix has been generated.
STATUS_COLUMN = "status"


def _panel(title: str, trailing: QWidget | None = None) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("Panel")
    outer = QVBoxLayout(frame)
    outer.setContentsMargins(16, 16, 16, 16)
    outer.setSpacing(12)
    eyebrow = QLabel(title.upper())
    eyebrow.setObjectName("Eyebrow")
    if trailing is None:
        outer.addWidget(eyebrow)
    else:
        header = QHBoxLayout()
        header.addWidget(eyebrow)
        header.addStretch(1)
        header.addWidget(trailing)
        outer.addLayout(header)
    return frame, outer


def _step_badge(number: str) -> QLabel:
    badge = QLabel(number)
    badge.setObjectName("StepBadge")
    badge.setFixedSize(26, 26)
    badge.setAlignment(Qt.AlignCenter)
    badge.setStyleSheet(BADGE_STATES["idle"])
    return badge


class MainWindow(QMainWindow):
    # Signals to invoke worker slots on its own thread (queued).
    request_generate = Signal(object, object, int)
    request_import = Signal(str)
    request_adopt = Signal(object, object)
    request_predict = Signal(object)

    def __init__(self, run_root: Path) -> None:
        super().__init__()
        self.setWindowTitle("AutoFork — Automatic Front Fork Iteration Bench")
        # Fit the default size to the available screen; the input column
        # scrolls when the window is shorter than its content.
        avail = self.screen().availableGeometry()
        self.resize(min(1280, avail.width() - 40), min(880, avail.height() - 60))
        self.store = RunStore(run_root)
        self.current_run_id: str | None = None
        self.seed = 42
        self._pending_target: list = []
        # (ImportResult, Envelope) between preview accept and worker adoption.
        self._pending_import: tuple | None = None
        self.report_dialog = TrainingReportDialog(self)
        self.rig_dialog = ForkRigDialog(self)
        self.rig = self.rig_dialog.rig
        self.studio = TrainingStudioDialog(self)
        self.studio.model_accepted.connect(self._on_model_accepted)

        self._build_ui()
        self._start_worker()
        self._refresh_step_badges()

    # ---- UI construction -------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(16)

        # Scroll container so short windows scroll the input column instead of
        # squeezing the grids below their minimum size (rows would overlap).
        scroll = QScrollArea()
        scroll.setWidget(self._build_input_column())
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(378)  # 360 content + room for the scrollbar
        root.addWidget(scroll, 0)
        root.addWidget(self._build_results_column(), 1)

    def _build_input_column(self) -> QWidget:
        col = QWidget()
        col.setFixedWidth(360)
        layout = QVBoxLayout(col)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        # --- Target strain panel — first, feeds the envelope+generate step ---
        tgt_panel, tgt_l = _panel("Target Strain")
        tgt_grid = QGridLayout()
        tgt_grid.setSpacing(6)
        self.sg_inputs: list[QLineEdit] = []
        for k in range(10):
            row, coln = divmod(k, 5)
            box = QVBoxLayout()
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(3)
            label = QLabel(f"SG{k + 1}")
            label.setObjectName("Eyebrow")
            box.addWidget(label)
            edit = QLineEdit("100")
            # Grid columns otherwise shrink to ~43px, which scroll-clips 3+ digits.
            edit.setMinimumWidth(60)
            self.sg_inputs.append(edit)
            box.addWidget(edit)
            container = QWidget()
            container.setLayout(box)
            tgt_grid.addWidget(container, row, coln)
        tgt_l.addLayout(tgt_grid)
        layout.addWidget(tgt_panel)

        # --- Envelope panel — second, closes with the Generate Matrix action ---
        self.row_estimate_label = QLabel("")
        self.row_estimate_label.setObjectName("Eyebrow")
        self.row_estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
        self.row_estimate_label.setToolTip(
            "Matrix rows the current envelope will generate (angle steps × load steps)."
        )
        env_panel, env_l = _panel("Envelope", trailing=self.row_estimate_label)
        grid = QGridLayout()
        grid.setSpacing(6)
        self.env_inputs: dict[str, QLineEdit] = {}
        rows = [
            ("angle", "Angle (°)", [30, 150, 10]),
            ("load", "Load (kN)", [0, 100, 20]),
        ]
        grid.addWidget(QLabel("min"), 0, 1)
        grid.addWidget(QLabel("max"), 0, 2)
        grid.addWidget(QLabel("inc"), 0, 3)
        for r, (key, label, defaults) in enumerate(rows, start=1):
            grid.addWidget(QLabel(label), r, 0)
            for c, part in enumerate(("min", "max", "inc"), start=1):
                edit = QLineEdit(str(defaults[c - 1]))
                self.env_inputs[f"{key}_{part}"] = edit
                grid.addWidget(edit, r, c)
        env_l.addLayout(grid)
        for edit in self.env_inputs.values():
            edit.textChanged.connect(self._update_row_estimate)
        self._update_row_estimate()

        self.env_error_label = QLabel("")
        self.env_error_label.setWordWrap(True)
        self.env_error_label.setStyleSheet(
            "color:#B91C1C; background:#FEF2F2; border:1px solid #FECACA;"
            " border-radius:8px; padding:6px 8px; font-size:11px;"
        )
        self.env_error_label.setVisible(False)
        env_l.addWidget(self.env_error_label)

        # Step 1 · Generate Matrix — attached to the end of the input group.
        step1_row = QHBoxLayout()
        self.badge_generate = _step_badge("1")
        step1_row.addWidget(self.badge_generate)
        step1_text = QVBoxLayout()
        step1_text.setSpacing(1)
        step1_title = QLabel("Generate Matrix")
        step1_title.setStyleSheet("font-weight:600;")
        step1_hint = QLabel("Sweep the angle × load grid and populate strain.")
        step1_hint.setObjectName("Eyebrow")
        step1_hint.setWordWrap(True)
        step1_text.addWidget(step1_title)
        step1_text.addWidget(step1_hint)
        step1_row.addLayout(step1_text, 1)
        env_l.addLayout(step1_row)

        self.btn_generate = QPushButton("Generate Matrix")
        self.btn_generate.setObjectName("Primary")
        self.btn_generate.clicked.connect(self._on_generate)
        env_l.addWidget(self.btn_generate)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        env_l.addWidget(self.progress_bar)

        status_row = QHBoxLayout()
        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("Eyebrow")
        status_row.addWidget(self.status_label, 1)
        seed_label = QLabel("SEED")
        seed_label.setObjectName("Eyebrow")
        status_row.addWidget(seed_label)
        self.seed_input = QLineEdit(str(self.seed))
        self.seed_input.setFixedWidth(72)
        self.seed_input.setAlignment(Qt.AlignCenter)
        status_row.addWidget(self.seed_input)
        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self._on_reset)
        status_row.addWidget(reset_btn)
        env_l.addLayout(status_row)

        layout.addWidget(env_panel)

        # --- Train & Predict panel — steps 2 & 3, separate from the input group ---
        flow_panel, flow_l = _panel("Train & Predict")

        step2_row = QHBoxLayout()
        self.badge_train = _step_badge("2")
        step2_row.addWidget(self.badge_train)
        step2_text = QVBoxLayout()
        step2_text.setSpacing(1)
        step2_title = QLabel("Train Model")
        step2_title.setStyleSheet("font-weight:600;")
        step2_hint = QLabel("Pick a model, tune it, and train in the Studio.")
        step2_hint.setObjectName("Eyebrow")
        step2_hint.setWordWrap(True)
        step2_text.addWidget(step2_title)
        step2_text.addWidget(step2_hint)
        step2_row.addLayout(step2_text, 1)
        flow_l.addLayout(step2_row)

        self.btn_train = QPushButton("Open Training Studio →")
        self.btn_train.setObjectName("Primary")
        self.btn_train.setEnabled(False)
        self.btn_train.clicked.connect(self._on_open_studio)
        flow_l.addWidget(self.btn_train)

        step3_row = QHBoxLayout()
        self.badge_predict = _step_badge("3")
        step3_row.addWidget(self.badge_predict)
        step3_text = QVBoxLayout()
        step3_text.setSpacing(1)
        step3_title = QLabel("Predict")
        step3_title.setStyleSheet("font-weight:600;")
        step3_hint = QLabel("Run the target vector through the model.")
        step3_hint.setObjectName("Eyebrow")
        step3_hint.setWordWrap(True)
        step3_text.addWidget(step3_title)
        step3_text.addWidget(step3_hint)
        step3_row.addLayout(step3_text, 1)
        flow_l.addLayout(step3_row)

        self.btn_predict = QPushButton("Predict")
        self.btn_predict.setObjectName("Primary")
        self.btn_predict.setEnabled(False)
        self.btn_predict.clicked.connect(self._on_predict)
        flow_l.addWidget(self.btn_predict)

        layout.addWidget(flow_panel)
        layout.addStretch(1)
        return col

    def _build_results_column(self) -> QWidget:
        col = QWidget()
        layout = QVBoxLayout(col)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        # --- Recommendation hero ---
        hero = QFrame()
        hero.setObjectName("Hero")
        hero_l = QHBoxLayout(hero)
        hero_l.setContentsMargins(22, 20, 22, 20)
        hero_l.setSpacing(28)

        hero_title_box = QVBoxLayout()
        hero_title_box.setSpacing(2)
        hero_eyebrow = QLabel("RECOMMENDATION")
        hero_eyebrow.setObjectName("HeroEyebrow")
        hero_caption = QLabel("Optimal bench setting")
        hero_caption.setObjectName("HeroCaption")
        hero_title_box.addWidget(hero_eyebrow)
        hero_title_box.addWidget(hero_caption)
        hero_l.addLayout(hero_title_box)
        hero_l.setAlignment(hero_title_box, Qt.AlignVCenter)

        for label_text, obj_prefix in (("ANGLE", "angle"), ("LOAD", "load")):
            box = QVBoxLayout()
            box.setSpacing(2)
            eyebrow = QLabel(label_text)
            eyebrow.setObjectName("HeroEyebrow")
            box.addWidget(eyebrow)
            value_row = QHBoxLayout()
            value_row.setSpacing(4)
            value_label = QLabel("—")
            value_label.setObjectName("HeroMetric")
            # Muted while no prediction exists; switched to full white on predict.
            value_label.setStyleSheet("color:#64748B;")
            unit_label = QLabel("°" if obj_prefix == "angle" else "kN")
            unit_label.setObjectName("HeroUnit")
            value_row.addWidget(value_label)
            value_row.addWidget(unit_label)
            box.addLayout(value_row)
            hero_l.addLayout(box)
            hero_l.setAlignment(box, Qt.AlignVCenter)
            setattr(self, f"hero_{obj_prefix}_value", value_label)

        hero_l.addStretch(1)
        self.hero_status = QLabel("")
        self.hero_status.setStyleSheet(
            "color:#4ADE80; background:rgba(22,163,74,0.16); border:1px solid rgba(22,163,74,0.4);"
            " border-radius:999px; padding:6px 14px; font-weight:600; font-size:13px;"
        )
        self.hero_status.setVisible(False)
        hero_l.addWidget(self.hero_status)

        # --- 3D visualization card — sibling of the hero; the
        # rig itself lives in a separate window, opened from this card.
        viz_card = QFrame()
        viz_card.setObjectName("Hero")
        viz_l = QVBoxLayout(viz_card)
        viz_l.setContentsMargins(22, 20, 22, 20)
        viz_l.setSpacing(2)
        viz_eyebrow = QLabel("3D VISUALIZATION")
        viz_eyebrow.setObjectName("HeroEyebrow")
        viz_caption = QLabel("Front fork rig · pose at recommendation")
        viz_caption.setObjectName("HeroCaption")
        viz_l.addWidget(viz_eyebrow)
        viz_l.addWidget(viz_caption)
        viz_l.addStretch(1)
        self.btn_rig = QPushButton("Open 3D Fork →")
        self.btn_rig.setObjectName("HeroButton")
        self.btn_rig.setEnabled(False)  # needs a generated matrix
        self.btn_rig.clicked.connect(self._on_open_rig)
        viz_l.addWidget(self.btn_rig)

        top_row = QHBoxLayout()
        top_row.setSpacing(16)
        top_row.addWidget(hero, 1)
        top_row.addWidget(viz_card)
        layout.addLayout(top_row)

        # --- Matrix table (full width) ---
        export_bar = QWidget()
        export_l = QHBoxLayout(export_bar)
        export_l.setContentsMargins(0, 0, 0, 0)
        export_l.setSpacing(8)
        # Import stays enabled from app start (and across Reset): unlike the
        # export buttons it is how the FIRST matrix can arrive.
        self.btn_import = QPushButton("Import…")
        self.btn_import.clicked.connect(self._on_import)
        self.btn_export_csv = QPushButton("Export CSV")
        self.btn_export_xlsx = QPushButton("Export Excel")
        self.btn_export_csv.setEnabled(False)
        self.btn_export_xlsx.setEnabled(False)
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        self.btn_export_xlsx.clicked.connect(self._on_export_xlsx)
        export_l.addWidget(self.btn_import)
        export_l.addWidget(self.btn_export_csv)
        export_l.addWidget(self.btn_export_xlsx)
        matrix_panel, matrix_l = _panel("Matrix", trailing=export_bar)
        matrix_l.setSpacing(6)
        # Empty until a matrix lands, then it carries that run's row count and
        # id. It used to open by listing the columns the header shows anyway.
        self.matrix_subtitle = QLabel("")
        self.matrix_subtitle.setObjectName("Eyebrow")
        matrix_l.addWidget(self.matrix_subtitle)

        self.table = QTableWidget(0, len(MATRIX_COLUMNS) + 1)
        # Display-only header names; the dataframe/export keep MATRIX_COLUMNS as-is.
        self.table.setHorizontalHeaderLabels(
            ["#" if col == "index" else col for col in MATRIX_COLUMNS] + [STATUS_COLUMN]
        )
        self.table.setAlternatingRowColors(True)
        # Index stays narrow; every other column stretches to share the full
        # table width equally, which also rules out horizontal scrolling.
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        self.table.setColumnWidth(0, 40)
        matrix_l.addWidget(self.table)
        layout.addWidget(matrix_panel, 1)

        # --- Training summary (below matrix, full width) ---
        self.btn_open_report = QPushButton("Open training report →")
        self.btn_open_report.setEnabled(False)
        self.btn_open_report.clicked.connect(self._on_open_report)
        train_panel, train_l = _panel("Training", trailing=self.btn_open_report)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)
        self.card_r2 = MetricCard("R² TEST", "—")
        self.card_mae_angle = MetricCard("MAE ANGLE", "—", "°")
        self.card_mae_load = MetricCard("MAE LOAD", "—", "kN")
        cards_row.addWidget(self.card_r2, 1)
        cards_row.addWidget(self.card_mae_angle, 1)
        cards_row.addWidget(self.card_mae_load, 1)
        train_l.addLayout(cards_row)
        layout.addWidget(train_panel)

        return col

    # ---- worker thread ---------------------------------------------------
    def _start_worker(self) -> None:
        self.thread = QThread(self)
        self.worker = IterationWorker()
        self.worker.moveToThread(self.thread)

        self.request_generate.connect(self.worker.generate_matrix)
        self.request_import.connect(self.worker.import_matrix)
        self.request_adopt.connect(self.worker.adopt_matrix)
        self.request_predict.connect(self.worker.predict)

        self.worker.matrix_ready.connect(self._on_matrix_ready)
        self.worker.import_ready.connect(self._on_import_ready)
        self.worker.matrix_adopted.connect(self._on_matrix_adopted)
        self.worker.predicted.connect(self._on_predicted)
        self.worker.failed.connect(self._on_failed)
        self.worker.progress.connect(self._on_progress)

        self.thread.start()

    # ---- input parsing ---------------------------------------------------
    @staticmethod
    def _parse_float(text: str, field: str) -> float:
        return parse_envelope_value(text, field)

    def _read_envelope(self) -> Envelope:
        def val(name: str) -> float:
            return self._parse_float(self.env_inputs[name].text(), name)

        return Envelope(
            angle_min=val("angle_min"), angle_max=val("angle_max"), angle_inc=val("angle_inc"),
            load_min=val("load_min"), load_max=val("load_max"), load_inc=val("load_inc"),
        )

    def _read_target(self) -> list[float]:
        out: list[float] = []
        for k, edit in enumerate(self.sg_inputs):
            text = edit.text().strip()
            if not text:
                raise TargetError(f"SG{k + 1}", f"SG{k + 1} must not be empty")
            try:
                out.append(float(text))
            except ValueError:
                raise TargetError(f"SG{k + 1}", f"SG{k + 1} must be a number")
        return out

    def _read_seed(self) -> int:
        try:
            return int(self.seed_input.text())
        except ValueError:
            return self.seed

    def _update_row_estimate(self) -> None:
        try:
            env = self._read_envelope()
        except (ValueError, EnvelopeError):
            self.row_estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
            self.row_estimate_label.setText("—")
            return
        n_angle = len(env.axis_values("angle"))
        n_load = len(env.axis_values("load"))
        total = n_angle * n_load
        if total == 0:
            self.row_estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
            self.row_estimate_label.setText("—")
            return
        base = f"{n_angle} × {n_load} = {total} rows"
        if total < LOW_ROW_ADVISORY:
            self.row_estimate_label.setStyleSheet(f"color:{COLORS['amber']};")
            self.row_estimate_label.setText(f"{base} · few for training")
        else:
            self.row_estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
            self.row_estimate_label.setText(base)

    # ---- step badges -------------------------------------------------------
    def _refresh_step_badges(self) -> None:
        matrix_done = self.worker.matrix is not None if hasattr(self, "worker") else False
        trained_done = self.worker.model is not None if hasattr(self, "worker") else False
        self.badge_generate.setStyleSheet(BADGE_STATES["done" if matrix_done else "active"])
        self.badge_generate.setText("\u2713" if matrix_done else "1")
        self.badge_train.setStyleSheet(
            BADGE_STATES["done" if trained_done else ("active" if matrix_done else "idle")]
        )
        self.badge_train.setText("\u2713" if trained_done else "2")
        self.badge_predict.setStyleSheet(BADGE_STATES["idle" if not trained_done else "active"])
        self.badge_predict.setText("3")

    # ---- button handlers -------------------------------------------------
    def _on_generate(self) -> None:
        self.env_error_label.setVisible(False)
        try:
            envelope = self._read_envelope()
            envelope.validate()
            target = self._read_target()
            validate_target(target)
        except (EnvelopeError, TargetError) as exc:
            self._on_failed(str(exc), exc.field)
            return
        self.seed = self._read_seed()
        self._set_busy("Sweeping angle × load grid…")
        self._pending_target = target
        self.request_generate.emit(envelope, target, self.seed)

    def _on_open_studio(self) -> None:
        self.studio.set_matrix(self.worker.matrix, self.seed)
        self.studio.show()
        self.studio.raise_()
        self.studio.activateWindow()

    def _on_import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import matrix", str(Path.home() / "Documents"),
            "Matrix files (*.csv *.xlsx)",
        )
        if not path:
            return
        self._set_busy("Reading file…")
        self.request_import.emit(path)

    def _on_predict(self) -> None:
        try:
            target = self._read_target()
            validate_target(target)
        except (EnvelopeError, TargetError) as exc:
            self._on_failed(str(exc), exc.field)
            return
        self._set_busy("Predicting from target vector…")
        self.request_predict.emit(target)

    def _on_reset(self) -> None:
        self.table.setRowCount(0)
        self.rig.clear()
        self.rig_dialog.close()
        self.studio.reset()
        self.studio.close()
        self.btn_rig.setEnabled(False)
        self.current_run_id = None
        self.hero_angle_value.setText("—")
        self.hero_load_value.setText("—")
        self.hero_angle_value.setStyleSheet("color:#64748B;")
        self.hero_load_value.setStyleSheet("color:#64748B;")
        self.hero_status.setVisible(False)
        self.card_r2.set_value("—")
        self.card_mae_angle.set_value("—")
        self.card_mae_load.set_value("—")
        self.btn_train.setEnabled(False)
        self.btn_predict.setEnabled(False)
        self.btn_open_report.setEnabled(False)
        self.btn_export_csv.setEnabled(False)
        self.btn_export_xlsx.setEnabled(False)
        self._set_status("Ready")
        self.progress_bar.setValue(0)
        self._refresh_step_badges()

    def _on_open_rig(self) -> None:
        self.rig_dialog.show()
        self.rig_dialog.raise_()
        self.rig_dialog.activateWindow()

    def _on_open_report(self) -> None:
        self.report_dialog.show()
        self.report_dialog.raise_()
        self.report_dialog.activateWindow()

    # ---- worker signal handlers -----------------------------------------
    def _register_run(self, df, env: Envelope, target: list,
                      source: dict | None) -> tuple[str, str]:
        """Create the run folder for an active matrix. Returns (run_id, stamp)."""
        created = datetime.now()
        now = created.isoformat(timespec="seconds")
        run_id = self.store.make_run_id(now, uuid.uuid4().hex[:6])
        self.rig.set_envelope(env)
        self.store.create_run(
            run_id,
            {"angle": [env.angle_min, env.angle_max, env.angle_inc],
             "load": [env.load_min, env.load_max, env.load_inc]},
            target, self.seed, df, source=source,
        )
        self.current_run_id = run_id
        # English date display; the raw run id stays available in the tooltip.
        return run_id, created.strftime("%b %d, %Y %H:%M:%S")

    def _enable_matrix_actions(self, df) -> None:
        """The shared tail of both matrix paths (generated and imported)."""
        self.btn_train.setEnabled(True)
        # A new matrix invalidates the previous run's attempts.
        self.studio.set_matrix(df, self.seed)
        self.studio.reset()
        self.btn_predict.setEnabled(False)
        self.btn_export_csv.setEnabled(True)
        self.btn_export_xlsx.setEnabled(True)
        self.btn_rig.setEnabled(True)
        self._refresh_step_badges()

    def _on_matrix_ready(self, df) -> None:
        self._populate_table(df)
        # The rig gets the envelope read here, for this matrix — never the form
        # at render time, which the engineer may have edited since Generate.
        env = self._read_envelope()
        run_id, stamp = self._register_run(df, env, self._pending_target, None)
        suffix = run_id.rsplit("_", 1)[-1]
        self.matrix_subtitle.setText(f"{len(df)} rows · training set · {stamp} · run {suffix}")
        self.matrix_subtitle.setToolTip(f"Run folder: {run_id}")
        self._end_busy(f"Matrix ready ({len(df)} rows)")
        self._enable_matrix_actions(df)

    def _on_import_ready(self, result) -> None:
        """A parsed file arrived; nothing is adopted until the preview accepts."""
        self._end_busy("File parsed")
        dialog = ImportPreviewDialog(result, self)
        if dialog.exec() == ImportPreviewDialog.Accepted:
            env = dialog.envelope()
            self._pending_import = (result, env)
            self._set_busy("Adopting matrix…")
            self.request_adopt.emit(result.df, env)
        else:
            self._set_status("Import cancelled")

    def _on_matrix_adopted(self, df) -> None:
        result, env = self._pending_import
        self._pending_import = None
        # The main form shows the accepted (possibly corrected) envelope, so
        # _read_envelope(), the row estimate and the rig stay consistent.
        for field in ENV_FIELDS:
            self.env_inputs[field].setText(f"{getattr(env, field):g}")
        self._populate_table(df)
        # Import needs no target (nothing is generated from it); Predict
        # re-validates the form at click time. Store it only if it is valid.
        try:
            target = self._read_target()
            validate_target(target)
        except TargetError:
            target = []
        self.seed = self._read_seed()
        run_id, _stamp = self._register_run(
            df, env, target, {"kind": "imported", "file": result.filename})
        suffix = run_id.rsplit("_", 1)[-1]
        self.matrix_subtitle.setText(
            f"{len(df)} rows · imported · {result.filename} · run {suffix}")
        self.matrix_subtitle.setToolTip(f"Run folder: {run_id}")
        self._end_busy(f"Matrix imported ({len(df)} rows)")
        self._enable_matrix_actions(df)

    def _on_model_accepted(self, outcome) -> None:
        """Adopt the Studio's model: fill the cards, persist, enable Predict."""
        metrics = outcome.metrics
        self.card_r2.set_value(f"{metrics['r2_test']:.3f}")
        self.card_mae_angle.set_value(f"{metrics['mae_angle']:.2f}")
        self.card_mae_load.set_value(f"{metrics['mae_load']:.2f}")
        self.report_dialog.update_report(metrics, outcome.diagnostics)
        self.worker.set_model(outcome.model)

        if self.current_run_id:
            # The Studio already built this record, and it carries whether the
            # attempt came from a search; rebuilding it here would lose that.
            record = self.studio.selected_attempt_record
            if record is not None:
                self.store.append_attempt(self.current_run_id, record)
                self.store.set_chosen_attempt(self.current_run_id, record.n)
            self.store.save_training(
                self.current_run_id, outcome.model, metrics,
                self.report_dialog.charts.to_png_bytes(),
            )

        self._set_status("Model adopted")
        self.btn_predict.setEnabled(True)
        self.btn_open_report.setEnabled(True)
        self._refresh_step_badges()

    def _on_predicted(self, rec) -> None:
        self.hero_angle_value.setText(f"{rec.angle:g}")
        self.hero_load_value.setText(f"{rec.load:g}")
        self.hero_angle_value.setStyleSheet("")
        self.hero_load_value.setStyleSheet("")
        self.hero_status.setText(
            "✓ In envelope · snapped"
            if rec.in_envelope else "⚠ Snapped to envelope"
        )
        self.hero_status.setVisible(True)
        self.rig.set_recommendation(rec)
        if self.current_run_id:
            self.store.save_recommendation(self.current_run_id, rec)
        self._end_busy("Recommendation ready")
        self.btn_train.setEnabled(True)
        self.btn_predict.setEnabled(True)
        self._refresh_step_badges()

    def _on_failed(self, message: str, field: str) -> None:
        self._end_busy("Failed")
        self.btn_train.setEnabled(self.worker.matrix is not None)
        self.btn_predict.setEnabled(self.worker.model is not None)
        if field in ("angle_min", "angle_max", "angle_inc", "load_min", "load_max", "load_inc"):
            self.env_error_label.setText(message)
            self.env_error_label.setVisible(True)
        detail = f"{message}" + (f"\n\nField: {field}" if field else "")
        QMessageBox.warning(self, "Cannot proceed", detail)
        self._refresh_step_badges()

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self._set_status(f"{msg} ({pct}%)")

    # ---- helpers ---------------------------------------------------------
    def _set_status(self, message: str) -> None:
        # The status label shares its row with SEED + Reset, so long messages
        # (e.g. export paths) are elided; the full text lives in the tooltip.
        self.status_label.setToolTip(message)
        metrics = self.status_label.fontMetrics()
        width = max(self.status_label.width() - 4, 60)
        self.status_label.setText(metrics.elidedText(message, Qt.ElideRight, width))

    def _populate_table(self, df) -> None:
        self.table.setRowCount(len(df))
        for r in range(len(df)):
            for c, col in enumerate(MATRIX_COLUMNS):
                # Display index is 1-based; the underlying dataframe stays 0-based.
                value = r + 1 if col == "index" else df.iloc[r][col]
                if col == "index":
                    text = str(value)
                elif col.startswith("SG"):
                    # Display rounding only — matrix.csv keeps full precision.
                    text = f"{value:.2f}"
                else:
                    text = f"{value:g}"
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, c, item)
            status_item = QTableWidgetItem("Saved")
            status_item.setTextAlignment(Qt.AlignCenter)
            status_item.setForeground(Qt.GlobalColor.darkGreen)
            font = status_item.font()
            font.setBold(True)
            status_item.setFont(font)
            self.table.setItem(r, len(MATRIX_COLUMNS), status_item)

    def _set_busy(self, message: str) -> None:
        self.btn_generate.setEnabled(False)
        self.btn_import.setEnabled(False)
        self.btn_train.setEnabled(False)
        self.btn_predict.setEnabled(False)
        self.progress_bar.setValue(5)
        self._set_status(message)

    def _end_busy(self, message: str) -> None:
        self.btn_generate.setEnabled(True)
        self.btn_import.setEnabled(True)
        self.btn_train.setEnabled(self.worker.matrix is not None)
        self.progress_bar.setValue(100)
        self._set_status(message)

    def _on_export_csv(self) -> None:
        self._export_matrix("csv", "CSV files (*.csv)")

    def _on_export_xlsx(self) -> None:
        self._export_matrix("xlsx", "Excel files (*.xlsx)")

    def _export_matrix(self, kind: str, file_filter: str) -> None:
        if self.current_run_id is None:
            return
        # Save-As dialog doubles as the confirmation step: the user picks (or
        # cancels) the destination instead of a silent write into runs/.
        default_dir = Path.home() / "Documents"
        suggested = str(default_dir / f"{self.current_run_id}_matrix.{kind}")
        path, _ = QFileDialog.getSaveFileName(self, "Export matrix", suggested, file_filter)
        if not path:
            return
        df = self.store.load_matrix(self.current_run_id)
        try:
            if kind == "csv":
                df.to_csv(path, index=False)
            else:
                df.to_excel(path, index=False)
        except OSError as exc:
            QMessageBox.critical(
                self, "Export failed",
                f"Could not write the file:\n{path}\n\n{exc}\n\n"
                "Close the file if it is open in another program and try again.",
            )
            return
        self._set_status(f"Exported {kind.upper()} → {path}")
        box = QMessageBox(self)
        box.setWindowTitle("Export complete")
        box.setIcon(QMessageBox.Information)
        box.setText(f"Matrix ({len(df)} rows) exported to:\n{path}")
        open_file = box.addButton("Open File", QMessageBox.AcceptRole)
        open_folder = box.addButton("Open Folder", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() is open_file:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        elif box.clickedButton() is open_folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.report_dialog.close()
        self.studio.shutdown()
        self.studio.close()
        self.thread.quit()
        self.thread.wait(2000)
        super().closeEvent(event)
