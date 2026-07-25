"""MainWindow — F1–F4 layout and wiring to the off-thread IterationWorker."""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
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

from autofork.core.envelope import Envelope, EnvelopeError, LOW_ROW_ADVISORY
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.model_hybrid import HYBRID_TIER
from autofork.core.strain import TargetError, validate_target
from autofork.data.run_store import RunStore
from autofork.ui.theme import BADGE_STATES, COLORS, amber_style
from autofork.ui.widgets.matrix_cloud_3d import MatrixCloudDialog
from autofork.ui.widgets.metric_card import MetricCard
from autofork.ui.widgets.training_report_dialog import TrainingReportDialog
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
    request_train = Signal(str, int, object)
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
        self.report_dialog = TrainingReportDialog(self)
        self.cloud_dialog = MatrixCloudDialog(self)
        self.cloud = self.cloud_dialog.cloud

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

        # --- Target strain panel (F2) — first, feeds the envelope+generate step ---
        tgt_panel, tgt_l = _panel("Target Strain · F2")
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

        # --- Envelope panel (F1) — second, closes with the Generate Matrix action ---
        self.row_estimate_label = QLabel("")
        self.row_estimate_label.setObjectName("Eyebrow")
        self.row_estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
        self.row_estimate_label.setToolTip(
            "Matrix rows the current envelope will generate (angle steps × load steps)."
        )
        env_panel, env_l = _panel("Envelope · F1", trailing=self.row_estimate_label)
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

        # Model-tier selector (F3.4 / PRD §7 two-tier table).
        self.tier_combo = QComboBox()
        self.tier_combo.addItem("Placeholder (sklearn)", "sklearn-placeholder")
        self.tier_combo.addItem("Hybrid MLP+CNN (PyTorch)", HYBRID_TIER)
        tier_label = QLabel("MODEL")
        tier_label.setObjectName("Eyebrow")
        flow_l.addWidget(tier_label)
        flow_l.addWidget(self.tier_combo)

        # Hyperparam row — shown only for the Hybrid tier.
        self.hp_row_widget = QWidget()
        hp_row = QHBoxLayout(self.hp_row_widget)
        hp_row.setContentsMargins(0, 0, 0, 0)
        hp_row.setSpacing(8)
        epochs_box = QVBoxLayout(); epochs_box.setSpacing(3)
        epochs_lbl = QLabel("EPOCHS"); epochs_lbl.setObjectName("Eyebrow")
        self.epochs_input = QLineEdit("200")
        epochs_box.addWidget(epochs_lbl); epochs_box.addWidget(self.epochs_input)
        lr_box = QVBoxLayout(); lr_box.setSpacing(3)
        lr_lbl = QLabel("LEARNING RATE"); lr_lbl.setObjectName("Eyebrow")
        self.lr_input = QLineEdit("0.01")
        lr_box.addWidget(lr_lbl); lr_box.addWidget(self.lr_input)
        hp_row.addLayout(epochs_box, 1)
        hp_row.addLayout(lr_box, 1)
        flow_l.addWidget(self.hp_row_widget)
        self.hp_row_widget.setVisible(False)
        self.tier_combo.currentIndexChanged.connect(self._on_tier_changed)

        step2_row = QHBoxLayout()
        self.badge_train = _step_badge("2")
        step2_row.addWidget(self.badge_train)
        step2_text = QVBoxLayout()
        step2_text.setSpacing(1)
        step2_title = QLabel("Train Model")
        step2_title.setStyleSheet("font-weight:600;")
        step2_hint = QLabel("Fit the regressor: X = SG1–10, y = (angle, load).")
        step2_hint.setObjectName("Eyebrow")
        step2_hint.setWordWrap(True)
        step2_text.addWidget(step2_title)
        step2_text.addWidget(step2_hint)
        step2_row.addLayout(step2_text, 1)
        flow_l.addLayout(step2_row)

        self.btn_train = QPushButton("Train Model")
        self.btn_train.setObjectName("Primary")
        self.btn_train.setEnabled(False)
        self.btn_train.clicked.connect(self._on_train)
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

        placeholder_banner = QLabel(
            "⚠ PLACEHOLDER — strain is a random stub (PRD M5). "
            "Metrics & recommendation have no physical meaning yet."
        )
        placeholder_banner.setWordWrap(True)
        placeholder_banner.setStyleSheet(amber_style())
        layout.addWidget(placeholder_banner)

        # --- Recommendation hero (F4) ---
        hero = QFrame()
        hero.setObjectName("Hero")
        hero_l = QHBoxLayout(hero)
        hero_l.setContentsMargins(22, 20, 22, 20)
        hero_l.setSpacing(28)

        hero_title_box = QVBoxLayout()
        hero_title_box.setSpacing(2)
        hero_eyebrow = QLabel("RECOMMENDATION · F4")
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

        # --- 3D visualization card (PRD §10 / M6) — sibling of the hero; the
        # cloud itself lives in a separate window, opened from this card.
        viz_card = QFrame()
        viz_card.setObjectName("Hero")
        viz_l = QVBoxLayout(viz_card)
        viz_l.setContentsMargins(22, 20, 22, 20)
        viz_l.setSpacing(2)
        viz_eyebrow = QLabel("3D VISUALIZATION")
        viz_eyebrow.setObjectName("HeroEyebrow")
        viz_caption = QLabel("Matrix cloud · angle × load × strain")
        viz_caption.setObjectName("HeroCaption")
        viz_l.addWidget(viz_eyebrow)
        viz_l.addWidget(viz_caption)
        viz_l.addStretch(1)
        self.btn_cloud = QPushButton("Open 3D Cloud →")
        self.btn_cloud.setObjectName("HeroButton")
        self.btn_cloud.setEnabled(False)  # needs a generated matrix
        self.btn_cloud.clicked.connect(self._on_open_cloud)
        viz_l.addWidget(self.btn_cloud)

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
        self.btn_export_csv = QPushButton("Export CSV")
        self.btn_export_xlsx = QPushButton("Export Excel")
        self.btn_export_csv.setEnabled(False)
        self.btn_export_xlsx.setEnabled(False)
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        self.btn_export_xlsx.clicked.connect(self._on_export_xlsx)
        export_l.addWidget(self.btn_export_csv)
        export_l.addWidget(self.btn_export_xlsx)
        matrix_panel, matrix_l = _panel("Matrix · F3", trailing=export_bar)
        matrix_l.setSpacing(6)
        self.matrix_subtitle = QLabel("index, angle, load, SG1–SG10, status")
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
        self.card_r2 = MetricCard("R² TEST", "—", "PLACEHOLDER — no physical meaning")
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
        self.request_train.connect(self.worker.train)
        self.request_predict.connect(self.worker.predict)

        self.worker.matrix_ready.connect(self._on_matrix_ready)
        self.worker.trained.connect(self._on_trained)
        self.worker.predicted.connect(self._on_predicted)
        self.worker.failed.connect(self._on_failed)
        self.worker.progress.connect(self._on_progress)

        self.thread.start()

    # ---- input parsing ---------------------------------------------------
    @staticmethod
    def _parse_float(text: str, field: str) -> float:
        text = text.strip()
        if not text:
            raise EnvelopeError(field, f"{field} must not be empty")
        try:
            return float(text)
        except ValueError:
            raise EnvelopeError(field, f"{field} must be a number")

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

    def _on_tier_changed(self) -> None:
        self.hp_row_widget.setVisible(self.tier_combo.currentData() == HYBRID_TIER)

    def _read_hyperparams(self) -> dict | None:
        """Return hyperparams for the Hybrid tier, or {} for sklearn.

        Returns None (and shows an inline error) on invalid input — NFR-4.
        """
        if self.tier_combo.currentData() != HYBRID_TIER:
            return {}
        try:
            epochs = int(self.epochs_input.text())
            lr = float(self.lr_input.text())
        except ValueError:
            self.env_error_label.setText("Epochs must be an integer and learning rate a number.")
            self.env_error_label.setVisible(True)
            return None
        if epochs <= 0 or lr <= 0:
            self.env_error_label.setText("Epochs and learning rate must be greater than zero.")
            self.env_error_label.setVisible(True)
            return None
        return {"epochs": epochs, "lr": lr}

    def _on_train(self) -> None:
        hp = self._read_hyperparams()
        if hp is None:
            return
        tier = self.tier_combo.currentData()
        label = "Hybrid MLP+CNN" if tier == HYBRID_TIER else "placeholder regressor"
        self._set_busy(f"Training {label}…")
        self.request_train.emit(tier, self.seed, hp)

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
        self.cloud.clear()
        self.cloud_dialog.close()
        self.btn_cloud.setEnabled(False)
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

    def _on_open_cloud(self) -> None:
        self.cloud_dialog.show()
        self.cloud_dialog.raise_()
        self.cloud_dialog.activateWindow()

    def _on_open_report(self) -> None:
        self.report_dialog.show()
        self.report_dialog.raise_()
        self.report_dialog.activateWindow()

    # ---- worker signal handlers -----------------------------------------
    def _on_matrix_ready(self, df) -> None:
        self._populate_table(df)
        self.cloud.set_matrix(df)
        created = datetime.now()
        now = created.isoformat(timespec="seconds")
        run_id = self.store.make_run_id(now, uuid.uuid4().hex[:6])
        env = self._read_envelope()
        self.store.create_run(
            run_id,
            {"angle": [env.angle_min, env.angle_max, env.angle_inc],
             "load": [env.load_min, env.load_max, env.load_inc]},
            self._pending_target, self.seed, df,
        )
        self.current_run_id = run_id
        # English date display; the raw run id stays available in the tooltip.
        stamp = created.strftime("%b %d, %Y %H:%M:%S")
        suffix = run_id.rsplit("_", 1)[-1]
        self.matrix_subtitle.setText(f"{len(df)} rows · training set · {stamp} · run {suffix}")
        self.matrix_subtitle.setToolTip(f"Run folder: {run_id}")
        self._end_busy(f"Matrix ready ({len(df)} rows)")
        self.btn_train.setEnabled(True)
        self.btn_predict.setEnabled(False)
        self.btn_export_csv.setEnabled(True)
        self.btn_export_xlsx.setEnabled(True)
        self.btn_cloud.setEnabled(True)
        self._refresh_step_badges()

    def _on_trained(self, metrics: dict, diagnostics) -> None:
        self.card_r2.set_value(f"{metrics['r2_test']:.3f}")
        self.card_mae_angle.set_value(f"{metrics['mae_angle']:.2f}")
        self.card_mae_load.set_value(f"{metrics['mae_load']:.2f}")
        self.report_dialog.update_report(metrics, diagnostics)
        if self.current_run_id:
            self.store.save_training(
                self.current_run_id, self.worker.model, metrics, self.report_dialog.charts.to_png_bytes()
            )
        self._end_busy("Trained (metrics are PLACEHOLDER)")
        self.btn_train.setEnabled(True)
        self.btn_predict.setEnabled(True)
        self.btn_open_report.setEnabled(True)
        self._refresh_step_badges()

    def _on_predicted(self, rec) -> None:
        self.hero_angle_value.setText(f"{rec.angle:g}")
        self.hero_load_value.setText(f"{rec.load:g}")
        self.hero_angle_value.setStyleSheet("")
        self.hero_load_value.setStyleSheet("")
        self.hero_status.setText(
            "✓ In envelope · snapped · placeholder"
            if rec.in_envelope else "⚠ Snapped to envelope · placeholder"
        )
        self.hero_status.setVisible(True)
        self.cloud.set_recommendation(rec, self._pending_target)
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
        self.btn_train.setEnabled(False)
        self.btn_predict.setEnabled(False)
        self.progress_bar.setValue(5)
        self._set_status(message)

    def _end_busy(self, message: str) -> None:
        self.btn_generate.setEnabled(True)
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
        self.thread.quit()
        self.thread.wait(2000)
        super().closeEvent(event)
