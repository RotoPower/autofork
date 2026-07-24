"""MainWindow — F1–F4 layout and wiring to the off-thread IterationWorker."""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from autofork.core.envelope import Envelope
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.data.run_store import RunStore
from autofork.ui.theme import BADGE_STATES
from autofork.ui.widgets.metric_card import MetricCard
from autofork.ui.widgets.training_report_dialog import TrainingReportDialog
from autofork.workers.iteration_worker import IterationWorker

# Extra UI-only column (not part of the science-layer MATRIX_COLUMNS) —
# every row is "Saved" once the matrix has been generated.
STATUS_COLUMN = "status"


def _panel(title: str) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("Panel")
    outer = QVBoxLayout(frame)
    outer.setContentsMargins(16, 16, 16, 16)
    outer.setSpacing(12)
    eyebrow = QLabel(title.upper())
    eyebrow.setObjectName("Eyebrow")
    outer.addWidget(eyebrow)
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
    request_train = Signal(int)
    request_predict = Signal(object)

    def __init__(self, run_root: Path) -> None:
        super().__init__()
        self.setWindowTitle("AutoFork — Automatic Front Fork Iteration Bench")
        self.resize(1280, 820)
        self.store = RunStore(run_root)
        self.current_run_id: str | None = None
        self.seed = 42
        self._pending_target: list = []
        self.report_dialog = TrainingReportDialog(self)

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

        root.addWidget(self._build_input_column(), 0)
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
            box.setSpacing(3)
            label = QLabel(f"SG{k + 1}")
            label.setObjectName("Eyebrow")
            box.addWidget(label)
            edit = QLineEdit("100")
            self.sg_inputs.append(edit)
            box.addWidget(edit)
            container = QWidget()
            container.setLayout(box)
            tgt_grid.addWidget(container, row, coln)
        tgt_l.addLayout(tgt_grid)
        layout.addWidget(tgt_panel)

        # --- Envelope panel (F1) — second, closes with the Generate Matrix action ---
        env_panel, env_l = _panel("Envelope · F1")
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
        self.seed_input.setFixedWidth(48)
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
            unit_label = QLabel("°" if obj_prefix == "angle" else "kN")
            unit_label.setObjectName("HeroUnit")
            value_row.addWidget(value_label)
            value_row.addWidget(unit_label)
            box.addLayout(value_row)
            hero_l.addLayout(box)
            setattr(self, f"hero_{obj_prefix}_value", value_label)

        hero_l.addStretch(1)
        self.hero_status = QLabel("")
        self.hero_status.setStyleSheet(
            "color:#4ADE80; background:rgba(22,163,74,0.16); border:1px solid rgba(22,163,74,0.4);"
            " border-radius:999px; padding:6px 14px; font-weight:600; font-size:12px;"
        )
        self.hero_status.setVisible(False)
        hero_l.addWidget(self.hero_status)
        layout.addWidget(hero)

        # --- Matrix table (full width) ---
        matrix_panel, matrix_l = _panel("Matrix · F3")
        header_row = QHBoxLayout()
        self.matrix_subtitle = QLabel("index, angle, load, SG1–SG10, status")
        self.matrix_subtitle.setObjectName("Eyebrow")
        header_row.addWidget(self.matrix_subtitle, 1)
        self.btn_export_csv = QPushButton("Export CSV")
        self.btn_export_xlsx = QPushButton("Export Excel")
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        self.btn_export_xlsx.clicked.connect(self._on_export_xlsx)
        header_row.addWidget(self.btn_export_csv)
        header_row.addWidget(self.btn_export_xlsx)
        matrix_l.addLayout(header_row)

        self.table = QTableWidget(0, len(MATRIX_COLUMNS) + 1)
        self.table.setHorizontalHeaderLabels([*MATRIX_COLUMNS, STATUS_COLUMN])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setAlternatingRowColors(True)
        matrix_l.addWidget(self.table)
        layout.addWidget(matrix_panel, 1)

        # --- Training summary (below matrix, full width) ---
        train_panel, train_l = _panel("Training")
        train_header = QHBoxLayout()
        badge = QLabel("PLACEHOLDER")
        badge.setStyleSheet(
            "color:#92400E; background:#FEF3C7; border:1px solid #FCD34D;"
            " border-radius:999px; padding:2px 8px; font-weight:600; font-size:10px;"
        )
        train_header.addStretch(1)
        train_header.addWidget(badge)
        train_l.addLayout(train_header)

        cards_row = QHBoxLayout()
        self.card_r2 = MetricCard("R² TEST", "—", "PLACEHOLDER — no physical meaning")
        self.card_mae_angle = MetricCard("MAE ANGLE", "—", "°")
        self.card_mae_load = MetricCard("MAE LOAD", "—", "kN")
        cards_row.addWidget(self.card_r2)
        cards_row.addWidget(self.card_mae_angle)
        cards_row.addWidget(self.card_mae_load)
        self.btn_open_report = QPushButton("Open training report →")
        self.btn_open_report.setEnabled(False)
        self.btn_open_report.clicked.connect(self._on_open_report)
        cards_row.addWidget(self.btn_open_report)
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
    def _read_envelope(self) -> Envelope:
        def val(name: str) -> float:
            return float(self.env_inputs[name].text())

        return Envelope(
            angle_min=val("angle_min"), angle_max=val("angle_max"), angle_inc=val("angle_inc"),
            load_min=val("load_min"), load_max=val("load_max"), load_inc=val("load_inc"),
        )

    def _read_target(self) -> list[float]:
        out: list[float] = []
        for edit in self.sg_inputs:
            text = edit.text().strip()
            out.append(float(text) if text else None)
        return out

    def _read_seed(self) -> int:
        try:
            return int(self.seed_input.text())
        except ValueError:
            return self.seed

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
            target = self._read_target()
        except ValueError:
            QMessageBox.warning(self, "Invalid input", "Envelope and target must be numbers.")
            return
        self.seed = self._read_seed()
        self._set_busy("Sweeping angle × load grid…")
        self._pending_target = target
        self.request_generate.emit(envelope, target, self.seed)

    def _on_train(self) -> None:
        self._set_busy("Training placeholder regressor…")
        self.request_train.emit(self.seed)

    def _on_predict(self) -> None:
        self._set_busy("Predicting from target vector…")
        self.request_predict.emit(self._read_target())

    def _on_reset(self) -> None:
        self.table.setRowCount(0)
        self.current_run_id = None
        self.hero_angle_value.setText("—")
        self.hero_load_value.setText("—")
        self.hero_status.setVisible(False)
        self.card_r2.set_value("—")
        self.card_mae_angle.set_value("—")
        self.card_mae_load.set_value("—")
        self.btn_train.setEnabled(False)
        self.btn_predict.setEnabled(False)
        self.btn_open_report.setEnabled(False)
        self._set_status("Ready")
        self.progress_bar.setValue(0)
        self._refresh_step_badges()

    def _on_open_report(self) -> None:
        self.report_dialog.show()
        self.report_dialog.raise_()
        self.report_dialog.activateWindow()

    # ---- worker signal handlers -----------------------------------------
    def _on_matrix_ready(self, df) -> None:
        self._populate_table(df)
        now = datetime.now().isoformat(timespec="seconds")
        run_id = self.store.make_run_id(now, uuid.uuid4().hex[:6])
        env = self._read_envelope()
        self.store.create_run(
            run_id,
            {"angle": [env.angle_min, env.angle_max, env.angle_inc],
             "load": [env.load_min, env.load_max, env.load_inc]},
            self._pending_target, self.seed, df,
        )
        self.current_run_id = run_id
        self.matrix_subtitle.setText(f"{len(df)} rows · training set · run {run_id}")
        self._end_busy(f"Matrix ready ({len(df)} rows)")
        self.btn_train.setEnabled(True)
        self.btn_predict.setEnabled(False)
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
        self.hero_status.setText(
            "✓ In envelope · snapped to grid" if rec.in_envelope else "⚠ Snapped to envelope"
        )
        self.hero_status.setVisible(True)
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
        if self.current_run_id is None:
            return
        df = self.store.load_matrix(self.current_run_id)
        out = self.store.root / self.current_run_id / "export.csv"
        df.to_csv(out, index=False)
        self._set_status(f"Exported CSV → {out}")

    def _on_export_xlsx(self) -> None:
        if self.current_run_id is None:
            return
        df = self.store.load_matrix(self.current_run_id)
        out = self.store.root / self.current_run_id / "export.xlsx"
        df.to_excel(out, index=False)
        self._set_status(f"Exported Excel → {out}")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.report_dialog.close()
        self.thread.quit()
        self.thread.wait(2000)
        super().closeEvent(event)
