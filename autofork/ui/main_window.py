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
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from autofork.core.envelope import Envelope
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.data.run_store import RunStore
from autofork.ui.widgets.metric_card import MetricCard
from autofork.ui.widgets.training_charts import TrainingCharts
from autofork.workers.iteration_worker import IterationWorker


def _panel(title: str) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("Panel")
    outer = QVBoxLayout(frame)
    outer.setContentsMargins(24, 24, 24, 24)
    outer.setSpacing(16)
    eyebrow = QLabel(title.upper())
    eyebrow.setObjectName("Eyebrow")
    outer.addWidget(eyebrow)
    return frame, outer


class MainWindow(QMainWindow):
    # Signals to invoke worker slots on its own thread (queued).
    request_generate = Signal(object, object, int)
    request_train = Signal(int)
    request_predict = Signal(object)

    def __init__(self, run_root: Path) -> None:
        super().__init__()
        self.setWindowTitle("AutoFork — Automatic Front Fork Iteration Bench")
        self.resize(1200, 780)
        self.store = RunStore(run_root)
        self.current_run_id: str | None = None
        self.seed = 42
        self._pending_target: list = []

        self._build_ui()
        self._start_worker()

    # ---- UI construction -------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(24)

        root.addWidget(self._build_input_column(), 0)
        root.addWidget(self._build_results_column(), 1)

    def _build_input_column(self) -> QWidget:
        col = QWidget()
        col.setFixedWidth(380)
        layout = QVBoxLayout(col)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(24)

        # Envelope panel
        env_panel, env_l = _panel("Envelope")
        grid = QGridLayout()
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
        layout.addWidget(env_panel)

        # Target strain panel
        tgt_panel, tgt_l = _panel("Target Strain")
        tgt_grid = QGridLayout()
        self.sg_inputs: list[QLineEdit] = []
        for k in range(10):
            row, coln = divmod(k, 5)
            box = QVBoxLayout()
            box.addWidget(QLabel(f"SG{k + 1}"))
            edit = QLineEdit("100")
            self.sg_inputs.append(edit)
            box.addWidget(edit)
            container = QWidget()
            container.setLayout(box)
            tgt_grid.addWidget(container, row, coln)
        tgt_l.addLayout(tgt_grid)
        layout.addWidget(tgt_panel)

        # Buttons
        self.btn_generate = QPushButton("Generate Matrix")
        self.btn_generate.setObjectName("Primary")
        self.btn_train = QPushButton("Train")
        self.btn_train.setObjectName("Primary")
        self.btn_train.setEnabled(False)
        self.btn_predict = QPushButton("Predict")
        self.btn_predict.setObjectName("Primary")
        self.btn_predict.setEnabled(False)

        self.btn_generate.clicked.connect(self._on_generate)
        self.btn_train.clicked.connect(self._on_train)
        self.btn_predict.clicked.connect(self._on_predict)

        layout.addWidget(self.btn_generate)
        layout.addWidget(self.btn_train)
        layout.addWidget(self.btn_predict)

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("Eyebrow")
        layout.addWidget(self.status_label)
        layout.addStretch(1)
        return col

    def _build_results_column(self) -> QWidget:
        col = QWidget()
        layout = QVBoxLayout(col)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(24)

        # Matrix table
        matrix_panel, matrix_l = _panel("Matrix")
        self.table = QTableWidget(0, len(MATRIX_COLUMNS))
        self.table.setHorizontalHeaderLabels(MATRIX_COLUMNS)
        matrix_l.addWidget(self.table)
        export_row = QHBoxLayout()
        self.btn_export_csv = QPushButton("Export CSV")
        self.btn_export_xlsx = QPushButton("Export Excel")
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        self.btn_export_xlsx.clicked.connect(self._on_export_xlsx)
        export_row.addWidget(self.btn_export_csv)
        export_row.addWidget(self.btn_export_xlsx)
        export_row.addStretch(1)
        matrix_l.addLayout(export_row)
        layout.addWidget(matrix_panel, 2)

        # Training panel
        train_panel, train_l = _panel("Training (PLACEHOLDER)")
        cards_row = QHBoxLayout()
        self.card_r2 = MetricCard("R² TEST", "—", "PLACEHOLDER — no physical meaning")
        self.card_mae_angle = MetricCard("MAE ANGLE", "—", "°")
        self.card_mae_load = MetricCard("MAE LOAD", "—", "kN")
        cards_row.addWidget(self.card_r2)
        cards_row.addWidget(self.card_mae_angle)
        cards_row.addWidget(self.card_mae_load)
        train_l.addLayout(cards_row)
        self.charts = TrainingCharts()
        train_l.addWidget(self.charts)
        layout.addWidget(train_panel, 3)

        # Recommendation panel
        rec_panel, rec_l = _panel("Recommendation")
        self.rec_label = QLabel("Run Predict to see the recommended setting.")
        self.rec_label.setObjectName("Metric")
        rec_l.addWidget(self.rec_label)
        self.rec_status = QLabel("")
        self.rec_status.setObjectName("Eyebrow")
        rec_l.addWidget(self.rec_status)
        layout.addWidget(rec_panel, 1)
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

    # ---- button handlers -------------------------------------------------
    def _on_generate(self) -> None:
        try:
            envelope = self._read_envelope()
            target = self._read_target()
        except ValueError:
            QMessageBox.warning(self, "Invalid input", "Envelope and target must be numbers.")
            return
        self._set_busy("Generating matrix…")
        self._pending_target = target
        self.request_generate.emit(envelope, target, self.seed)

    def _on_train(self) -> None:
        self._set_busy("Training…")
        self.request_train.emit(self.seed)

    def _on_predict(self) -> None:
        self._set_busy("Predicting…")
        self.request_predict.emit(self._read_target())

    # ---- worker signal handlers -----------------------------------------
    def _on_matrix_ready(self, df) -> None:
        self._populate_table(df)
        # persist a new run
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
        self._end_busy(f"Matrix ready ({len(df)} rows) — run {run_id}")
        self.btn_train.setEnabled(True)
        self.btn_predict.setEnabled(False)

    def _on_trained(self, metrics: dict, diagnostics) -> None:
        self.card_r2.set_value(f"{metrics['r2_test']:.3f}")
        self.card_mae_angle.set_value(f"{metrics['mae_angle']:.2f}")
        self.card_mae_load.set_value(f"{metrics['mae_load']:.2f}")
        self.charts.render(diagnostics)
        if self.current_run_id:
            self.store.save_training(
                self.current_run_id, self.worker.model, metrics, self.charts.to_png_bytes()
            )
        self._end_busy("Trained (metrics are PLACEHOLDER)")
        self.btn_train.setEnabled(True)
        self.btn_predict.setEnabled(True)

    def _on_predicted(self, rec) -> None:
        self.rec_label.setText(f"Angle {rec.angle:g}°   ·   Load {rec.load:g} kN")
        status = "✓ in envelope" if rec.in_envelope else "⚠ prediction was outside envelope — snapped"
        self.rec_status.setText(status)
        if self.current_run_id:
            self.store.save_recommendation(self.current_run_id, rec)
        self._end_busy("Recommendation ready")
        self.btn_train.setEnabled(True)
        self.btn_predict.setEnabled(True)

    def _on_failed(self, message: str, field: str) -> None:
        self._end_busy("Failed")
        # restore whatever states are valid given what has been computed
        self.btn_train.setEnabled(self.worker.matrix is not None)
        self.btn_predict.setEnabled(self.worker.model is not None)
        detail = f"{message}" + (f"\n\nField: {field}" if field else "")
        QMessageBox.warning(self, "Cannot proceed", detail)

    def _on_progress(self, pct: int, msg: str) -> None:
        self.status_label.setText(f"{msg} ({pct}%)")

    # ---- helpers ---------------------------------------------------------
    def _populate_table(self, df) -> None:
        self.table.setRowCount(len(df))
        for r in range(len(df)):
            for c, col in enumerate(MATRIX_COLUMNS):
                item = QTableWidgetItem(f"{df.iloc[r][col]:g}")
                self.table.setItem(r, c, item)

    def _set_busy(self, message: str) -> None:
        # Disable all action buttons while a worker job runs.
        self.btn_generate.setEnabled(False)
        self.btn_train.setEnabled(False)
        self.btn_predict.setEnabled(False)
        self.status_label.setText(message)

    def _end_busy(self, message: str) -> None:
        # Generate is always available again; train/predict set by the caller.
        self.btn_generate.setEnabled(True)
        self.status_label.setText(message)

    def _on_export_csv(self) -> None:
        if self.current_run_id is None:
            return
        df = self.store.load_matrix(self.current_run_id)
        out = self.store.root / self.current_run_id / "export.csv"
        df.to_csv(out, index=False)
        self.status_label.setText(f"Exported CSV → {out}")

    def _on_export_xlsx(self) -> None:
        if self.current_run_id is None:
            return
        df = self.store.load_matrix(self.current_run_id)
        out = self.store.root / self.current_run_id / "export.xlsx"
        df.to_excel(out, index=False)
        self.status_label.setText(f"Exported Excel → {out}")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.thread.quit()
        self.thread.wait(2000)
        super().closeEvent(event)
