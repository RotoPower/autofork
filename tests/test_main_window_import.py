# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""MainWindow import wiring — button, preview flow, adoption, run meta."""
import json

import pandas as pd
import pytest
from PySide6.QtWidgets import QDialog

from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.matrix_import import load_matrix_file
from autofork.ui.main_window import MainWindow
from autofork.ui.widgets.import_preview_dialog import ImportPreviewDialog


def write_import_file(tmp_path, name="bench.csv",
                      angles=(35, 45, 55, 65), loads=(0, 20, 40)):
    rows = []
    i = 0
    for a in angles:
        for l in loads:
            rows.append([i, a, l, *[100.0 + i] * 10])
            i += 1
    path = tmp_path / name
    pd.DataFrame(rows, columns=MATRIX_COLUMNS).to_csv(path, index=False)
    return path


def accept_dialog(self):
    """Patched exec: press Import; result() reports what really happened."""
    self._on_import()
    return self.result()


def test_import_button_enabled_from_start_and_after_reset(qtbot, tmp_path):
    w = MainWindow(tmp_path)
    qtbot.addWidget(w)
    try:
        assert w.btn_import.isEnabled() is True
        assert w.btn_export_csv.isEnabled() is False  # unlike export
        w._on_reset()
        assert w.btn_import.isEnabled() is True
    finally:
        w.close()


def test_accepted_import_adopts_matrix_and_creates_run(
    qtbot, tmp_path, monkeypatch
):
    monkeypatch.setattr(ImportPreviewDialog, "exec", accept_dialog)
    run_root = tmp_path / "runs"
    w = MainWindow(run_root)
    qtbot.addWidget(w)
    try:
        result = load_matrix_file(write_import_file(tmp_path))
        with qtbot.waitSignal(w.worker.matrix_adopted, timeout=8000):
            w._on_import_ready(result)
        qtbot.waitUntil(lambda: w.current_run_id is not None, timeout=8000)

        assert w.table.rowCount() == 12
        assert w.btn_train.isEnabled() is True
        assert w.btn_predict.isEnabled() is False
        assert w.btn_export_csv.isEnabled() is True
        assert w.btn_rig.isEnabled() is True
        assert w.badge_generate.text() == "✓"
        assert "imported" in w.matrix_subtitle.text()
        assert "bench.csv" in w.matrix_subtitle.text()
        # The main form now shows the imported envelope, not the defaults.
        assert w.env_inputs["angle_min"].text() == "35"
        assert w.env_inputs["load_max"].text() == "40"
        assert w.rig._env is not None

        meta = json.loads(
            (run_root / w.current_run_id / "run_meta.json").read_text())
        assert meta["source"] == {"kind": "imported", "file": "bench.csv"}
        assert meta["envelope"]["angle"] == [35, 65, 10]
        assert meta["target"] == [100.0] * 10  # form defaults, valid
        assert meta["matrix_rows"] == 12
    finally:
        w.close()


def test_import_via_button_uses_file_dialog(qtbot, tmp_path, monkeypatch):
    path = write_import_file(tmp_path)
    monkeypatch.setattr(
        "autofork.ui.main_window.QFileDialog.getOpenFileName",
        staticmethod(lambda *a, **k: (str(path), "csv")),
    )
    monkeypatch.setattr(ImportPreviewDialog, "exec", accept_dialog)
    w = MainWindow(tmp_path / "runs")
    qtbot.addWidget(w)
    try:
        with qtbot.waitSignal(w.worker.matrix_adopted, timeout=8000):
            w.btn_import.click()
        qtbot.waitUntil(lambda: w.current_run_id is not None, timeout=8000)
        assert w.table.rowCount() == 12
    finally:
        w.close()


def test_cancelled_preview_changes_nothing(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(
        ImportPreviewDialog, "exec", lambda self: QDialog.Rejected)
    w = MainWindow(tmp_path / "runs")
    qtbot.addWidget(w)
    try:
        result = load_matrix_file(write_import_file(tmp_path))
        w._on_import_ready(result)

        assert w.table.rowCount() == 0
        assert w.current_run_id is None
        assert w.btn_train.isEnabled() is False
        assert "cancelled" in w.status_label.toolTip()
    finally:
        w.close()


def test_envelope_edited_in_preview_reaches_form_and_meta(
    qtbot, tmp_path, monkeypatch
):
    def edit_and_accept(self):
        self.env_inputs["load_inc"].setText("25")
        self._on_import()
        return self.result()

    monkeypatch.setattr(ImportPreviewDialog, "exec", edit_and_accept)
    run_root = tmp_path / "runs"
    w = MainWindow(run_root)
    qtbot.addWidget(w)
    try:
        result = load_matrix_file(write_import_file(tmp_path))
        with qtbot.waitSignal(w.worker.matrix_adopted, timeout=8000):
            w._on_import_ready(result)
        qtbot.waitUntil(lambda: w.current_run_id is not None, timeout=8000)

        assert w.env_inputs["load_inc"].text() == "25"
        meta = json.loads(
            (run_root / w.current_run_id / "run_meta.json").read_text())
        assert meta["envelope"]["load"] == [0, 40, 25]
    finally:
        w.close()


def test_invalid_form_target_is_stored_empty(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(ImportPreviewDialog, "exec", accept_dialog)
    run_root = tmp_path / "runs"
    w = MainWindow(run_root)
    qtbot.addWidget(w)
    try:
        w.sg_inputs[0].setText("")  # import must not require a target
        result = load_matrix_file(write_import_file(tmp_path))
        with qtbot.waitSignal(w.worker.matrix_adopted, timeout=8000):
            w._on_import_ready(result)
        qtbot.waitUntil(lambda: w.current_run_id is not None, timeout=8000)

        meta = json.loads(
            (run_root / w.current_run_id / "run_meta.json").read_text())
        assert meta["target"] == []
    finally:
        w.close()
