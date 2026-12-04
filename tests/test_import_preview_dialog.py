# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""ImportPreviewDialog — editable derived envelope, issues, accept/cancel."""
import pandas as pd
import pytest
from PySide6.QtWidgets import QDialog, QLabel

from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.matrix_import import ImportIssue, load_matrix_file
from autofork.ui.widgets.import_preview_dialog import ImportPreviewDialog


def result_from(tmp_path, angles=(30, 40, 50, 60), loads=(0, 20, 40)):
    rows = []
    i = 0
    for a in angles:
        for l in loads:
            rows.append([i, a, l, *[100.0 + i] * 10])
            i += 1
    path = tmp_path / "bench.csv"
    pd.DataFrame(rows, columns=MATRIX_COLUMNS).to_csv(path, index=False)
    return load_matrix_file(path)


def test_prefills_envelope_fields_from_the_guess(qtbot, tmp_path):
    dialog = ImportPreviewDialog(result_from(tmp_path))
    qtbot.addWidget(dialog)

    texts = {k: e.text() for k, e in dialog.env_inputs.items()}
    assert texts == {
        "angle_min": "30", "angle_max": "60", "angle_inc": "10",
        "load_min": "0", "load_max": "40", "load_inc": "20",
    }


def test_header_shows_file_rows_and_levels(qtbot, tmp_path):
    dialog = ImportPreviewDialog(result_from(tmp_path))
    qtbot.addWidget(dialog)

    assert "bench.csv" in dialog.file_label.text()
    summary = dialog.summary_label.text()
    assert "12 rows" in summary
    assert "4 angle" in summary and "3 load" in summary


def test_issues_are_rendered(qtbot, tmp_path):
    result = result_from(tmp_path)
    result.issues.append(ImportIssue("warning", "spacing is a guess"))
    result.issues.append(ImportIssue("info", "2 extra columns ignored"))
    dialog = ImportPreviewDialog(result)
    qtbot.addWidget(dialog)

    labels = " | ".join(l.text() for l in dialog.findChildren(QLabel))
    assert "spacing is a guess" in labels
    assert "2 extra columns ignored" in labels


def test_accept_returns_the_edited_envelope(qtbot, tmp_path):
    dialog = ImportPreviewDialog(result_from(tmp_path))
    qtbot.addWidget(dialog)

    dialog.env_inputs["load_inc"].setText("25")
    dialog.btn_import.click()

    assert dialog.result() == QDialog.Accepted
    env = dialog.envelope()
    assert env.load_inc == 25
    assert env.angle_min == 30


def test_invalid_envelope_keeps_the_dialog_open(qtbot, tmp_path):
    dialog = ImportPreviewDialog(result_from(tmp_path))
    qtbot.addWidget(dialog)

    dialog.env_inputs["angle_inc"].setText("0")
    dialog.btn_import.click()

    assert dialog.result() != QDialog.Accepted
    assert dialog.error_label.isVisibleTo(dialog)
    assert "increment" in dialog.error_label.text()


def test_non_numeric_envelope_field_is_reported_inline(qtbot, tmp_path):
    dialog = ImportPreviewDialog(result_from(tmp_path))
    qtbot.addWidget(dialog)

    dialog.env_inputs["load_max"].setText("abc")
    dialog.btn_import.click()

    assert dialog.result() != QDialog.Accepted
    assert "load_max" in dialog.error_label.text()


def test_cancel_rejects(qtbot, tmp_path):
    dialog = ImportPreviewDialog(result_from(tmp_path))
    qtbot.addWidget(dialog)

    dialog.btn_cancel.click()

    assert dialog.result() == QDialog.Rejected
