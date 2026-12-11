# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""validate_matrix — the checks load_matrix runs, returned instead of raised."""
import pandas as pd
import pytest

import autofork


def bench_df(angles=(-6, 0, 6, 12, 18), loads=(10, 20, 30, 40, 50)):
    rows = []
    i = 0
    for a in angles:
        for l in loads:
            rows.append([a, l, 50.0 + i, -40.0 - i, 80.0 + 2 * i, -10.0 - i])
            i += 1
    return pd.DataFrame(rows, columns=[
        "load_angle", "target_load", "la1_max", "la1_min", "la2_max", "la2_min"])


def test_clean_data_is_ok_and_says_what_would_load():
    report = autofork.validate_matrix(bench_df())

    assert report.ok
    assert report.errors == () and report.warnings == ()
    assert report.rows == 25
    assert report.features == ("la1_max", "la1_min", "la2_max", "la2_min")
    assert "valid" in report.summary() and "25 rows" in report.summary()


def test_broken_file_is_reported_not_raised(tmp_path):
    df = bench_df()
    df.loc[2, "target_load"] = -10.0
    df.loc[7, ["la1_max", "la1_min"]] = [1.0, 5.0]
    path = tmp_path / "bench.csv"
    df.to_csv(path, index=False)

    report = autofork.validate_matrix(path)

    assert not report.ok
    assert report.rows == 0 and report.features == ()
    assert [(i.check, i.row, i.column) for i in report.errors] == [
        ("negative_load", 4, "load"),
        ("max_below_min", 9, "la1_max"),
    ]
    summary = report.summary()
    assert "bench.csv: refused — 2 error(s)" in summary
    assert "row 4" in summary and "row 9" in summary


def test_load_matrix_refuses_what_the_report_refuses(tmp_path):
    df = bench_df()
    df.loc[2, "target_load"] = -10.0
    path = tmp_path / "bench.csv"
    df.to_csv(path, index=False)

    report = autofork.validate_matrix(path)
    with pytest.raises(autofork.MatrixError) as caught:
        autofork.load_matrix(path)

    assert [i.check for i in caught.value.issues] == [
        i.check for i in report.errors]
    assert "cannot be negative" in str(caught.value)


def test_warnings_do_not_refuse_and_reach_the_matrix():
    df = bench_df()
    df.loc[11, "la2_max"] = 50000.0

    report = autofork.validate_matrix(df)
    matrix = autofork.Matrix.from_dataframe(df, source="measured")

    assert report.ok
    assert [w.check for w in report.warnings] == ["outlier"]
    assert matrix.warnings == tuple(w.message for w in report.warnings)


def test_missing_file_is_a_finding_too(tmp_path):
    report = autofork.validate_matrix(tmp_path / "absent.csv")

    assert not report.ok
    assert report.errors[0].check == "unreadable"


def test_report_types_are_exported():
    assert isinstance(autofork.validate_matrix(bench_df()),
                      autofork.ValidationReport)
    assert autofork.ImportIssue("error", "x").check == ""
