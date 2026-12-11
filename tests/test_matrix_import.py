# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""core/matrix_import — file parsing, validation, envelope derivation."""
import numpy as np
import pandas as pd
import pytest

from autofork.core.matrix import MATRIX_COLUMNS, SG_COLUMNS
from autofork.core.matrix_import import load_matrix_file, parse_frame


def make_df(angles=(30, 40, 50, 60), loads=(0, 20, 40)):
    """Small factorial matrix with deterministic SG values."""
    rows = []
    i = 0
    for a in angles:
        for l in loads:
            rows.append([i, a, l, *[100.0 + i + k / 10 for k in range(10)]])
            i += 1
    return pd.DataFrame(rows, columns=MATRIX_COLUMNS)


# ---- parsing happy path -------------------------------------------------


def test_round_trip_csv(tmp_path):
    df = make_df()
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.errors == []
    assert list(result.df.columns) == MATRIX_COLUMNS
    assert np.allclose(result.df[["angle", "load", *SG_COLUMNS]].to_numpy(),
                       df[["angle", "load", *SG_COLUMNS]].to_numpy())
    assert result.filename == "matrix.csv"


def test_round_trip_xlsx(tmp_path):
    df = make_df()
    path = tmp_path / "matrix.xlsx"
    df.to_excel(path, index=False)

    result = load_matrix_file(path)

    assert result.errors == []
    assert np.allclose(result.df[["angle", "load", *SG_COLUMNS]].to_numpy(),
                       df[["angle", "load", *SG_COLUMNS]].to_numpy())


def test_headers_match_case_insensitive_and_trimmed(tmp_path):
    df = make_df()
    df.columns = ["Index", " Angle", "LOAD ", *[f" sg{k} " for k in range(1, 11)]]
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.errors == []
    assert list(result.df.columns) == MATRIX_COLUMNS


def test_index_column_is_regenerated(tmp_path):
    df = make_df(angles=(30, 40), loads=(0,))
    df["index"] = [7, 9]
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert list(result.df["index"]) == [0, 1]


def test_missing_index_column_is_fine(tmp_path):
    df = make_df(angles=(30, 40), loads=(0,)).drop(columns=["index"])
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.errors == []
    assert list(result.df["index"]) == [0, 1]


def test_extra_columns_ignored_and_reported(tmp_path):
    df = make_df(angles=(30, 40), loads=(0,))
    df["timestamp"] = ["a", "b"]
    df["operator"] = ["x", "y"]
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.errors == []
    assert list(result.df.columns) == MATRIX_COLUMNS
    infos = " | ".join(i.message for i in result.infos)
    assert "timestamp" in infos and "operator" in infos


def test_level_counts_are_raw_distinct_values(tmp_path):
    df = make_df(angles=(30, 40, 50, 60), loads=(0, 20, 40))
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.n_angle_levels == 4
    assert result.n_load_levels == 3


# ---- blocking errors ----------------------------------------------------


def test_missing_columns_block_and_name_themselves(tmp_path):
    df = make_df().drop(columns=["SG10", "load"])
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.df is None
    joined = " | ".join(e.message for e in result.errors)
    assert "SG10" in joined and "load" in joined
    # The engineer sees what WAS found, to spot a naming problem.
    assert "SG9" in joined


def test_text_cell_blocks_with_spreadsheet_row_and_column(tmp_path):
    df = make_df(angles=(30, 40), loads=(0, 20))
    df["SG3"] = df["SG3"].astype(object)
    df.loc[1, "SG3"] = "abc"
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.df is None
    assert len(result.errors) == 1
    err = result.errors[0]
    # df row 1 = spreadsheet row 3 (header is row 1).
    assert err.row == 3
    assert err.column == "SG3"
    assert "SG3" in err.message


def test_empty_cell_blocks(tmp_path):
    df = make_df(angles=(30, 40), loads=(0, 20))
    df.loc[0, "load"] = np.nan
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.df is None
    assert result.errors[0].row == 2
    assert result.errors[0].column == "load"


def test_inf_cell_blocks(tmp_path):
    df = make_df(angles=(30, 40), loads=(0, 20))
    df.loc[2, "SG1"] = np.inf
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.df is None
    assert result.errors[0].row == 4
    assert result.errors[0].column == "SG1"


def test_multiple_bad_cells_collect_in_one_pass(tmp_path):
    df = make_df(angles=(30, 40), loads=(0, 20))
    df["SG2"] = df["SG2"].astype(object)
    df.loc[0, "SG2"] = "x"
    df.loc[3, "SG2"] = ""
    df.loc[1, "angle"] = np.nan
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert len(result.errors) == 3


def test_empty_file_blocks(tmp_path):
    path = tmp_path / "matrix.csv"
    path.write_text("", encoding="utf-8")

    result = load_matrix_file(path)

    assert result.df is None
    assert result.errors


def test_header_only_file_blocks(tmp_path):
    path = tmp_path / "matrix.csv"
    path.write_text(",".join(MATRIX_COLUMNS) + "\n", encoding="utf-8")

    result = load_matrix_file(path)

    assert result.df is None
    assert any("no data rows" in e.message for e in result.errors)


def test_duplicate_required_column_blocks(tmp_path):
    path = tmp_path / "matrix.csv"
    headers = ["angle", "Angle ", "load", *SG_COLUMNS]
    row = ["30", "30", "0", *["1.0"] * 10]
    path.write_text(
        ",".join(headers) + "\n" + ",".join(row) + "\n", encoding="utf-8")

    result = load_matrix_file(path)

    assert result.df is None
    assert any("duplicate" in e.message.lower() for e in result.errors)


def test_unsupported_extension_blocks(tmp_path):
    path = tmp_path / "matrix.txt"
    path.write_text("angle,load\n", encoding="utf-8")

    result = load_matrix_file(path)

    assert result.df is None
    assert any(".txt" in e.message for e in result.errors)


def test_format_error_report_caps_at_ten_lines(tmp_path):
    from autofork.core.matrix_import import ImportIssue, format_error_report

    issues = [ImportIssue("error", f"bad cell {n}") for n in range(14)]
    report = format_error_report(issues)

    lines = report.splitlines()
    assert len(lines) == 11
    assert "4 more" in lines[-1]


def test_format_error_report_short_list_has_no_tail(tmp_path):
    from autofork.core.matrix_import import ImportIssue, format_error_report

    issues = [ImportIssue("error", "bad"), ImportIssue("warning", "meh")]
    report = format_error_report(issues)

    assert report == "bad"


# ---- envelope derivation ------------------------------------------------


def test_clean_grid_derives_exact_envelope(tmp_path):
    df = make_df(angles=(30, 40, 50, 60), loads=(0, 20, 40))
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    env = load_matrix_file(path).envelope_guess

    assert (env.angle_min, env.angle_max, env.angle_inc) == (30, 60, 10)
    assert (env.load_min, env.load_max, env.load_inc) == (0, 40, 20)
    env.validate()


def test_jittered_grid_guesses_inc_from_cluster_centres(tmp_path):
    offsets = (0.02, -0.02, 0.01)
    rows = []
    i = 0
    for level in range(30, 151, 10):
        for load in (0, 50, 100):
            rows.append([i, level + offsets[i % 3], load,
                         *[100.0 + i + k for k in range(10)]])
            i += 1
    df = pd.DataFrame(rows, columns=MATRIX_COLUMNS)
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)
    env = result.envelope_guess

    # Raw extremes, not cluster centres.
    assert env.angle_min == pytest.approx(df["angle"].min())
    assert env.angle_max == pytest.approx(df["angle"].max())
    # The guess tracks the intended 10-degree grid, not the 0.04 jitter.
    assert env.angle_inc == pytest.approx(10, abs=0.05)
    env.validate()


def test_missing_node_inc_is_median_spacing(tmp_path):
    df = make_df(angles=(30, 40, 60, 70), loads=(0, 20))
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    env = load_matrix_file(path).envelope_guess

    assert env.angle_inc == 10


def test_single_level_axis_gets_placeholder_inc(tmp_path):
    df = make_df(angles=(30, 40, 50, 60), loads=(50,))
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    env = load_matrix_file(path).envelope_guess

    assert env.load_min == 50 and env.load_max == 50
    assert env.load_inc == 1.0
    env.validate()


def test_blocking_result_has_no_envelope(tmp_path):
    df = make_df().drop(columns=["SG10"])
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    assert load_matrix_file(path).envelope_guess is None


# ---- warnings and infos -------------------------------------------------


def test_clean_large_grid_has_no_warnings(tmp_path):
    df = make_df(angles=(30, 40, 50, 60, 70), loads=(0, 20, 40, 60, 80, 100))
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    assert load_matrix_file(path).warnings == []


def test_warns_when_training_would_refuse(tmp_path):
    df = make_df(angles=(30, 40), loads=(0,))  # 2 rows < MIN_ROWS
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    warnings = " | ".join(w.message for w in load_matrix_file(path).warnings)
    assert "training needs at least" in warnings


def test_warns_few_rows_advisory_between_10_and_24(tmp_path):
    df = make_df(angles=(30, 40, 50, 60), loads=(0, 20, 40))  # 12 rows
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    warnings = [w.message for w in load_matrix_file(path).warnings]
    assert any("few for training" in w for w in warnings)
    assert not any("training needs at least" in w for w in warnings)


def test_warns_below_four_angle_levels(tmp_path):
    df = make_df(angles=(30, 40, 50),
                 loads=(0, 10, 20, 30, 40, 50, 60, 70, 80, 90))  # 30 rows
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    warnings = " | ".join(w.message for w in load_matrix_file(path).warnings)
    assert "random row split" in warnings


def test_warns_jitter_pathology_when_levels_exceed_half_the_rows(tmp_path):
    rows = []
    for i in range(30):
        rows.append([i, 30 + i * 1.7, (0 if i % 2 else 50),
                     *[100.0 + i + k for k in range(10)]])
    df = pd.DataFrame(rows, columns=MATRIX_COLUMNS)
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    warnings = " | ".join(w.message for w in load_matrix_file(path).warnings)
    assert "jitter" in warnings


def test_warns_non_uniform_spacing_marks_inc_a_guess(tmp_path):
    df = make_df(angles=(30, 40, 60, 70),
                 loads=(0, 10, 20, 30, 40, 50, 60, 70))  # 32 rows
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    warnings = " | ".join(w.message for w in load_matrix_file(path).warnings)
    assert "increment is a guess" in warnings


def test_duplicate_angle_load_rows_are_counted_as_info(tmp_path):
    df = make_df(angles=(30, 40, 50, 60), loads=(0, 20, 40))
    # The same two settings measured again: same angle and load, new strain.
    again = df.iloc[[0, 1]].copy()
    again[SG_COLUMNS] += 0.5
    df = pd.concat([df, again], ignore_index=True)
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.errors == []
    infos = " | ".join(i.message for i in result.infos)
    assert "duplicate" in infos and "2" in infos


def test_multi_sheet_workbook_reports_first_sheet_info(tmp_path):
    path = tmp_path / "matrix.xlsx"
    with pd.ExcelWriter(path) as writer:
        make_df().to_excel(writer, sheet_name="sweep", index=False)
        pd.DataFrame({"notes": ["x"]}).to_excel(
            writer, sheet_name="notes", index=False)

    result = load_matrix_file(path)

    assert result.errors == []
    assert len(result.df) == 12
    infos = " | ".join(i.message for i in result.infos)
    assert "sweep" in infos and "2" in infos


def test_min_rows_constant_mirrors_training_worker():
    from autofork.core.matrix_import import MIN_TRAIN_ROWS
    from autofork.workers.training_worker import MIN_ROWS

    assert MIN_TRAIN_ROWS == MIN_ROWS


# ---- content rules: certainly wrong, so they block -----------------------


def bench_df(angles=(-6, 0, 6, 12), loads=(10, 20, 30)):
    """A bench-layout matrix: two gauges, a cycle max and min each."""
    rows = []
    i = 0
    for a in angles:
        for l in loads:
            rows.append([a, l, 50.0 + i, -40.0 - i, 80.0 + 2 * i, -10.0 - i])
            i += 1
    return pd.DataFrame(rows, columns=[
        "load_angle", "target_load", "la1_max", "la1_min", "la2_max", "la2_min"])


def checks(result, kind="error"):
    return [i.check for i in result.issues if i.kind == kind]


def test_clean_grid_passes_every_new_check(tmp_path):
    path = tmp_path / "matrix.csv"
    make_df(angles=(30, 40, 50, 60, 70), loads=(0, 10, 20, 30, 40)).to_csv(
        path, index=False)

    result = load_matrix_file(path)

    assert result.errors == []
    assert result.warnings == []


def test_negative_load_blocks_with_row_and_column(tmp_path):
    df = make_df()
    df.loc[4, "load"] = -5.0
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.df is None
    issue = result.errors[0]
    assert (issue.check, issue.row, issue.column) == ("negative_load", 6, "load")
    assert "cannot be negative" in issue.message


def test_negative_angle_is_allowed():
    result = parse_frame(bench_df(), layout="auto")

    assert result.errors == []


def test_exact_duplicate_row_blocks_naming_both_rows(tmp_path):
    df = make_df()
    df = pd.concat([df, df.iloc[[2]]], ignore_index=True)
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert checks(result) == ["duplicate_row"]
    assert result.errors[0].row == 14
    assert "row 14 repeats row 4" in result.errors[0].message


def test_cycle_max_below_min_blocks():
    df = bench_df()
    df.loc[3, ["la2_max", "la2_min"]] = [1.0, 5.0]

    result = parse_frame(df, layout="auto")

    assert checks(result) == ["max_below_min"]
    issue = result.errors[0]
    assert (issue.row, issue.column) == (5, "la2_max")
    assert "la2_min" in issue.message


def test_constant_strain_column_blocks(tmp_path):
    df = make_df()
    df["SG7"] = 250.0
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert checks(result) == ["constant_column"]
    assert result.errors[0].column == "SG7"


def test_exactly_repeated_header_blocks(tmp_path):
    path = tmp_path / "matrix.csv"
    lines = make_df().to_csv(index=False).splitlines()
    lines[0] = lines[0].replace("SG2", "SG1")  # two columns both named SG1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = load_matrix_file(path)

    assert "duplicate_column" in checks(result)


def test_empty_file_has_its_own_message(tmp_path):
    path = tmp_path / "matrix.csv"
    path.write_text("", encoding="utf-8")

    result = load_matrix_file(path)

    assert checks(result) == ["empty_file"]
    assert "file is empty" in result.errors[0].message


def test_semicolon_file_is_diagnosed_as_such(tmp_path):
    path = tmp_path / "matrix.csv"
    make_df().to_csv(path, index=False, sep=";", decimal=",")

    result = load_matrix_file(path)

    assert checks(result) == ["separator"]
    assert "';'" in result.errors[0].message


def test_decimal_comma_cell_is_named(tmp_path):
    df = make_df().astype(object)
    df.loc[1, "SG3"] = "101,5"
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert checks(result) == ["not_a_number"]
    assert "decimal separator" in result.errors[0].message


def test_empty_row_in_the_middle_is_one_error_with_true_row_numbers(tmp_path):
    path = tmp_path / "matrix.csv"
    lines = make_df().to_csv(index=False).splitlines()
    lines.insert(3, "")              # a blank line where row 4 should be
    lines[6] = lines[6].replace("104.5", "oops")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = load_matrix_file(path)

    assert checks(result) == ["empty_row", "not_a_number"]
    assert result.errors[0].row == 4
    # The blank line is counted, so the bad cell keeps its spreadsheet row.
    assert result.errors[1].row == 7


def test_trailing_empty_rows_are_dropped_silently(tmp_path):
    path = tmp_path / "matrix.csv"
    lines = make_df().to_csv(index=False).splitlines()
    lines += ["", "," * 12]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = load_matrix_file(path)

    assert result.errors == []
    assert len(result.df) == 12


def test_empty_row_in_bench_layout_does_not_drop_every_gauge():
    df = bench_df()
    df.loc[5] = np.nan

    result = parse_frame(df, layout="auto")

    assert checks(result) == ["empty_row"]
    assert checks(result, "warning") == []


# ---- content advisories: unusual, so they only warn ----------------------


def test_outlier_warns_and_still_loads(tmp_path):
    df = make_df(angles=(30, 40, 50, 60, 70), loads=(0, 10, 20, 30, 40))
    df.loc[7, "SG4"] = 9000.0
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.errors == []
    warning = [w for w in result.warnings if w.check == "outlier"][0]
    assert (warning.column, warning.row) == ("SG4", 9)


def test_incomplete_grid_warns_with_the_missing_point(tmp_path):
    df = make_df(angles=(30, 40, 50, 60, 70), loads=(0, 10, 20, 30, 40))
    df = df[~((df["angle"] == 50) & (df["load"] == 20))]
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.errors == []
    warning = [w for w in result.warnings if w.check == "incomplete_grid"][0]
    assert "1 of 25" in warning.message
    assert "angle 50, load 20" in warning.message


def test_every_issue_carries_a_check_code(tmp_path):
    df = make_df(angles=(30, 40), loads=(0, 20))        # few rows, few levels
    df["extra"] = 1
    path = tmp_path / "matrix.csv"
    df.to_csv(path, index=False)

    result = load_matrix_file(path)

    assert result.issues and all(i.check for i in result.issues)
