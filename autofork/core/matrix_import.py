# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Matrix import from CSV/XLSX — pure parsing, validation, envelope derivation.

One general import path: any file carrying angle, load, SG1..SG10 columns
qualifies, which makes AutoFork's own exports round-trip automatically. Values
are stored exactly as read — jitter and irregular grids produce warnings, never
silent modification (an explicit user decision, 2026-08-10 design). No Qt here:
the worker calls this off-thread and the preview dialog renders the result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from autofork.core.envelope import Envelope, LOW_ROW_ADVISORY
from autofork.core.matrix import MATRIX_COLUMNS, SG_COLUMNS
from autofork.core.model import MIN_TEST_LEVELS

REQUIRED_COLUMNS = ["angle", "load", *SG_COLUMNS]
# Mirrors workers/training_worker.MIN_ROWS. Core must not import a Qt module,
# so the value is pinned here and a test asserts the two stay equal.
MIN_TRAIN_ROWS = 10
# Below 2 * MIN_TEST_LEVELS distinct angle levels, split_matrix falls back to
# the random row split (too few levels to hold two out and keep two).
MIN_GROUPED_LEVELS = 2 * MIN_TEST_LEVELS
# Spacing spread beyond this fraction of the median spacing marks the derived
# increment as a guess (a missing grid node, not float drift).
SPACING_REL_TOL = 0.01
# Spreadsheet rows as the engineer sees them: header is row 1, data starts at 2.
HEADER_ROWS = 1
# A gap wider than this fraction of the axis span separates two clusters. The
# clustering exists ONLY to place the increment guess: jittered duplicates
# (gap ~0.04 on a 120-degree span) merge, genuinely distinct levels 1 degree
# apart (gap 1 > 0.6) stay separate. Stored values are never touched.
CLUSTER_REL_TOL = 0.005
# The increment guess on an axis with fewer than two clusters (a single
# level): any positive value yields that one-point axis, and the engineer can
# correct it in the preview.
SINGLE_LEVEL_INC = 1.0


@dataclass
class ImportIssue:
    kind: str  # "error" | "warning" | "info"
    message: str
    row: int | None = None  # spreadsheet row (header = 1)
    column: str | None = None


@dataclass
class ImportResult:
    df: pd.DataFrame | None
    envelope_guess: Envelope | None
    issues: list[ImportIssue] = field(default_factory=list)
    filename: str = ""
    n_angle_levels: int = 0
    n_load_levels: int = 0

    def _of_kind(self, kind: str) -> list[ImportIssue]:
        return [i for i in self.issues if i.kind == kind]

    @property
    def errors(self) -> list[ImportIssue]:
        return self._of_kind("error")

    @property
    def warnings(self) -> list[ImportIssue]:
        return self._of_kind("warning")

    @property
    def infos(self) -> list[ImportIssue]:
        return self._of_kind("info")


def _read_frame(path: Path, issues: list[ImportIssue]) -> pd.DataFrame | None:
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix == ".xlsx":
            with pd.ExcelFile(path) as workbook:
                names = workbook.sheet_names
                frame = workbook.parse(names[0])
            if len(names) > 1:
                issues.append(ImportIssue(
                    "info",
                    f"workbook has {len(names)} sheets — imported the first "
                    f"('{names[0]}')"))
            return frame
        issues.append(ImportIssue(
            "error", f"unsupported file type '{suffix}' — use .csv or .xlsx"))
    except Exception as exc:  # noqa: BLE001 - any parse failure is one report
        issues.append(ImportIssue("error", f"file cannot be read: {exc}"))
    return None


def _match_columns(
    raw: pd.DataFrame, issues: list[ImportIssue]
) -> dict[str, str] | None:
    """Map contract name -> actual column label, case-insensitive, trimmed."""
    wanted = {c.lower() for c in REQUIRED_COLUMNS} | {"index"}
    found: dict[str, str] = {}
    extras: list[str] = []
    duplicated = False
    for col in raw.columns:
        key = str(col).strip().lower()
        if key in wanted:
            if key in found:
                issues.append(ImportIssue(
                    "error",
                    f"duplicate column '{key}' — found "
                    f"'{found[key]}' and '{col}'"))
                duplicated = True
            else:
                found[key] = col
        else:
            extras.append(str(col).strip())
    if extras:
        issues.append(ImportIssue(
            "info",
            f"{len(extras)} extra column(s) ignored: {', '.join(extras)}"))
    missing = [c for c in REQUIRED_COLUMNS if c.lower() not in found]
    if missing:
        headers = ", ".join(str(c).strip() for c in raw.columns)
        issues.append(ImportIssue(
            "error",
            f"missing required column(s): {', '.join(missing)} — "
            f"found headers: {headers}"))
        return None
    return None if duplicated else found


def _describe_cell(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "empty cell"
    if pd.isna(value):
        return "empty cell"
    text = str(value)
    return f"'{text[:20]}'" if len(text) > 20 else f"'{text}'"


def _validate_cells(
    raw: pd.DataFrame,
    found: dict[str, str],
    data: dict[str, np.ndarray],
    issues: list[ImportIssue],
) -> bool:
    """Report every non-finite cell with its spreadsheet row. True if clean."""
    clean = True
    for name in REQUIRED_COLUMNS:
        values = data[name]
        bad = np.flatnonzero(~np.isfinite(values))
        for idx in bad:
            clean = False
            row = int(idx) + HEADER_ROWS + 1
            got = _describe_cell(raw[found[name.lower()]].iloc[int(idx)])
            issues.append(ImportIssue(
                "error",
                f"row {row}, column {name}: must be a finite number "
                f"(got {got})",
                row=row, column=name))
    return clean


def _cluster_centres(values: np.ndarray) -> list[float]:
    """Sorted unique values grouped by gap; each centre is its cluster mean."""
    uniq = np.unique(values)
    if uniq.size == 0:
        return []
    tol = float(uniq[-1] - uniq[0]) * CLUSTER_REL_TOL
    clusters: list[list[float]] = [[float(uniq[0])]]
    for v in uniq[1:]:
        if float(v) - clusters[-1][-1] > tol:
            clusters.append([float(v)])
        else:
            clusters[-1].append(float(v))
    return [float(np.mean(c)) for c in clusters]


def _guess_inc(centres: list[float]) -> float:
    if len(centres) < 2:
        return SINGLE_LEVEL_INC
    return float(np.median(np.diff(centres)))


def derive_envelope(df: pd.DataFrame) -> Envelope:
    """Envelope guess: exact data extremes, cluster-based increment guess."""
    angle = df["angle"].to_numpy(dtype=float)
    load = df["load"].to_numpy(dtype=float)
    return Envelope(
        angle_min=float(angle.min()), angle_max=float(angle.max()),
        angle_inc=_guess_inc(_cluster_centres(angle)),
        load_min=float(load.min()), load_max=float(load.max()),
        load_inc=_guess_inc(_cluster_centres(load)),
    )


def format_error_report(issues: list[ImportIssue], cap: int = 10) -> str:
    """Join the blocking errors into one message, capped for the dialog."""
    errors = [i for i in issues if i.kind == "error"]
    lines = [i.message for i in errors[:cap]]
    if len(errors) > cap:
        lines.append(f"… and {len(errors) - cap} more")
    return "\n".join(lines)


def _collect_advisories(
    df: pd.DataFrame, n_angle_levels: int, issues: list[ImportIssue]
) -> None:
    """Non-blocking warnings and infos about a successfully parsed matrix."""
    n = len(df)
    if n < MIN_TRAIN_ROWS:
        issues.append(ImportIssue(
            "warning",
            f"only {n} rows — training needs at least {MIN_TRAIN_ROWS}"))
    elif n < LOW_ROW_ADVISORY:
        issues.append(ImportIssue("warning", f"{n} rows is few for training"))
    if n_angle_levels < MIN_GROUPED_LEVELS:
        issues.append(ImportIssue(
            "warning",
            f"only {n_angle_levels} distinct angle levels — evaluation falls "
            "back to a random row split"))
    elif n_angle_levels > n / 2:
        issues.append(ImportIssue(
            "warning",
            f"{n_angle_levels} distinct angle values in {n} rows look like "
            "jitter — grouped evaluation degenerates toward a random split"))
    for axis in ("angle", "load"):
        spacings = np.diff(_cluster_centres(df[axis].to_numpy(dtype=float)))
        if len(spacings) >= 2 and (
            spacings.max() - spacings.min()
        ) > SPACING_REL_TOL * float(np.median(spacings)):
            issues.append(ImportIssue(
                "warning",
                f"{axis} level spacing is not uniform — the increment is a "
                "guess, correct it if needed"))
    duplicates = n - len(df.drop_duplicates(subset=["angle", "load"]))
    if duplicates:
        issues.append(ImportIssue(
            "info", f"{duplicates} duplicate (angle, load) row(s) kept"))


def load_matrix_file(path: Path) -> ImportResult:
    """Parse one CSV/XLSX file into the MATRIX_COLUMNS contract.

    Never raises for content problems: everything wrong with the file lands in
    `issues`, and any "error" issue makes the result blocking (df stays None).
    """
    path = Path(path)
    issues: list[ImportIssue] = []
    raw = _read_frame(path, issues)
    if raw is None:
        return ImportResult(None, None, issues, filename=path.name)
    return parse_frame(raw, filename=path.name, issues=issues)


def parse_frame(
    raw: pd.DataFrame,
    filename: str = "",
    issues: list[ImportIssue] | None = None,
) -> ImportResult:
    """Validate an already-read table against the MATRIX_COLUMNS contract.

    The half of `load_matrix_file` that does not touch the disk, so a caller
    holding a DataFrame (the library's `Matrix.from_dataframe`) gets exactly the
    checks, warnings and envelope guess a file would.
    """
    issues = [] if issues is None else issues
    found = _match_columns(raw, issues)
    if found is None:
        return ImportResult(None, None, issues, filename=filename)
    if len(raw) == 0:
        issues.append(ImportIssue("error", "file has no data rows"))
        return ImportResult(None, None, issues, filename=filename)

    data: dict[str, np.ndarray] = {}
    for name in REQUIRED_COLUMNS:
        data[name] = pd.to_numeric(
            raw[found[name.lower()]], errors="coerce").to_numpy(dtype=float)
    if not _validate_cells(raw, found, data, issues):
        return ImportResult(None, None, issues, filename=filename)

    df = pd.DataFrame({"index": np.arange(len(raw)), **data},
                      columns=MATRIX_COLUMNS)
    n_angle = len(np.unique(df["angle"].to_numpy()))
    n_load = len(np.unique(df["load"].to_numpy()))
    _collect_advisories(df, n_angle, issues)
    return ImportResult(
        df, derive_envelope(df), issues,
        filename=filename, n_angle_levels=n_angle, n_load_levels=n_load,
    )
