# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""Matrix import from CSV/XLSX — pure parsing, validation, envelope derivation.

One general import path: any file carrying angle, load, SG1..SG10 columns
qualifies, which makes AutoFork's own exports round-trip automatically. Values
are stored exactly as read — jitter and irregular grids produce warnings, never
silent modification (an explicit user decision, 2026-08-10 design). No Qt here:
the worker calls this off-thread and the preview dialog renders the result.

Two layouts. `layout="sg"` (the default, and what the desktop app uses) is the
contract above. `layout="auto"` (the library) also accepts bench exports whose
strain columns are named per gauge — `la1_max, la1_min, ...` — in any number,
with `load_angle` / `target_load` standing in for `angle` / `load`. In such a
file a gauge column that some rows lack is dropped, with a warning naming it,
so a model only ever trains on gauges every row has. A file with all of
SG1..SG10 is read exactly as under "sg", empty cells an error included.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from autofork.core.envelope import Envelope, LOW_ROW_ADVISORY
from autofork.core.matrix import SG_COLUMNS
from autofork.core.model import MIN_TEST_LEVELS

REQUIRED_COLUMNS = ["angle", "load", *SG_COLUMNS]
# Bench exports name the two settings after what they set. The exact name wins;
# an alias is consulted only when the exact name is absent.
COLUMN_ALIASES = {"angle": ("load_angle",), "load": ("target_load",)}
# A strain column under layout="auto": letters, a gauge number, and optionally
# which extreme of the cycle it holds ("la3_min", "SG7").
FEATURE_PATTERN = re.compile(r"^[a-z]+\d+(_(max|min))?$")
# One feature cannot place a point on two axes (angle and load).
MIN_FEATURES = 2
LAYOUTS = ("sg", "auto")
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
    features: list[str] = field(default_factory=list)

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
        probe = _match_auto(raw, [])
        if probe is not None:
            issues.append(ImportIssue(
                "error",
                f"this file carries {len(probe[1])} gauge column(s) "
                f"({probe[1][0][0]} … {probe[1][-1][0]}) instead of SG1..SG10 "
                "— that layout is supported by the Python library only for "
                "now (autofork.load_matrix)"))
        return None
    return None if duplicated else found


def _match_auto(
    raw: pd.DataFrame, issues: list[ImportIssue]
) -> tuple[dict[str, str], list[tuple[str, str]]] | None:
    """Find angle, load and the strain columns of a file in any gauge layout.

    Returns ({"angle": label, "load": label}, [(feature name, label), ...]) or
    None when the file cannot be a matrix. A file with all of SG1..SG10 is read
    exactly as layout="sg" reads it: those ten, everything else ignored.
    """
    by_key: dict[str, str] = {}
    clean = True
    for col in raw.columns:
        key = str(col).strip().lower()
        if key in by_key:
            issues.append(ImportIssue(
                "error",
                f"duplicate column '{key}' — found "
                f"'{by_key[key]}' and '{col}'"))
            clean = False
        else:
            by_key[key] = col

    found: dict[str, str] = {}
    claimed = {"index"}
    for name, aliases in COLUMN_ALIASES.items():
        for key in (name, *aliases):
            if key in by_key:
                found[name] = by_key[key]
                claimed.add(key)
                break
    missing = [name for name in COLUMN_ALIASES if name not in found]

    if all(c.lower() in by_key for c in SG_COLUMNS):
        features = [(c, by_key[c.lower()]) for c in SG_COLUMNS]
    else:
        features = [
            (str(label).strip(), label) for key, label in by_key.items()
            if key not in claimed and FEATURE_PATTERN.match(key)
        ]
    claimed |= {name.lower() for name, _ in features}

    headers = ", ".join(str(c).strip() for c in raw.columns)
    if missing:
        wanted = [" or ".join((n, *COLUMN_ALIASES[n])) for n in missing]
        issues.append(ImportIssue(
            "error",
            f"missing required column(s): {', '.join(wanted)} — "
            f"found headers: {headers}"))
        clean = False
    if len(features) < MIN_FEATURES:
        issues.append(ImportIssue(
            "error",
            f"found {len(features)} strain column(s), need at least "
            f"{MIN_FEATURES} — expected SG1..SG10 or one column per gauge "
            f"reading such as la1_max, la1_min — found headers: {headers}"))
        clean = False
    extras = [str(label).strip() for key, label in by_key.items()
              if key not in claimed]
    if extras:
        issues.append(ImportIssue(
            "info",
            f"{len(extras)} extra column(s) ignored: {', '.join(extras)}"))
    return (found, features) if clean else None


def _drop_partial_gauges(
    raw: pd.DataFrame,
    features: list[tuple[str, str]],
    issues: list[ImportIssue],
) -> list[tuple[str, str]]:
    """Keep the strain columns every row has; warn about each one dropped.

    Sets of bench data with different gauge counts share gauge positions, so a
    model may train on their union of rows — but only on the gauges all of
    those rows carry. An empty cell means "this row has no such gauge"; a cell
    holding something that is not a number is still an error, reported later.
    """
    kept = []
    for name, label in features:
        absent = int(raw[label].isna().sum())
        if absent:
            issues.append(ImportIssue(
                "warning",
                f"gauge column {name} dropped — {absent} of {len(raw)} row(s) "
                "have no value for it, and a model uses only the gauges every "
                "row has",
                column=name))
        else:
            kept.append((name, label))
    return kept


def _describe_cell(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "empty cell"
    if pd.isna(value):
        return "empty cell"
    text = str(value)
    return f"'{text[:20]}'" if len(text) > 20 else f"'{text}'"


def _validate_cells(
    raw: pd.DataFrame,
    labels: dict[str, str],
    data: dict[str, np.ndarray],
    issues: list[ImportIssue],
) -> bool:
    """Report every non-finite cell with its spreadsheet row. True if clean."""
    clean = True
    for name, values in data.items():
        bad = np.flatnonzero(~np.isfinite(values))
        for idx in bad:
            clean = False
            row = int(idx) + HEADER_ROWS + 1
            got = _describe_cell(raw[labels[name]].iloc[int(idx)])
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


def load_matrix_file(path: Path, layout: str = "sg") -> ImportResult:
    """Parse one CSV/XLSX file into a matrix (`index, angle, load, <strain>`).

    Never raises for content problems: everything wrong with the file lands in
    `issues`, and any "error" issue makes the result blocking (df stays None).
    `layout` is "sg" (exactly SG1..SG10) or "auto" (any gauge layout, see the
    module docstring).
    """
    path = Path(path)
    issues: list[ImportIssue] = []
    raw = _read_frame(path, issues)
    if raw is None:
        return ImportResult(None, None, issues, filename=path.name)
    return parse_frame(raw, filename=path.name, issues=issues, layout=layout)


def parse_frame(
    raw: pd.DataFrame,
    filename: str = "",
    issues: list[ImportIssue] | None = None,
    layout: str = "sg",
) -> ImportResult:
    """Validate an already-read table against the matrix contract.

    The half of `load_matrix_file` that does not touch the disk, so a caller
    holding a DataFrame (the library's `Matrix.from_dataframe`) gets exactly the
    checks, warnings and envelope guess a file would.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r} — use one of {LAYOUTS}")
    issues = [] if issues is None else issues
    blocked = ImportResult(None, None, issues, filename=filename)
    if layout == "sg":
        found = _match_columns(raw, issues)
        if found is None:
            return blocked
        labels = {name: found[name.lower()] for name in REQUIRED_COLUMNS}
    else:
        matched = _match_auto(raw, issues)
        if matched is None:
            return blocked
        settings, features = matched
        # A complete SG1..SG10 file keeps its old contract: an empty cell there
        # is an error, as it is under layout="sg".
        if len(raw) and [name for name, _ in features] != SG_COLUMNS:
            features = _drop_partial_gauges(raw, features, issues)
            if len(features) < MIN_FEATURES:
                issues.append(ImportIssue(
                    "error",
                    f"only {len(features)} gauge column(s) have a value in "
                    f"every row — a model needs at least {MIN_FEATURES}"))
                return blocked
        labels = {**settings, **dict(features)}
    if len(raw) == 0:
        issues.append(ImportIssue("error", "file has no data rows"))
        return blocked

    data: dict[str, np.ndarray] = {}
    for name, label in labels.items():
        data[name] = pd.to_numeric(
            raw[label], errors="coerce").to_numpy(dtype=float)
    if not _validate_cells(raw, labels, data, issues):
        return blocked

    names = [n for n in labels if n not in ("angle", "load")]
    df = pd.DataFrame({"index": np.arange(len(raw)), **data},
                      columns=["index", "angle", "load", *names])
    n_angle = len(np.unique(df["angle"].to_numpy()))
    n_load = len(np.unique(df["load"].to_numpy()))
    _collect_advisories(df, n_angle, issues)
    return ImportResult(
        df, derive_envelope(df), issues,
        filename=filename, n_angle_levels=n_angle, n_load_levels=n_load,
        features=names,
    )
