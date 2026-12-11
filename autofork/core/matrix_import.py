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

Validation runs in three passes, each needing the one before: structure (the
file reads, the columns are there, none twice), cells (every one a finite
number, no empty row), then content (`_check_content`: rules a table of clean
numbers can still break). What is certainly wrong blocks; what is only unusual
(`_collect_advisories`) warns. Every issue carries a stable `check` code.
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
# A strain value further than this many robust standard deviations from its
# column's median is flagged. The scale is the column's own MAD, so the
# threshold follows each gauge's spread instead of being a fixed microstrain
# figure; a warning only, because strain legitimately swings with load.
OUTLIER_MADS = 6.0
# MAD -> standard deviation for normally distributed data.
MAD_TO_SIGMA = 1.4826
# How many example rows or grid points one advisory names before it stops.
EXAMPLES = 3
# pandas renames a repeated header "SG1" to "SG1.1" before anyone sees it.
MANGLED_HEADER = re.compile(r"^(.*)\.(\d+)$")
# "1,5": a number written with a decimal comma, which reads as text.
DECIMAL_COMMA = re.compile(r"^[+-]?\d+,\d+$")


@dataclass
class ImportIssue:
    """One finding about a file or table.

    Attributes:
        kind: ``"error"`` (the data is refused), ``"warning"`` (loaded, worth
            a look) or ``"info"``.
        message: The finding in words, naming the row and column it concerns.
        row: Spreadsheet row, counting the header as row 1; ``None`` when the
            finding is about a column or the whole file.
        column: The column concerned, or ``None``.
        check: A stable name for the rule that fired, such as
            ``"negative_load"`` or ``"outlier"``.
    """

    kind: str  # "error" | "warning" | "info"
    message: str
    row: int | None = None  # spreadsheet row (header = 1)
    column: str | None = None
    # A stable name for the rule that fired ("negative_load", "outlier", ...),
    # so a caller can filter findings without matching on message text.
    check: str = ""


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
            # Blank lines are kept (and judged in parse_frame): skipping them
            # here would shift every later row number in a report.
            frame = pd.read_csv(path, skip_blank_lines=False)
            if frame.shape[1] == 1:
                header = str(frame.columns[0])
                for sep, label in ((";", "';'"), ("\t", "tabs")):
                    if sep in header:
                        issues.append(ImportIssue(
                            "error",
                            f"this file separates its columns with {label}, "
                            "not commas — save it as a comma-separated CSV "
                            "with a point as the decimal separator, or as "
                            ".xlsx",
                            check="separator"))
                        return None
            return frame
        if suffix == ".xlsx":
            with pd.ExcelFile(path) as workbook:
                names = workbook.sheet_names
                frame = workbook.parse(names[0])
            if len(names) > 1:
                issues.append(ImportIssue(
                    "info",
                    f"workbook has {len(names)} sheets — imported the first "
                    f"('{names[0]}')", check="first_sheet"))
            return frame
        issues.append(ImportIssue(
            "error", f"unsupported file type '{suffix}' — use .csv or .xlsx",
            check="file_type"))
    except pd.errors.EmptyDataError:
        issues.append(ImportIssue(
            "error", "file is empty — it has no header row and no data",
            check="empty_file"))
    except Exception as exc:  # noqa: BLE001 - any parse failure is one report
        issues.append(ImportIssue(
            "error", f"file cannot be read: {exc}", check="unreadable"))
    return None


def _repeated_headers(
    raw: pd.DataFrame, used: set[str], issues: list[ImportIssue]
) -> bool:
    """Report a used header that appears twice, spelled identically.

    pandas has already renamed the second "SG1" to "SG1.1" by the time a file
    is a DataFrame, so the case-insensitive check never sees the pair and the
    first copy would be read silently. True when one was found.
    """
    labels = {str(col) for col in raw.columns}
    hit = False
    for col in raw.columns:
        mangled = MANGLED_HEADER.match(str(col))
        if not mangled or mangled.group(1) not in labels:
            continue
        base = mangled.group(1)
        if base.strip().lower() in used:
            issues.append(ImportIssue(
                "error",
                f"duplicate column '{base.strip()}' — it appears more than "
                "once, and only one may hold the values",
                column=base.strip(), check="duplicate_column"))
            hit = True
    return hit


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
                    f"'{found[key]}' and '{col}'",
                    check="duplicate_column"))
                duplicated = True
            else:
                found[key] = col
        else:
            extras.append(str(col).strip())
    if extras:
        issues.append(ImportIssue(
            "info",
            f"{len(extras)} extra column(s) ignored: {', '.join(extras)}",
            check="extra_columns"))
    # Before the missing-column report: a header typed twice usually explains
    # the one that is missing.
    if _repeated_headers(raw, wanted, issues):
        duplicated = True
    missing = [c for c in REQUIRED_COLUMNS if c.lower() not in found]
    if missing:
        headers = ", ".join(str(c).strip() for c in raw.columns)
        issues.append(ImportIssue(
            "error",
            f"missing required column(s): {', '.join(missing)} — "
            f"found headers: {headers}", check="missing_column"))
        probe = _match_auto(raw, [])
        if probe is not None:
            issues.append(ImportIssue(
                "error",
                f"this file carries {len(probe[1])} gauge column(s) "
                f"({probe[1][0][0]} … {probe[1][-1][0]}) instead of SG1..SG10 "
                "— that layout is supported by the Python library only for "
                "now (autofork.load_matrix)", check="layout"))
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
                f"'{by_key[key]}' and '{col}'",
                check="duplicate_column"))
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
            f"found headers: {headers}", check="missing_column"))
        clean = False
    if len(features) < MIN_FEATURES:
        issues.append(ImportIssue(
            "error",
            f"found {len(features)} strain column(s), need at least "
            f"{MIN_FEATURES} — expected SG1..SG10 or one column per gauge "
            f"reading such as la1_max, la1_min — found headers: {headers}",
            check="too_few_gauges"))
        clean = False
    if _repeated_headers(raw, claimed, issues):
        clean = False
    extras = [str(label).strip() for key, label in by_key.items()
              if key not in claimed]
    if extras:
        issues.append(ImportIssue(
            "info",
            f"{len(extras)} extra column(s) ignored: {', '.join(extras)}",
            check="extra_columns"))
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
                column=name, check="gauge_dropped"))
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
    skip: np.ndarray | None = None,
) -> bool:
    """Report every non-finite cell with its spreadsheet row. True if clean.

    Rows marked in `skip` (wholly empty, already reported once) are passed over.
    """
    clean = True
    for name, values in data.items():
        wrong = ~np.isfinite(values)
        if skip is not None:
            wrong &= ~skip
        for idx in np.flatnonzero(wrong):
            clean = False
            row = _sheet_row(idx)
            cell = raw[labels[name]].iloc[int(idx)]
            got = _describe_cell(cell)
            hint = ""
            if isinstance(cell, str) and DECIMAL_COMMA.match(cell.strip()):
                hint = " — write the decimal separator as a point, not a comma"
            issues.append(ImportIssue(
                "error",
                f"row {row}, column {name}: must be a finite number "
                f"(got {got}){hint}",
                row=row, column=name, check="not_a_number"))
    return clean


def _sheet_row(position) -> int:
    """Spreadsheet row of a 0-based data position (the header is row 1)."""
    return int(position) + HEADER_ROWS + 1


def _check_content(df: pd.DataFrame, issues: list[ImportIssue]) -> bool:
    """Rules a table of clean numbers can still break. True if it breaks none.

    Each is certainly wrong rather than merely unusual, so each blocks: a
    negative load, a row repeated value for value, a cycle maximum below its
    own minimum, a gauge that never changes.
    """
    before = len(issues)
    features = [c for c in df.columns if c not in ("index", "angle", "load")]

    load = df["load"].to_numpy(dtype=float)
    for idx in np.flatnonzero(load < 0):
        row = _sheet_row(idx)
        issues.append(ImportIssue(
            "error",
            f"row {row}, column load: load cannot be negative "
            f"(got {load[idx]:g})",
            row=row, column="load", check="negative_load"))

    values = df[["angle", "load", *features]].to_numpy(dtype=float)
    first_seen: dict[bytes, int] = {}
    for idx, record in enumerate(values):
        key = (record + 0.0).tobytes()  # + 0.0 folds -0.0 into 0.0
        if key in first_seen:
            row = _sheet_row(idx)
            issues.append(ImportIssue(
                "error",
                f"row {row} repeats row {_sheet_row(first_seen[key])} — every "
                "value is the same; delete one of them",
                row=row, check="duplicate_row"))
        else:
            first_seen[key] = idx

    by_key = {name.lower(): name for name in features}
    for key, high in by_key.items():
        if not key.endswith("_max"):
            continue
        low = by_key.get(key[: -len("_max")] + "_min")
        if low is None:
            continue
        top = df[high].to_numpy(dtype=float)
        bottom = df[low].to_numpy(dtype=float)
        for idx in np.flatnonzero(top < bottom):
            row = _sheet_row(idx)
            issues.append(ImportIssue(
                "error",
                f"row {row}: {high} ({top[idx]:g}) is below {low} "
                f"({bottom[idx]:g}) — a cycle maximum cannot be less than its "
                "minimum",
                row=row, column=high, check="max_below_min"))

    if len(df) > 1:
        for name in features:
            column = df[name].to_numpy(dtype=float)
            if np.ptp(column) == 0:
                issues.append(ImportIssue(
                    "error",
                    f"column {name} holds the same value ({column[0]:g}) in "
                    "every row — a gauge that never changes tells a model "
                    "nothing; check the channel, or remove the column",
                    column=name, check="constant_column"))
    return len(issues) == before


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
    jitter = False
    if n < MIN_TRAIN_ROWS:
        issues.append(ImportIssue(
            "warning",
            f"only {n} rows — training needs at least {MIN_TRAIN_ROWS}",
            check="too_few_rows"))
    elif n < LOW_ROW_ADVISORY:
        issues.append(ImportIssue(
            "warning", f"{n} rows is few for training", check="few_rows"))
    if n_angle_levels < MIN_GROUPED_LEVELS:
        issues.append(ImportIssue(
            "warning",
            f"only {n_angle_levels} distinct angle levels — evaluation falls "
            "back to a random row split", check="few_angle_levels"))
    elif n_angle_levels > n / 2:
        jitter = True
        issues.append(ImportIssue(
            "warning",
            f"{n_angle_levels} distinct angle values in {n} rows look like "
            "jitter — grouped evaluation degenerates toward a random split",
            check="angle_jitter"))
    for axis in ("angle", "load"):
        spacings = np.diff(_cluster_centres(df[axis].to_numpy(dtype=float)))
        if len(spacings) >= 2 and (
            spacings.max() - spacings.min()
        ) > SPACING_REL_TOL * float(np.median(spacings)):
            issues.append(ImportIssue(
                "warning",
                f"{axis} level spacing is not uniform — the increment is a "
                "guess, correct it if needed", check="uneven_spacing"))
    duplicates = n - len(df.drop_duplicates(subset=["angle", "load"]))
    if duplicates:
        issues.append(ImportIssue(
            "info", f"{duplicates} duplicate (angle, load) row(s) kept",
            check="repeated_setting"))
    if not jitter:
        _advise_incomplete_grid(df, issues)
    _advise_outliers(df, issues)


def _nearest(values: np.ndarray, centres: list[float]) -> np.ndarray:
    """Index of the closest centre for each value."""
    grid = np.asarray(centres, dtype=float)
    return np.abs(values[:, None] - grid[None, :]).argmin(axis=1)


def _advise_incomplete_grid(df: pd.DataFrame, issues: list[ImportIssue]) -> None:
    """Warn when some angle x load combination of the levels present has no row."""
    angle = df["angle"].to_numpy(dtype=float)
    load = df["load"].to_numpy(dtype=float)
    angles, loads = _cluster_centres(angle), _cluster_centres(load)
    if len(angles) < 2 or len(loads) < 2:
        return
    filled = np.zeros((len(angles), len(loads)), dtype=bool)
    filled[_nearest(angle, angles), _nearest(load, loads)] = True
    holes = np.argwhere(~filled)
    if len(holes) == 0:
        return
    shown = "; ".join(
        f"angle {angles[a]:g}, load {loads[b]:g}" for a, b in holes[:EXAMPLES])
    more = f"; and {len(holes) - EXAMPLES} more" if len(holes) > EXAMPLES else ""
    issues.append(ImportIssue(
        "warning",
        f"{len(holes)} of {filled.size} angle × load combinations have no row "
        f"({shown}{more}) — the sweep is incomplete there",
        check="incomplete_grid"))


def _advise_outliers(df: pd.DataFrame, issues: list[ImportIssue]) -> None:
    """Warn about strain values far outside their own column's spread."""
    for name in (c for c in df.columns if c not in ("index", "angle", "load")):
        column = df[name].to_numpy(dtype=float)
        centre = float(np.median(column))
        mad = float(np.median(np.abs(column - centre)))
        if mad == 0:
            continue
        far = np.flatnonzero(
            np.abs(column - centre) > OUTLIER_MADS * MAD_TO_SIGMA * mad)
        if len(far) == 0:
            continue
        rows = ", ".join(str(_sheet_row(i)) for i in far[:EXAMPLES])
        more = f" and {len(far) - EXAMPLES} more" if len(far) > EXAMPLES else ""
        issues.append(ImportIssue(
            "warning",
            f"column {name}: {len(far)} value(s) lie far from the rest of the "
            f"column (row {rows}{more}) — check them against the bench record",
            row=_sheet_row(far[0]), column=name, check="outlier"))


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
    # A wholly empty row is no measurement. Trailing ones (a stray newline, a
    # cleared spreadsheet row) are dropped; one in the middle is reported once,
    # by row, instead of as an empty cell in every column.
    empty = raw.isna().all(axis=1).to_numpy(dtype=bool)
    raw = raw.iloc[: int(np.flatnonzero(~empty).max()) + 1 if (~empty).any() else 0]
    empty = empty[: len(raw)]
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
            features = _drop_partial_gauges(raw[~empty], features, issues)
            if len(features) < MIN_FEATURES:
                issues.append(ImportIssue(
                    "error",
                    f"only {len(features)} gauge column(s) have a value in "
                    f"every row — a model needs at least {MIN_FEATURES}",
                    check="too_few_gauges"))
                return blocked
        labels = {**settings, **dict(features)}
    if len(raw) == 0:
        issues.append(ImportIssue(
            "error", "file has no data rows", check="no_rows"))
        return blocked
    for idx in np.flatnonzero(empty):
        row = _sheet_row(idx)
        issues.append(ImportIssue(
            "error", f"row {row} is empty — delete it or fill it in",
            row=row, check="empty_row"))

    data: dict[str, np.ndarray] = {}
    for name, label in labels.items():
        data[name] = pd.to_numeric(
            raw[label], errors="coerce").to_numpy(dtype=float)
    if not _validate_cells(raw, labels, data, issues, skip=empty) or empty.any():
        return blocked

    names = [n for n in labels if n not in ("angle", "load")]
    df = pd.DataFrame({"index": np.arange(len(raw)), **data},
                      columns=["index", "angle", "load", *names])
    if not _check_content(df, issues):
        return blocked
    n_angle = len(np.unique(df["angle"].to_numpy()))
    n_load = len(np.unique(df["load"].to_numpy()))
    _collect_advisories(df, n_angle, issues)
    return ImportResult(
        df, derive_envelope(df), issues,
        filename=filename, n_angle_levels=n_angle, n_load_levels=n_load,
        features=names,
    )
