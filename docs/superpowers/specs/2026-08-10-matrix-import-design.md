# Matrix import from CSV/XLSX — Design

**Date:** 2026-08-10
**Status:** approved

## Problem

The app can export a matrix (CSV/Excel) but nothing can bring one back in. A
matrix exists only if `generate_strain()` invents it, and that stub is the one
thing standing between the app and real data: the project's own scope decision
says AutoFork consumes exported data files, never a live hardware link. Import
is that data path. Two audiences share it:

- files AutoFork itself exported (archive, another PC, another engineer);
- measurement files from the bench/DAQ world — the first practical step toward
  M5, where measured strain replaces the synthetic rosette.

## Decisions (brainstormed 2026-08-10)

1. **One general import path.** Any file carrying `angle`, `load`,
   `SG1`..`SG10` columns qualifies. AutoFork's own exports match automatically;
   so does a hand-assembled spreadsheet with the same columns.
2. **Envelope is derived from the file and confirmed in a preview dialog.**
   An exported matrix does not carry min/max/increment, and Predict (snap,
   in-envelope check) and the 3D rig both need an envelope. The derived six
   values are shown pre-filled and **editable** in the preview.
3. **Imported values are stored exactly as read.** No clustering, no snapping
   of jittered levels — warnings instead of modification. This is the user's
   decision against the cluster-and-snap alternative that was offered: measured
   data is not silently rewritten.
4. **Entry point: an `Import…` button in the Matrix panel header**, beside
   Export CSV / Export Excel — all matrix file operations in one place. Unlike
   the export buttons it is **enabled from app start** and stays enabled after
   Reset: import is how the first matrix can arrive.

## File contract and parsing rules

- Accepted: `.csv` and `.xlsx`. For a workbook, the **first sheet only**;
  further sheets are ignored and reported as an info line in the preview.
- Parser: pandas `read_csv` / `read_excel`. `openpyxl` is already a dependency
  (Excel export) — **no new packages**.
- Required columns: `angle`, `load`, `SG1`..`SG10`, matched case-insensitively
  with surrounding whitespace trimmed (`Angle`, ` sg1 ` match). `index` is
  optional and ignored — it is regenerated `0..n-1` so the stored frame keeps
  the exact `MATRIX_COLUMNS` contract. Extra columns (timestamps, operator
  names, …) are ignored and reported. Missing required columns are a blocking
  error naming the missing columns and listing the headers that were found.
- **Cell validation (blocking, NFR-4 in spirit):** every required cell must
  parse as a finite number. Empty cells, text, `inf`, `NaN` are each reported
  with the spreadsheet row the engineer would see (header = row 1) and the
  column name. All errors are collected in one pass — never fail-on-first —
  and the report caps at 10 lines plus "… and N more".
- **Deliberately allowed:** negative SG values (compression is legitimate in
  measured strain; no model requires positivity) and duplicate `(angle, load)`
  rows (repeat measurements are normal; the count appears as an info line).

## Warnings (non-blocking, shown in the preview)

| Condition | Message theme |
|---|---|
| rows < 10 (`MIN_ROWS`) | training will refuse this matrix |
| rows < 25 (`LOW_ROW_ADVISORY`) | few rows for training |
| distinct angle levels < 4 | grouped holdout falls back to a random row split (`split_matrix`) |
| distinct angle levels > rows / 2 | jitter pathology — grouped evaluation degenerates toward the leaky random split |
| non-uniform level spacing | the derived increment is a guess — correct it if needed |

## Envelope derivation

- `min` / `max`: the exact data extremes per axis.
- `inc`: unique values are clustered internally **only to place the guess**.
  The rule: sort the unique values; a new cluster starts wherever the gap to
  the previous value exceeds `span * CLUSTER_REL_TOL`, with
  `CLUSTER_REL_TOL = 0.005` (0.5 % of the axis span, `span = max - min` of the
  raw values). The increment is the **median spacing between cluster centres**
  (each centre the mean of its members). The stored matrix keeps the raw
  values — clustering informs the guess and nothing else. Rationale: with
  jittered duplicates (29.98, 30.02, 39.97, …) the minimum spacing is
  jitter-sized (0.04°) and a raw median can land on either side; cluster
  centres make the guess track the intended grid, while genuinely distinct
  levels 1° apart on a 120° span (gap 1 > 0.6) stay separate.
- Fewer than two cluster centres on an axis (a single level, or all values
  within tolerance) gets the placeholder `inc = 1.0`: any positive increment
  yields that one-point axis, `Envelope.validate()` requires `inc > 0`, and
  the engineer can correct it in the preview.
- **Level counts are counts of distinct raw values, never cluster counts** —
  everywhere: the preview header, the warnings, `n_angle_levels` /
  `n_load_levels`. Those are the numbers `split_matrix` will actually see, so
  a jittery file honestly shows "71 angle levels" right beside the warning
  that explains it.

## Import preview dialog

`ImportPreviewDialog`, **modal** — it is a confirmation step inside a flow,
unlike the app's non-modal analysis windows.

```
┌─ Import matrix ──────────────────────────────────┐
│ bench_sweep_aug.xlsx                             │
│ 78 rows · 13 angle levels × 6 load levels        │
│                                                  │
│ ENVELOPE — derived from the file, correct if     │
│ needed                                           │
│          min      max      inc                   │
│ Angle    [30  ]   [150 ]   [10  ]                │
│ Load     [0   ]   [100 ]   [20  ]                │
│                                                  │
│ ⚠ Angle level spacing is not uniform — inc is a  │
│   guess                                          │
│ ℹ 2 extra columns ignored: timestamp, operator   │
│                                                  │
│                      [ Cancel ]   [ Import ]     │
└──────────────────────────────────────────────────┘
```

- The six envelope fields are pre-filled with the derived guess and editable.
- `Import` validates through the existing `Envelope.validate()`; an
  `EnvelopeError` shows inline (the `env_error_label` style) naming the field,
  and the dialog stays open (NFR-4).
- No row-preview table: the main table shows everything on accept, and
  cancel-plus-reimport is cheap.

## Data flow and adoption

```
[Import…] → QFileDialog (*.csv *.xlsx)
   → request_import(path)                    (queued signal)
   → IterationWorker.import_matrix(path)     — OFF-THREAD (NFR-1)
        core.matrix_import.load_matrix_file(path)
        ├─ blocking errors → failed(joined message) → existing message box
        └─ success        → import_ready(result)   — worker state untouched
   → GUI: ImportPreviewDialog(result)
        ├─ Cancel → nothing changed, status "Import cancelled"
        └─ Import → validate envelope
             → adopt_matrix(df, envelope)    (queued slot on the worker)
                  sets _matrix, _envelope; clears _model, _diagnostics
                  emits matrix_adopted(df)
             → GUI _on_matrix_adopted:
                  fill the main envelope form with the accepted values,
                  create the run folder, populate the table,
                  studio.set_matrix + reset, enable Train/Export/rig,
                  tick step badge 1; Predict stays disabled until retrain
```

Load-bearing points:

- **The worker adopts nothing before Accept.** Parsing produces a pure
  `ImportResult`; a cancelled preview leaves the active matrix and model
  untouched.
- **Adoption goes through a queued worker slot and the UI reacts to its
  signal** — never by setting `worker._matrix` from the GUI thread. Badges and
  `_end_busy` read `worker.matrix`, so worker state must be set before the UI
  refreshes; this is the same ordering reason `generate` communicates by
  signal.
- **The main envelope form is filled with the final (possibly edited) preview
  values**, so `_read_envelope()`, the row estimate, and the rig stay
  consistent with the active run — the same property the generate path has.
- The parse runs under the existing busy state; the Import button disables
  with the other action buttons while it runs.
- Matrix subtitle: `78 rows · imported · bench_sweep_aug.xlsx · run a1b2c3`.

`core/matrix_import.py` returns:

```python
@dataclass
class ImportIssue:
    kind: str        # "error" | "warning" | "info"
    message: str
    row: int | None = None      # spreadsheet row, header = 1
    column: str | None = None

@dataclass
class ImportResult:
    df: pd.DataFrame            # exact MATRIX_COLUMNS, index regenerated
    envelope_guess: Envelope
    issues: list[ImportIssue]
    filename: str
    n_angle_levels: int
    n_load_levels: int
```

Any `kind == "error"` issue makes the result blocking; the worker then emits
`failed` with the joined report instead of `import_ready`.

## Persistence

- The run folder is created exactly as after Generate (`matrix.csv` +
  `run_meta.json`), with one addition: `run_meta.source` —
  `{"kind": "imported", "file": "<basename>"}`, and `{"kind": "generated"}` on
  generated runs. No reader exists today; it is provenance for when bench data
  lands (M5). Runs written before this key stay readable.
- `target`: the form's current values if they parse and validate, else `[]`.
  Import needs no target (no `generate_strain` call), and Predict re-validates
  its own form at click time.
- `seed`: recorded unchanged; it still drives the training split later.

## Error handling

- The core module **collects** errors into `issues` rather than raising on the
  first — a broken file usually has many broken cells, and the engineer should
  fix them in one round. File-level failures (unreadable, empty, missing
  columns, corrupt workbook) travel the same path.
- The worker joins blocking errors into one `failed` message (cap 10 lines,
  "… and N more"), delivered through the existing `_on_failed` message box.
- Envelope validation in the preview reuses `EnvelopeError` inline; after
  Accept there is no new failure path — adoption consumes already-validated
  data.

## Out of scope

- Column-mapping UI, sheet chooser, unit conversion (the full wizard). The
  column contract is fixed; YAGNI.
- Cluster-and-snap of jittered levels. Offered and declined; revisit if
  grouped evaluation visibly suffers on real bench files.
- Browsing or reloading past runs from `runs/`. Import is file → new run.

## Testing

**Core (`tests/test_matrix_import.py`, no Qt — the bulk):**
- Round-trip: `build_matrix` frame → export CSV/XLSX → `load_matrix_file` →
  equal values (CSV keeps full precision; XLSX floats are exact).
- Case-insensitive/whitespace headers; extra columns reported; `index` ignored
  and regenerated; missing required columns block and name themselves.
- Text / empty / `inf` cells block with the correct spreadsheet row and
  column; multiple errors collect in one pass.
- Envelope derivation: clean grid → exact min/max/inc; jittered grid → inc
  from cluster centres (not jitter-sized); missing node → median spacing stays
  sane; single level → placeholder inc 1.0.
- Warning triggers: < 10 rows, < 4 angle levels, angle levels > rows / 2,
  non-uniform spacing. Duplicates allowed and counted.

**Worker (pytest-qt):** `import_matrix` emits `import_ready` for a healthy
file and `failed` for a broken one — and leaves `worker.matrix` untouched in
both cases (adoption happens only through `adopt_matrix`).

**UI (pytest-qt):** Import button enabled before any matrix exists; Accept
populates the table, enables Train/Export/rig, ticks badge 1, creates a run
folder with `source: imported`; Cancel leaves state untouched; envelope edits
in the preview reach the main form and `run_meta.json`; an invalid envelope
keeps the dialog open with the inline message. No test needs `--runslow`.

## Files touched

| File | Change |
|---|---|
| `core/matrix_import.py` | new — pure parser, validation, envelope derivation |
| `workers/iteration_worker.py` | `import_matrix` + `adopt_matrix` slots, `import_ready` + `matrix_adopted` signals |
| `ui/widgets/import_preview_dialog.py` | new — modal preview with editable envelope |
| `ui/main_window.py` | Import button, wiring, `_on_matrix_adopted`, subtitle |
| `data/run_store.py` | optional `source` on `create_run` |
| `tests/…` | core, worker, and UI tests above |
