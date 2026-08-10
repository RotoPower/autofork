# UI copy cleanup — remove spec jargon and the PLACEHOLDER warnings

**Date:** 2026-08-10
**Status:** approved

## Problem

Two kinds of text on screen serve the spec rather than the engineer.

**Spec tags.** Four panel titles carry the requirement number they implement —
`Target Strain · F2`, `Envelope · F1`, `Matrix · F3`, `RECOMMENDATION · F4`.
The numbers mean something in `docs/PRD.md` and nothing at the bench.

**The PLACEHOLDER warning.** It says the strain numbers are not bench
measurements: `core/strain.generate_strain()` computes SG1–SG10 from an invented
rosette formula, so a high R² describes that formula, not a real fork. The
warning appears **six times** in one workflow — two full banners with nearly
identical wording, three amber pills, one metric-card caption — and three of
those cite `PRD M5`, a milestone label the engineer cannot act on.

The user decided to remove the warning entirely, having been told what it
guards. That is recorded here as a decision, not a recommendation: with it gone,
nothing on screen distinguishes a synthetic result from a measured one until
real bench data replaces the stub (M5).

## What is removed

### Spec tags (`ui/main_window.py`)

| Before | After |
|---|---|
| `Target Strain · F2` | `Target Strain` |
| `Envelope · F1` | `Envelope` |
| `Matrix · F3` | `Matrix` |
| `RECOMMENDATION · F4` | `RECOMMENDATION` |

### The PLACEHOLDER warning — widget and all

The widget goes with the string. A cleared label still costs its layout height
and leaves an API that lies about what it does.

| File | Removed |
|---|---|
| `ui/main_window.py` | `placeholder_banner` (the `QLabel` and its `addWidget`); the caption argument `"PLACEHOLDER — no physical meaning"` on `card_r2` |
| `ui/widgets/training_studio/dialog.py` | the `note` `QLabel` and `outer.addWidget(note)` |
| `ui/widgets/matrix_cloud_3d.py` | the `badge` pill |
| `ui/widgets/training_report_dialog.py` | the `badge` pill, the amber `note` paragraph, the `card_r2` caption |
| `ui/widgets/training_studio/search_results.py` | the `badge` pill |
| `ui/widgets/metric_card.py` | `set_placeholder()` in full |

`MetricCard.set_placeholder()` has **no production caller** — only a test. It
was already dead code before this change; it goes with the rest.

### `amber_style()` goes too

Design review assumed this helper was shared with the small-grid advisory (R2)
and the parameter-ceiling advisory, and so would survive. It is not: both of
those set `color: COLORS['amber']` on a plain `Eyebrow` label, and the Studio's
below-baseline button sets its amber locally. The helper's only two callers were
the two PLACEHOLDER banners, so it is unreferenced once they go — deleted from
`ui/theme.py` along with its import in `main_window.py` and `dialog.py`.

### Dynamic strings the panel-title scan missed

Three user-visible strings are built at runtime rather than at construction, so
they did not appear in the initial sweep of `QLabel(...)` literals:

| File | Before | After |
|---|---|---|
| `main_window.py` | status `Model adopted (metrics are PLACEHOLDER)` | `Model adopted` |
| `main_window.py` | hero pill `✓ In envelope · snapped · placeholder` | `✓ In envelope · snapped` |
| `main_window.py` | hero pill `⚠ Snapped to envelope · placeholder` | `⚠ Snapped to envelope` |

`matrix_subtitle` is **kept as a widget** for the same reason: `_on_matrix_ready`
refills it with `{n} rows · training set · {timestamp} · run {id}`, which is that
run's identity and not redundant. Only its construction-time text — the column
list — is dropped, so it now opens empty.

### Redundant copy

| File | Removed |
|---|---|
| `ui/main_window.py` | `matrix_subtitle`'s initial text — `index, angle, load, SG1–SG10, status`, which repeats the column headers directly beneath it. The label stays; see above |
| `ui/widgets/matrix_cloud_3d.py` | `sub` — `angle × load × strain channel — strain is a random stub (PRD M5)`; the plot axes label themselves |

## What stays

- **Per-step hints** in the left column (`Sweep the angle × load grid…` and its
  two siblings) — not selected for removal.
- **`PLACEHOLDER_NOTE`** in `workers/training_worker.py`, written into
  `metrics.json`. Not UI, and it is an archival trace: older run folders already
  carry it, so dropping it from new ones would make two generations of runs
  disagree with nothing on screen to show for it.
- **`★ marks the configuration…`** in `search_results.py` — it explains the star
  in the table, which is not jargon.
- **Docstrings and comments** in `core/` and `theme.py` that mention
  PLACEHOLDER. They explain code to a reader of code.

## Tests

Two existing tests assert the presence of what is being removed, so there is no
remaining behaviour for them to cover. Both are deleted, not weakened:

- `tests/test_widgets.py::test_placeholder_banner_no_longer_calls_the_strain_random`
  reads `window.placeholder_banner.text()`.
- `tests/test_widgets.py::test_metric_card_placeholder_toggle` calls
  `set_placeholder()`.

`test_metric_card_sets_value` passes `"placeholder"` as a positional caption
argument only. The `caption` parameter survives (it carries `"°"` and `"kN"`),
so that test is unchanged.

One new test replaces both. It constructs `MainWindow`, `TrainingStudioDialog`,
`TrainingReportDialog`, `MatrixCloudDialog` and `SearchResultsDialog`, walks
every descendant `QLabel`, and asserts no text matches
`PLACEHOLDER|PRD|NFR|· F1|· F2|· F3|· F4`. One test covering every window
catches a regression wherever it reappears, not only in the files edited today.

## Layout consequences

Every removal frees **height only**; none changes a width. The computed-width
machinery that cost a spec each to get right — `attempt_table._fit_columns`,
`search_results`' fixed Loss column, `model_panel`'s `_FlowLayout`, and
`live_chart`'s 260 px floor — is untouched.

| Window | Effect |
|---|---|
| Main window | Right column gains ~2 banner lines + 1 subtitle line; the matrix table takes them |
| Studio | The amber note above the footer goes; the chart and attempt table (1 : 2 stretch) take the surplus. This is the inverse of the 2026-08-03 defect, so the direction is safe |
| Training Report | The amber paragraph goes; `TrainingCharts` (stretch 1) takes it |
| 3D Cloud | The header is left with its title and a stretch; `MatrixCloud3D` takes the rest |
| Search Results | The pill leaves the header; the table is unchanged |

No widget is left as an empty shell: in each case the layout item is removed
along with its construction.

## Verification

1. `./.venv/Scripts/python.exe -m pytest --ignore=tests/test_fork_rig.py` —
   green, at two fewer tests plus the one added. `tests/test_fork_rig.py` is
   untracked and imports `autofork.ui.widgets.fork_rig_3d`, which does not
   exist; it fails collection on `main` before this change and is unrelated to
   it.
2. `poetry run autofork` — open all five windows once. Removed height is what a
   width test does not check.

## Follow-up, deliberately not done here

`CLAUDE.md` records the PLACEHOLDER banner as permanent (R1). That note is
corrected during implementation, not in this spec.
