# Design — 3D Matrix Cloud Visualization (PRD §10 / M6)

**Date:** 2026-07-25
**Status:** Approved for planning
**PRD refs:** §10 (3D Visualization — Recommendation, row A "Matrix cloud + recommendation"), M6.

## Goal

Add the PRD §10 **matrix cloud** visualization: a 3D scatter of the swept matrix
(X = angle, Y = load, Z = one chosen strain channel) with the recommended
(angle, load) highlighted. It is a **toggle-able companion panel, not the main
view** — the primary UI stays the existing 2D workspace.

Only PRD §10 row A is in scope. Row B (target strain on a fork CAD mesh via
PyVista) is **excluded** — it needs a CAD mesh asset the repo does not have, and
is deferred with the rest of M6.

## Constraints (from brainstorming)

- **No new dependencies, no large assets.** Render engine is **matplotlib**
  (`mpl_toolkits.mplot3d` via `FigureCanvasQTAgg`) — already used by
  `training_charts.py`. PRD §10 names `pyqtgraph.opengl`; we deliberately use
  matplotlib instead to avoid `pyqtgraph`/`pyopengl` and OpenGL-driver risk.
  Grids are small (default envelope = 13 × 6 = 78 nodes), so matplotlib is ample.
- **Off the main view.** Collapsible panel, hidden by default, **lazy-built**.
- **Do not touch the two swappable seams** (`generate_strain`, `Regressor`) or
  the sweep/matrix/worker code. This is a pure-UI addition reading existing state.

## Architecture

Mirror the existing `training_charts.py` pattern: one matplotlib canvas widget,
Qt-only (no science-layer logic), fed by state `MainWindow` already holds (the
matrix `DataFrame` and the `Recommendation`).

### New file — `autofork/ui/widgets/matrix_cloud_3d.py`

`MatrixCloud3D(QWidget)`:

- Constructs a `Figure` with a single `Axes3D`, wrapped in `FigureCanvasQTAgg`,
  plus a channel dropdown (SG1–SG10, default SG1) above the canvas.
- Uses the theme already configured in `ui/theme.py` (matplotlib rc + `COLORS`)
  so it matches the training charts.

Public methods:

| Method | Behavior |
|---|---|
| `set_matrix(df)` | Store the DataFrame; render if the panel is visible. |
| `set_recommendation(rec, target)` | Store rec + target vector; overlay the highlight if visible. |
| `render_if_needed()` | Called when the panel becomes visible (lazy first render). |
| `clear()` | Drop stored matrix/rec and empty the axes (used by Reset). |

Private:

- `_render()` — full redraw. Scatter X = `angle`, Y = `load`, Z = selected
  channel column; points colored by Z via colormap. If a recommendation is
  stored, overlay a large highlight marker at
  `(rec.angle, rec.load, target[channel_index])` plus a vertical drop line to the
  floor (Z = axis min). **Option A** from brainstorming: the highlight sits at
  the target channel's height, showing where the recommendation lands in the grid.
- Guard: `_render()` is a no-op unless `isVisible()` **and** a matrix is stored.

### Changes — `autofork/ui/main_window.py`

In `_build_results_column`, add a new collapsible panel **below the matrix
table**:

- Panel header carries a **"Show 3D"** checkbox (unchecked by default) and a
  PLACEHOLDER subtitle consistent with the existing amber banner.
- Panel body is the `MatrixCloud3D` widget, `setVisible(False)` until the box is
  checked. First check → build/lazy-render; uncheck → hide (keep data).

Wiring into existing handlers:

- `_on_matrix_ready(df)` → `cloud.set_matrix(df)` (renders only if visible).
- `_on_predicted(rec)` → `cloud.set_recommendation(rec, self._pending_target)`.
- `_on_reset()` → `cloud.clear()` and uncheck the box.

No changes to `core/`, `workers/`, `data/`, or the seams. `pyproject.toml`
unchanged.

## Data flow

```
matrix DataFrame ──(existing)──> _on_matrix_ready ──> cloud.set_matrix
Recommendation   ──(existing)──> _on_predicted    ──> cloud.set_recommendation
target vector    ──(existing _pending_target)─────────┘
channel dropdown ──> _render (Z column only)
```

The recommendation has no strain output of its own (strain is the model input,
not its prediction); the highlight height uses the **target vector's** value for
the selected channel.

## Error handling & edge cases

- **No matrix yet** — body shows "Generate a matrix first"; render is a no-op.
- **Not predicted yet** — cloud renders without the highlight; `set_recommendation`
  adds it later without rebuilding the scatter.
- **Degenerate grid** (1 node, e.g. angle_min == angle_max) — scatter renders the
  single point; `Axes3D` does not crash. No special guard.
- **Channel change** — re-render Z from the stored DataFrame only.
- **NaN/inf** — impossible: `validate_target` + `generate_strain` guarantee finite
  values (NFR-4). No extra guard.
- **PLACEHOLDER** — panel subtitle labels the view as placeholder, matching the
  results-column banner.

## Lazy build

`MatrixCloud3D` is constructed once (cheap — empty figure). `_render()` runs only
when the panel is visible and a matrix exists. Toggle on → render; toggle off →
hide without clearing stored data.

## Testing

`tests/test_matrix_cloud.py` (pytest-qt, Agg backend from `conftest.py`), asserting
via matplotlib artist introspection (`ax.collections`), not pixels — headless-safe:

- Construct → no crash; dropdown has 10 items.
- `set_matrix(df)` while visible → one scatter collection; point count == `len(df)`.
- Change channel → Z data changes; still one scatter collection.
- `set_recommendation(...)` → highlight artist present (collection count increases).
- `clear()` → axes empty.

## Non-goals (YAGNI)

- No animation, no 3D-image export (training report already exports PNG).
- No PyVista / CAD mesh (PRD §10 row B — blocked on a mesh asset, deferred).
- No multi-channel overlay; one Z channel at a time.

## Dependencies

None added. `pyproject.toml` is unchanged.
