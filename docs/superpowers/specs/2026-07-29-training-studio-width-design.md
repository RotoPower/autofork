# Training Studio width and attempt-history legibility — design

**Date:** 2026-07-29
**Status:** approved, ready for planning
**Touches:** `autofork/ui/widgets/training_studio/dialog.py`,
`autofork/ui/widgets/training_studio/attempt_table.py`

## Problem

The Training Studio opens at a fixed 980×700 with a 280 px fixed left rail, so the
attempt-history table gets about 654 px. It needs more. The six columns are
`#, Model, Hyperparameters, R² test, Verdict, Used`, and only `Hyperparameters`
is configured (`Stretch`); the other five sit at Qt's ~100 px default. Two
consequences:

- `Model` holds the raw tier id `sklearn-placeholder`, which needs 145 px, so it
  truncates despite being a short string.
- `Hyperparameters` renders as one joined line —
  `hidden_layer_sizes=(64, 32) · learning_rate_init=0.001 · alpha=0.0001 · max_iter=1000`
  — needing 548 px on its own. The table as a whole wants ~990 px.

Measured on the target machine with the app's own stylesheet: Segoe UI 14 px,
available screen 1536×816 logical (device pixel ratio 1.25). An earlier
measurement under `QT_QPA_PLATFORM=offscreen` reported roughly double these
widths; that platform substituted a much wider fallback font and its numbers do
not describe the running app.

## Decisions

Four choices were settled during design, recorded here because each closed off a
reasonable alternative:

1. **Keep full parameter names.** Abbreviated forms (`layers=(64,32) · lr=0.001`)
   would fit in a narrower window, but the table is a record of what was trained
   and the schema's own names are what `run_meta.json` stores.
2. **One parameter per line** inside the Hyperparameters cell, rather than a
   joined string. This drops the column's width requirement from 548 px to
   200 px and raises row height from ~30 px to 88 px.
3. **Widen anyway.** The newline format alone would fit inside today's 980 px.
   The extra width is for comfort: full names never crowd, and the narrow columns
   stop truncating.
4. **Give the attempt table more vertical share than the chart** (2 : 1), to
   partly offset the row-height cost that decision 2 introduces.

## Design

### Window geometry

`dialog.py` replaces the fixed `self.resize(980, 700)` with the screen-clamped
form already used in `main_window.py`:

```python
avail = self.screen().availableGeometry()
self.resize(min(1320, avail.width() - 40), min(860, avail.height() - 60))
```

On the target machine this yields 1320×756 — the screen, not the ceiling, is the
binding constraint on height here. The left rail keeps
`setFixedWidth(280)` — it is a form of four fields and gains nothing from width —
so every extra pixel lands in the results column.

### Vertical split

Height is capped by the screen at 756 px (the ceiling is 860, for taller
monitors). After the stage strip, divider, verdict banner, PLACEHOLDER note and
footer, the chart and the attempt table share about 490 px.

Stretch alone was tried first — chart 1, table 2 — and it was wrong. It left the
curve 163 px tall, and because axis labels, ticks and legend cost a fixed ~110 px
whatever the height, the plot area collapsed to a sliver. So the split is
governed by a **floor on the chart**, not by stretch:

```python
# in LiveLossChart.__init__
self.setMinimumHeight(int(self._figure.get_figheight() * self._figure.dpi))  # 260
```

The number is the figure's own designed height, read from the figure rather than
hard-coded, so the two cannot drift apart. `FigureCanvasQTAgg` has no minimum of
its own, which is why the table could squeeze it at all.

The stretch stays chart 1 : table 2, but it now only distributes *surplus* — on a
monitor taller than this one the extra height goes mostly to the table. On this
screen the floor binds: chart 260 px, table ~229 px.

**Accepted cost:** at 79 px per row, 2–3 attempts are visible where about 10 fit
before, and the table scrolls. The asymmetry is deliberate — a table that scrolls
is still fully usable, a squeezed plot is not, so the chart gets the guarantee and
the table gives way.

### Attempt table

**Cell content.** In `add()`, the Hyperparameters value changes from
`" · ".join(...)` to `"\n".join(f"{key}={value}" for key, value in
record.hyperparams.items())`. No bullet or dash prefix: the cell borders and the
newlines already read as a group.

**Row height.** `QTableWidget` does not grow a row for embedded newlines on its
own, so `add()` calls `self.table.resizeRowsToContents()` after inserting. All
rows, not just the new one — rows shift down on insert and carry their explicit
heights with them, so resizing only row 0 would be correct today and quietly
wrong if insertion order ever changes. It is an O(rows) call on a table holding a
handful of attempts.

**Columns.** Two error columns join the set, so it becomes
`#, Model, Hyperparameters, R² test, MAE, RMSE, Verdict, Used`. `MAE` and `RMSE`
each carry both targets on their own labelled line — `angle = 8.42°` over
`load = 1.19 kN` — reading `mae_angle` / `mae_load` / `rmse_angle` / `rmse_load`
from `compute_diagnostics()`. The targets are named rather than left to be
inferred from ° versus kN: the two columns sit side by side, and an unlabelled
pair of numbers is legible only to a reader who already knows the convention. The
`label = value` form matches the hyperparameters cell in the same row. A two-line
cell is free inside a row already four lines tall. An
attempt recorded before these metrics existed renders `—`; `run_meta.json` files
from earlier runs are still read back into this table.

`HYPERPARAMS` and `USED` are module constants derived from `COLUMNS.index(...)`.
The order has now moved once, and every hard-coded index is a silent mis-render
waiting to happen — two tests were pinned to a literal column 5 and broke on this
change.

**Column widths.** Sizing every column to its content leaves spare width that has
to go somewhere, and a single stretched section is the wrong home for it: at
1320 px the surplus is ~287 px, which made the Hyperparameters column ~460 px
with its text against the left edge, or the `Used` column 345 px around one tick.
So the widths are computed rather than delegated — all sections `Interactive`,
and `_fit_columns()` gives each column its natural width plus an equal share of
the surplus:

```python
natural = [max(sizeHintForColumn(c), header.sectionSizeHint(c)) for c in ...]
share = max(0, (viewport().width() - sum(natural)) // len(COLUMNS))
```

Measured result at 1320 px: 26 px of padding on every column. It runs on viewport
resize (via an event filter, which is where the new viewport width is actually
known), after `add()` — a first hybrid attempt after a sklearn one can widen a
column — and after `clear()`. A reentrancy guard is required: setting widths can
add or remove a scrollbar, which resizes the viewport, which lands back in
`_fit_columns`. `stretchLastSection` stays on to absorb the rounding remainder,
under one pixel per column.

When content exceeds the viewport there is no surplus, every column keeps its
natural width, and the table scrolls rather than squeezing anything.

**Alignment.** The hyperparameters block moves to `AlignLeft | AlignTop` so it
starts at the top of the tall row. The five scalar columns keep `AlignCenter`,
sitting mid-row against the block.

**Narrow-screen fallback.** The item carries the joined single-line string as its
tooltip. On a screen too narrow for 1320 px the column compresses and lines
elide; hovering still reveals everything.

## Out of scope

- Abbreviated or two-up (2 × 2) hyperparameter layouts — considered and rejected
  above.
- Showing `TIER_LABELS` friendly names in the `Model` column instead of the raw
  tier id. `ResizeToContents` makes the raw id fit, which was the actual
  complaint.
- Any change to `main_window.py`, the matrix table, or the training report
  dialog.

## Testing

No existing test asserts on the hyperparameters cell, so
`tests/test_training_studio_widgets.py` and `tests/test_training_studio.py` pass
unchanged. New tests:

- the Hyperparameters cell's `splitlines()` has one entry per hyperparameter, in
  schema order
- `rowHeight(0)` is at least `len(hyperparams) × table.fontMetrics().height()` —
  the guard that catches a future removal of `resizeRowsToContents()`
- the item tooltip contains every `key=value` pair
- the Studio's default width equals `min(1320, available − 40)` and never exceeds
  the available screen width
- the attempt table's layout stretch factor exceeds the chart's
- the chart still stands at its minimum height with six attempts in the table —
  the guard on the floor
- `MAE` and `RMSE` show both targets with their units, and fall back to `—` for a
  record lacking them
- the surplus width is shared evenly: padding differs by at most one pixel across
  columns, and every column has some
- with a viewport too narrow for the content, no column drops below its natural
  width
