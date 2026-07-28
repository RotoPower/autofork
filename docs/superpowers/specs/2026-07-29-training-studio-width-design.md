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
self.resize(min(1320, avail.width() - 40), min(760, avail.height() - 60))
```

On the target machine this yields 1320×756. The left rail keeps
`setFixedWidth(280)` — it is a form of four fields and gains nothing from width —
so every extra pixel lands in the results column.

### Vertical split

Height is capped by the screen at 756 px. After the stage strip, divider, verdict
banner, PLACEHOLDER note and footer, the chart and the attempt table share about
485 px:

| chart : table stretch | chart | table | tall rows visible |
|---|---|---|---|
| 1 : 1 (current) | ~242 px | ~242 px | ~2.4 |
| **1 : 2 (chosen)** | ~162 px | ~323 px | **~3.4** |

So `right.addWidget(self.attempts, 1)` becomes `right.addWidget(self.attempts, 2)`;
the chart keeps stretch 1. `LiveLossChart` sets no minimum height, so it shrinks
from its 260 px preferred figure height without clipping, and it matters most
during a run, when the table is empty.

**Accepted cost:** at 88 px per row roughly 3–4 attempts are visible where about
10 fit today. This is the price of the newline format. 1 : 2 is the largest share
the table can take without starving the chart.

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

**Column sizing.**

```python
for column in (0, 1, 3, 4, 5):
    header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
header.setSectionResizeMode(2, QHeaderView.Stretch)
```

Each narrow column then takes exactly what its text needs, and the window's extra
width pools as slack in the Hyperparameters column, where a longer parameter name
from a future tier can use it without a redesign.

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
