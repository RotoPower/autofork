# Search results move to their own window; the one-point curve becomes visible

Date: 2026-08-03
Status: approved

Two defects the engineer meets in the same minute — press **Run search**, then
press **Train** — and which turn out to be unrelated in cause.

## 1. The search report crowds the rail out

`_on_tuned` builds a five-line block (status, "Best configurations:", three
formatted trials) and drops it into `tune_status`, a word-wrapped `QLabel` in the
Studio's fixed 280 px rail. The lines are up to 74 characters, so they wrap to
roughly nine.

Measured on the running dialog at its default 1320 × 756, with a real PCR search
result:

| | before the report | after |
|---|---|---|
| `tune_status` height | 16 px | **144 px** |
| `ModelPanel` height | 514 px | **386 px** |

The rail has exactly one stretching child — the hyperparameter form — so every
pixel the report takes is a pixel taken from the form. That is the same 250 px of
form the 2026-08-02 width work spent a whole spec fitting, and it is given away
the moment a search finishes.

### The fix

`tune_status` keeps one line. The detail moves behind a button.

```
Search done · 20 trials
[ Search results… ]
```

**One line means measured at the width the rail gives it**, which is 223 px, not
the label's own `sizeHint` (that reports the unwrapped line and would pass on
text three times too wide). The old form measured 456 px and wrapped to three;
`Search done · 148 trials` is 182 px at the worst case. Both the spent-units
figure and "press Train" are dropped from the line — the first is in the
window's own summary, and the second is said better by the button beside it and
by Train becoming enabled.

`TuningResult` already carries everything the detail view needs — `trials`,
`units_run`, `cancelled`, `search_space`, `configs` — so nothing new is computed.
The report is not shortened; it is relocated.

**Lifecycle.** The line and the button survive Train, and further Trains: the
engineer is judging the attempt that used the search precisely when they most
want to re-read it. The next search replaces them; `reset()` clears them. The
window is constructed lazily on first click and reused thereafter, matching
`MatrixCloudDialog` and `TrainingReportDialog`.

## 2. `SearchResultsDialog`

New module `autofork/ui/widgets/training_studio/search_results.py`. Non-modal
`QDialog`, 900 × 600, fed by `set_result(TuningResult)`.

Header:

```
SEARCH RESULTS                              [PLACEHOLDER]
Searched: n_components, head, alpha
20 configurations · 20 configs spent · done
```

`configs` and `units_run` supply the middle numbers, `search_unit(tier)` the
word, and `cancelled` swaps `done` for `stopped early`.

Then a table: one row per trial, best first, the winner marked with `★` in a
`Best` column.

**Columns are derived from the schema, not from the data.** `#` (rank), `Trial`
(the search-order index), `Loss`, then one column per hyperparameter in
`specs_for(tier)` declaration order. For an iterative tier, `Rung` and `Epochs`
follow `Trial`; a closed-form tier carries `0` in both, so they are omitted rather
than rendered as a column of zeros.

`Loss` sits before the hyperparameters rather than after them. Last, it was the
one column whose position depended on how many parameters the engineer ticked —
on a full PCR space that put it at x=780 in a 584 px viewport, so the number the
table is *sorted by* was the first thing to scroll out of sight. It is also the
value every other cell exists to explain, so it reads better beside the rank.

Schema order rather than the key order of `trial.hyperparams`: `suggest_config`
writes a dependent parameter's key only on the branch that draws it, so key order
genuinely varies between trials of one search, and a union over rows would
shuffle the columns.

**Numeric columns sort numerically**, through a `QTableWidgetItem` subclass whose
`__lt__` compares a float stashed in `Qt.UserRole`. Text sorting would rank
`0.09` above `0.5` above `10`; `setData(Qt.EditRole, float)` does **not** fix it —
measured, `QTableWidgetItem.__lt__` compares DisplayRole and nothing consults
EditRole to sort. The fallback for a cell with no key compares `text()` rather
than calling `super().__lt__`: delegating to the C++ base from a Python override
re-enters the override through PySide6's binding and takes the process down with
an access violation (verified on PySide6 6.x, Windows). Floats display through
the same `:g` rule `format_trial` uses, so a log-drawn `1.09648e-04` stays
legible instead of becoming `0.000110`.

Widths use `QHeaderView.ResizeToContents`, with **no stretched last section** and
`Loss` held at a fixed floor. `AttemptTable`'s computed-width machinery exists
because that table is squeezed into a fixed pane beside a chart; a window sized to
the widest table it can show has no such constraint, and importing that complexity
here would be cargo.

`stretchLastSection` looks like the obvious default and is wrong here, because it
does not only stretch: once the columns sum past the viewport it **squeezes** the
last section instead of leaving it alone. Two defects came out of that. It first
left `Loss` — then the last column — 76 px for 73 px of text, and after `Loss`
moved to the front it handed the same squeeze to `Polynomial`: 42 px for a 68 px
header, centre-elided, so the header showed its own middle and read `yno`. Off, a
column too wide for the window is reached by scrolling to it whole.

`Loss` additionally takes `QHeaderView.Fixed` at the width of `WIDEST_LOSS`
(`-1.23457e-05`) plus 24 px. `ResizeToContents` fits the values one search
happened to produce, so a run of `0.0012` losses sizes the column to 76 px and the
next run's `1.09648e-04` — same column, same window — has 3 px of slack that any
DPI scaling erases. Sizing to the format's own worst case makes the column stable
across searches rather than lucky within one.

The default size is `min(1200, avail − 40) × min(600, avail − 60)`, clamped to the
screen the way `main_window.py` does. 900 px was chosen before the columns were
measured: a full PCR space is 11 columns summing to 1147 px, so the window
scrolled horizontally on the very case it exists for. **These widths only
reproduce with the app's stylesheet applied** — the theme gives the header a
larger font, and unthemed the same space sums to 856 px in an 856 px viewport,
where nothing is squeezed at all.

`format_trial` and `top_trials` stay in `core/tuning.py` unchanged — both are
still tested there, and `format_trial` remains the one-line form. **No `core/`
module changes for this feature.**

## 3. The chart draws nothing after a search

Not caused by searching. A search fills the form with its winner, and the winner
**pins `n_components` to an integer**. With `k` pinned, `PCRRegressor.fit()`
evaluates one candidate and emits exactly one `EpochUpdate` — verified directly:
`n_components="auto"` reports 10 updates, `n_components=4` reports 1.

`LiveLossChart._redraw` then calls `ax.plot()` on a one-element series.
Matplotlib's default is `marker='None'`, so it draws a line with no segments:
axes, labels, ticks and legend all render, and the data is invisible. Probed on
the real widget — `npoints 1, marker 'None'`, a log-scaled y-axis, and an empty
frame.

Setting Components to `4` by hand reproduces it with no search involved. The
search is how the engineer *arrives* at a pinned `k`, not why the plot is blank.

### The fix, in `live_chart.py` only

**Markers on short series.** Plot with `marker="o"` when the series has at most
`MARKER_LIMIT = 30` points, plain line above that. One point becomes a visible
dot; a 10-point PCR sweep reads as ten measured candidates rather than an
interpolation between them; a 200-epoch hybrid run stays a clean line instead of
200 overlapping blobs.

**A caption when there is nothing to compare.** On the final redraw, when exactly
one point was plotted and the unit is `component`:

> One component fitted (k = 3) — no sweep to plot. Set Components to 'auto' for
> the full curve.

Worded about what was plotted, not about why. A sweep the engineer **stopped**
after its first candidate also lands here, and "pinned to 1" would be a false
claim about that run; this wording is true of both.

The condition keys off `self._unit`, which `progress_unit(tier)` already sets, so
there is no new plumbing and no epoch-loop run can reach it — only a closed-form
tier reports `component`. That coupling carries a comment: a future third unit
would need this revisited.

`PCRRegressor` is untouched. Sweeping 1..N to draw a fuller curve would change
what Train *does*, not merely what it shows, and would cost ten fits where one
was asked for.

**The caption pays for itself out of a fixed strip.** It is the second occupant of
the 260 px chart floor from the 2026-07-29 width work, and by default it would have
been the *greedy* one: a `FigureCanvasQTAgg` is `Preferred` vertically, so it does
not claim surplus, while a word-wrapped `QLabel` is `Minimum`, so it does. Measured
before the fix — 54 px of label to draw 16 px of text at 320 px of chart, and 160 px
of canvas surrendered at 420 px, with the plot pinned to its 260 px hint throughout.
`QSizePolicy.Fixed` on the label and `Expanding` on the canvas invert that: the
caption becomes a constant ~22 px strip and every further pixel goes to the plot
(230 px of plot area at 320 px, against 192 px before). The one-point case is the
one with least to draw, but it is not the one that should be squeezed.

## Testing

- `tune_status` holds one line after a search, and its height stays within a few
  pixels of its pre-search height — the regression that motivated this.
- The results button is hidden before any search, visible after one, still
  visible after Train, and hidden again after `reset()`.
- `SearchResultsDialog` renders one row per trial, ranked best-first, with the
  winner marked; its hyperparameter columns follow schema order; the loss column
  sorts numerically.
- A PCR tier shows no `Rung`/`Epochs` columns; the hybrid tier shows both.
- `LiveLossChart` plots visible markers for a one-point series, and reports the
  pinned-component caption; a long series draws none. Asserted on whether the
  marker is *visible*, not on `get_marker()` directly: matplotlib normalises a
  `None` marker to the **string** `'None'`, so comparing against Python's `None`
  passes for the wrong reason.
- The caption costs the canvas the same number of pixels at 320 px and at 420 px of
  chart height. Two heights, not one: a single height cannot distinguish a fixed
  cost from a proportional one, and the defect was that the cost was proportional.
- The `Loss` column holds its widest formatted value with room to spare, keeps that
  width across two searches of very different magnitude, and stays inside the
  viewport on a full PCR space at 640 px. **Every one of these must show the dialog
  before measuring** — an unlaid-out `QTableWidget` reports a stretch over its
  unlaid-out viewport (126 px for a column that becomes 76 px once shown), which is
  why these tests passed against the unfixed widget until a `laid_out()` helper was
  added. Verified failing on both the original widget and on a reorder-only variant,
  so the position fix and the width fix are each pinned by the test written for it.
- No column is narrower than its own header label, at 640 / 700 / 900 / 1200 px on
  both tiers, and the window's default size fits a full search space without
  scrolling. Clipping is measured with the **header's** font metrics, not the
  table's — the theme gives the two different sizes and the header is the wider.
  **Both tests build the dialog with `build_qss()` applied**, for the same reason
  `laid_out()` exists: unthemed, a full PCR space sums to 856 px in an 856 px
  viewport, nothing is squeezed, and both tests passed against the unfixed widget.
  With the theme they fail on it, reporting `Polynomial` clipped at 640 px and
  1059 px of columns in an 848 px viewport.
- The existing `test_a_search_reports_its_best_configurations` moves from
  `tune_status` to the window.

## Not in scope

- No change to what a search runs, or to how `n_components` is chosen.
- No re-plot of a pinned fit as a full sweep.
- The results window does not let the engineer apply a non-winning trial. The
  form already carries the winner; picking a runner-up is a separate feature and
  a separate decision about what `source: "tuned"` would then mean.
