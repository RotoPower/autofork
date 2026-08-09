# Choosing which attempt to use

**Date:** 2026-08-10
**Status:** design, approved for planning
**Surfaces:** `ui/widgets/training_studio/dialog.py`,
`ui/widgets/training_studio/attempt_table.py`,
`ui/widgets/training_studio/live_chart.py`, `ui/main_window.py`

## The defect

"Use this model" does not say which model. The button sits in the Studio's
footer; the attempt it adopts is the most recent one, which is the first row of
a table in the middle of the window — and nothing on screen connects the two.
The engineer reported it as discomfort rather than as a wrong result, which is
what an invisible referent feels like: the button works, and you cannot tell
what it just did.

Two consequences follow from the same cause.

**The referent is invisible.** After four attempts the footer still reads "Use
this model". Which one is *this*? The answer exists only in the dialog's
`_last_outcome` field.

**Only the last attempt is reachable.** `AttemptTable` sets
`setSelectionMode(NoSelection)`, so attempt #2 can be read and not chosen. An
engineer who finds their third attempt was the best must retype its
hyperparameters and train it again, and the history they are reading exists
precisely to make that comparison.

## What changes

The attempt table becomes the selector. One row is selected at a time; the
footer button names that row and adopts it; the verdict banner describes it.
Selection defaults to the newest attempt, so an engineer who never clicks the
table sees exactly today's behaviour with the button now saying what it does.

Nothing in `core/` changes. No worker, no persistence format, no schema.

## 1. Selected attempt as the dialog's state

`TrainingStudioDialog` today keeps `_last_outcome` (one `TrainingOutcome`,
overwritten by each Train) and `_last_record`. These are replaced by:

- `_outcomes: dict[int, TrainingOutcome]` — attempt number to outcome
- `_records: dict[int, AttemptRecord]` — attempt number to record
- `_selected: int | None` — the attempt the footer and banner describe

`_selected` moves for exactly two reasons: an attempt finishes (it becomes the
new attempt — the engineer just pressed Train and that is what they are looking
at), or the engineer clicks a table row.

**Memory.** A `TrainingOutcome` holds one fitted model, a metrics dict and a
`Diagnostics` whose plot arrays are the length of the test split. PCR is 38
parameters at its usual setting, the hybrid net about 9,000 floats; ten attempts
stay well under a megabyte. Retaining every attempt for the life of one matrix
is not a cost worth managing. `reset()` clears both dicts and `_selected`, so a
new matrix inherits nothing.

**`last_attempt_record` becomes `selected_attempt_record`.** `main_window.py`
reads that property to persist the chosen attempt (`append_attempt` +
`set_chosen_attempt`). Left as-is it would record attempt #4 as chosen while the
engineer adopted #2 — the run folder would disagree with the model in memory.
The old name is deleted rather than aliased: it has one caller in this repo, and
a name that quietly means something different is worse than a rename that fails
loudly.

## 2. The table selects

`AttemptTable` moves to `SingleSelection` + `SelectRows` and gains a signal:

```python
attempt_selected = Signal(int)   # attempt number, never a row index
```

**Number, not row index.** `add()` inserts at position 0 and shifts every
existing row down, so a row index is not stable across attempts —
`_rows_by_n` exists because of this. The attempt number is stored in
`Qt.UserRole` on the `#` column so reading it back does not parse display text.

**`add()` selects row 0 explicitly.** Qt moves an existing selection down with
its row on insert, which is correct about the model and wrong about intent: the
engineer who just pressed Train wants the result they just produced. Selecting
row 0 after the insert makes the newest attempt selected, which is also what
makes the default behaviour identical to today's.

**Selection highlight and the in-use marker must read differently.** The theme
already gives `QTableView` `selection-background-color: #DBEAFE` — that is
"being looked at". "Being used" is the text `✓ IN USE` in the `Used` column.
One is a background, one is text; both can be true of the same row at once
without either hiding the other.

**`mark_chosen()` must call `_fit_columns()`.** The `Used` column is currently
sized for `✓` alone, because widths are computed from content at `add()` time
and not when a cell's text changes later. Without the refit, `✓ IN USE` is
clipped — the same failure already recorded for the `Polynomial` header in the
search-results window.

Unchanged: `_fit_columns` itself, per-pixel scrolling on both axes, column
order, and the `HYPERPARAMS`/`USED` constants.

## 3. The button names its referent

`btn_use` is rebuilt whenever `_selected` moves, from `_records[_selected]`:

```
Use attempt #2 · hybrid-mlp-cnn · R² 0.883
```

Three fields and no more: the number answers *which*, the tier answers *what
model*, R² test answers *how good*. MAE is excluded — two targets means two
numbers with two units, and the table above already carries them.

**Width.** The footer is `addStretch(1)` followed by Close and Use, so the
button takes its content width. The longest form measures roughly 320 px on the
1320 px dialog and still fits at the narrowest screen clamp the app uses
(`avail.width() - 40`). No elide, no wrap: if a future tier name does not fit,
the fix is a shorter tier name.

The other three states:

| State | Text | Style |
|---|---|---|
| no attempts yet | `Use this model` | disabled |
| selected is the one in use | `✓ Attempt #2 in use` | disabled |
| selected is below baseline | `⚠ Use attempt #2 · below baseline` | enabled, amber |

**Below baseline warns but does not block.** `verdict.beats_baseline` false
means the model did not beat a mean predictor. The engineer keeps the decision;
the app refuses to hide that the model has no signal. R² and tier are dropped
from that label deliberately — putting a good-looking number beside a warning
softens it.

**Amber is a local stylesheet on the button, not `amber_style()`.** That helper
produces a cream advisory box with a border, the wrong shape for a button.
Returning to a normal state must clear the stylesheet so the global
`QPushButton#Primary` rule applies again; stylesheets stacked over an
objectName are the easiest way to lose the primary style permanently.

**Adopting disables the button until selection moves.** This also removes a
latent duplicate: `_on_use` appends a record through `main_window`, and today
the button stays enabled, so two clicks append the same attempt twice.

## 4. The banner follows, the chart does not

`_on_selection_changed` calls `banner.set_verdict()` with the selected
attempt's verdict and `progress_unit(record.tier)` — **the tier of that
attempt, never the model panel's**, since attempts may differ in tier and the
unit word ("epoch" vs "component") comes with it.

The suggestion button stays live. Filling the form with the advice from an
older attempt is exactly what an engineer inspecting an older attempt wants.

**The loss curve keeps showing the last run.** Replaying an old attempt would
mean storing every epoch series, and the curve adds nothing to the adoption
decision — the metrics do. To stop it lying, `LiveLossChart` gains a caption
line when the selected attempt is not the one plotted:

```
Showing attempt #4 · selected attempt #2
```

The caption label is the one added for the one-point sweep note (2026-08-03),
the second occupant of the 260 px chart floor, carrying `QSizePolicy.Fixed` so
it stays a constant ~22 px strip. **It now has two writers**, and both can be
true at once — a one-point sweep whose attempt is not the selected one. The
caption text is therefore composed in one place from the two notes joined, not
written by whichever code path ran last.

## Testing

Widget tests (`tests/test_training_studio_widgets.py`):

- `attempt_selected` carries the attempt number, not the row index, after rows
  have shifted — add three attempts, select the bottom row, assert the number.
- `add()` leaves the new row selected even when an older row was selected first.
- `mark_chosen()` leaves the `Used` column wide enough for `✓ IN USE`. Per the
  standing rule in `CLAUDE.md`, this test must `show()` the widget and apply
  `build_qss()`, or it passes against the unfixed code.

Dialog tests (`tests/test_training_studio.py`):

- After two attempts the button names #2; selecting row for #1 renames it to #1
  and the banner headline changes to #1's verdict.
- Clicking the button emits `model_accepted` with the *selected* attempt's
  outcome, not the newest — the direct-worker path (`direct=True`) makes this
  runnable without a thread.
- The button disables after adoption and re-enables when selection moves.
- A below-baseline verdict leaves the button enabled with the warning text.
- `selected_attempt_record.n` equals the selected number.

Existing tests pinned to `studio.btn_use.isEnabled()` and to
`last_attempt_record` are updated; the property rename is what makes them fail,
which is the intent.

## Out of scope

- Replaying old loss curves.
- Sorting or filtering attempt history, or a "best so far" marker. Selecting an
  attempt is the request; ranking them is a separate question about which metric
  ranks, and the flat cross-validation surface recorded in `CLAUDE.md` says that
  question is not simple.
- Re-adopting an attempt from a previous run loaded off disk. `run_meta.json`
  stores records, not models; the models are not all on disk.
