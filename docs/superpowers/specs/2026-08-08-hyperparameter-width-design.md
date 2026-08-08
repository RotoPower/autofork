# Hyperparameter width: three surfaces that scroll sideways

**Date:** 2026-08-08
**Status:** design, approved for planning

## The complaint

On the Hybrid MLP + CNN tier, hyperparameters need horizontal scrolling to read.

## What was measured

Three surfaces show hyperparameters. All three overflow, measured on the
engineer's display (1536 x 816, `build_qss()` applied, widgets shown):

| surface | content | viewport | overflow |
|---|---|---|---|
| Model panel form (280 px rail) | 390 px | 262 px | 128 px, **unreachable** |
| Search Results window | 4815 px | 1454 px | 3361 px |
| Attempt History table | 1260 px | 958 px | 302 px |

They share a root cause only in the loose sense that the hybrid tier's 20
hyperparameters (2026-08-06) and their two-word labels break width assumptions
that held at PCR's 7. The three mechanisms are independent and are fixed
independently.

## Surface 1: the model panel form

The worst of the three, because `form_scroll` sets
`setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)` — a deliberate choice from
the 2026-08-02 width spec ("a form that scrolls sideways hides controls behind an
axis nobody thinks to drag"). Content wider than the rail is therefore **clipped,
not scrollable**.

**This is not hybrid-specific.** Measured: all 7 PCR rows and all 20 hybrid rows
sit 128 px past the viewport. The defect has been shipping on the default tier.

### Cause

`QFormLayout` sizes its two columns **uniformly**. The widest label anywhere in
the form sets the label column for every row; the widest field sets the field
column. Both tiers land on exactly 390 px, by coincidence of different causes:

| tier | widest label | widest field | + 6 px spacing |
|---|---|---|---|
| `pcr` | 168 (`Kernel width`) | 216 (`linear/ridge/kernel-ridge` combo) | 390 |
| `hybrid-mlp-cnn` | 238 (`Branch projection`) | 146 (`none/cosine/plateau` combo) | 390 |

A `QComboBox`'s minimum size hint is its widest item plus chrome, so one long
enum value — `kernel-ridge` — sets the field column for parameters whose values
are `1` or `16`.

### Fix

Both columns, because either alone fails. Measured:

| change | PCR overflow | hybrid overflow |
|---|---|---|
| baseline | 128 px | 138 px |
| combo floor 90 px only | 2 px | 82 px |
| label cap 150 px only | 128 px | 50 px |
| **combo floor 90 px + label cap 150 px** | **0** | **0** |

Each alone leaves the form clipped, and they fail on different tiers: the label
cap does nothing for PCR (whose 216 px combo is the binding constraint) and the
combo floor leaves hybrid 82 px over (whose 238 px label is).

- **Combos** take `QSizePolicy.Ignored` horizontally with a 90 px minimum width.
  This is the same technique the 2026-08-02 spec already applies to range fields,
  for the same reason: a content-derived hint imposes a floor nothing needs.
- **Labels** cap at 150 px and elide, with the full text on a tooltip.

150 px is the largest cap that fits both tiers, which is why it is not smaller.

### Elide, not abbreviate

Two ways to shorten a label: rewrite it (`Branch projection` -> `Branch proj`) or
elide it. Elision is chosen.

Abbreviation invents a vocabulary the engineer must decode, and `spec.label` is
**shared** — the same string is a Search Results column header — so an
abbreviation would propagate to a surface that has room for the full text.
Elision degrades gracefully, is reversible on hover, and touches no schema.

**Accepted cost:** at a 150 px cap, 15 of 20 hybrid labels elide (5 of 7 PCR
labels do not). Real, and the reason the cap is as large as it is.

## Surface 2: the Search Results window

### Cause (a): columns for parameters the search never varied

`trial_columns()` emits one column per `specs_for(tier)` — every hyperparameter
the tier declares, whether or not this search varied it. An unvaried parameter
has no key on any `TrialRecord`, so its column carries `—` in every row.

`set_result` already receives the answer: `result.search_space`.

The column set comes from `search_space`, with declaration order preserved by
filtering `specs_for(tier)` against it. The existing rule stands and its reason is
unchanged: order comes from the schema, **never** from a union over trial dicts,
because `suggest_config` writes a dependent parameter's key only on the branch
that draws it.

### Cause (b): ResizeToContents sizes to the header

Every hybrid label is a two-word phrase. `Branch projection` is a 204 px header
over a 12 px value (`0`). The header, not the data, sets the column.

Headers wrap at the space.

### Measured, together

| parameters searched | today | (a) | (a) + (b) |
|---|---|---|---|
| 19 (everything searchable) | 4815 | 4053 | 2821 |
| **12 (tier-1 default)** | 4815 | 2702 | **1834** |
| 3 | 4815 | 987 | 847 |

### The honest limit

The tier-1 default search still overflows a 1454 px viewport by 380 px. A
19-parameter search still scrolls badly. Nineteen columns of real data do not fit
1454 px, and no column will be hidden to make the number look better.

The promise is: **small searches fit outright; the default search scrolls 380 px
instead of 3361 px** — an 89% reduction. `_widen_to_fit` already grows the window
to the screen clamp, so it takes what the display allows.

## Surface 3: the Attempt History table

### Cause

`_fit_columns` gives each column its natural width from `sizeHintForColumn`.
Three columns dominate:

| column | width | content |
|---|---|---|
| `Model` | 203 px | `hybrid-mlp-cnn` |
| `MAE` | 203 px | `angle = 8.42°` / `load = 1.19 kN` |
| `RMSE` | 203 px | same shape |

609 px of the 1260 px total.

### Fix

Cap the natural width of those columns. Their content is a fixed format, so the
true need is measurable rather than whatever `sizeHintForColumn` returns with cell
padding.

**The exact cap is measured during implementation, not fixed here.** Writing an
unverified number into a spec is how a plan inherits a guess.

The even-surplus split and its reentrancy guard are untouched — the cap changes
what `_natural_widths` reports, not how surplus is shared.

## Testing

One test per surface, each asserting content width <= viewport width at
1536 x 816.

Every test **must** `show()` the widget and apply `build_qss()`. Both are
mandatory and both are load-bearing:

- An unlaid-out table reports a stretched width that collapses on screen.
- Unthemed, the theme's larger header font is missing, and columns that overflow
  in the shipped app fit in the test.

`CLAUDE.md` records both traps from the 2026-08-03 work, and the 2026-08-08
scrolling fix hit the second one again.

Surface 2's test pins the **12-parameter tier-1 default** space. Pinning 19 would
be a permanently-red test for a target that cannot be met.

Each test is verified red against the unfixed widget before it is called done.

## Out of scope

- **Shortening the schema labels.** They live in `core/hyperparams.py`, are shared
  across all three surfaces, and belong to the science layer.
- **Changing which hyperparameters the hybrid tier declares.** The 2026-08-06 spec
  establishes that membership comes from conventional practice, never from sweeps
  on this synthetic grid.
- **Turning the model panel's horizontal scrollbar on.** The 2026-08-02 reasoning
  holds; the rows are made to fit instead.
