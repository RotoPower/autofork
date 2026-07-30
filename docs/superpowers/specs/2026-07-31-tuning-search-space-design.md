# Engineer-defined search space — design

**Date:** 2026-07-31
**Status:** approved, not yet implemented
**Touches:** `core/hyperparams.py`, `core/tuning.py`, `workers/training_worker.py`,
`ui/widgets/training_studio/model_panel.py`, `ui/widgets/training_studio/dialog.py`

## Problem

Auto-tune already exists: `core/tuning.py` runs Optuna TPE over a
successive-halving ladder, reachable from the model panel or the verdict banner's
plateau advice. What the engineer cannot do is say **what** it searches. The
ranges come from `HYPERPARAM_SCHEMA`, the searched set comes from a coarse
tier-1/tier-2 split behind an "Extended search" checkbox, and the budget comes
from a constant. An engineer who knows the learning rate matters only below 1e-3
on this bench has no way to say so, and spends the whole ladder rediscovering it.

This adds a **Tuning toggle** that turns the hyperparameter form into a search
space: per-parameter opt-in, a range or choice subset for each, and an explicit
configuration count.

### A bug this lands on

`configs_for_rows()` is dead code in the app path. `dialog.py` sets
`self.tune_configs = TUNE_CONFIGS` (12) once and never reassigns it; the worker
falls back to `configs_for_rows(len(df))` only when `n_configs` is falsy, so 12
always wins. The 15 → 30 → 50 → 80 row-scaling the 2026-07-28 spec introduced,
and which CLAUDE.md documents, has never run from the UI — and the panel's
estimate label reads "12 configs" for the same reason. The Configs field replaces
that plumbing with an explicit value defaulting to `configs_for_rows(n_rows)`,
which is what finally makes the documented behaviour real.

## Decisions

| Decision | Choice | Why |
|---|---|---|
| What the fields control | Search ranges and budget | The capability that does not exist yet. Revealing the existing controls would be pure re-layout. |
| Range limits | Narrow within the schema only | `quick_tune` ends with `validate_hyperparams(winner)`, which enforces `spec.low`/`high` — a wider search could propose a config that then fails validation. The bounds also encode findings: `lr`'s ceiling is 1e-2 because Adam went unstable above it. |
| Opt-in | Per-parameter checkbox | One mechanism instead of two. "Extended search" was a coarse proxy for exactly this choice, so it is deleted; `HyperparamSpec.tier` supplies the default checked state. |
| Representation | Narrowed `HyperparamSpec` | `suggest_config` already reads `spec.low`/`high`/`choices` and never consults the schema, so a narrowed spec **is** a search space. Nothing downstream changes. |
| Layout | Two-line rows | The rail affords ~258 px. One line per parameter forces `Learn.rate`/`W.decay` abbreviations — the exact failure the 2026-07-29 tier-label fix was written to undo. |
| Handoff | Toggle flips off on completion | Train always reads single values, never a mode. One source of truth for "what will train". |

## Core

### `hyperparams.py`

```python
def narrow(spec, low=None, high=None, choices=None) -> HyperparamSpec:
    """A sub-range of `spec`. Raises HyperparamError if it is not contained."""
```

Built on `dataclasses.replace` — the dataclass is already frozen, so this is the
idiomatic move and the result is a normal `HyperparamSpec` every existing
consumer accepts. It raises when the requested range is not contained in the
spec's own bounds, when `low > high`, or when a choice set is empty or is not a
subset of `spec.choices`.

Error fields are `f"{spec.name}_low"` and `f"{spec.name}_high"`, because a row
now owns two editors and NFR-4 requires the report to name the offending one. The
panel registers its editors under the same keys, so `set_error` still focuses the
exact field.

`HyperparamSpec.tier` keeps its meaning and gains a second job: it is each
parameter's **default checked state** (tier 1 checked, tier 2 unchecked). The
Extended-search checkbox disappears; the knowledge it carried does not.

### `tuning.py`

- `quick_tune(..., specs=None)` — `None` preserves today's behaviour
  (`search_specs(tier)`), so every existing call site and test is unaffected.
- `search_specs(tier)` loses its `extended` parameter and becomes "the default
  space for this tier". Keeping the flag alongside per-parameter checkboxes would
  be two controls governing one decision.

Nothing else in the module changes. `suggest_config`, `ladder`, `budget_applies`,
the parameter-ceiling filter and `estimate_seconds` all read the spec objects
they are handed. This is what makes the feature cheap: the search machinery was
already parameterised by specs; only the source of those specs moves.

### Budget

The Configs field accepts **5..80**. The floor is not arbitrary:
`TPE_STARTUP_TRIALS = 4`, so below about five configurations every draw is random
startup and TPE never models anything — the search would be a random search
wearing a Bayesian label. The ceiling is the existing `MAX_CONFIGS`. Default is
`configs_for_rows(n_rows)`. `estimate_seconds` and the two-click confirm above
`WARN_SECONDS` already take `n_configs` and simply start receiving a real one.

## Panel

The `Tuning` checkbox sits on the HYPERPARAMETERS eyebrow row, governed by the
same `is_iterative(tier)` predicate that already hides Auto-tune — PCR shows no
toggle, and `CLOSED_FORM_NOTE` keeps explaining why.

`_build_form()` gains a mode:

- **Off** — today's form, unchanged.
- **On** — each searchable parameter becomes two rows: checkbox plus label, then
  an indented range editor (two line edits; a row of small checkboxes for
  `batch_size`). The epoch parameter keeps a plain single-value row with no
  checkbox, because the ladder owns it per rung and `search_specs` has always
  excluded it.

Editor keys become `name`, `name_low`, `name_high`, `name_choices`.

`Auto-tune` is renamed **Run search** and shown only while the toggle is on; its
arm-and-confirm behaviour above `WARN_SECONDS` is unchanged.

New `search_space()` returns the narrowed specs, raising `HyperparamError` with
its field. `values()` is untouched when the toggle is off.

## Flow

The dialog passes narrowed specs and the configs value to the worker's `tune`
slot; `extended` is replaced by `specs`. **The `@Slot(object, str, int, int,
bool)` decorator must change with it** — a stale slot signature on a queued
connection fails at call time, not at import, so this is the one change here that
tests must pin rather than trust.

On `tuned`, the dialog fills stage 2 as it does today and then switches the
toggle **off**, so the winner is visible and editable as ordinary single values.
The panel retains the ranges, so toggling back on restores the space for a
second, narrower search.

The verdict banner's plateau advice still launches a search in one click, using
whatever space the panel holds, and turns the toggle on so the engineer can see
which space was spent.

## Validation and persistence

Contained-sub-range, inverted-range and empty-choice-set errors all report
against their field (NFR-4).

Tuning on with nothing checked **disables Run search with a reason** rather than
failing after the click. There is no useful search to run, and a disabled control
that explains itself beats an error dialog.

The attempt in `run_meta.json` records the space and the configs count beside
`source: "tuned"`:

```json
{"source": "tuned", "configs": 15,
 "search_space": {"lr": {"low": 1e-4, "high": 1e-3},
                  "batch_size": {"choices": [8, 16, 32]}}}
```

NFR-2 holds that the same envelope, target and seed reproduce the model. Once the
engineer defines the space, the space is one of those inputs.

## Testing

| Case | Assertion |
|---|---|
| `narrow` accepts | A contained sub-range returns a `HyperparamSpec` with the new bounds |
| `narrow` rejects | Superset, inverted (`low > high`), empty choice set, non-subset choices |
| Error field | The raised `HyperparamError.field` is `lr_low` / `lr_high`, not `lr` |
| Space is honoured | Across every trial of `quick_tune(specs=…)`, no proposed value falls outside the narrowed space |
| Default unchanged | `quick_tune(specs=None)` proposes from the full tier-1 space, as today |
| Budget default | A 78-row matrix reaches `quick_tune` with 15 configs, not 12 — the regression guard for the dead-code bug |
| Toggle gating | No Tuning checkbox on PCR; present on the hybrid tier |
| Form rebuild | Toggling on replaces single-value editors with range editors; toggling off restores them |
| Field focus | An out-of-schema bound reports against its own editor and focuses it |
| Handoff | A completed search leaves the toggle off and the winner in the single-value fields |
| Nothing checked | Run search is disabled and the reason is shown |

## Out of scope

- **Tuning for PCR.** It sweeps its own single knob closed-form on every train
  (`is_iterative("pcr")` is `False`), so a search has no budget to allocate. If
  the per-target `k` work from the 2026-07-30 selection audit lands, revisit.
- **Widening beyond the schema.** Would require relaxing `validate_hyperparams`
  and would let a tuned run train on a value the manual form rejects.
- **Cross-validated trial scoring.** `quick_tune` deliberately scores on one
  held-out split; changing that is a separate decision with its own budget cost.
