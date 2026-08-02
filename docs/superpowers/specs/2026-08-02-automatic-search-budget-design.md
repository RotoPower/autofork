# Automatic search budget — design

**Date:** 2026-08-02
**Status:** approved, not yet implemented
**Supersedes:** the manual Configs field introduced in
`2026-07-31-tuning-search-space-design.md`

## 1. The problem

The Tuning toggle asks the engineer for a number they have no way to choose.

"Configs" is the number of configurations the first rung screens. To answer it
well you would need to know that Optuna's TPE sampler spends its first four
draws on random startup, that a wider search over a small grid overfits the
search itself, and roughly how much of a space a given number of samples
covers. None of that is on screen, and none of it is the engineer's job. The
field currently defaults to `configs_for_rows(n_rows)` — 15 on the default
78-row grid — which is scaled to the *matrix*, and so says nothing about the
parameters the engineer just ticked. Ticking four more boxes does not change
it.

The field is therefore jargon carrying a number that is already wrong for the
question it appears next to.

## 2. What replaces it

The field is deleted. The budget is derived from two things the engineer has
already decided:

- **what they ticked** — the size of the search space
- **how many rows the matrix has** — already known, already used

and reported as a plain sentence above the button that spends it:

```
[x] Tuning
    ...search-space form...

    Trying 20 configurations · ≈ 0.4 s
    [        Run search        ]
```

No input, no validation, nothing to get wrong.

## 3. The formula

Information content, not dimension count. Each parameter contributes the bits
it adds to the space; the total is multiplied by a configurations-per-bit
constant and a row multiplier.

```
bits(spec)  = log2(len(spec.choices))     for kind == "choice"
            = CONT_BITS                    otherwise

CONFIGS_PER_BIT = 2.25
CONT_BITS       = 4.0        # a continuous range is worth ~16 samples
ROW_MULTIPLIERS = ((100, 1.0), (500, 1.5), (2000, 2.0))
TOP_MULTIPLIER  = 2.5

configs = clamp(round(CONFIGS_PER_BIT * Σ bits * row_multiplier),
                MIN_CONFIGS, MAX_CONFIGS)
```

`MIN_CONFIGS = 5` moves from `model_panel.py` to `tuning.py`, beside the formula
that now applies it; `MAX_CONFIGS = 80` is already there. Both keep their
existing reasons: below five, every TPE draw is random startup
(`TPE_STARTUP_TRIALS = 4`) and the search is a random search wearing a Bayesian
label; eighty is the ceiling `configs_for_rows` already tops out at.

The row thresholds are deliberately the same `(100, 500, 2000)` as
`ROW_BUDGETS`. Rows scale the budget rather than setting it: the same reason
`configs_for_rows` exists (a full-size search against a small grid overfits the
search itself) applies as a *cap on ambition*, not as the source of the number.

**Why bits rather than one budget per ticked parameter.** Ticking `whiten`
(2 values) is not the same amount of extra work as ticking `n_components`
(10 values). Bits price them at 1 and 3.3 respectively, which is the ratio of
the work actually added. A per-dimension formula prices them the same, and on
PCR's full space it overshoots to 56 where the agreed target was ~40.

**Why not √(space size).** PCR's full space is 360 cells × 2 continuous
dimensions; its square root alone is 96, so that formula saturates at the
ceiling almost everywhere and stops distinguishing spaces at all.

Measured against the real schema, on the default 78-row grid:

| Ticked | Budget |
|---|---|
| PCR default (`n_components`, `head`, `alpha`) | 20 |
| PCR, everything ticked | 37 |
| `n_components` alone | 7 |
| `whiten` alone | all 2 |
| `whiten` + `poly_degree` | all 4 |
| Hybrid default (`lr`, `batch_size`) | 14 |

## 4. Small spaces are enumerated, not sampled

When every ticked parameter is a `choice` and the cell count is at most the
computed budget, the space is finite and small enough to run whole. Sampling it
would be strictly worse: TPE would draw duplicates, and "Trying 5
configurations" over a space with 2 possibilities reads as a bug.

`enumerate_space(specs)` returns the distinct configurations in that case and
`None` otherwise. It applies the same `depends_on` rule as `suggest_config` — a
dependent parameter is held at its default for parent values that do not call
for it, and the resulting duplicates collapse. Today both dependent parameters
(`alpha`, `gamma`) are `log_float`, so their presence already sends the space
down the sampled path and the rule never fires here; it is implemented anyway,
because the condition that makes it dead is `spec.kind`, which a future
choice-valued dependent would change. `quick_tune` draws from it in place of
`study.ask()` on the first rung, so each cell runs exactly once and the reported
`configs` is the true count.

**This path deliberately bypasses Optuna**, and the reason is `depends_on`, not
a limitation of the samplers. Three things were measured on Optuna 4.9.0, over
a 6-cell space:

- **TPE** covered only 5 distinct cells in 6 draws. A probabilistic sampler
  cannot honour a promise of "all N combinations", so it is out.
- **`GridSampler` and `BruteForceSampler` both cover every cell exactly once**
  under ask-and-tell. Each raises `RuntimeError` from `study.stop()` on the
  *final* `tell`, but the score is recorded first and every trial completes —
  so the exception is an end-of-grid signal, not a blocker. An earlier draft of
  this document claimed this ruled them out; that claim was wrong.

What rules them out is that a grid must be declared up front as a flat `dict` of
value lists, while `suggest_config` draws conditionally: `alpha` is only sampled
when `head` calls for it. A grid cannot express that, so it would count
`head=linear × alpha=1e-3` and `head=linear × alpha=1e-2` as two cells when they
are one model — the exact duplication `depends_on` exists to prevent
(`CLAUDE.md`: two models differing only in a value neither reads are not two
trials). The promised count and the run count would diverge, and the sentence
would have to soften to "up to N combinations".

That divergence is latent rather than active today — both dependent parameters
are continuous, so no space reaches this path with one — but adopting a sampler
whose cell model contradicts `depends_on` would make the count wrong the moment
a choice-valued dependent is declared. Enumerating in our own code reuses the
rule `suggest_config` already implements, so the count shown is the count run.
It also avoids catching-and-ignoring a `RuntimeError` on every enumerated
search, which would suppress genuine errors alongside the end-of-grid one.

Nothing is lost by skipping the sampler here: when every cell will be tried,
there is nothing left to model.

The sampled path is unchanged — Optuna TPE, ask-and-tell, no pruner, exactly as
today.

Two consequences to get right:

**Enumeration replaces rung-1 draws only.** The ladder is untouched. An
all-choice tick set is reachable on the hybrid tier too (`batch_size` alone, 4
values), where `ladder(4)` is `((4, 25), (1, 50), (1, 100))` — the four cells
run on the first rung and promotion proceeds as usual. On a closed-form tier the
ladder is one flat rung, so enumeration is the whole search.

**The parameter ceiling still prunes.** A cell over `PARAMS_PER_ROW * n_train`
is skipped exactly as a sampled configuration is, minus the `study.tell(FAIL)`
that has no study to report to. The count shown must therefore be the cells that
will actually run, computed after the ceiling filter — otherwise "all 4
combinations" is a claim the search does not honour.

## 5. What changes where

**`core/tuning.py`** (no Qt; the formula is pure arithmetic)

- add `CONT_BITS`, `CONFIGS_PER_BIT`, `ROW_MULTIPLIERS`, `TOP_MULTIPLIER`
- add `space_bits(specs) -> float`
- add `configs_for_space(specs, n_rows) -> int`
- add `enumerate_space(specs) -> tuple[dict, ...] | None`
- `quick_tune` first rung draws from `enumerate_space` when it returns a list,
  from `study.ask()` otherwise
- `configs_for_rows` **stays**: it remains the worker's default for
  `n_configs=0`, the non-UI path

**`ui/widgets/training_studio/model_panel.py`**

- delete `configs_edit` and `MAX_CONFIGS_FIELD`; `MIN_CONFIGS` moves to
  `tuning.py`
- delete the `HyperparamError("configs", ...)` branch from `search_space()`
- `configs` becomes derived: `configs_for_space(space, self._rows)` over the
  space that will actually be searched — the ticked specs when the toggle is
  open, `search_specs(tier)` when it is closed
- `set_rows` stops writing to the field; it only banks `_rows`
- `configs_row` holds only the button
- `_refresh_estimate` reads the derived number and reports
  `Trying N configurations · ≈ T s`, or `Trying all N combinations · ≈ T s` on
  the enumerated path

**Unchanged:** `estimate_seconds`, `ladder`, `ladder_units`, the `WARN_SECONDS`
amber threshold, `TuningResult.configs`, and what `run_meta.json` records.

## 6. Accepted cost

The engineer loses manual control of the budget. There is no longer a way to
run 80 configurations over a small space out of curiosity. This follows
directly from deleting the field, and can be restored later as an advanced
setting without disturbing the formula — the derived number would simply become
that setting's default.

## 7. Tests that move

Seven assertions in `tests/test_training_studio_widgets.py` are pinned to the
field (`"12 configs"`, `panel.configs == 15`, the two `HyperparamError`
round-trips, `configs_row.isEnabled()`). The `studio` fixture in
`tests/test_training_studio.py` sets `configs_edit` to `"5"` to keep searches
short, as do three tests in that file; they must instead tick a small space, or
assert against the derived number.

No test may pin a particular winning configuration — the cross-validated
surface is flatter than its own fold noise, as recorded in `CLAUDE.md`.
