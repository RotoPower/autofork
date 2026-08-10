# Design — a two-speed test suite

**Date:** 2026-08-10
**Status:** Approved (brainstormed with the engineer; implementation inline)

## Problem

The full suite costs ~236 s on a quiet machine and up to ~1867 s on a busy one
(see `memory/autofork-suite-is-cpu-sensitive.md`). The cost is real compute,
not waiting: hybrid-tier torch fits, Optuna searches, PCR sweeps, and ~90
widget tests that build the Studio with its matplotlib figures. A developer
iterating on one widget pays for full model training every run, so the suite
stops being run — which is the real cost.

## Decision

Two speeds, chosen by the engineer per run:

| Invocation | What runs | When |
|---|---|---|
| `pytest` | everything except tests marked `slow`; skipped ones show as `s` with reason `need --runslow` | the daily loop |
| `pytest --runslow` | the full suite | before claiming green |
| `pytest --runslow -n auto` | full suite, parallel across cores | pre-commit verification |

**What "green" means changes with this.** A plain `pytest` pass is no longer a
full verification, and any claim that "the suite passes" must come from a
`--runslow` run. `CLAUDE.md`'s Commands section carries both invocations and
that rule; the visible `s` marks in the default run are the guard against the
skips going unnoticed.

## Mechanics

- **Marker, not directory split.** `slow` is registered in
  `[tool.pytest.ini_options]` (`pyproject.toml`). Tests keep their homes; a
  test moving between speeds is a one-line diff.
- **`--runslow` opt-in flag** — the pytest-documentation pattern:
  `conftest.py` adds the option and a `pytest_collection_modifyitems` hook that
  attaches `skip(reason="need --runslow")` to marked tests when absent.
  Not `addopts = -m "not slow"`: an addopts default silently interacts with any
  user-supplied `-m`, and clearing it (`-m ""`) is unguessable; a named flag
  documents itself in `--help`.
- **Which tests get marked is measured, not guessed.** One `--durations=0`
  full run on a quiet machine draws the line. The line is *what the cost buys*,
  not a bare threshold: long-compute science tests (full hybrid fits, real
  searches, big sweeps) are `slow`; widget tests stay in the default run even
  at 1–2 s each, because they are what catches UI regressions during UI work —
  the work the daily loop exists for.
- **`pytest-xdist` as a dev dependency, not a default.** `-n auto` is opt-in
  on the command line. This repo's width-sensitive widget tests (`show()` +
  `build_qss()` + real layout) are the flake risk under parallel collection;
  stability is verified by repeated `-n auto` runs during implementation, and
  promoting `-n` into a default is a separate later decision once trust is
  earned.
- **Torch threads under xdist.** Each worker process gets
  `torch.set_num_threads(1)` (guarded on `PYTEST_XDIST_WORKER` in the
  environment, applied lazily only if torch is imported) — N workers × default
  BLAS threads oversubscribes every core and makes the parallel run *slower*
  than serial. A plain unparallel run keeps torch's own defaults.

## Not done (YAGNI)

- No test content is thinned: fixtures, epochs and grids stay as they are.
  Cheapening a test changes what it proves; that is its own decision with its
  own measurements, not a side effect of re-bucketing.
- `test_performance.py` is untouched inside (already designed loose); it is
  marked `slow` like any other long-compute test — it trains the hybrid net.
- No CI changes (the repo has no CI configuration).

## Verification

1. `pytest` — fast loop passes; skips visible; wall time recorded.
2. `pytest --runslow` — full suite passes, same test count as before the
   change (nothing lost to collection).
3. `pytest --runslow -n auto` ×3 — full suite passes repeatedly; wall time
   recorded; any flaking test is investigated before the dependency lands.
