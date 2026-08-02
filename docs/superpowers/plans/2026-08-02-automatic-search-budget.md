# Automatic Search Budget Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Delete the manual "Configs" field and derive the search budget from the
information content of the ticked search space and the matrix row count, running
small all-choice spaces exhaustively instead of sampling them.

**Architecture:** Two pure functions in `core/tuning.py` (`space_bits`,
`configs_for_space`) compute the budget from `HyperparamSpec` objects the panel
already builds. A third (`enumerate_space`) returns every cell of a finite
all-choice space when it fits inside that budget, or `None`. `quick_tune` draws
its first rung from the enumeration when there is one and from `study.ask()`
otherwise; the ladder, the estimate, and `run_meta.json` are untouched. The model
panel loses `configs_edit` and reports the derived number as a sentence above the
button that spends it.

**Tech Stack:** Python 3.12, PySide6, Optuna 4.9.0, pytest / pytest-qt.

## Global Constraints

- `core/` imports no Qt. `space_bits`, `configs_for_space` and `enumerate_space`
  are pure arithmetic and belong there.
- `MIN_CONFIGS = 5` moves from `model_panel.py` to `tuning.py`; `MAX_CONFIGS = 80`
  is already in `tuning.py` and keeps its value and its reason.
- `configs_for_rows` **stays** in `tuning.py`: it remains the worker's default for
  `n_configs=0` (the non-UI path), and `tests/test_tuning.py::test_budget_scales_with_matrix_rows`
  and `tests/test_training_worker.py` keep asserting it.
- `estimate_seconds`, `ladder`, `ladder_units`, `WARN_SECONDS`, the
  `TuningResult` field names, and what `run_meta.json` records do not change.
- No test may pin a particular winning configuration or a particular
  `n_components` — the cross-validated surface is flatter than its own fold
  noise (`CLAUDE.md`).
- Constants, exact values from the spec:
  `CONFIGS_PER_BIT = 2.25`, `CONT_BITS = 4.0`,
  `ROW_MULTIPLIERS = ((100, 1.0), (500, 1.5), (2000, 2.0))`,
  `TOP_MULTIPLIER = 2.5`, `MIN_CONFIGS = 5`, `MAX_CONFIGS = 80`.
- Run tests with `./.venv/Scripts/python.exe -m pytest`.
- The suite is CPU-sensitive (236 s quiet vs 1867 s busy) — check machine load
  before calling a slow test a regression.
- Commit after every task.

## File Structure

| File | Responsibility after this change |
|---|---|
| `autofork/core/tuning.py` | adds the four constants, `space_bits`, `configs_for_space`, `enumerate_space`; `quick_tune`'s rung-1 draw branches on the enumeration |
| `autofork/ui/widgets/training_studio/model_panel.py` | loses `configs_edit`, `MAX_CONFIGS_FIELD`, `MIN_CONFIGS` and the `HyperparamError("configs", …)` branch; gains a derived `configs` and a `_search_budget()` helper; `_refresh_estimate` writes the new sentence |
| `tests/test_tuning.py` | new tests for the three functions and the enumerated rung |
| `tests/test_training_studio_widgets.py` | seven assertions move off the field onto the derived number |
| `tests/test_training_studio.py` | the `studio` fixture and four tests stop setting the field |
| `CLAUDE.md` | one paragraph recording the change |

## Measured reference values

These are computed against the real schema and are what the tests below assert.
Verified before writing this plan.

| Space | bits | 78 rows → configs |
|---|---|---|
| `search_specs("pcr")` (`n_components`, `head`, `alpha`) | 8.91 | 20 |
| `searchable_specs("pcr")` (all seven) | 16.49 | 37 |
| `n_components` alone | 3.32 | 7 |
| `whiten` alone | 1.00 | 5 (clamped) |
| `whiten` + `poly_degree` | 2.00 | 5 (clamped) |
| `search_specs("hybrid-mlp-cnn")` (`lr`, `batch_size`) | 6.00 | 14 |
| `searchable_specs("hybrid-mlp-cnn")` (all three) | 10.00 | 22 |
| `batch_size` alone | 2.00 | 5 (clamped) |

---

### Task 1: The budget formula

**Files:**
- Modify: `autofork/core/tuning.py` (constants beside `MAX_CONFIGS` at line 41; functions after `configs_for_rows`)
- Test: `tests/test_tuning.py`

**Interfaces:**
- Consumes: `HyperparamSpec` (`kind`, `choices`) from `core.hyperparams`; `MAX_CONFIGS` already in this module.
- Produces:
  - `MIN_CONFIGS: int = 5`, `CONFIGS_PER_BIT: float = 2.25`, `CONT_BITS: float = 4.0`,
    `ROW_MULTIPLIERS: tuple[tuple[int, float], ...]`, `TOP_MULTIPLIER: float = 2.5`
  - `space_bits(specs: tuple[HyperparamSpec, ...]) -> float`
  - `configs_for_space(specs: tuple[HyperparamSpec, ...], n_rows: int | None) -> int`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_tuning.py`:

```python
def test_bits_price_a_choice_by_how_many_values_it_offers():
    """Ticking `whiten` (2 values) is not the same work as `n_components` (10)."""
    from autofork.core.tuning import space_bits

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    assert space_bits((specs["whiten"],)) == pytest.approx(1.0)
    assert space_bits((specs["head"],)) == pytest.approx(1.585, abs=1e-3)
    assert space_bits((specs["n_components"],)) == pytest.approx(3.322, abs=1e-3)


def test_a_continuous_range_is_worth_a_fixed_number_of_bits():
    """A range has no cell count, so it is priced at ~16 samples (CONT_BITS)."""
    from autofork.core.tuning import CONT_BITS, space_bits

    alpha = next(s for s in searchable_specs("pcr") if s.name == "alpha")
    assert space_bits((alpha,)) == pytest.approx(CONT_BITS)


def test_bits_add_across_the_ticked_parameters():
    from autofork.core.tuning import space_bits

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    pair = (specs["whiten"], specs["poly_degree"])
    assert space_bits(pair) == pytest.approx(2.0)
    assert space_bits(()) == 0.0


def test_the_budget_is_derived_from_the_space_the_engineer_ticked():
    """The numbers the design records against the real schema, at 78 rows."""
    from autofork.core.tuning import configs_for_space

    assert configs_for_space(search_specs("pcr"), 78) == 20
    assert configs_for_space(searchable_specs("pcr"), 78) == 37
    assert configs_for_space(search_specs("hybrid-mlp-cnn"), 78) == 14


def test_ticking_more_parameters_raises_the_budget():
    """The complaint the field could not answer: four more ticks changed nothing."""
    from autofork.core.tuning import configs_for_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    narrow_space = (specs["n_components"],)
    wide_space = (specs["n_components"], specs["head"], specs["alpha"])
    assert configs_for_space(wide_space, 78) > configs_for_space(narrow_space, 78)


def test_rows_scale_the_budget_rather_than_setting_it():
    """Same space, more rows, more ambition -- but the space is still the source."""
    from autofork.core.tuning import configs_for_space

    space = searchable_specs("pcr")
    assert configs_for_space(space, 78) == 37
    assert configs_for_space(space, 250) < configs_for_space(space, 1000)
    assert configs_for_space(space, 1000) < configs_for_space(space, 5000)


def test_the_budget_is_clamped_at_both_ends():
    """Below MIN_CONFIGS every TPE draw is random startup; MAX_CONFIGS is the
    ceiling configs_for_rows already topped out at."""
    from autofork.core.tuning import MAX_CONFIGS, MIN_CONFIGS, configs_for_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    assert configs_for_space((specs["whiten"],), 78) == MIN_CONFIGS
    assert configs_for_space(searchable_specs("pcr"), 100_000) == MAX_CONFIGS
    assert configs_for_space((), 78) == MIN_CONFIGS


def test_an_unknown_row_count_still_gives_a_budget():
    """The panel draws its estimate before a matrix ever arrives."""
    from autofork.core.tuning import configs_for_space

    assert configs_for_space(search_specs("hybrid-mlp-cnn"), None) == 14
```

- [ ] **Step 2: Run them to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -k "bits or budget_is or ticking_more or rows_scale or clamped or unknown_row" -v`
Expected: FAIL with `ImportError: cannot import name 'space_bits' from 'autofork.core.tuning'`

- [ ] **Step 3: Add the constants**

In `autofork/core/tuning.py`, replace the block ending at `MAX_CONFIGS = 80`
(line 41) with:

```python
# Configurations the first rung screens, unless the caller says otherwise.
TUNE_CONFIGS = 12
# Configurations to screen, by matrix size. A full-size search against a small
# grid overfits the search itself, and the wider configurations would carry more
# parameters than there are training rows.
ROW_BUDGETS = ((100, 15), (500, 30), (2000, 50))
MAX_CONFIGS = 80
# Below five, every TPE draw is random startup (TPE_STARTUP_TRIALS = 4) and the
# search is a random search wearing a Bayesian label. Lived in model_panel.py
# while the engineer typed the number; it now belongs beside the formula that
# applies it.
MIN_CONFIGS = 5

# The derived budget: information content, not dimension count. Each parameter
# contributes the bits it adds to the space; the total is multiplied by a
# configurations-per-bit constant and a row multiplier.
#
# Bits rather than one budget per ticked parameter because ticking `whiten`
# (2 values) is not the same amount of extra work as ticking `n_components`
# (10). Bits price them at 1 and 3.3, which is the ratio of the work actually
# added; a per-dimension formula prices them the same.
CONFIGS_PER_BIT = 2.25
# A continuous range has no cell count. Four bits is worth ~16 samples, which is
# what a log-scaled range over three decades needs before TPE has anything to
# model.
CONT_BITS = 4.0
# Deliberately the same thresholds as ROW_BUDGETS: rows scale the budget rather
# than setting it, so the reason configs_for_rows exists applies here as a cap on
# ambition, not as the source of the number.
ROW_MULTIPLIERS = ((100, 1.0), (500, 1.5), (2000, 2.0))
TOP_MULTIPLIER = 2.5
```

- [ ] **Step 4: Add the two functions**

Immediately after `configs_for_rows` (which keeps its body unchanged), add:

```python
def space_bits(specs: tuple[HyperparamSpec, ...]) -> float:
    """Information a search space carries, in bits.

    A choice contributes log2 of the values it offers; a range contributes
    CONT_BITS, because a continuous parameter has no cell count to measure.
    """
    total = 0.0
    for spec in specs:
        if spec.kind == "choice":
            total += math.log2(len(spec.choices))
        else:
            total += CONT_BITS
    return total


def _row_multiplier(n_rows: int | None) -> float:
    """How much ambition the matrix size affords. Unknown reads as the smallest."""
    if not n_rows:
        return ROW_MULTIPLIERS[0][1]
    for limit, multiplier in ROW_MULTIPLIERS:
        if n_rows < limit:
            return multiplier
    return TOP_MULTIPLIER


def configs_for_space(
    specs: tuple[HyperparamSpec, ...], n_rows: int | None
) -> int:
    """Screening budget for the space the engineer ticked, on a matrix of n_rows.

    This is what replaced the manual Configs field. The engineer had no way to
    choose that number: it required knowing TPE's startup behaviour and how much
    of a space a given sample count covers, and the default it carried was scaled
    to the matrix, so ticking four more parameters did not move it.
    """
    raw = CONFIGS_PER_BIT * space_bits(specs) * _row_multiplier(n_rows)
    return max(MIN_CONFIGS, min(MAX_CONFIGS, round(raw)))
```

`math` is already imported at the top of the module.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -v`
Expected: PASS, including the pre-existing `test_budget_scales_with_matrix_rows`
(`configs_for_rows` is untouched).

- [ ] **Step 6: Commit**

```bash
git add autofork/core/tuning.py tests/test_tuning.py
git commit -m "feat(core): derive the search budget from the space's information content"
```

---

### Task 2: Enumerating a small finite space

**Files:**
- Modify: `autofork/core/tuning.py` (after `configs_for_space`; `_default_of` and `suggest_config` already exist above the insertion point is false — `_default_of` sits at line 162, so place `enumerate_space` **after** `suggest_config`)
- Test: `tests/test_tuning.py`

**Interfaces:**
- Consumes: `_default_of(name)` and the `depends_on` rule already implemented in `suggest_config`; `n_params`, `PARAMS_PER_ROW`, `budget_applies` already imported/defined in this module.
- Produces:
  `enumerate_space(specs, n_configs, fixed=None, tier=None, n_train=None) -> tuple[dict, ...] | None`

  The design document lists this as `enumerate_space(specs)`. It needs three more
  inputs to keep its own promise: `n_configs` is the budget the cell count must
  fit inside, `fixed` resolves a `depends_on` parent the engineer pinned but did
  not tick, and `tier`/`n_train` apply the parameter ceiling — without which
  "all 4 combinations" is a claim the search does not honour, because
  `quick_tune` skips an over-parameterised cell exactly as it skips a sampled one.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_tuning.py`:

```python
def test_a_small_all_choice_space_is_enumerated_whole():
    """Sampling 5 draws over a 4-cell space would draw duplicates, and
    "Trying 5 configurations" over 4 possibilities reads as a bug."""
    from autofork.core.tuning import enumerate_space

    batch = next(
        s for s in searchable_specs("hybrid-mlp-cnn") if s.name == "batch_size"
    )
    cells = enumerate_space((batch,), n_configs=5)
    assert cells is not None
    assert len(cells) == len(batch.choices)
    assert {cell["batch_size"] for cell in cells} == set(batch.choices)


def test_enumeration_covers_the_cross_product():
    from autofork.core.tuning import enumerate_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    pair = (specs["whiten"], specs["poly_degree"])
    cells = enumerate_space(pair, n_configs=5)
    assert len(cells) == 4
    assert len({(c["whiten"], c["poly_degree"]) for c in cells}) == 4


def test_a_space_larger_than_its_budget_is_sampled_not_enumerated():
    """10 components against a budget of 7: there is nothing exhaustive to promise."""
    from autofork.core.tuning import configs_for_space, enumerate_space

    k = next(s for s in searchable_specs("pcr") if s.name == "n_components")
    budget = configs_for_space((k,), 78)
    assert enumerate_space((k,), n_configs=budget) is None


def test_a_continuous_parameter_makes_the_space_unenumerable():
    from autofork.core.tuning import enumerate_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    space = (specs["whiten"], specs["alpha"])
    assert enumerate_space(space, n_configs=80) is None


def test_an_empty_space_is_not_enumerable():
    """Nothing ticked is not "one empty configuration" -- can_search rejects it."""
    from autofork.core.tuning import enumerate_space

    assert enumerate_space((), n_configs=5) is None


def test_enumeration_applies_the_depends_on_rule_and_collapses_duplicates():
    """Two models differing only in a value neither reads are not two trials.

    No space reaches this path with a dependent today -- `alpha` and `gamma` are
    both log_float, so their presence already sends the space to the sampler.
    The rule is implemented and tested anyway, because the condition that makes
    it dead is `spec.kind`, which a future choice-valued dependent would change.
    """
    from dataclasses import replace

    from autofork.core.tuning import enumerate_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    head = specs["head"]
    # A hypothetical choice-valued dependent, live only for the two ridge heads.
    penalty = replace(specs["alpha"], kind="choice", choices=(0.1, 1.0), default=0.1)
    cells = enumerate_space((head, penalty), n_configs=80)
    # 3 heads x 2 penalties = 6 raw cells, but the linear head reads no penalty,
    # so its two collapse to one: 5 distinct models.
    assert len(cells) == 5
    linear = [cell for cell in cells if cell["head"] == "linear"]
    assert len(linear) == 1
    assert linear[0]["alpha"] == penalty.default


def test_enumeration_skips_cells_over_the_parameter_ceiling():
    """The count shown must be the cells that will actually run."""
    from autofork.core.tuning import enumerate_space

    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    space = (specs["n_components"], specs["poly_degree"])
    # 62 training rows -> a 620-parameter ceiling; poly_degree=2 at k=10 is 672.
    kept = enumerate_space(space, n_configs=80, tier="pcr", n_train=62)
    unfiltered = enumerate_space(space, n_configs=80)
    assert kept is not None and len(kept) < len(unfiltered)
    assert all(
        n_params("pcr", cell, n_train=62) <= PARAMS_PER_ROW * 62 for cell in kept
    )
```

Add `n_params` and `PARAMS_PER_ROW` to the `autofork.core.hyperparams` import
block at the top of `tests/test_tuning.py`.

- [ ] **Step 2: Run them to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -k enumerat -v`
Expected: FAIL with `ImportError: cannot import name 'enumerate_space'`

- [ ] **Step 3: Implement `enumerate_space`**

Insert into `autofork/core/tuning.py` immediately after `suggest_config`
(so `_default_of` and the `depends_on` rule it mirrors are both above it):

```python
def enumerate_space(
    specs: tuple[HyperparamSpec, ...],
    n_configs: int,
    fixed: dict | None = None,
    tier: str | None = None,
    n_train: int | None = None,
) -> tuple[dict, ...] | None:
    """Every distinct configuration, when the space is finite and small enough.

    `None` when it is not: any continuous parameter, an empty space, or a cell
    count over `n_configs`. In those cases the caller samples as before.

    When every ticked parameter is a choice and the whole space fits inside the
    budget, sampling it would be strictly worse -- TPE would draw duplicates, and
    "Trying 5 configurations" over a space with 2 possibilities reads as a bug.

    This path deliberately bypasses Optuna, and the reason is `depends_on`, not a
    limitation of the samplers. `GridSampler` and `BruteForceSampler` do cover
    every cell exactly once under ask-and-tell, but a grid must be declared up
    front as a flat dict of value lists, while `suggest_config` draws
    conditionally. A grid would count `head=linear x alpha=1e-3` and
    `head=linear x alpha=1e-2` as two cells when they are one model -- the exact
    duplication `depends_on` exists to prevent -- so the promised count and the
    run count would diverge. Enumerating here reuses the rule `suggest_config`
    already implements, so the count shown is the count run.

    `tier` and `n_train` apply the parameter ceiling, for the same reason: a cell
    over it is skipped by `quick_tune`, so counting it would overstate the run.
    """
    if not specs or any(spec.kind != "choice" for spec in specs):
        return None

    fixed = fixed or {}
    cells: list[dict] = []
    seen: set[tuple] = set()
    for values in itertools.product(*(spec.choices for spec in specs)):
        config: dict = {}
        for spec, value in zip(specs, values):
            if spec.depends_on is not None:
                parent, wanted = spec.depends_on
                # Declaration order guarantees a searched parent is already in
                # `config`; otherwise it is a form value, or the schema default.
                parent_value = config.get(
                    parent, fixed.get(parent, _default_of(parent))
                )
                if parent_value not in wanted:
                    config[spec.name] = spec.default
                    continue
            config[spec.name] = value
        key = tuple(config[spec.name] for spec in specs)
        if key in seen:
            # Two draws that differ only in a value neither model reads.
            continue
        seen.add(key)
        if (
            tier is not None
            and n_train is not None
            and budget_applies(tier, n_train)
            and n_params(tier, config, n_train=n_train) > PARAMS_PER_ROW * n_train
        ):
            continue
        cells.append(config)
        if len(cells) > n_configs:
            # Bigger than the budget: there is no exhaustive run to promise.
            return None
    return tuple(cells)
```

Add `import itertools` beside `import math` at the top of the module.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add autofork/core/tuning.py tests/test_tuning.py
git commit -m "feat(core): enumerate a small all-choice search space instead of sampling it"
```

---

### Task 3: `quick_tune` runs the enumeration

**Files:**
- Modify: `autofork/core/tuning.py` (`quick_tune`, lines 300-424)
- Test: `tests/test_tuning.py`

**Interfaces:**
- Consumes: `enumerate_space` from Task 2.
- Produces: no signature change. `TuningResult.configs` now reports the enumerated
  cell count when the first rung was enumerated, so the number the panel shows
  and the number recorded in `run_meta.json` agree.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_tuning.py`:

```python
def enumerable_matrix(n=60):
    """Rows and targets in the shape quick_tune expects, small enough to be fast."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 100, size=(n, 10))
    y = np.column_stack([X[:, 0] * 1.5 + 10, X[:, 1] * 0.8 + 5])
    return X, y


def test_an_enumerated_search_runs_every_cell_exactly_once():
    """"All 4 combinations" is a promise, so each must run and none twice."""
    X, y = enumerable_matrix()
    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    space = (specs["whiten"], specs["poly_degree"])

    result = quick_tune("pcr", X, y, seed=0, n_configs=20, specs=space)

    seen = [
        (record.hyperparams["whiten"], record.hyperparams["poly_degree"])
        for record in result.trials
    ]
    assert len(seen) == 4
    assert len(set(seen)) == 4


def test_an_enumerated_search_reports_the_count_it_ran():
    """The budget was 20; the space has 4 cells, so 4 is the honest number."""
    X, y = enumerable_matrix()
    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    space = (specs["whiten"], specs["poly_degree"])

    result = quick_tune("pcr", X, y, seed=0, n_configs=20, specs=space)
    assert result.configs == 4


def test_a_sampled_search_is_unchanged():
    """The sampled path keeps its budget and its Optuna draws."""
    X, y = enumerable_matrix()
    specs = {spec.name: spec for spec in searchable_specs("pcr")}
    space = (specs["n_components"], specs["alpha"])

    result = quick_tune("pcr", X, y, seed=0, n_configs=6, specs=space)
    assert result.configs == 6
    assert len(result.trials) == 6


def test_enumeration_replaces_the_first_rung_only():
    """The ladder is untouched: 4 cells on an iterative tier still promote."""
    from autofork.core.tuning import ladder

    assert ladder(4, "hybrid-mlp-cnn") == ((4, 25), (1, 50), (1, 100))
```

- [ ] **Step 2: Run them to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -k "enumerated_search or sampled_search_is_unchanged or first_rung_only" -v`
Expected: FAIL — `test_an_enumerated_search_runs_every_cell_exactly_once` sees 20
trials with duplicates; `test_an_enumerated_search_reports_the_count_it_ran` sees
`configs == 20`.

- [ ] **Step 3: Branch the rung-1 draw**

In `quick_tune`, after the `specs` line and before `rungs = ladder(...)`, insert
the ceiling computation (moved up from where it currently sits) and the
enumeration, then rebind the budget:

```python
    study = make_study(seed)
    # A caller-supplied space is already narrowed and validated by `narrow`;
    # None means the tier's default. Either way these are plain HyperparamSpec
    # objects, which is why suggest_config below needs no change at all.
    specs = search_specs(tier) if specs is None else specs
    # A preference, not a mandate: only prune over-parameterised configurations
    # when the tier has at least one that fits, else the filter would starve the
    # search (see budget_applies).
    ceiling = (
        PARAMS_PER_ROW * n_train
        if n_train is not None and budget_applies(tier, n_train)
        else None
    )
    # A finite all-choice space small enough to run whole: every cell runs once
    # and nothing is sampled. `cells` is already ceiling-filtered, so its length
    # is the count the search honours.
    cells = enumerate_space(
        specs, n_configs, fixed=fixed, tier=tier, n_train=n_train
    )
    if cells is not None:
        n_configs = len(cells)
    rungs = ladder(n_configs, tier)
    total = sum(size for size, _ in rungs)
    epoch_key = TIER_ROLES[tier]["epochs"] if is_iterative(tier) else None
```

Delete the now-duplicated `ceiling = (...)` block that currently sits between
`rungs = ladder(...)` and `total = ...`.

Then change the rung-1 branch inside the position loop:

```python
            if rung_number == 1:
                if cells is not None:
                    # Enumerated: the cell is already chosen and already known to
                    # fit the ceiling, so there is no sampler to ask and nothing
                    # to tell. When every cell will be tried, there is nothing
                    # left to model.
                    ask = None
                    config = cells[position]
                else:
                    # Ask and tell one at a time, so each configuration is chosen
                    # in light of the previous ones' scores. Asking for all twelve
                    # up front would leave TPE nothing to model.
                    ask = study.ask()
                    config = suggest_config(specs, ask, fixed)
                    if (
                        ceiling is not None
                        and n_params(tier, config, n_train=n_train) > ceiling
                    ):
                        # Tell TPE to avoid this region, and spend no rung on it.
                        study.tell(ask, state=optuna.trial.TrialState.FAIL)
                        continue
            else:
```

`configs=n_configs` in the returned `TuningResult` now carries the enumerated
count automatically, because `n_configs` was rebound above.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -v`
Expected: PASS, all of it — the existing `quick_tune` tests use spaces containing
a continuous parameter or more cells than their budget, so they stay on the
sampled path.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/tuning.py tests/test_tuning.py
git commit -m "feat(core): draw the first rung from an enumerated space when there is one"
```

---

### Task 4: The panel derives the budget and loses the field

**Files:**
- Modify: `autofork/ui/widgets/training_studio/model_panel.py`
- Test: `tests/test_training_studio_widgets.py`

**Interfaces:**
- Consumes: `configs_for_space`, `enumerate_space` from Tasks 1-2.
- Produces:
  - `ModelPanel.configs -> int` — derived, never typed. Same name, same type, so
    `dialog.py` needs no change.
  - `ModelPanel._search_budget() -> tuple[int, bool]` — (count, exhaustive).
  - `ModelPanel.configs_edit` and `MAX_CONFIGS_FIELD` are **gone**.
    `configs_row` survives, holding only `btn_tune`.

- [ ] **Step 1: Write the failing tests**

Replace the seven field-pinned assertions in
`tests/test_training_studio_widgets.py`. Delete these four tests entirely —
`test_the_config_count_defaults_to_the_row_scaled_budget`,
`test_the_estimate_follows_the_config_count`,
`test_a_config_count_below_the_tpe_startup_is_rejected`,
`test_a_config_count_above_the_ceiling_is_rejected` — and add in their place:

```python
def test_the_budget_is_derived_from_the_ticked_space(qtbot):
    """The field is gone: the number follows what the engineer ticked."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rows(78)
    panel.set_tuning(True)
    assert not hasattr(panel, "configs_edit")
    assert panel.configs == 20  # PCR's default space: n_components, head, alpha


def test_ticking_another_parameter_raises_the_budget(qtbot):
    """The complaint that started this: four more ticks moved nothing."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rows(78)
    panel.set_tuning(True)
    before = panel.configs
    panel.search_checks["poly_degree"].setChecked(True)
    assert panel.configs > before


def test_a_closed_toggle_costs_the_tier_default_space(qtbot):
    """No space defined means the default one, which is what the search runs."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_rows(78)
    assert panel.configs == 14


def test_a_half_typed_range_never_breaks_the_budget(qtbot):
    """The estimate redraws on every keystroke, so it must not raise."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_rows(78)
    panel.set_tuning(True)
    panel.editors["lr_low"].setText("")
    assert panel.configs > 0


def test_a_small_space_is_reported_as_every_combination(qtbot):
    """"Trying 5 configurations" over a 4-cell space would read as a bug."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_rows(78)
    panel.set_tuning(True)
    panel.search_checks["lr"].setChecked(False)  # leaves batch_size: 4 cells
    assert panel.configs == 4
    assert "all 4 combinations" in panel.estimate_label.text()
```

Change the two `"12 configs"` assertions (in
`test_the_panel_offers_tuning_with_no_estimate_yet` and
`test_a_measured_rate_becomes_a_seconds_estimate`) to the new sentence. The
hybrid default space is 14 configurations, and `ladder_units(14, "hybrid-mlp-cnn")`
is 750, so at 0.02 s per epoch the estimate is 15 s:

```python
def test_the_panel_offers_tuning_with_no_estimate_yet(qtbot):
    panel = tuning_panel(qtbot)
    panel.set_tuning(True)
    assert panel.btn_tune.text() == "Run search"
    assert "Trying 14 configurations" in panel.estimate_label.text()


def test_a_measured_rate_becomes_a_seconds_estimate(qtbot):
    panel = tuning_panel(qtbot)
    panel.set_rate(0.02)  # 750 epoch-units -> about 15 s
    assert "15 s" in panel.estimate_label.text()
    assert "Trying 14 configurations" in panel.estimate_label.text()
```

`test_a_running_search_freezes_the_toggle_and_the_budget` keeps its
`configs_row.isEnabled()` assertions — the row survives, holding the button —
but its docstring should now read "the toggle and the button".

- [ ] **Step 2: Run them to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -k "budget or combination or configurations" -v`
Expected: FAIL — `panel.configs` still reads a field that still exists.

- [ ] **Step 3: Update the imports and delete the constants**

In `model_panel.py`, replace the `autofork.core.tuning` import block (lines 38-43):

```python
from autofork.core.tuning import (
    WARN_SECONDS,
    configs_for_space,
    enumerate_space,
    estimate_seconds,
    search_specs,
)
```

Delete the `MIN_CONFIGS = 5` / `MAX_CONFIGS_FIELD = 80` block and its comment —
`MIN_CONFIGS` now lives in `tuning.py` and nothing here reads either name.

- [ ] **Step 4: Delete the field and shrink `configs_row`**

Replace lines 272-287 (the `configs_edit` construction and the `configs_row`
layout) with:

```python
        # The button that spends the budget. It kept a "Configs" label and an
        # edit box beside it until the budget stopped being the engineer's to
        # type; the row survives so `set_enabled_inputs` still has one thing to
        # freeze, and so the button keeps its own line above the estimate.
        self.configs_row = QWidget()
        configs_layout = QHBoxLayout(self.configs_row)
        configs_layout.setContentsMargins(0, 0, 0, 0)
        configs_layout.setSpacing(6)
        configs_layout.addWidget(self.btn_tune, 1)
```

- [ ] **Step 5: Derive `configs`**

Replace the `configs` property (lines 348-355) with:

```python
    @property
    def configs(self) -> int:
        """The screening budget, derived from the space that will be searched.

        There is no field: the engineer had no way to choose this number, and
        the default it used to carry was scaled to the matrix, so ticking four
        more parameters did not move it. `configs_for_space` prices the ticked
        parameters by the bits each adds and scales the total by the row count.
        """
        return self._search_budget()[0]

    def _search_budget(self) -> tuple[int, bool]:
        """(configurations, whether that is every combination there is).

        Falls back rather than raising — the estimate label redraws on every
        keystroke and must survive a half-typed range, which `search_space`
        reports as an error only when Run search is actually pressed.
        """
        if not is_searchable(self.tier):
            return 0, False
        try:
            space = self.search_space()
        except HyperparamError:
            space = None
        if space is None:
            # A closed toggle means the tier default, which is what the search
            # will run -- so it is what the estimate must cost.
            space = search_specs(self.tier)
        budget = configs_for_space(space, self._rows)
        cells = enumerate_space(
            space,
            budget,
            fixed=self.fixed_values(),
            tier=self.tier,
            n_train=self._rows,
        )
        if cells is None:
            return budget, False
        return len(cells), True
```

- [ ] **Step 6: Stop `search_space` validating a field that is gone**

Delete lines 407-416 from `search_space()` — the `configs_edit` read and both
`HyperparamError("configs", …)` branches — so the method goes straight from the
`if not self.tuning: return None` guard to `narrowed = []`.

- [ ] **Step 7: `set_rows` only banks the count**

Replace `set_rows` (lines 598-609):

```python
    def set_rows(self, n_rows: int | None) -> None:
        """Record the training row count, then redraw the budget and the advisory.

        Rows scale the derived budget rather than setting it; they no longer
        write a number into a field, because there is no field.
        """
        self._rows = n_rows
        self._refresh_estimate()
        self._refresh_advisory()
```

- [ ] **Step 8: Rewrite the estimate sentence**

Replace `_refresh_estimate` (lines 672-689):

```python
    def _refresh_estimate(self) -> None:
        """A plain sentence above the button that spends it. No input to get wrong."""
        if not is_searchable(self.tier):
            return
        count, exhaustive = self._search_budget()
        trying = (
            f"Trying all {count} combinations"
            if exhaustive
            else f"Trying {count} configurations"
        )
        if self._rate is None:
            self.estimate_label.setText(f"{trying} · estimating…")
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
            return
        seconds = estimate_seconds(self._rate, count, self.tier)
        text = f"{trying} · ≈ {seconds:.0f} s"
        if seconds > WARN_SECONDS:
            # A warning that fires on a 12-second job trains engineers to
            # ignore it, so it only appears once the measured cost earns it.
            self.estimate_label.setText(f"{text} · long run, click twice")
            self.estimate_label.setStyleSheet(f"color:{COLORS['amber']};")
        else:
            self.estimate_label.setText(text)
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
```

`search_unit(tier)` is no longer read here; drop it from the
`autofork.core.hyperparams` import block if nothing else in the file uses it
(check with `grep -n search_unit autofork/ui/widgets/training_studio/model_panel.py`).

- [ ] **Step 9: Run the widget suite**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -v`
Expected: PASS

- [ ] **Step 10: Commit**

```bash
git add autofork/ui/widgets/training_studio/model_panel.py tests/test_training_studio_widgets.py
git commit -m "feat(studio): derive the search budget instead of asking for it"
```

---

### Task 5: The Studio tests stop setting a field that is gone

**Files:**
- Modify: `tests/test_training_studio.py`

**Interfaces:**
- Consumes: the derived `ModelPanel.configs` from Task 4.
- Produces: nothing new; this task only migrates tests.

The `studio` fixture set `configs_edit` to `"5"` to keep searches short. The
replacement is to tick a small space: on the hybrid tier, `batch_size` alone is
four cells, which enumerate and give `ladder(4)` → 4 + 1 + 1 = 6 trials, one
fewer than the seven the fixture ran before.

Four tests keep the tier's default space deliberately — that is what they assert
about — and will run 14 + 4 + 2 = 20 trials instead of 7. Measure the suite before
and after and record the figure in the commit message; if it exceeds ~30 s, narrow
those tests to a two-parameter space instead.

- [ ] **Step 1: Update the fixture**

Replace the `studio` fixture's last two lines:

```python
@pytest.fixture
def studio(qtbot):
    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    dialog.set_matrix(fake_matrix(), seed=42)
    dialog.model_panel.set_tier("hybrid-mlp-cnn")
    dialog.model_panel.set_values({"epochs": 50})
    return dialog


def small_space(dialog):
    """Open the toggle over `batch_size` alone: 4 cells, enumerated, 6 trials.

    The budget is derived now, so a search is shortened by ticking less rather
    than by typing a smaller number.
    """
    dialog.model_panel.set_tuning(True)
    dialog.model_panel.search_checks["lr"].setChecked(False)
```

- [ ] **Step 2: Point the budget test at the derived number**

Replace `test_the_search_uses_the_panel_budget_not_a_constant`:

```python
def test_the_search_spends_the_derived_budget_not_a_constant(studio):
    """End to end: the ladder gets the number the ticked space earns."""
    small_space(studio)
    tune_once(studio)
    assert studio.last_tuning_result.configs == studio.model_panel.configs == 4
```

- [ ] **Step 3: Update the three tests that typed a number**

In `test_a_pcr_search_runs_from_the_studio`, replace the
`configs_edit.setText("5")` line and its comment, and the trial-count assertion:

```python
    dialog.model_panel.set_tuning(True)
    # Ticking less, not typing less: `whiten` and `poly_degree` are four cells,
    # which enumerate and run whole on PCR's single flat rung.
    for name, check in dialog.model_panel.search_checks.items():
        check.setChecked(name in ("whiten", "poly_degree"))
    dialog._start_tuning(direct=True)

    result = dialog.last_tuning_result
    assert result is not None
    assert result.tier == "pcr"
    assert len(result.trials) == 4
```

In `test_the_search_summary_counts_configurations_not_epochs`, replace the
`configs_edit.setText("5")` line with the same four-line tick block, and change
the assertion to `assert "4 trials" in summary` — the summary line reports trials
and units, and `"configs"` was never in it (`search_unit("pcr")` renders as
`"configuration"`). Keep `assert "epochs" not in summary`.

In `test_a_pinned_head_survives_the_search`, replace the
`configs_edit.setText("5")` line with:

```python
    for name, check in dialog.model_panel.search_checks.items():
        check.setChecked(name in ("whiten", "poly_degree"))
```

(the existing `search_checks["head"].setChecked(False)` line becomes redundant
and should be deleted, since the loop already unticks it.)

- [ ] **Step 4: Update the recorded-space test**

Replace `test_a_tuned_attempt_records_the_space_it_came_from`:

```python
def test_a_tuned_attempt_records_the_space_it_came_from(studio):
    small_space(studio)
    tune_once(studio)
    train_once(studio)
    assert studio.last_attempt_record.search_space
    assert studio.last_attempt_record.configs == 4
```

- [ ] **Step 5: Run the Studio suite and time it**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio.py -v --durations=10`
Expected: PASS. Note the total; the four default-space tests
(`test_a_search_prefills_the_form`, `test_a_search_reports_its_trials`,
`test_a_search_reports_its_best_configurations`,
`test_a_closed_toggle_searches_the_tier_default`) are the slow ones.

- [ ] **Step 6: Commit**

```bash
git add tests/test_training_studio.py
git commit -m "test(studio): shorten searches by ticking less, not by typing less"
```

---

### Task 6: Documentation

**Files:**
- Modify: `CLAUDE.md`
- Modify: `docs/superpowers/specs/2026-08-02-automatic-search-budget-design.md` (status line only)

**Interfaces:**
- Consumes: everything above. Produces: nothing executable.

- [ ] **Step 1: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS. If a `test_performance` case fails, check machine load before
calling it a regression — the suite is CPU-sensitive (236 s quiet vs 1867 s busy).

- [ ] **Step 2: Append the paragraph to `CLAUDE.md`**

After the "The tuning form fits the rail (2026-08-02)" paragraph:

```markdown
The search budget is derived, not typed (2026-08-02): the Configs field is
deleted. It asked the engineer for a number they had no way to choose — answering
it well needed TPE's startup behaviour, how much of a space a given sample count
covers, and the knowledge that its own default (`configs_for_rows`) was scaled to
the *matrix*, so ticking four more parameters did not move it. `configs_for_space`
replaces it: **information content, not dimension count**. Each parameter
contributes `log2(len(choices))`, or `CONT_BITS = 4.0` for a range; the sum is
multiplied by `CONFIGS_PER_BIT = 2.25` and a row multiplier sharing `ROW_BUDGETS`'
own `(100, 500, 2000)` thresholds, then clamped to `MIN_CONFIGS`..`MAX_CONFIGS`
(5..80 — `MIN_CONFIGS` moved here from `model_panel.py`). Bits rather than a
per-dimension budget because ticking `whiten` (2 values) is not the work ticking
`n_components` (10) is; bits price them 1 against 3.3, and a per-dimension formula
overshoots PCR's full space to 56 where ~40 was the target. Not √(space size)
either: PCR's full space square-roots to 96 and saturates the ceiling everywhere.
Measured on the default 78-row grid: PCR default 20, PCR all-ticked 37,
`n_components` alone 7, hybrid default 14.

**A small all-choice space is enumerated, not sampled.** `enumerate_space` returns
every cell when each ticked parameter is a `choice` and the cell count fits the
budget; `quick_tune` draws rung 1 from it and reports `configs = len(cells)`, so
the promised count is the run count. This bypasses Optuna deliberately, and the
reason is `depends_on`, **not** a sampler limitation — measured on Optuna 4.9.0,
`GridSampler` and `BruteForceSampler` both cover every cell exactly once under
ask-and-tell (the `RuntimeError` from `study.stop()` fires on the final `tell`,
after the score is recorded). What rules them out is that a grid must be declared
up front as a flat dict of value lists while `suggest_config` draws
conditionally, so a grid would count `head=linear × alpha=1e-3` and
`head=linear × alpha=1e-2` as two cells when they are one model. That divergence
is latent today — both dependent parameters are `log_float`, so any space
containing one already goes to the sampler — but the condition that makes the
rule dead is `spec.kind`, which a future choice-valued dependent would change.
Enumeration replaces **rung 1 only**; the ladder is untouched, and the cells are
ceiling-filtered before they are counted, or "all 4 combinations" would be a
claim the search does not honour. `configs_for_rows` stays as the worker's
`n_configs=0` default (the non-UI path). **Accepted cost:** no way to run 80
configurations over a small space out of curiosity; restorable later as an
advanced setting whose default is the derived number. See
`docs/superpowers/specs/2026-08-02-automatic-search-budget-design.md`.
```

- [ ] **Step 3: Mark the spec implemented**

In `docs/superpowers/specs/2026-08-02-automatic-search-budget-design.md`, change
line 4 from `**Status:** approved, not yet implemented` to
`**Status:** implemented 2026-08-02`.

- [ ] **Step 4: Commit**

```bash
git add CLAUDE.md docs/superpowers/specs/2026-08-02-automatic-search-budget-design.md
git commit -m "docs: record the derived search budget"
```
