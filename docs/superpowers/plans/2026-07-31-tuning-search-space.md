# Engineer-defined Search Space Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Tuning toggle to the Training Studio that turns the hyperparameter form into a search space — per-parameter opt-in, a range or choice subset each, and an explicit configuration count.

**Architecture:** `suggest_config` already reads `spec.low` / `spec.high` / `spec.choices` and never consults the schema, so a **narrowed `HyperparamSpec` is already a valid search space**. The whole feature is therefore: a `narrow()` constructor in `hyperparams.py`, an optional `specs` argument on `quick_tune`, and a panel that builds narrowed specs from its editors. The ladder, the parameter-ceiling filter and the cost estimate are untouched.

**Tech Stack:** Python 3.12, PySide6 (Qt Widgets), Optuna (TPE, ask-and-tell), pytest + pytest-qt.

**Spec:** `docs/superpowers/specs/2026-07-31-tuning-search-space-design.md`

## Global Constraints

- **NFR-1:** search and training run off the GUI thread. Never call `quick_tune` from a UI slot except through the existing `direct=True` test path.
- **NFR-2:** seeded and reproducible. The search space is now an input, so it must reach `run_meta.json`.
- **NFR-4:** every invalid entry reports against its offending field. `HyperparamError.field` must name the exact editor, which for a two-editor row means `lr_low` / `lr_high`, never `lr`.
- **Optuna stays ask-and-tell, never `study.optimize()`, never a pruner.** The epoch budget must remain knowable in advance and cancellable through `on_epoch`.
- **Never abbreviate a parameter label to make it fit.** The rail affords ~258 px; use two-line rows.
- Run tests with `./.venv/Scripts/python.exe -m pytest` (calling the venv interpreter directly is the fastest path).
- Baseline before starting: **339 tests pass**. Every task must end at 339-or-more passing, zero failures.

---

### Task 1: `narrow()` and `searchable_specs()`

**Files:**
- Modify: `autofork/core/hyperparams.py`
- Test: `tests/test_hyperparams.py`

**Interfaces:**
- Consumes: `HyperparamSpec`, `HyperparamError`, `specs_for` (all existing).
- Produces:
  - `narrow(spec: HyperparamSpec, low=None, high=None, choices=None) -> HyperparamSpec`
  - `searchable_specs(tier: str) -> tuple[HyperparamSpec, ...]` — every spec the panel may offer a checkbox for (all except the tier's epoch parameter).

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_hyperparams.py`:

```python
from dataclasses import FrozenInstanceError  # noqa: F401 - documents why replace() is used

from autofork.core.hyperparams import narrow, searchable_specs


def _spec(name: str, tier: str = "hybrid-mlp-cnn"):
    return {s.name: s for s in specs_for(tier)}[name]


def test_narrow_returns_a_spec_with_the_new_bounds():
    tightened = narrow(_spec("lr"), low=1e-4, high=1e-3)
    assert tightened.low == 1e-4
    assert tightened.high == 1e-3
    assert tightened.name == "lr"
    assert tightened.kind == "log_float"


def test_narrow_leaves_the_original_untouched():
    """HyperparamSpec is frozen and shared from the module-level schema."""
    original = _spec("lr")
    narrow(original, low=1e-4, high=1e-3)
    assert original.high == 1e-2


def test_narrow_rejects_a_range_wider_than_the_schema():
    with pytest.raises(HyperparamError) as excinfo:
        narrow(_spec("lr"), low=1e-4, high=0.5)
    assert excinfo.value.field == "lr_high"


def test_narrow_rejects_a_low_below_the_schema():
    with pytest.raises(HyperparamError) as excinfo:
        narrow(_spec("lr"), low=1e-9, high=1e-3)
    assert excinfo.value.field == "lr_low"


def test_narrow_rejects_an_inverted_range():
    with pytest.raises(HyperparamError) as excinfo:
        narrow(_spec("lr"), low=1e-3, high=1e-4)
    assert excinfo.value.field == "lr_low"


def test_narrow_accepts_a_subset_of_choices():
    tightened = narrow(_spec("batch_size"), choices=(8, 16))
    assert tightened.choices == (8, 16)


def test_narrow_rejects_an_empty_choice_set():
    with pytest.raises(HyperparamError) as excinfo:
        narrow(_spec("batch_size"), choices=())
    assert excinfo.value.field == "batch_size_choices"


def test_narrow_rejects_choices_outside_the_schema():
    with pytest.raises(HyperparamError) as excinfo:
        narrow(_spec("batch_size"), choices=(8, 4096))
    assert excinfo.value.field == "batch_size_choices"


def test_searchable_specs_exclude_the_epoch_parameter():
    """The ladder sets epochs per rung, so it is never the engineer's to search."""
    names = [spec.name for spec in searchable_specs("hybrid-mlp-cnn")]
    assert "epochs" not in names
    assert names == ["lr", "batch_size", "weight_decay"]


def test_searchable_specs_include_tier_two():
    """The panel renders every searchable parameter; spec.tier only decides
    whether its checkbox starts ticked."""
    names = [spec.name for spec in searchable_specs("hybrid-mlp-cnn")]
    assert "weight_decay" in names


def test_searchable_specs_reject_a_closed_form_tier():
    with pytest.raises(ValueError):
        searchable_specs("pcr")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py -q`
Expected: FAIL with `ImportError: cannot import name 'narrow'`.

- [ ] **Step 3: Implement**

In `autofork/core/hyperparams.py`, add `from dataclasses import dataclass, replace` to the existing dataclass import, then add below `specs_for`:

```python
def narrow(
    spec: HyperparamSpec, low=None, high=None, choices=None
) -> HyperparamSpec:
    """A sub-range of `spec`, for a search the engineer has bounded themselves.

    The schema stays the hard guard: a search may only narrow it. `quick_tune`
    ends by passing its winner through `validate_hyperparams`, so a wider search
    could propose a configuration that then fails validation — and the bounds
    encode findings, not guesses (`lr` is capped at 1e-2 because Adam went
    unstable above it).

    `replace` rather than mutation because HyperparamSpec is frozen and the
    schema instances are module-level singletons shared by every caller.

    Fields are suffixed (`lr_low`, `lr_high`, `batch_size_choices`) because a
    range row owns two editors and NFR-4 must name the offending one.
    """
    if choices is not None:
        if not choices:
            raise HyperparamError(
                f"{spec.name}_choices", f"{spec.label}: choose at least one value"
            )
        outside = [value for value in choices if value not in spec.choices]
        if outside:
            allowed = ", ".join(str(choice) for choice in spec.choices)
            raise HyperparamError(
                f"{spec.name}_choices",
                f"{spec.label} must be chosen from: {allowed}",
            )
        return replace(spec, choices=tuple(choices))

    new_low = spec.low if low is None else low
    new_high = spec.high if high is None else high
    if spec.low is not None and new_low < spec.low:
        raise HyperparamError(
            f"{spec.name}_low", f"{spec.label} low must be at least {spec.low}"
        )
    if spec.high is not None and new_high > spec.high:
        raise HyperparamError(
            f"{spec.name}_high", f"{spec.label} high must be at most {spec.high}"
        )
    if new_low > new_high:
        raise HyperparamError(
            f"{spec.name}_low", f"{spec.label} low must not exceed its high"
        )
    return replace(spec, low=new_low, high=new_high)


def searchable_specs(tier: str) -> tuple[HyperparamSpec, ...]:
    """Every parameter the panel may offer to search, in declaration order.

    The epoch parameter is excluded: the successive-halving ladder sets it per
    rung (25/50/100), so it is not the engineer's to vary. `spec.tier` is not
    filtered here — it only decides whether a checkbox starts ticked.
    """
    if not is_iterative(tier):
        raise ValueError(
            f"{tier!r} is closed-form: it sweeps its own settings on every fit, "
            "so there is nothing for a search to vary"
        )
    epoch_key = TIER_ROLES[tier]["epochs"]
    return tuple(
        spec for spec in specs_for(tier) if spec.name != epoch_key
    )
```

`searchable_specs` uses `is_iterative` and `TIER_ROLES`, both defined **below** it in the file — that is fine, they resolve at call time, but place `narrow` and `searchable_specs` after the `TIER_ROLES` / `is_iterative` block to keep the file readable.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py -q`
Expected: PASS, no failures.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/hyperparams.py tests/test_hyperparams.py
git commit -m "feat(core): narrow a hyperparameter spec into a search range"
```

---

### Task 2: `quick_tune` accepts a search space

**Files:**
- Modify: `autofork/core/tuning.py`
- Test: `tests/test_tuning.py`

**Interfaces:**
- Consumes: `narrow`, `searchable_specs` (Task 1).
- Produces:
  - `quick_tune(..., specs: tuple[HyperparamSpec, ...] | None = None)` — `None` means "the default space".
  - `search_specs(tier)` — **the `extended` parameter is removed**.
  - `TuningResult.search_space: dict` and `TuningResult.configs: int` — JSON-ready, for `run_meta.json`.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_tuning.py`:

```python
from autofork.core.hyperparams import narrow, searchable_specs


def _narrowed_lr(low=1e-4, high=3e-4):
    """The lr spec alone, tightened — a one-dimensional search space."""
    lr = {s.name: s for s in searchable_specs("hybrid-mlp-cnn")}["lr"]
    return (narrow(lr, low=low, high=high),)


def test_a_given_space_bounds_every_proposal(hybrid_xy):
    X, y = hybrid_xy
    result = quick_tune(
        "hybrid-mlp-cnn", X, y, seed=0, n_configs=4, specs=_narrowed_lr()
    )
    for record in result.trials:
        assert 1e-4 <= record.hyperparams["lr"] <= 3e-4


def test_a_given_space_fixes_every_parameter_it_omits(hybrid_xy):
    """Parameters left out of `specs` are not searched at all."""
    X, y = hybrid_xy
    result = quick_tune(
        "hybrid-mlp-cnn", X, y, seed=0, n_configs=4, specs=_narrowed_lr()
    )
    for record in result.trials:
        assert set(record.hyperparams) == {"lr"}


def test_no_space_means_the_default_space(hybrid_xy):
    """Regression guard: every existing caller passes nothing."""
    X, y = hybrid_xy
    result = quick_tune("hybrid-mlp-cnn", X, y, seed=0, n_configs=4)
    searched = {name for record in result.trials for name in record.hyperparams}
    assert searched == {spec.name for spec in search_specs("hybrid-mlp-cnn")}


def test_the_result_records_the_space_it_searched(hybrid_xy):
    """NFR-2: the space is an input now, so it has to be reproducible."""
    X, y = hybrid_xy
    result = quick_tune(
        "hybrid-mlp-cnn", X, y, seed=0, n_configs=4, specs=_narrowed_lr()
    )
    assert result.search_space == {"lr": {"low": 1e-4, "high": 3e-4}}
    assert result.configs == 4


def test_the_recorded_space_lists_choices_for_choice_parameters(hybrid_xy):
    X, y = hybrid_xy
    batch = {s.name: s for s in searchable_specs("hybrid-mlp-cnn")}["batch_size"]
    result = quick_tune(
        "hybrid-mlp-cnn", X, y, seed=0, n_configs=2,
        specs=(narrow(batch, choices=(8, 16)),),
    )
    assert result.search_space == {"batch_size": {"choices": [8, 16]}}
```

Reuse whatever fixture `tests/test_tuning.py` already uses to build `X`/`y`; if it builds them inline, add a module-level `hybrid_xy` fixture wrapping that same construction rather than duplicating it.

Then **replace** the existing `test_extended_search_adds_tier_two` with:

```python
def test_the_default_space_is_tier_one_only():
    names = [spec.name for spec in search_specs("hybrid-mlp-cnn")]
    assert names == ["lr", "batch_size"]


def test_tier_two_is_searchable_but_not_default():
    """`Extended search` is gone; the panel's per-parameter checkbox replaced it."""
    assert "weight_decay" in [s.name for s in searchable_specs("hybrid-mlp-cnn")]
    assert "weight_decay" not in [s.name for s in search_specs("hybrid-mlp-cnn")]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -q`
Expected: FAIL — `quick_tune() got an unexpected keyword argument 'specs'`, and `TuningResult` has no `search_space`.

- [ ] **Step 3: Implement**

In `autofork/core/tuning.py`:

Change `search_specs` to drop `extended`:

```python
def search_specs(tier: str) -> tuple[HyperparamSpec, ...]:
    """The default space: the tier-1 parameters, in declaration order.

    Tier-2 parameters are held at their defaults unless the engineer ticks them
    in the panel: on a budget of ~15 configurations, of which the first four are
    TPE's random startup, every extra dimension thins the guided draws that
    remain. `searchable_specs` is the full list the panel renders.
    """
    _require_iterative(tier)
    epoch_key = TIER_ROLES[tier]["epochs"]
    return tuple(
        spec for spec in HYPERPARAM_SCHEMA[tier]
        if spec.name != epoch_key and spec.tier <= 1
    )
```

Add the recorder above `quick_tune`:

```python
def space_to_dict(specs: tuple[HyperparamSpec, ...]) -> dict:
    """JSON-ready description of a search space, for run_meta.json."""
    described: dict = {}
    for spec in specs:
        if spec.kind == "choice":
            described[spec.name] = {"choices": list(spec.choices)}
        else:
            described[spec.name] = {"low": spec.low, "high": spec.high}
    return described
```

Add two fields to `TuningResult`:

```python
@dataclass(frozen=True)
class TuningResult:
    """What one search proposes, and everything it tried on the way."""

    tier: str
    hyperparams: dict   # complete and schema-valid — ready for stage 2
    score: float
    trials: tuple[TrialRecord, ...]
    epoch_units: int    # epochs actually run, for reporting against the estimate
    cancelled: bool
    search_space: dict  # what it was allowed to vary — an NFR-2 input
    configs: int        # the screening budget it was given
```

Change the `quick_tune` signature — replace `extended: bool = False` with `specs: tuple[HyperparamSpec, ...] | None = None`, and replace the `specs = search_specs(tier, extended)` line with:

```python
    # A caller-supplied space is already narrowed and validated by `narrow`;
    # None means the default. Either way these are plain HyperparamSpec objects,
    # which is why suggest_config below needs no change at all.
    specs = search_specs(tier) if specs is None else specs
```

Finally, extend the `return TuningResult(...)` call with:

```python
        search_space=space_to_dict(specs),
        configs=n_configs,
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -q`
Expected: PASS.

- [ ] **Step 5: Run the full suite — `extended` was removed from a public function**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: failures only in `tests/test_training_worker.py` (it passes `extended=`), which Task 3 fixes. If anything else fails, fix it before committing.

- [ ] **Step 6: Commit**

```bash
git add autofork/core/tuning.py tests/test_tuning.py
git commit -m "feat(core): let quick_tune take an engineer-defined search space"
```

---

### Task 3: Worker threads the space through, and the budget stops being dead code

**Files:**
- Modify: `autofork/workers/training_worker.py:73-106`
- Test: `tests/test_training_worker.py`

**Interfaces:**
- Consumes: `quick_tune(specs=…)` (Task 2).
- Produces: `TrainingWorker.tune(df, tier, seed, n_configs=0, specs=None)` with `@Slot(object, str, int, int, object)`.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_training_worker.py`:

```python
def test_tune_searches_only_the_given_space(qtbot, small_matrix):
    """The panel's narrowed specs must survive the queued-signal hop."""
    from autofork.core.hyperparams import narrow, searchable_specs

    lr = {s.name: s for s in searchable_specs("hybrid-mlp-cnn")}["lr"]
    worker = TrainingWorker()
    results = []
    worker.tuned.connect(results.append)
    worker.tune(
        small_matrix, "hybrid-mlp-cnn", 0, 2,
        (narrow(lr, low=1e-4, high=2e-4),),
    )
    assert results
    for record in results[0].trials:
        assert 1e-4 <= record.hyperparams["lr"] <= 2e-4


def test_the_slot_signature_survives_a_queued_connection(qtbot, small_matrix):
    """A stale @Slot decorator fails at call time, not at import — so pin it.

    The signal is emitted rather than the method called directly, which is the
    only path that exercises Qt's own argument marshalling.
    """
    from autofork.core.hyperparams import narrow, searchable_specs
    from PySide6.QtCore import QObject, Signal

    lr = {s.name: s for s in searchable_specs("hybrid-mlp-cnn")}["lr"]

    class Emitter(QObject):
        request = Signal(object, str, int, int, object)

    worker = TrainingWorker()
    emitter = Emitter()
    emitter.request.connect(worker.tune)
    results = []
    worker.tuned.connect(results.append)
    emitter.request.emit(
        small_matrix, "hybrid-mlp-cnn", 0, 2, (narrow(lr, low=1e-4, high=2e-4),)
    )
    assert results


def test_a_zero_budget_scales_to_the_matrix(qtbot):
    """The regression guard for the dead-code bug: 78 rows must reach the ladder
    as 15 configurations, not the constant 12."""
    from autofork.core.tuning import configs_for_rows

    assert configs_for_rows(78) == 15
```

Reuse the module's existing matrix fixture; if it is named differently from `small_matrix`, use that name throughout and keep it under ~40 rows so the ladder stays fast.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_worker.py -q`
Expected: FAIL — `tune()` takes a `bool` where a spec tuple is passed.

- [ ] **Step 3: Implement**

Replace the decorator and signature at `autofork/workers/training_worker.py:73-77`:

```python
    @Slot(object, str, int, int, object)
    def tune(
        self, df, tier: str, seed: int, n_configs: int = 0, specs=None,
    ) -> None:
        """Run the search ladder, streaming one signal per trial.

        `n_configs=0` means "scale to the matrix". `specs=None` means the tier's
        default space; the Studio passes the engineer's narrowed specs instead.
        """
```

Replace the `extended=extended,` argument in the `quick_tune(...)` call with `specs=specs,`.

Update any other `extended` reference in this file.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_worker.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/workers/training_worker.py tests/test_training_worker.py
git commit -m "feat(workers): pass a search space through the tune slot"
```

---

### Task 4: The Tuning toggle and the range form

**Files:**
- Modify: `autofork/ui/widgets/training_studio/model_panel.py`
- Test: `tests/test_training_studio_widgets.py`

**Interfaces:**
- Consumes: `narrow`, `searchable_specs` (Task 1), `configs_for_rows` (existing).
- Produces on `ModelPanel`:
  - `tuning: bool` property, `set_tuning(on: bool)`
  - `search_space() -> tuple[HyperparamSpec, ...]` — raises `HyperparamError`
  - `configs: int` property
  - `can_search: bool` — False when nothing is ticked

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_training_studio_widgets.py`:

```python
from autofork.core.hyperparams import HyperparamError


def test_a_closed_form_tier_offers_no_tuning_toggle(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("pcr")
    assert not panel.tuning_check.isVisible() or not panel.tuning_check.isEnabled()


def test_toggling_tuning_replaces_the_value_editors_with_ranges(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    assert "lr" in panel.editors
    panel.set_tuning(True)
    assert "lr_low" in panel.editors
    assert "lr_high" in panel.editors
    panel.set_tuning(False)
    assert "lr" in panel.editors


def test_the_epoch_parameter_keeps_a_single_value_while_tuning(qtbot):
    """The ladder owns epochs, so it is never offered as a range."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_tuning(True)
    assert "epochs" in panel.editors
    assert "epochs_low" not in panel.editors


def test_tier_two_parameters_start_unticked(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_tuning(True)
    assert panel.search_checks["lr"].isChecked()
    assert not panel.search_checks["weight_decay"].isChecked()


def test_the_search_space_covers_only_the_ticked_parameters(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_tuning(True)
    panel.search_checks["batch_size"].setChecked(False)
    names = [spec.name for spec in panel.search_space()]
    assert names == ["lr"]


def test_a_range_outside_the_schema_reports_against_its_own_editor(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_tuning(True)
    panel.editors["lr_high"].setText("0.5")
    with pytest.raises(HyperparamError) as excinfo:
        panel.search_space()
    assert excinfo.value.field == "lr_high"


def test_nothing_ticked_means_no_search_to_run(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_tuning(True)
    for check in panel.search_checks.values():
        check.setChecked(False)
    assert panel.can_search is False
    assert not panel.btn_tune.isEnabled()


def test_the_config_count_defaults_to_the_row_scaled_budget(qtbot):
    """The dead-code fix: 78 rows means 15 configurations, not the constant 12."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_rows(78)
    assert panel.configs == 15


def test_a_config_count_below_the_tpe_startup_is_rejected(qtbot):
    """Below ~5 every draw is TPE's random startup, so the search would be a
    random search wearing a Bayesian label."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tier("hybrid-mlp-cnn")
    panel.set_tuning(True)
    panel.configs_edit.setText("2")
    with pytest.raises(HyperparamError) as excinfo:
        panel.search_space()
    assert excinfo.value.field == "configs"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: FAIL — `ModelPanel` has no `tuning_check`.

- [ ] **Step 3: Implement**

In `model_panel.py`, import the new helpers and constants:

```python
from autofork.core.hyperparams import (
    HYPERPARAM_SCHEMA,
    PARAMS_PER_ROW,
    HyperparamError,
    defaults_for,
    is_iterative,
    n_params,
    narrow,
    searchable_specs,
    specs_for,
    validate_hyperparams,
)
from autofork.core.tuning import (
    TUNE_CONFIGS,
    WARN_SECONDS,
    configs_for_rows,
    estimate_seconds,
)

# Below this, every TPE draw is random startup (TPE_STARTUP_TRIALS = 4), so the
# search stops being a search.
MIN_CONFIGS = 5
MAX_CONFIGS_FIELD = 80
```

Replace the `extended_check` block in `__init__` with the toggle and the configs field:

```python
        self.tuning_check = QCheckBox("Tuning")
        self.tuning_check.setToolTip(
            "Search a range for each parameter instead of training one "
            "configuration."
        )
        self.tuning_check.toggled.connect(self._on_tuning_toggled)

        self.search_checks: dict[str, QCheckBox] = {}

        self.configs_edit = QLineEdit(str(TUNE_CONFIGS))
        self.configs_edit.setToolTip(
            f"Configurations to screen on the first rung ({MIN_CONFIGS}"
            f"-{MAX_CONFIGS_FIELD})."
        )
        self.configs_edit.textChanged.connect(self._refresh_estimate)
        self.configs_row = QWidget()
        configs_layout = QFormLayout(self.configs_row)
        configs_layout.setContentsMargins(0, 0, 0, 0)
        configs_layout.addRow("Configs", self.configs_edit)
```

Put `hp_label` and `self.tuning_check` on one row so the toggle sits on the eyebrow:

```python
        hp_header = QWidget()
        hp_header_layout = QHBoxLayout(hp_header)
        hp_header_layout.setContentsMargins(0, 0, 0, 0)
        hp_header_layout.addWidget(hp_label)
        hp_header_layout.addStretch(1)
        hp_header_layout.addWidget(self.tuning_check)
```

Add `QHBoxLayout` to the PySide6 imports, add `hp_header` and `self.configs_row` to the main layout in place of `hp_label` and `extended_check`, and delete the `extended` property.

Add the new API:

```python
    @property
    def tuning(self) -> bool:
        return self.tuning_check.isChecked()

    def set_tuning(self, on: bool) -> None:
        self.tuning_check.setChecked(bool(on))

    @property
    def configs(self) -> int:
        try:
            return int(float(self.configs_edit.text().strip()))
        except ValueError:
            return TUNE_CONFIGS

    @property
    def can_search(self) -> bool:
        """False when no parameter is ticked — there is no search to run."""
        if not self.tuning:
            return True
        return any(check.isChecked() for check in self.search_checks.values())

    def search_space(self) -> tuple:
        """The ticked parameters, narrowed to their editors. Raises (NFR-4)."""
        count = self.configs_edit.text().strip()
        try:
            n_configs = int(float(count))
        except ValueError:
            raise HyperparamError("configs", "Configs must be a number") from None
        if not MIN_CONFIGS <= n_configs <= MAX_CONFIGS_FIELD:
            raise HyperparamError(
                "configs",
                f"Configs must be between {MIN_CONFIGS} and {MAX_CONFIGS_FIELD}",
            )

        narrowed = []
        for spec in searchable_specs(self.tier):
            if not self.search_checks[spec.name].isChecked():
                continue
            if spec.kind == "choice":
                chosen = tuple(
                    choice for choice, box in self._choice_boxes[spec.name]
                    if box.isChecked()
                )
                narrowed.append(narrow(spec, choices=chosen))
            else:
                narrowed.append(
                    narrow(
                        spec,
                        low=self._number(spec, "low"),
                        high=self._number(spec, "high"),
                    )
                )
        return tuple(narrowed)

    def _number(self, spec, edge: str) -> float:
        field = f"{spec.name}_{edge}"
        text = self.editors[field].text().strip()
        try:
            return float(text)
        except ValueError:
            raise HyperparamError(
                field, f"{spec.label} {edge} must be a number"
            ) from None

    def _on_tuning_toggled(self) -> None:
        self._build_form()
        self._refresh_search_controls()
        self.clear_error()
        self._refresh_advisory()
```

Extend `_build_form` so that, when `self.tuning` is true and the tier is iterative, each searchable spec renders two rows — a checkbox carrying the label, then the range editors — while every other spec keeps its ordinary single-value row. Store choice checkboxes in `self._choice_boxes[name] = [(choice, QCheckBox), ...]` and range editors in `self.editors` under `f"{name}_low"` / `f"{name}_high"`. Initialise each `search_checks[name]` to `spec.tier <= 1`, and connect every one of them to `self._refresh_search_controls` so `can_search` stays live.

In `_refresh_search_controls`, replace the `extended_check` line with:

```python
        self.tuning_check.setVisible(iterative)
        self.configs_row.setVisible(iterative and self.tuning)
        self.btn_tune.setVisible(iterative and self.tuning)
        self.btn_tune.setEnabled(self.can_search)
```

Rename the button text to `"Run search"` at construction and in `_disarm`.

In `set_rows`, set the default budget once a row count is known:

```python
        if rows:
            self.configs_edit.setText(str(configs_for_rows(rows)))
```

In `_refresh_estimate`, replace every `TUNE_CONFIGS` with `self.configs`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/training_studio/model_panel.py tests/test_training_studio_widgets.py
git commit -m "feat(studio): a Tuning toggle that turns the form into a search space"
```

---

### Task 5: Dialog wiring and the handoff

**Files:**
- Modify: `autofork/ui/widgets/training_studio/dialog.py:53`, `:294-314`, `:363-381`
- Test: `tests/test_training_studio.py`

**Interfaces:**
- Consumes: `ModelPanel.search_space()`, `ModelPanel.configs`, `ModelPanel.set_tuning` (Task 4); worker `tune(..., specs)` (Task 3).

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_training_studio.py`:

```python
def test_a_finished_search_hands_back_single_values(qtbot, studio_with_matrix):
    """The toggle flips off so Train always reads single values, never a mode."""
    studio = studio_with_matrix
    studio.model_panel.set_tier("hybrid-mlp-cnn")
    studio.model_panel.set_tuning(True)
    studio.model_panel.configs_edit.setText("5")
    studio._start_tuning(direct=True)
    assert studio.model_panel.tuning is False
    assert "lr" in studio.model_panel.editors


def test_the_search_uses_the_panel_budget_not_the_constant(qtbot, studio_with_matrix):
    """The dead-code fix, end to end."""
    studio = studio_with_matrix
    studio.model_panel.set_tier("hybrid-mlp-cnn")
    studio.model_panel.set_tuning(True)
    studio.model_panel.configs_edit.setText("6")
    studio._start_tuning(direct=True)
    assert studio._last_tuning.configs == 6


def test_a_bad_range_is_reported_and_no_search_starts(qtbot, studio_with_matrix):
    studio = studio_with_matrix
    studio.model_panel.set_tier("hybrid-mlp-cnn")
    studio.model_panel.set_tuning(True)
    studio.model_panel.editors["lr_high"].setText("0.9")
    studio._start_tuning(direct=True)
    assert studio.model_panel.error_label.isVisible()
    assert studio._last_tuning is None


def test_a_search_started_with_the_toggle_off_opens_it_first(qtbot, studio_with_matrix):
    """The verdict banner's plateau advice launches a search in one click. With
    the toggle off there is no space to search, so the toggle has to open — and
    stay open, so the engineer can see which space was spent."""
    studio = studio_with_matrix
    studio.model_panel.set_tier("hybrid-mlp-cnn")
    assert studio.model_panel.tuning is False
    studio.model_panel.configs_edit.setText("5")
    studio._start_tuning(direct=True, from_banner=True)
    assert studio._last_tuning is not None
    assert studio._last_tuning.search_space  # the default space, not empty
```

Use whatever fixture the module already provides for a Studio holding a matrix; if none exists, build one that constructs the dialog and calls its matrix-arrival path with a small envelope (about 20–40 rows) so the ladder stays fast.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio.py -q`
Expected: FAIL — the search still runs with `extended` and the toggle stays on.

- [ ] **Step 3: Implement**

Change the signal declaration at line 53:

```python
    request_tune = Signal(object, str, int, int, object)
```

Replace the body of `_start_tuning` after `self.model_panel.clear_error()`:

```python
        tier = self.model_panel.tier
        # The banner's plateau advice is one click and arrives with the toggle
        # off, which would read as an empty space. Open it first, and leave it
        # open: the engineer should see which space their click just spent.
        if from_banner and not self.model_panel.tuning:
            self.model_panel.set_tuning(True)
        try:
            specs = self.model_panel.search_space()
        except HyperparamError as exc:
            self.model_panel.set_error(exc.field, str(exc))
            return
        n_configs = self.model_panel.configs
        self._set_training(True)
        # No total yet: the ladder runs more trials than n_configs (12 -> 4 -> 2
        # is 18), and the worker's first trial signal carries the real figure.
        self.tune_status.setText("Searching · starting…")
        if direct:
            self.worker.tune(self._matrix, tier, self._seed, n_configs, specs)
        else:
            if not self.thread.isRunning():
                self.thread.start()
            self.request_tune.emit(
                self._matrix, tier, self._seed, n_configs, specs
            )
```

Change the signature to `def _start_tuning(self, direct: bool = False, from_banner: bool = False) -> None:` and pass `from_banner=True` from whichever handler the verdict banner's suggestion is wired to.

Note the reordering: validation now happens **before** `_set_training(True)`, so a rejected range leaves the dialog idle rather than stuck in a training state. Import `HyperparamError` from `autofork.core.hyperparams`.

One consequence to keep in mind while implementing: a banner-triggered search leaves the toggle **on** when it starts, and `_on_tuned` then switches it off on completion — the same handoff as any other search. That is intended; the engineer sees the space during the search and the winner after it.

In `_on_tuned`, after `self.model_panel.set_values(result.hyperparams)`:

```python
        # The winner belongs in the ordinary value fields: Train reads single
        # values and must never have to ask what mode the panel is in. The panel
        # keeps the ranges, so toggling back on restores the space.
        self.model_panel.set_tuning(False)
```

Delete `self.tune_configs` (line 76) and its two uses.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio.py -q`
Expected: PASS.

- [ ] **Step 5: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add autofork/ui/widgets/training_studio/dialog.py tests/test_training_studio.py
git commit -m "feat(studio): search the engineer's space and hand back single values"
```

---

### Task 6: Record the space in `run_meta.json`

**Files:**
- Modify: `autofork/core/training.py:214-260` (`AttemptRecord`), `autofork/ui/widgets/training_studio/dialog.py:333-343` (`_on_finished`)
- Test: `tests/test_training.py`, `tests/test_run_store.py`

**Interfaces:**
- Consumes: `TuningResult.search_space`, `TuningResult.configs` (Task 2).
- Produces: `AttemptRecord.search_space: dict | None`, `AttemptRecord.configs: int | None`, both in `to_dict()`.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_training.py`:

```python
def test_an_attempt_records_the_space_that_produced_it(sample_outcome):
    record = AttemptRecord.from_outcome(
        1, sample_outcome, source="tuned",
        search_space={"lr": {"low": 1e-4, "high": 1e-3}}, configs=15,
    )
    assert record.to_dict()["search_space"] == {"lr": {"low": 1e-4, "high": 1e-3}}
    assert record.to_dict()["configs"] == 15


def test_a_manual_attempt_records_no_space(sample_outcome):
    """Only a search has a space; a hand-entered run must not invent one."""
    record = AttemptRecord.from_outcome(1, sample_outcome)
    assert record.to_dict()["search_space"] is None
    assert record.to_dict()["configs"] is None
```

Reuse the module's existing outcome fixture; if it is named differently from `sample_outcome`, use that name.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training.py -q`
Expected: FAIL — `from_outcome()` got an unexpected keyword argument.

- [ ] **Step 3: Implement**

In `autofork/core/training.py`, add two fields to `AttemptRecord` after `chosen`:

```python
    # Only a tuned attempt has these: the space is an NFR-2 input, so a run that
    # was searched is not reproducible without it.
    search_space: dict | None = None
    configs: int | None = None
```

Add the two keyword arguments to `from_outcome` (defaulting to `None`) and pass them through, then add both keys to `to_dict()`.

In `dialog.py`, `_on_finished`, replace the `AttemptRecord.from_outcome(...)` call:

```python
        tuned = self._next_source == "tuned" and self._last_tuning is not None
        record = AttemptRecord.from_outcome(
            self._attempt_count, outcome, source=self._next_source,
            search_space=self._last_tuning.search_space if tuned else None,
            configs=self._last_tuning.configs if tuned else None,
        )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training.py tests/test_run_store.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/training.py autofork/ui/widgets/training_studio/dialog.py tests/test_training.py
git commit -m "feat(core): record the searched space on a tuned attempt"
```

---

### Task 7: Documentation

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Update the project guide**

Append a dated paragraph after the PCR selection-hygiene entry, in the house style — dense, giving reasons, naming accepted costs:

```markdown
Engineer-defined search space (2026-07-31): the Tuning toggle turns the
hyperparameter form into a search space — a checkbox per searchable parameter, a
range or choice subset each, and an explicit configuration count. The machinery
needed almost nothing: `suggest_config` reads `spec.low`/`high`/`choices` and
never consults the schema, so a **narrowed `HyperparamSpec` is already a search
space** (`narrow()` in `core/hyperparams.py`, built on `dataclasses.replace`
because the schema instances are frozen module-level singletons). Ranges may only
**narrow** the schema, never widen it: `quick_tune` ends by passing its winner
through `validate_hyperparams`, so a wider search could propose a configuration
that then fails validation, and the bounds encode findings (`lr` is capped at
1e-2 because Adam went unstable above it). `search_specs(tier)` is now the
*default* space (tier 1) and `searchable_specs(tier)` the full list the panel
renders; `spec.tier` survives as the default checked state, and the "Extended
search" checkbox is deleted — it was a coarse proxy for exactly that checkbox.
Two-line rows, because one line per parameter forces `Learn.rate`/`W.decay`
abbreviations in a 258 px rail. A finished search **flips the toggle off** so
Train always reads single values and never has to ask what mode the panel is in.
Configs is bounded at 5..80: below five, every TPE draw is random startup
(`TPE_STARTUP_TRIALS = 4`) and the search is a random search wearing a Bayesian
label. **Bug fixed in passing:** `configs_for_rows()` had never run from the UI —
`dialog.py` pinned `tune_configs` to the constant 12 and the worker only
row-scaled when that value was falsy, so the documented 15/30/50/80 budget was
dead code since the day it was written. The Configs field defaults to it. See
`docs/superpowers/specs/2026-07-31-tuning-search-space-design.md`.
```

- [ ] **Step 2: Run the full suite one last time**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: all pass, no warnings beyond the pre-existing joblib/numpy `DeprecationWarning`s.

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: record the engineer-defined search space"
```

---

## Self-Review

**Spec coverage.** Every spec section maps to a task: `narrow` and the error fields → Task 1; `quick_tune(specs=)`, `search_specs` losing `extended`, budget bounds → Tasks 2 and 4; the panel, layout, and the disabled-with-a-reason rule → Task 4; slot signature, handoff, banner path → Tasks 3 and 5; persistence → Task 6; the `configs_for_rows` bug → Tasks 3, 4 and 5, with the end-to-end guard in Task 5.

**Naming consistency.** `search_space()` is the panel method and `search_space` the recorded dict; `searchable_specs` is the full list, `search_specs` the default subset. `narrow` takes `low`/`high`/`choices` in Tasks 1, 2 and 4 alike.

**Gap found and closed.** The verdict banner's plateau path calls `_start_tuning`, which now requires a valid space — with the toggle off, `search_space()` returns `()` and the search would have had nothing to vary. Task 5 now carries a `from_banner` flag that opens the toggle first, plus a test pinning it.

**Ordering.** Tasks 1→2→3 must run in order (each consumes the previous interface). Task 2 leaves the suite red until Task 3 lands, which is called out in its Step 5. Tasks 6 and 7 depend only on Tasks 2 and 5.
