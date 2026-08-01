# PCR Hyperparameter Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the PCR tier a seven-parameter search space and let the Tuning toggle reach it, so the app's default model can be tuned instead of only swept.

**Architecture:** `PCRRegressor` becomes a configurable pipeline (`scaler → [poly] → PCA(k, whiten) → head`) whose defaults reproduce today's model exactly. The search reaches it through a new `is_searchable(tier)` predicate that splits off from `is_iterative`, and `quick_tune` runs one flat TPE rung instead of the epoch ladder — one `fit` call already *is* one grouped-CV configuration score.

**Tech Stack:** Python 3.12, scikit-learn (Pipeline, PCA, Ridge, KernelRidge, PolynomialFeatures, RobustScaler, MinMaxScaler), Optuna (TPE, ask-and-tell), PySide6, pytest + pytest-qt.

**Spec:** `docs/superpowers/specs/2026-08-01-pcr-hyperparameter-tuning-design.md`

## Global Constraints

- **NFR-1:** training, searching and probing run off the GUI thread. No science in `ui/`.
- **NFR-2:** seeded and reproducible. Optuna stays **ask-and-tell, never `study.optimize()`, never a pruner** — the budget must be knowable in advance and cancellable.
- **NFR-3:** each run is one folder; `run_meta.json` keeps its existing schema.
- **NFR-4:** every validation error carries the offending field. Range editors use suffixed fields (`{name}_low`, `{name}_high`, `{name}_choices`).
- **`core/` imports no Qt.** `hyperparams.py` must not import `model_pcr.py` — the schema stays tier-agnostic and declarative.
- **Defaults must reproduce today's PCR model exactly.** A `run_meta.json` written before this change must reload as the same model.
- **No test pins a particular winning configuration or a particular `n_components`.** The CV surface is flatter than its own fold noise (±52–94 against a best mean of 213–314). Assertable properties are: the search completes, its winner validates, it is reproducible under a seed.
- **Address attempt-table columns through the `HYPERPARAMS`/`USED` constants, never a literal index.**
- Run tests with `./.venv/Scripts/python.exe -m pytest` (calling the venv interpreter directly, per CLAUDE.md). Baseline is **280 passing**.
- Poetry is the on-PATH binary (`/d/poetry/bin/poetry`). Never `python -m poetry`.

## Deviation from the spec, with its reason

The spec's testing section says "`component_ceiling` respects the expanded feature count." **It does not need to change.** The sweep is capped at 10 components (the largest value the schema offers), and the polynomial expansion only ever *raises* the feature count (10 → 65), so the feature term never binds. Task 3 adds the named `MAX_COMPONENTS` constant that makes this cap explicit instead of implicit in `N_FEATURES`, and Task 12 amends the spec.

One thing the spec did not anticipate, added in Task 6: **`suggest_config` needs the non-searched parameter values.** `depends_on` resolves `alpha` against the current `head`, and when `head` is not itself being searched, its value lives in the panel's editor — which `suggest_config` never sees. Without this, an engineer who pins `head = ridge` manually and searches only `alpha` gets a winner recorded as `head = linear`. A `fixed` dict threaded from the panel through the worker into `quick_tune` fixes it, and fixes the same latent loss for every unticked parameter on the hybrid tier.

## File Structure

**Core (no Qt):**
- `autofork/core/model_pcr.py` — *modify*. Configurable pipeline; new head/scaler/poly/whiten constructor parameters. Gains `MAX_COMPONENTS`.
- `autofork/core/hyperparams.py` — *modify*. Two new `HyperparamSpec` fields (`search_exclude`, `depends_on`); `SEARCHABLE_TIERS` + `is_searchable`; `search_unit`; widened PCR schema; `n_params` gains `n_train` and the expanded-feature branch; `searchable_specs` handles a closed-form tier.
- `autofork/core/tuning.py` — *modify*. `ladder`/`ladder_units`/`estimate_seconds` become tier-aware; `search_specs` handles a closed-form tier; `suggest_config` honours `depends_on` and takes `fixed`; `quick_tune` runs one rung for a closed-form tier; `TuningResult.epoch_units` → `units_run`.

**Workers:**
- `autofork/workers/training_worker.py` — *modify*. `probe_rate` times one pinned-`k` PCR fit; `tune` forwards `fixed`.

**UI:**
- `autofork/ui/widgets/training_studio/model_panel.py` — *modify*. `is_searchable` in place of `is_iterative`; `CLOSED_FORM_NOTE` deleted; `_refresh_dependencies`; `QScrollArea` around the form; `fixed_values()`; `can_search` choice-subset guard.
- `autofork/ui/widgets/training_studio/dialog.py` — *modify*. `is_searchable` for the probe gate; `units_run` + `search_unit` in the summary; forwards `fixed`.

**Tests:** `tests/test_model_pcr.py`, `tests/test_hyperparams.py`, `tests/test_tuning.py`, `tests/test_training_worker.py`, `tests/test_training_studio_widgets.py`, `tests/test_training_studio.py`.

**Docs:** the spec (amend), `CLAUDE.md` (record the measurement).

---

### Task 1: `is_searchable` — split the predicate

Adds the predicate. No call site moves yet, so the suite must stay green at 280.

**Files:**
- Modify: `autofork/core/hyperparams.py` (after `is_iterative`, ~line 182)
- Test: `tests/test_hyperparams.py`

**Interfaces:**
- Consumes: `specs_for(tier)`, `PCR_TIER`, `HYBRID_TIER` (already in the module).
- Produces: `SEARCHABLE_TIERS: frozenset[str]`, `is_searchable(tier: str) -> bool`, `search_unit(tier: str) -> str`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_hyperparams.py`:

```python
def test_is_searchable_covers_both_tiers_today():
    """Searchable and iterative are different properties: PCR has a space to
    vary but no epoch loop."""
    from autofork.core.hyperparams import is_iterative, is_searchable

    assert is_searchable("pcr") is True
    assert is_searchable("hybrid-mlp-cnn") is True
    assert is_iterative("pcr") is False
    with pytest.raises(ValueError):
        is_searchable("nope")


def test_search_unit_names_what_one_trial_spends():
    """A closed-form tier spends configurations; an iterative one spends epochs."""
    from autofork.core.hyperparams import search_unit

    assert search_unit("hybrid-mlp-cnn") == "epoch"
    assert search_unit("pcr") == "config"
    with pytest.raises(ValueError):
        search_unit("nope")
```

- [ ] **Step 2: Run to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py -k "is_searchable or search_unit" -v`
Expected: FAIL — `ImportError: cannot import name 'is_searchable'`

- [ ] **Step 3: Implement**

In `autofork/core/hyperparams.py`, immediately after `is_iterative` (which is unchanged), add:

```python
# Tiers with a hyperparameter space worth varying. An explicit table rather than
# "searchable_specs is non-empty", which would be circular -- searchable_specs
# guards on this predicate. Both tiers qualify today; the set exists so a future
# single-parameter tier can opt out without the predicate lying about why.
SEARCHABLE_TIERS = frozenset({PCR_TIER, HYBRID_TIER})


def is_searchable(tier: str) -> bool:
    """True when a search has something to vary on this tier.

    Deliberately not the same question as `is_iterative`. PCR has a space but no
    epoch loop; the two properties were one predicate only while the closed-form
    tier had a single hyperparameter its own fit already swept.
    """
    specs_for(tier)
    return tier in SEARCHABLE_TIERS


def search_unit(tier: str) -> str:
    """The resource one search trial spends -- the word the Studio reports in.

    An iterative tier spends epochs on a successive-halving ladder; a closed-form
    tier spends one whole configuration per trial, so the budget is counted in
    configurations.
    """
    return "epoch" if is_iterative(tier) else "config"
```

- [ ] **Step 4: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS, 282 tests (280 + 2 new).

- [ ] **Step 5: Commit**

```bash
git add autofork/core/hyperparams.py tests/test_hyperparams.py
git commit -m "feat(core): is_searchable splits from is_iterative

PCR has a hyperparameter space but no epoch loop. One predicate gated
both, so a closed-form tier could not be searched at all."
```

---

### Task 2: `PCRRegressor` becomes a configurable pipeline

The model gains the knobs. The schema does not expose them yet, so the app is unchanged and the suite stays green.

**Files:**
- Modify: `autofork/core/model_pcr.py`
- Test: `tests/test_model_pcr.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: `PCRRegressor(seed, n_components, head, alpha, gamma, scaler, whiten, poly_degree)`; module constants `HEAD_LINEAR = "linear"`, `HEAD_RIDGE = "ridge"`, `HEAD_KERNEL = "kernel-ridge"`, `HEADS = (HEAD_LINEAR, HEAD_RIDGE, HEAD_KERNEL)`, `SCALERS: dict[str, type]` keyed `"standard" | "robust" | "minmax"`, `MAX_COMPONENTS = 10`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_model_pcr.py`:

```python
def test_the_defaults_reproduce_todays_pipeline():
    """Every new parameter defaults to what the fixed pipeline already did:
    standard scaler, no polynomial expansion, no whitening, a linear head."""
    from autofork.core.model_pcr import HEAD_LINEAR

    model = PCRRegressor(seed=0)
    assert model.head == HEAD_LINEAR
    assert model.scaler == "standard"
    assert model.whiten is False
    assert model.poly_degree == 1

    steps = dict(model._pipeline(3).named_steps)
    assert list(steps) == ["scaler", "pca", "head"]
    assert type(steps["scaler"]).__name__ == "StandardScaler"
    assert type(steps["head"]).__name__ == "LinearRegression"
    assert steps["pca"].whiten is False


def test_every_head_fits_and_predicts():
    from autofork.core.model_pcr import HEADS

    X, y = grid_xy()
    for head in HEADS:
        model = PCRRegressor(seed=0, n_components=4, head=head, alpha=0.1, gamma=0.05)
        model.fit(X, y)
        predicted = model.predict(X)
        assert predicted.shape == (len(X), 2)
        assert np.all(np.isfinite(predicted))


def test_every_scaler_fits_and_predicts():
    from autofork.core.model_pcr import SCALERS

    X, y = grid_xy()
    for scaler in SCALERS:
        model = PCRRegressor(seed=0, n_components=4, scaler=scaler)
        model.fit(X, y)
        assert np.all(np.isfinite(model.predict(X)))


def test_whitening_and_polynomial_expansion_fit_and_predict():
    X, y = grid_xy()
    model = PCRRegressor(seed=0, n_components=4, whiten=True, poly_degree=2)
    model.fit(X, y)
    assert np.all(np.isfinite(model.predict(X)))


def test_the_polynomial_block_is_rescaled_before_pca():
    """PCA ranks by variance and squared terms carry a variance the linear ones
    do not, so without a second scaler the quadratic block owns every early
    component."""
    model = PCRRegressor(seed=0, n_components=3, poly_degree=2)
    assert list(model._pipeline(3).named_steps) == [
        "scaler", "poly", "poly_scaler", "pca", "head",
    ]


def test_an_unknown_head_is_rejected_at_construction():
    with pytest.raises(ValueError):
        PCRRegressor(seed=0, head="magic")


def test_an_unknown_scaler_is_rejected_at_construction():
    with pytest.raises(ValueError):
        PCRRegressor(seed=0, scaler="magic")


def test_the_sweep_is_capped_at_ten_components():
    """MAX_COMPONENTS is the largest value the schema offers. The polynomial
    expansion raises the feature count to 65 but must not widen the sweep."""
    from autofork.core.model_pcr import MAX_COMPONENTS, component_ceiling

    assert MAX_COMPONENTS == 10
    assert component_ceiling(500) == MAX_COMPONENTS
```

Add `import pytest` to the top of `tests/test_model_pcr.py` if it is not already there.

- [ ] **Step 2: Run to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_model_pcr.py -v`
Expected: FAIL — `ImportError: cannot import name 'HEAD_LINEAR'`

- [ ] **Step 3: Implement**

In `autofork/core/model_pcr.py`, replace the import block and the constants:

```python
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)

from autofork.core.training import EpochCallback, EpochUpdate

PCR_TIER = "pcr"
MODEL_TYPE = "PCR"
# SG1..SG10 in, (angle, load) out.
N_FEATURES = 10
N_OUTPUTS = 2
# Folds each candidate component count is scored on.
CV_FOLDS = 5
# Sentinel for "sweep the whole range and keep the best".
AUTO = "auto"

# Largest k the sweep considers, and the largest the schema offers. Named rather
# than left implicit in N_FEATURES: the polynomial expansion raises the feature
# count to 65, and the cap must not follow it -- k=10 is already full rank on the
# unexpanded block and scores no better than k=2.
MAX_COMPONENTS = 10

HEAD_LINEAR = "linear"
HEAD_RIDGE = "ridge"
HEAD_KERNEL = "kernel-ridge"
HEADS = (HEAD_LINEAR, HEAD_RIDGE, HEAD_KERNEL)

SCALERS = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
}
```

Change `component_ceiling` to use the new constant (behaviour identical — `N_FEATURES` and `MAX_COMPONENTS` are both 10 today, but only one of them means "cap the sweep"):

```python
def component_ceiling(n_train: int) -> int:
    """Most components the sweep will consider for `n_train` rows.

    Bounded by the rank of the centred data and by MAX_COMPONENTS; the `- 1` is
    the degree of freedom mean-centring removes. Never returns 0, so a
    degenerate call still yields one fittable candidate.

    Deliberately not bounded by the *expanded* feature count: with
    `poly_degree=2` there are 65 features, and following that would make the
    sweep six times longer for components the flat CV surface cannot rank.
    """
    return max(1, min(int(n_train) - 1, MAX_COMPONENTS))
```

Replace `PCRRegressor.__init__` and `_pipeline`:

```python
class PCRRegressor:
    """Multi-output PCR: [scaler] -> [poly] -> PCA(k, whiten) -> [head].

    `n_components` is either AUTO (sweep 1..N_MAX, keep the best) or a pinned
    integer. A pinned value above what the rows support is clamped rather than
    rejected: the schema cannot know the row count, so a hard error would fire
    on a value the form itself offered.

    Every other parameter defaults to what the fixed pipeline already did, so an
    unmodified construction is byte-for-byte the previous model.
    """

    def __init__(
        self,
        seed: int = 0,
        n_components=AUTO,
        head: str = HEAD_LINEAR,
        alpha: float = 1e-3,
        gamma: float = 0.1,
        scaler: str = "standard",
        whiten: bool = False,
        poly_degree: int = 1,
        **_,
    ) -> None:
        if head not in HEADS:
            raise ValueError(f"unknown head: {head!r}")
        if scaler not in SCALERS:
            raise ValueError(f"unknown scaler: {scaler!r}")
        self.tier = PCR_TIER
        self.model_type = MODEL_TYPE
        self.seed = int(seed)
        self.n_components = n_components
        self.head = head
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.scaler = scaler
        self.whiten = bool(whiten)
        self.poly_degree = int(poly_degree)
        self._pipe: Pipeline | None = None
        self.n_components_: int | None = None
        self.n_max_: int | None = None
        self.clamped_ = False

    def _head(self):
        """The regression head. Ridge and kernel ridge share `alpha`; only the
        kernel head reads `gamma`."""
        if self.head == HEAD_RIDGE:
            return Ridge(alpha=self.alpha)
        if self.head == HEAD_KERNEL:
            return KernelRidge(alpha=self.alpha, kernel="rbf", gamma=self.gamma)
        return LinearRegression()

    def _pipeline(self, k: int) -> Pipeline:
        """The scaler belongs inside, for two separate reasons.

        PCA ranks components by variance, so on unscaled gauges a single
        high-variance channel would own the first component. And inside the
        pipeline the scaler refits per fold, so validation statistics never
        leak into training.

        The polynomial block is rescaled after expansion for the same
        variance-ranking reason: squared terms carry a variance the linear ones
        do not, so without it the quadratic block owns every early component.
        """
        steps = [("scaler", SCALERS[self.scaler]())]
        if self.poly_degree > 1:
            steps.append((
                "poly",
                PolynomialFeatures(degree=self.poly_degree, include_bias=False),
            ))
            steps.append(("poly_scaler", StandardScaler()))
        steps.append((
            "pca",
            PCA(n_components=k, whiten=self.whiten, random_state=self.seed),
        ))
        steps.append(("head", self._head()))
        return Pipeline(steps)
```

The `Pipeline` step formerly named `"lr"` is now `"head"`. Search `autofork/` and `tests/` for `named_steps["lr"]` or `"lr"` used as a step key and update any hit.

- [ ] **Step 4: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS, 290 tests. If `test_model_pcr.py` has an existing assertion on the step name `"lr"`, update it to `"head"`.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/model_pcr.py tests/test_model_pcr.py
git commit -m "feat(core): PCR becomes a configurable pipeline

Head, scaler, whitening and polynomial degree are now constructor
parameters. Defaults reproduce the previous fixed pipeline exactly, so
nothing in the app changes yet -- the schema does not offer them."
```

---

### Task 3: Widen the PCR schema

Seven parameters, with the two new `HyperparamSpec` fields they need.

**Files:**
- Modify: `autofork/core/hyperparams.py`
- Test: `tests/test_hyperparams.py`

**Interfaces:**
- Consumes: `is_searchable` (Task 1); the model's parameter names (Task 2).
- Produces: `HyperparamSpec.search_exclude: tuple`, `HyperparamSpec.depends_on: tuple | None`; the seven-entry `HYPERPARAM_SCHEMA["pcr"]`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_hyperparams.py`, **replace** `test_pcr_schema_has_exactly_one_hyperparameter` with:

```python
def test_pcr_schema_offers_a_real_search_space():
    specs = {spec.name: spec for spec in HYPERPARAM_SCHEMA["pcr"]}
    assert set(specs) == {
        "n_components", "head", "alpha", "gamma",
        "scaler", "whiten", "poly_degree",
    }
    assert specs["n_components"].choices == ("auto", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    assert specs["n_components"].search_exclude == ("auto",)
    assert specs["head"].choices == ("linear", "ridge", "kernel-ridge")
    assert specs["alpha"].depends_on == ("head", ("ridge", "kernel-ridge"))
    assert specs["gamma"].depends_on == ("head", ("kernel-ridge",))


def test_pcr_defaults_reproduce_todays_model():
    """A form nobody touched must build the pipeline that shipped before."""
    assert defaults_for("pcr") == {
        "n_components": "auto",
        "head": "linear",
        "alpha": 1e-3,
        "gamma": 0.1,
        "scaler": "standard",
        "whiten": False,
        "poly_degree": 1,
    }


def test_an_old_run_meta_still_validates():
    """Backward compatibility: a run recorded before this change carried only
    n_components, and must reload as the same model."""
    assert validate_hyperparams("pcr", {"n_components": 4}) == {
        **defaults_for("pcr"), "n_components": 4,
    }


def test_pcr_tier_one_parameters_are_the_ones_that_matter():
    """Tier 1 starts ticked. Components, head and alpha attack the documented
    bottleneck; the rest are opt-in so they do not thin a 15-config budget."""
    tiers = {spec.name: spec.tier for spec in HYPERPARAM_SCHEMA["pcr"]}
    assert {name for name, tier in tiers.items() if tier <= 1} == {
        "n_components", "head", "alpha",
    }
```

Append:

```python
def test_the_hybrid_schema_declares_no_dependencies_or_exclusions():
    """The two new fields default to inert, so the existing tier is untouched."""
    for spec in HYPERPARAM_SCHEMA["hybrid-mlp-cnn"]:
        assert spec.search_exclude == ()
        assert spec.depends_on is None
```

- [ ] **Step 2: Run to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py -v`
Expected: FAIL — `AttributeError: 'HyperparamSpec' object has no attribute 'search_exclude'`

- [ ] **Step 3: Implement**

In `autofork/core/hyperparams.py`, add the two fields to `HyperparamSpec` (after `tier`):

```python
    # 1 = always searched; 2 = searched only when the engineer ticks it.
    # Tier 3 parameters are not declared here at all -- they are constants in the
    # model classes -- so only 1 and 2 appear.
    tier: int = 1
    # Choice values a search must never draw. `n_components="auto"` means "run
    # the inner sweep", which is exactly what a search must not do: the outer
    # search pins k, and a configuration that drew "auto" would silently
    # re-choose it, so TPE would be told a score for a k it did not select.
    # Declared here rather than inferred from a sentinel, because importing
    # model_pcr.AUTO would invert the dependency the schema keeps.
    search_exclude: tuple = ()
    # (parent_name, values_that_call_for_this). `alpha` is meaningless for a
    # linear head and `gamma` for anything but the kernel. One declaration
    # serves both consumers: suggest_config skips the draw, and the panel
    # disables the row. The parent MUST be declared before its dependent --
    # suggest_config resolves the parent from the config it has built so far.
    depends_on: tuple | None = None
```

Replace the `PCR_TIER` entry of `HYPERPARAM_SCHEMA`:

```python
    PCR_TIER: (
        HyperparamSpec(
            "n_components", "Components", "choice", "auto",
            choices=("auto", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
            search_exclude=("auto",),
            help="Principal components retained. 'auto' sweeps 1..N and keeps "
                 "the best; N is capped by the training rows. A search pins a "
                 "number instead, so 'auto' is not one of its choices.",
        ),
        HyperparamSpec(
            "head", "Head", "choice", "linear",
            choices=("linear", "ridge", "kernel-ridge"),
            help="The regressor fitted on the principal components. Ridge adds "
                 "an L2 penalty; kernel ridge (RBF) is the only non-linear one.",
        ),
        HyperparamSpec(
            "alpha", "Alpha", "log_float", 1e-3, low=1e-4, high=1e2,
            depends_on=("head", ("ridge", "kernel-ridge")),
            help="L2 penalty strength. Ignored by the linear head.",
        ),
        HyperparamSpec(
            "gamma", "Gamma", "log_float", 0.1, low=1e-3, high=1e1,
            depends_on=("head", ("kernel-ridge",)),
            help="RBF kernel width. Ignored by every head but kernel ridge.",
            tier=2,
        ),
        HyperparamSpec(
            "scaler", "Scaler", "choice", "standard",
            choices=("standard", "robust", "minmax"),
            help="Applied before PCA, and refitted per fold so validation "
                 "statistics never leak into training.",
            tier=2,
        ),
        HyperparamSpec(
            "whiten", "Whiten", "choice", False,
            choices=(False, True),
            help="Rescale the components to unit variance. A no-op for the "
                 "linear head, which is invariant to it; it only bites where "
                 "there is a penalty or a distance.",
            tier=2,
        ),
        HyperparamSpec(
            "poly_degree", "Poly degree", "choice", 1,
            choices=(1, 2),
            help="Degree 2 expands the 10 gauge channels to 65 terms before "
                 "PCA -- a second route to non-linearity.",
            tier=2,
        ),
    ),
```

- [ ] **Step 4: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: `tests/test_hyperparams.py` passes. Failures are expected in `test_hyperparams.py::test_pcr_param_count_is_loadings_plus_coefficients` — no; that one passes, because `poly_degree` defaults to 1 and `n_params` still uses `_N_INPUTS = 10`. Confirm the count is 290 + 4 new = 294 passing, 0 failing. If `tests/test_training_studio_widgets.py::test_the_panel_starts_on_pcr_with_its_defaults` fails, that is a genuine regression to fix here — the panel builds a row per spec and `values()` must return all seven.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/hyperparams.py tests/test_hyperparams.py
git commit -m "feat(core): PCR schema gains six more parameters

search_exclude keeps the 'auto' sentinel out of every search space;
depends_on declares that alpha and gamma belong to specific heads.
Defaults reproduce the previous model, and an old run_meta validates."
```

---

### Task 4: `n_params` counts the widened model

**Files:**
- Modify: `autofork/core/hyperparams.py` (`n_params`, ~line 94)
- Test: `tests/test_hyperparams.py`

**Interfaces:**
- Consumes: the widened schema (Task 3).
- Produces: `n_params(tier: str, hyperparams: dict, n_train: int | None = None) -> int`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_hyperparams.py`:

```python
def test_the_polynomial_expansion_widens_the_parameter_count():
    from autofork.core.hyperparams import n_params

    # Degree 2 expands 10 channels to 10 + 10*11/2 = 65 terms.
    # 65 loadings per component, 2 coefficients per component, 2 intercepts.
    assert n_params("pcr", {"n_components": 10, "poly_degree": 2}) == 672
    assert n_params("pcr", {"n_components": 1, "poly_degree": 2}) == 69


def test_a_kernel_head_is_counted_in_training_rows():
    """A kernel model carries one dual coefficient per training row, so its
    complexity scales with the data rather than the features."""
    from autofork.core.hyperparams import n_params

    kernel = {"n_components": 4, "head": "kernel-ridge"}
    assert n_params("pcr", kernel, n_train=62) == 62
    assert n_params("pcr", kernel, n_train=500) == 500


def test_a_kernel_head_without_a_row_count_falls_back_to_the_linear_count():
    """budget_applies calls n_params with no rows. Reporting a made-up number
    would be worse than reporting the feature-side count."""
    from autofork.core.hyperparams import n_params

    kernel = {"n_components": 4, "head": "kernel-ridge"}
    assert n_params("pcr", kernel) == n_params("pcr", {"n_components": 4})


def test_the_default_configuration_still_counts_as_it_did():
    """The advisory must not start firing on a model that never tripped it."""
    from autofork.core.hyperparams import n_params

    assert n_params("pcr", {"n_components": 3}) == 38
    assert n_params("pcr", {"n_components": 10}) == 122
    assert n_params("pcr", {"n_components": "auto"}) == 122
```

- [ ] **Step 2: Run to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_hyperparams.py -k "polynomial_expansion or kernel_head" -v`
Expected: FAIL — `n_params("pcr", {"n_components": 10, "poly_degree": 2})` returns 122, not 672.

- [ ] **Step 3: Implement**

In `autofork/core/hyperparams.py`, above `n_params`, add:

```python
# Largest k any search or sweep considers; mirrors model_pcr.MAX_COMPONENTS.
# Duplicated rather than imported, for the reason search_exclude exists: the
# schema module stays free of model imports. The literal "auto" below is
# duplicated from model_pcr.AUTO on the same grounds, and already was.
MAX_COMPONENTS = 10


def _expanded_features(poly_degree: int, n_features: int = _N_INPUTS) -> int:
    """Feature count after PolynomialFeatures(degree, include_bias=False).

    Degree 2 adds every square and every pairwise product: n(n+1)/2 terms on top
    of the n originals, so 10 channels become 65.
    """
    if int(poly_degree) <= 1:
        return n_features
    return n_features + n_features * (n_features + 1) // 2
```

Replace the `PCR_TIER` branch of `n_params`, and its signature:

```python
def n_params(tier: str, hyperparams: dict, n_train: int | None = None) -> int:
    """Trainable parameter count for a configuration.

    For PCR it is the PCA loadings plus the head's coefficients and intercepts,
    so it varies with `n_components` and the polynomial degree -- except for the
    kernel head, whose complexity is one dual coefficient per training row.
    For the hybrid tier `_Net` is a fixed architecture, so the count is constant
    and the hyperparameters are ignored. The hybrid number is read from `_Net`
    itself, not hard-coded, so it cannot drift out of sync.

    `n_train` is optional because `budget_applies` asks the question with no data
    in hand. Without it a kernel head reports the feature-side count, which is
    wrong in kind but honest in magnitude -- better than inventing a row count.
    """
    if tier == PCR_TIER:
        merged = validate_hyperparams(tier, hyperparams)
        if merged["head"] == "kernel-ridge" and n_train is not None:
            return int(n_train)
        n_features = _expanded_features(merged["poly_degree"])
        components = merged["n_components"]
        # "auto" is reported at the worst case the sweep can reach, so the
        # advisory never understates the model it might end up fitting.
        k = MAX_COMPONENTS if components == "auto" else int(components)
        return n_features * k + k * _N_OUTPUTS + _N_OUTPUTS

    if tier == HYBRID_TIER:
```

(The `HYBRID_TIER` branch and the trailing `raise` are unchanged.)

- [ ] **Step 4: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS, 298 tests.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/hyperparams.py tests/test_hyperparams.py
git commit -m "feat(core): n_params counts poly expansion and the kernel head

A kernel head's complexity is one dual coefficient per training row, so
n_params gains an optional n_train. The default configuration counts
exactly as it did, so the advisory does not start firing on it."
```

---

### Task 5: Search spaces reach a closed-form tier

`searchable_specs`, `search_specs` and `narrow` stop assuming an epoch parameter exists and start honouring `search_exclude`.

**Files:**
- Modify: `autofork/core/hyperparams.py` (`searchable_specs`, `narrow`), `autofork/core/tuning.py` (`search_specs`, `_require_iterative`)
- Test: `tests/test_tuning.py`, `tests/test_hyperparams.py`

**Interfaces:**
- Consumes: `is_searchable` (Task 1), `search_exclude` (Task 3).
- Produces: `searchable_specs(tier)` and `search_specs(tier)` both work for `"pcr"`; `_require_searchable(tier)` replaces `_require_iterative` in `tuning.py`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_tuning.py`, **replace** `searchable_tiers()` with:

```python
def searchable_tiers():
    """The tiers a search can touch. Both, since PCR gained a space."""
    from autofork.core.hyperparams import is_searchable

    return [tier for tier in HYPERPARAM_SCHEMA if is_searchable(tier)]
```

**Replace** `test_the_epoch_parameter_is_never_searched` and `test_search_space_is_the_rest_of_the_schema`:

```python
def test_the_epoch_parameter_is_never_searched():
    """The ladder sets epochs per rung; searching that parameter would fight it.
    A closed-form tier has none to exclude."""
    from autofork.core.hyperparams import is_iterative

    for tier in searchable_tiers():
        if not is_iterative(tier):
            continue
        specs = searchable_specs(tier)
        assert TIER_ROLES[tier]["epochs"] not in {spec.name for spec in specs}


def test_search_space_is_the_rest_of_the_schema():
    """Everything the panel can offer is the schema minus the ladder's epoch."""
    from autofork.core.hyperparams import is_iterative

    for tier in searchable_tiers():
        excluded = {TIER_ROLES[tier]["epochs"]} if is_iterative(tier) else set()
        searched = {spec.name for spec in searchable_specs(tier)}
        assert searched == {
            spec.name for spec in HYPERPARAM_SCHEMA[tier]
        } - excluded
```

Append to `tests/test_tuning.py`:

```python
def test_the_auto_sentinel_never_reaches_a_search_space():
    """A configuration that drew 'auto' would re-run the inner sweep and hand
    TPE a score for a k it did not choose."""
    for specs in (searchable_specs("pcr"), search_specs("pcr")):
        components = {spec.name: spec for spec in specs}["n_components"]
        assert "auto" not in components.choices
        assert components.choices == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)


def test_the_pcr_default_space_is_its_tier_one_parameters():
    assert {spec.name for spec in search_specs("pcr")} == {
        "n_components", "head", "alpha",
    }
```

Append to `tests/test_hyperparams.py`:

```python
def test_narrow_refuses_an_excluded_choice():
    """Even against the raw schema spec, where 'auto' is still in choices."""
    from autofork.core.hyperparams import narrow

    spec = {s.name: s for s in HYPERPARAM_SCHEMA["pcr"]}["n_components"]
    with pytest.raises(HyperparamError) as excinfo:
        narrow(spec, choices=("auto", 3))
    assert excinfo.value.field == "n_components_choices"
```

- [ ] **Step 2: Run to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py tests/test_hyperparams.py -v`
Expected: FAIL — `searchable_specs("pcr")` raises `ValueError: 'pcr' is closed-form`.

- [ ] **Step 3: Implement**

In `autofork/core/hyperparams.py`, replace `searchable_specs` and add its helper:

```python
def _search_form(spec: HyperparamSpec) -> HyperparamSpec:
    """`spec` with its search-excluded choices removed."""
    if spec.kind == "choice" and spec.search_exclude:
        return replace(
            spec,
            choices=tuple(
                value for value in spec.choices if value not in spec.search_exclude
            ),
        )
    return spec


def searchable_specs(tier: str) -> tuple[HyperparamSpec, ...]:
    """Every parameter the panel may offer to search, in declaration order.

    The epoch parameter is excluded where one exists: the successive-halving
    ladder sets it per rung, so it is not the engineer's to vary. A closed-form
    tier has none to exclude. `spec.tier` is not filtered here -- it only decides
    whether a checkbox starts ticked.
    """
    if not is_searchable(tier):
        raise ValueError(f"{tier!r} has no hyperparameter space to search")
    excluded = {TIER_ROLES[tier]["epochs"]} if is_iterative(tier) else set()
    return tuple(
        _search_form(spec) for spec in specs_for(tier) if spec.name not in excluded
    )
```

In `narrow`, add the exclusion guard as the first check inside the `choices is not None` branch, immediately after the empty-tuple check:

```python
        if any(value in spec.search_exclude for value in choices):
            excluded = ", ".join(str(value) for value in spec.search_exclude)
            raise HyperparamError(
                f"{spec.name}_choices",
                f"{spec.label} cannot be searched at: {excluded}",
            )
```

In `autofork/core/tuning.py`, replace `_require_iterative` and `search_specs`:

```python
def _require_searchable(tier: str) -> None:
    """A search needs a space to vary."""
    if not is_searchable(tier):
        raise ValueError(f"{tier!r} has no hyperparameter space to search")


def search_specs(tier: str) -> tuple[HyperparamSpec, ...]:
    """The **default** space: the tier-1 parameters, in declaration order.

    Two exclusions. The epoch parameter belongs to the ladder, which sets it per
    rung -- a closed-form tier has none. And tier-2 parameters start held at
    their defaults: on a budget of ~15 configurations, of which the first few are
    TPE's random startup, every extra dimension thins the guided draws.

    This is only the default. The engineer ticks whichever parameters they want
    searched in the model panel, and `hyperparams.searchable_specs` is the full
    list that panel renders.
    """
    _require_searchable(tier)
    return tuple(spec for spec in searchable_specs(tier) if spec.tier <= 1)
```

Update `tuning.py`'s imports: add `is_searchable` and `searchable_specs`, drop `HYPERPARAM_SCHEMA` if it becomes unused. Replace the remaining `_require_iterative(tier)` call in `quick_tune` with `_require_searchable(tier)`.

- [ ] **Step 4: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS. `tests/test_tuning.py` may report failures in tests that call `quick_tune("pcr", ...)` — there should be none yet; the tier is not exercised there until Task 7.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/hyperparams.py autofork/core/tuning.py tests/
git commit -m "feat(core): search spaces reach a closed-form tier

searchable_specs looked up TIER_ROLES[tier]['epochs'] unconditionally,
which raises for a tier with no epoch parameter. It and search_specs now
guard on is_searchable and strip search_exclude choices."
```

---

### Task 6: `suggest_config` honours `depends_on` and non-searched values

**Files:**
- Modify: `autofork/core/tuning.py` (`suggest_config`)
- Test: `tests/test_tuning.py`

**Interfaces:**
- Consumes: `depends_on` (Task 3).
- Produces: `suggest_config(specs, trial, fixed: dict | None = None) -> dict`. Returns only the parameters it drew or defaulted — **not** the `fixed` values themselves.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_tuning.py`:

```python
def test_a_dependent_parameter_is_not_drawn_when_its_parent_says_no():
    """A linear head ignores alpha, so drawing one would make two identical
    models look like two distinct trials and burn a slot on each."""
    specs = searchable_specs("pcr")
    study = make_study(0)
    seen_alpha = set()
    for step in range(24):
        trial = study.ask()
        config = suggest_config(specs, trial)
        if config["head"] == "linear":
            # Held at the schema default, never sampled.
            seen_alpha.add(config["alpha"])
        study.tell(trial, float(step))
    assert seen_alpha == {1e-3}


def test_a_dependent_parameter_is_drawn_when_its_parent_calls_for_it():
    specs = searchable_specs("pcr")
    study = make_study(1)
    drawn = []
    for step in range(40):
        trial = study.ask()
        config = suggest_config(specs, trial)
        if config["head"] == "kernel-ridge":
            drawn.append(config["gamma"])
        study.tell(trial, float(step))
    assert drawn, "40 draws produced no kernel-ridge configuration"
    assert len(set(drawn)) > 1


def test_a_fixed_parent_decides_a_dependent_that_is_searched_alone():
    """head pinned to ridge in the form, only alpha ticked: alpha must be drawn
    even though head is not in the space."""
    specs = tuple(
        spec for spec in searchable_specs("pcr") if spec.name == "alpha"
    )
    study = make_study(0)
    drawn = set()
    for step in range(8):
        trial = study.ask()
        drawn.add(suggest_config(specs, trial, fixed={"head": "ridge"})["alpha"])
        study.tell(trial, float(step))
    assert len(drawn) > 1


def test_a_fixed_parent_can_also_switch_a_dependent_off():
    specs = tuple(
        spec for spec in searchable_specs("pcr") if spec.name == "alpha"
    )
    study = make_study(0)
    trial = study.ask()
    config = suggest_config(specs, trial, fixed={"head": "linear"})
    assert config["alpha"] == 1e-3


def test_a_parent_is_declared_before_its_dependents():
    """suggest_config resolves a parent from the config it has built so far, so
    declaration order is load-bearing, not cosmetic."""
    from autofork.core.hyperparams import HYPERPARAM_SCHEMA

    for specs in HYPERPARAM_SCHEMA.values():
        position = {spec.name: index for index, spec in enumerate(specs)}
        for spec in specs:
            if spec.depends_on is None:
                continue
            parent, _ = spec.depends_on
            assert position[parent] < position[spec.name], spec.name
```

- [ ] **Step 2: Run to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -k "dependent or fixed_parent or declared_before" -v`
Expected: FAIL — `suggest_config() takes 2 positional arguments but 3 were given`, and the linear-head draws sample `alpha`.

- [ ] **Step 3: Implement**

In `autofork/core/tuning.py`, replace `suggest_config`:

```python
def suggest_config(
    specs: tuple[HyperparamSpec, ...],
    trial: optuna.Trial,
    fixed: dict | None = None,
) -> dict:
    """Ask the sampler for one configuration of the given searched parameters.

    `fixed` carries the parameters the engineer set but did not tick, so a
    dependency can be resolved against a parent that is not itself being
    searched. It is read, never returned: the caller owns merging it back in.

    A dependent parameter whose parent does not call for it is held at its
    schema default rather than drawn. Sampling it anyway would make two models
    that differ only in a value neither of them reads look like two distinct
    trials to TPE, and on a 15-configuration budget that is a third of the
    search spent on duplicates.
    """
    fixed = fixed or {}
    config: dict = {}
    for spec in specs:
        if spec.depends_on is not None:
            parent, wanted = spec.depends_on
            # Declaration order guarantees a searched parent is already in
            # `config`; otherwise it is a form value, or the schema default.
            parent_value = config.get(parent, fixed.get(parent, _default_of(parent)))
            if parent_value not in wanted:
                config[spec.name] = spec.default
                continue
        if spec.kind == "choice":
            # Optuna categoricals must be JSON primitives and several of ours
            # are tuples like (64, 32), so suggest the index and map it back.
            index = trial.suggest_categorical(
                spec.name, list(range(len(spec.choices)))
            )
            config[spec.name] = spec.choices[index]
        elif spec.kind in ("log_float", "float"):
            if spec.kind == "log_float" and spec.low == 0.0:
                # A log range cannot contain 0, but "no regularisation at all" is
                # a distinct hypothesis the search must be able to reach. Model it
                # as a separate on/off branch (the reference document's flag): off
                # is exact zero; on is a log draw over the positive range.
                if trial.suggest_categorical(f"{spec.name}_on", (False, True)):
                    config[spec.name] = trial.suggest_float(
                        spec.name, LOG_FLOOR, spec.high, log=True
                    )
                else:
                    config[spec.name] = 0.0
            else:
                # log=True or a uniform draw would spend 90% of its samples in the
                # top decade of a range that spans three.
                config[spec.name] = trial.suggest_float(
                    spec.name, spec.low, spec.high, log=spec.kind == "log_float"
                )
        else:
            # "int" is unreachable today: the only int parameters are the epoch
            # counts, which the ladder owns. Fail loudly rather than guess.
            raise ValueError(f"{spec.name}: cannot sample kind {spec.kind!r}")
    return config
```

Above it, add the lookup helper:

```python
def _default_of(name: str):
    """The schema default for `name`, from whichever tier declares it.

    Parameter names are unique across tiers today. A dependency resolved against
    neither a searched value nor a form value falls back here, which is the same
    thing `validate_hyperparams` would do with the key missing.
    """
    for specs in HYPERPARAM_SCHEMA.values():
        for spec in specs:
            if spec.name == name:
                return spec.default
    raise ValueError(f"unknown hyperparameter: {name!r}")
```

Keep `HYPERPARAM_SCHEMA` in `tuning.py`'s imports for this helper.

- [ ] **Step 4: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS. If `test_sampling_covers_exactly_the_searched_parameters` fails, it should not — the hybrid tier declares no dependencies.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/tuning.py tests/test_tuning.py
git commit -m "feat(core): suggest_config honours depends_on

A dependent parameter whose parent does not call for it is held at its
default rather than drawn, so two models differing only in a value
neither reads are not two trials. `fixed` resolves a parent the engineer
set but did not tick."
```

---

### Task 7: `quick_tune` runs one flat rung for a closed-form tier

The core of the feature. After this task PCR can be searched from Python.

**Files:**
- Modify: `autofork/core/tuning.py` (`ladder`, `ladder_epoch_units`, `estimate_seconds`, `TuningResult`, `quick_tune`, `format_trial`)
- Test: `tests/test_tuning.py`

**Interfaces:**
- Consumes: everything from Tasks 1–6.
- Produces: `ladder(n_configs, tier=HYBRID_TIER)`, `ladder_units(n_configs, tier=HYBRID_TIER)` (renamed from `ladder_epoch_units`), `estimate_seconds(rate, n_configs, tier=HYBRID_TIER)`, `TuningResult.units_run` (renamed from `epoch_units`), `quick_tune(..., fixed: dict | None = None)`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_tuning.py`, change the import `ladder_epoch_units` to `ladder_units` and **replace** `test_the_default_ladder_is_seven_hundred_epoch_units`:

```python
def test_the_default_ladder_is_seven_hundred_epoch_units():
    assert ladder_units(12) == 700
```

Search the file for `.epoch_units` and change each to `.units_run`.

Append:

```python
def grid_xy(seed: int = 42):
    """The default envelope -- 13 angle levels x 6 load levels = 78 rows."""
    from autofork.core.envelope import Envelope
    from autofork.core.matrix import build_matrix

    df = build_matrix(Envelope(30, 150, 10, 0, 100, 20), [100.0] * 10, seed=seed)
    X = df[[f"SG{k}" for k in range(1, 11)]].to_numpy(dtype=float)
    y = df[["angle", "load"]].to_numpy(dtype=float)
    return X, y


def test_a_closed_form_tier_gets_one_flat_rung():
    """No successive halving: a PCR fit is milliseconds, so halving would buy
    nothing while adding a second, noisier promotion criterion."""
    assert ladder(15, "pcr") == ((15, None),)
    assert ladder_units(15, "pcr") == 15


def test_the_iterative_ladder_is_untouched():
    assert ladder(12, "hybrid-mlp-cnn") == ((12, 25), (4, 50), (2, 100))
    assert ladder_units(12, "hybrid-mlp-cnn") == 700


def test_a_pcr_search_runs_exactly_the_configurations_it_was_given():
    X, y = grid_xy()
    result = quick_tune("pcr", X, y, seed=0, n_configs=6)
    assert len(result.trials) == 6
    assert result.units_run == 6
    assert all(record.rung == 1 for record in result.trials)


def test_every_pcr_winner_passes_validation():
    X, y = grid_xy()
    result = quick_tune("pcr", X, y, seed=0, n_configs=6)
    assert validate_hyperparams("pcr", result.hyperparams) == result.hyperparams
    assert result.hyperparams["n_components"] != "auto"


def test_a_pcr_search_is_reproducible_under_a_seed():
    """NFR-2. Pins reproducibility, never a particular winner: the CV surface is
    flatter than its own fold noise."""
    X, y = grid_xy()
    first = quick_tune("pcr", X, y, seed=3, n_configs=6)
    second = quick_tune("pcr", X, y, seed=3, n_configs=6)
    assert first.hyperparams == second.hyperparams
    assert first.score == second.score


def test_a_pcr_search_can_be_cancelled_between_configurations():
    X, y = grid_xy()
    seen = []
    result = quick_tune(
        "pcr", X, y, seed=0, n_configs=10,
        on_trial=lambda index, total, record: seen.append(index),
        should_stop=lambda: len(seen) >= 3,
    )
    assert result.cancelled is True
    assert len(result.trials) == 3


def test_a_pcr_search_records_the_space_it_searched():
    X, y = grid_xy()
    result = quick_tune("pcr", X, y, seed=0, n_configs=6)
    assert set(result.search_space) == {"n_components", "head", "alpha"}
    assert result.configs == 6


def test_the_parameter_ceiling_prunes_the_widest_pcr_corner():
    """62 training rows -> a 620 ceiling. Degree 2 at k=10 costs 672 and is
    failed so TPE avoids the region; the cheapest config costs 14, so the filter
    can never starve the search."""
    from autofork.core.hyperparams import n_params
    from autofork.core.tuning import budget_applies

    assert budget_applies("pcr", 62) is True
    assert n_params("pcr", {"n_components": 10, "poly_degree": 2}) > 620
    assert n_params("pcr", {"n_components": 1, "poly_degree": 1}) < 620

    X, y = grid_xy()
    specs = searchable_specs("pcr")
    result = quick_tune("pcr", X, y, seed=0, n_configs=10, specs=specs, n_train=62)
    for record in result.trials:
        assert n_params("pcr", record.hyperparams, n_train=62) <= 620


def test_a_fixed_value_survives_the_search():
    """An engineer who pins the head and searches only alpha must get their head
    back in the winner, not the schema default."""
    X, y = grid_xy()
    specs = tuple(
        spec for spec in searchable_specs("pcr") if spec.name == "alpha"
    )
    result = quick_tune(
        "pcr", X, y, seed=0, n_configs=5, specs=specs, fixed={"head": "ridge"}
    )
    assert result.hyperparams["head"] == "ridge"


def test_a_closed_form_trial_reports_no_epochs():
    X, y = grid_xy()
    result = quick_tune("pcr", X, y, seed=0, n_configs=3)
    for record in result.trials:
        assert record.epochs == 0
        assert record.epochs_run == 0
        assert " ep)" not in format_trial(record)
```

- [ ] **Step 2: Run to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_tuning.py -v`
Expected: FAIL — `ImportError: cannot import name 'ladder_units'`.

- [ ] **Step 3: Implement**

In `autofork/core/tuning.py`:

Replace `ladder` and `ladder_epoch_units`:

```python
def ladder(
    n_configs: int = TUNE_CONFIGS, tier: str = HYBRID_TIER
) -> tuple[tuple[int, int | None], ...]:
    """Return ((configs, epochs), ...) per rung -- widest and cheapest first.

    A closed-form tier gets one flat rung with no epoch budget: `None` means
    "inject nothing". Successive halving over millisecond fits would buy no wall
    clock while adding a second, noisier promotion criterion -- and a fold score
    is exactly the criterion the selection-hygiene audit measured as too noisy
    to rank on (+/-52..94 against a best mean of 213..314).
    """
    if not is_iterative(tier):
        return ((max(1, int(n_configs)), None),)
    return tuple(
        (max(1, n_configs // divisor), epochs)
        for divisor, epochs in zip(LADDER_DIVISORS, LADDER_EPOCHS)
    )


def ladder_units(n_configs: int = TUNE_CONFIGS, tier: str = HYBRID_TIER) -> int:
    """Total resource the ladder spends -- the unit the cost estimate multiplies.

    Epochs for an iterative tier, whole configurations for a closed-form one.
    `search_unit(tier)` is the word for it.
    """
    return sum(
        size * (1 if epochs is None else epochs) for size, epochs in ladder(n_configs, tier)
    )


def estimate_seconds(
    seconds_per_unit: float, n_configs: int = TUNE_CONFIGS, tier: str = HYBRID_TIER
) -> float:
    """Wall clock the ladder should take on this machine, from a measured rate."""
    return float(seconds_per_unit) * ladder_units(n_configs, tier)
```

Rename the `TuningResult` field:

```python
    units_run: int      # epochs or configurations actually run, against the estimate
```

In `quick_tune`, change the signature, the rung loop and the record construction:

```python
def quick_tune(
    tier: str,
    X,
    y,
    seed: int,
    n_configs: int = TUNE_CONFIGS,
    on_trial=None,
    should_stop=None,
    specs: tuple[HyperparamSpec, ...] | None = None,
    n_train: int | None = None,
    fixed: dict | None = None,
) -> TuningResult:
    """Successive halving over `n_configs` TPE-sampled configurations, or -- on a
    closed-form tier -- one flat rung of them.

    Each trial is scored on the best loss its own epoch history reported. For
    PCR that history is a single point: with `n_components` pinned, `fit()`
    reports the grouped-CV scaled MSE it selected on, so **one fit call is one
    cross-validated configuration score**. Search and fit therefore rank models
    by the same yardstick, which is not an addition here -- it is what falls out.

    Every trial uses the same `seed`, so every trial holds out the same rows and
    the scores are comparable.

    `fixed` carries the parameters the engineer set but did not tick. They are
    merged into the winner so a manual setting is not silently replaced by the
    schema default.

    Returns a proposal, never a model: the engineer still runs stage 3.
    """
    _require_searchable(tier)
    if n_configs < 1:
        raise ValueError("n_configs must be at least 1")

    study = make_study(seed)
    specs = search_specs(tier) if specs is None else specs
    rungs = ladder(n_configs, tier)
    ceiling = (
        PARAMS_PER_ROW * n_train
        if n_train is not None and budget_applies(tier, n_train)
        else None
    )
    total = sum(size for size, _ in rungs)
    epoch_key = TIER_ROLES[tier]["epochs"] if is_iterative(tier) else None

    trials: list[TrialRecord] = []
    survivors: list[dict] = []
    units_run = 0
    index = 0
    cancelled = False

    for rung_number, (size, epochs) in enumerate(rungs, start=1):
        scored: list[tuple[float, dict]] = []
        available = n_configs if rung_number == 1 else len(survivors)
        for position in range(min(size, available)):
            if rung_number == 1:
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
                # Later rungs promote configurations that already have a trial.
                # Telling those again would feed TPE duplicate parameters at a
                # different budget and distort the model it builds.
                ask = None
                config = survivors[position]

            index += 1
            history: list = []

            def on_epoch(update, _history=history) -> bool:
                _history.append(update)
                return not (should_stop is not None and should_stop())

            # The rung budget goes straight to the constructor: it is below the
            # schema minimum by design, so validate_hyperparams would reject it.
            # A closed-form tier has none to inject.
            settings = dict(config)
            if epoch_key is not None:
                settings[epoch_key] = epochs
            model = make_regressor(tier, seed=seed, **settings)
            model.fit(X, y, on_epoch=on_epoch)

            score = min((update.loss for update in history), default=math.inf)
            epochs_run = history[-1].epoch if history else 0
            if epochs is None:
                # One whole configuration, whatever its history reported: the
                # inner number is a component count, not a budget spent.
                units_run += 1
                epochs, epochs_run = 0, 0
            else:
                units_run += epochs_run

            if ask is not None:
                if math.isfinite(score):
                    study.tell(ask, score)
                else:
                    # A diverged trial has no usable number; recording it as a
                    # failure keeps TPE from modelling an infinity.
                    study.tell(ask, state=optuna.trial.TrialState.FAIL)

            record = TrialRecord(
                index=index,
                rung=rung_number,
                hyperparams=dict(config),
                epochs=epochs,
                epochs_run=epochs_run,
                score=score,
            )
            trials.append(record)
            scored.append((score, config))
            if on_trial is not None:
                on_trial(index, total, record)
            if should_stop is not None and should_stop():
                cancelled = True
                break
        if cancelled:
            break
        # Rank on score alone; the configs themselves are unorderable dicts.
        scored.sort(key=lambda pair: pair[0])
        survivors = [config for _, config in scored]

    # Best across all rungs rather than only the deepest: a deeper rung almost
    # always wins on loss anyway, and this still proposes something sensible
    # when the search was cancelled before reaching one.
    winner = min(trials, key=lambda record: record.score)
    return TuningResult(
        tier=tier,
        hyperparams=validate_hyperparams(
            tier, {**(fixed or {}), **winner.hyperparams}
        ),
        score=winner.score,
        trials=tuple(trials),
        units_run=units_run,
        cancelled=cancelled,
        search_space=space_to_dict(specs),
        configs=n_configs,
    )
```

> **Warning — the `epochs` rebind.** Inside the loop, `epochs` is the rung variable; setting it to `0` for a closed-form tier is safe only because that tier has exactly one rung and one pass. Do not copy this pattern into the iterative branch.

Replace `format_trial`'s return:

```python
    joined = " · ".join(parts)
    if not record.epochs_run:
        # A closed-form trial spends no epochs; "(0 ep)" would read as a failure.
        return f"{joined} → loss {record.score:.4g}"
    return f"{joined} → loss {record.score:.4g} ({record.epochs_run} ep)"
```

Add `is_iterative` and `HYBRID_TIER` to `tuning.py`'s imports from `hyperparams`.

- [ ] **Step 4: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS. Any remaining `epoch_units` reference in `tests/` or `autofork/` is a rename miss — `grep -rn "epoch_units" autofork tests` must return only `ladder_units`.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/tuning.py tests/test_tuning.py
git commit -m "feat(core): quick_tune searches a closed-form tier

One flat TPE rung instead of the epoch ladder. With n_components pinned,
one PCR fit already is one grouped-CV configuration score, so the trial
body needed no change -- only the budget and the unit did."
```

---

### Task 8: The worker probes and tunes PCR

**Files:**
- Modify: `autofork/workers/training_worker.py` (`probe_rate`, `tune`)
- Test: `tests/test_training_worker.py`

**Interfaces:**
- Consumes: `quick_tune(..., fixed=)` (Task 7), `component_ceiling` (Task 2).
- Produces: `TrainingWorker.tune(df, tier, seed, n_configs=0, specs=None, fixed=None)`; `probe_rate` emits seconds-per-**config** on a closed-form tier.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training_worker.py` (follow the file's existing fixture style for building a matrix; if it has a `matrix_df()` helper, reuse it rather than the inline build below):

```python
def test_the_worker_probes_a_rate_for_the_closed_form_tier(qtbot):
    """PCR has no epochs, but it does have a per-configuration cost, and the
    Studio needs one before the first search."""
    from autofork.core.envelope import Envelope
    from autofork.core.matrix import build_matrix
    from autofork.workers.training_worker import TrainingWorker

    df = build_matrix(Envelope(30, 150, 10, 0, 100, 20), [100.0] * 10, seed=42)
    worker = TrainingWorker()
    rates = []
    worker.rate.connect(rates.append)
    worker.probe_rate(df, "pcr", 42)
    assert len(rates) == 1
    assert rates[0] > 0.0


def test_the_worker_tunes_the_closed_form_tier(qtbot):
    from autofork.core.envelope import Envelope
    from autofork.core.matrix import build_matrix
    from autofork.core.hyperparams import validate_hyperparams
    from autofork.workers.training_worker import TrainingWorker

    df = build_matrix(Envelope(30, 150, 10, 0, 100, 20), [100.0] * 10, seed=42)
    worker = TrainingWorker()
    results = []
    worker.tuned.connect(results.append)
    worker.tune(df, "pcr", 42, 5, None, None)
    assert len(results) == 1
    result = results[0]
    assert result.tier == "pcr"
    assert len(result.trials) == 5
    assert validate_hyperparams("pcr", result.hyperparams) == result.hyperparams


def test_the_worker_forwards_fixed_values_to_the_search(qtbot):
    from autofork.core.envelope import Envelope
    from autofork.core.hyperparams import searchable_specs
    from autofork.core.matrix import build_matrix
    from autofork.workers.training_worker import TrainingWorker

    df = build_matrix(Envelope(30, 150, 10, 0, 100, 20), [100.0] * 10, seed=42)
    specs = tuple(s for s in searchable_specs("pcr") if s.name == "alpha")
    worker = TrainingWorker()
    results = []
    worker.tuned.connect(results.append)
    worker.tune(df, "pcr", 42, 5, specs, {"head": "ridge"})
    assert results[0].hyperparams["head"] == "ridge"
```

- [ ] **Step 2: Run to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_worker.py -k "closed_form or forwards_fixed" -v`
Expected: FAIL — `probe_rate` returns silently for PCR (no `rate` emitted), and `tune()` takes 5 positional arguments.

- [ ] **Step 3: Implement**

In `autofork/workers/training_worker.py`, replace `probe_rate`:

```python
    @Slot(object, str, int)
    def probe_rate(self, df, tier: str, seed: int) -> None:
        """Time a short fit so the cost estimate has a rate before attempt one.

        The unit follows the tier. An iterative tier is timed over PROBE_EPOCHS
        epochs and reports seconds per epoch; a closed-form tier is timed over
        one pinned-`k` fit -- which includes its own cross-validation -- and
        reports seconds per configuration.

        The closed-form probe uses the schema defaults with `k` pinned to the
        ceiling, so it measures a mid-cost configuration. A kernel head or a
        degree-2 expansion costs more, which makes the estimate a lower bound --
        acceptable because a PCR search is sub-second on any realistic grid and
        never reaches WARN_SECONDS.

        Stays silent on a matrix too small to train: the Studio probes as soon
        as it has a matrix, and "not enough rows yet" is an ordinary state
        there, not something worth a failure dialog.
        """
        try:
            if not is_searchable(tier):
                return
            if df is None or len(df) < MIN_ROWS:
                return
            X_train, _, y_train, _ = split_matrix(df, seed=seed)
            history: list = []
            if is_iterative(tier):
                settings = {TIER_ROLES[tier]["epochs"]: PROBE_EPOCHS}
            else:
                settings = {"n_components": component_ceiling(len(X_train))}
            model = make_regressor(tier, seed=seed, **settings)
            started = time.perf_counter()
            model.fit(
                X_train, y_train,
                on_epoch=lambda update: (history.append(update), True)[1],
            )
            elapsed = time.perf_counter() - started
            if not is_iterative(tier):
                # One whole configuration, however many components it reported.
                self.rate.emit(elapsed)
                return
            epochs = history[-1].epoch if history else PROBE_EPOCHS
            self.rate.emit(elapsed / max(1, epochs))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc), "")
```

Replace the `tune` slot decorator and signature, and forward `fixed`:

```python
    @Slot(object, str, int, int, object, object)
    def tune(
        self, df, tier: str, seed: int, n_configs: int = 0, specs=None, fixed=None,
    ) -> None:
        """Run the search, streaming one signal per trial.

        `n_configs=0` means "scale to the matrix" — the default the app uses.
        Tests pass an explicit small value to keep the search short.

        `specs=None` means the tier's default space; the Studio passes the
        engineer's narrowed specs instead. `fixed` carries the parameters they
        set but did not tick, so a manual setting survives the search.
        """
        try:
            self._cancel.clear()
            split = self._training_split(df, seed)
            if split is None:
                return
            X_train, _, y_train, _ = split
            if not n_configs:
                n_configs = configs_for_rows(len(df))
            result = quick_tune(
                tier,
                X_train,
                y_train,
                seed=seed,
                n_configs=n_configs,
                on_trial=lambda index, total, record: self.trial.emit(
                    index, total, record
                ),
                should_stop=self._cancel.is_set,
                specs=specs,
                n_train=len(X_train),
                fixed=fixed,
            )
            self.tuned.emit(result)
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            self.failed.emit(str(exc), "")
```

Update the imports at the top of the file: add `is_searchable` to the `hyperparams` import, and add `from autofork.core.model_pcr import component_ceiling`.

- [ ] **Step 4: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/workers/training_worker.py tests/test_training_worker.py
git commit -m "feat(workers): probe and tune the closed-form tier

probe_rate reports seconds per configuration for a tier with no epochs,
timed on one pinned-k fit including its cross-validation. tune forwards
the engineer's untouched values so a manual setting survives a search."
```

---

### Task 9: The panel offers the toggle on PCR

**Files:**
- Modify: `autofork/ui/widgets/training_studio/model_panel.py`
- Test: `tests/test_training_studio_widgets.py`

**Interfaces:**
- Consumes: `is_searchable`, `searchable_specs`, `search_unit` (Tasks 1, 3, 5), tier-aware `estimate_seconds` (Task 7).
- Produces: `ModelPanel.fixed_values() -> dict`; `_refresh_dependencies()`; `CLOSED_FORM_NOTE` **removed**.

- [ ] **Step 1: Write the failing tests**

In `tests/test_training_studio_widgets.py`, **replace** `test_the_panel_hides_search_controls_on_a_closed_form_tier` and `test_a_measured_rate_never_overwrites_the_closed_form_note` with:

```python
def test_the_toggle_is_offered_on_the_default_tier(qtbot):
    """PCR gained a space, so the toggle is no longer hidden for it."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    assert panel.tier == "pcr"
    assert not panel.tuning_check.isHidden()
    # Still behind the toggle, as on every tier.
    assert panel.btn_tune.isHidden()

    panel.set_tuning(True)
    assert not panel.btn_tune.isHidden()
    assert set(panel.search_checks) == {
        "n_components", "head", "alpha", "gamma",
        "scaler", "whiten", "poly_degree",
    }


def test_a_measured_rate_paints_a_cost_estimate_on_the_default_tier(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_rate(0.02)
    assert "config" in panel.estimate_label.text()
    assert "s" in panel.estimate_label.text()
```

Append:

```python
def test_the_tier_one_parameters_start_ticked(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tuning(True)
    ticked = {
        name for name, check in panel.search_checks.items() if check.isChecked()
    }
    assert ticked == {"n_components", "head", "alpha"}


def test_a_dependent_row_greys_when_its_head_does_not_call_for_it(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    # Toggle off: head is a value editor, so alpha follows it directly.
    assert panel.editors["head"].currentData() == "linear"
    assert not panel.editors["alpha"].isEnabled()
    assert not panel.editors["gamma"].isEnabled()

    index = panel.editors["head"].findData("kernel-ridge")
    panel.editors["head"].setCurrentIndex(index)
    assert panel.editors["alpha"].isEnabled()
    assert panel.editors["gamma"].isEnabled()

    index = panel.editors["head"].findData("ridge")
    panel.editors["head"].setCurrentIndex(index)
    assert panel.editors["alpha"].isEnabled()
    assert not panel.editors["gamma"].isEnabled()


def test_a_dependent_tick_stays_live_while_its_parent_is_searched(qtbot):
    """Some configurations will call for it and some will not, so the search
    decides per trial -- the panel cannot."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tuning(True)
    assert panel.search_checks["head"].isChecked()
    assert panel.search_checks["alpha"].isEnabled()

    panel.search_checks["head"].setChecked(False)
    # head is now a fixed value editor holding "linear", which ignores alpha.
    assert not panel.search_checks["alpha"].isEnabled()


def test_fixed_values_carry_only_what_is_not_being_searched(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tuning(True)
    fixed = panel.fixed_values()
    assert set(fixed) == {"gamma", "scaler", "whiten", "poly_degree"}
    assert fixed["scaler"] == "standard"


def test_the_search_button_refuses_an_empty_choice_subset(qtbot):
    """A ticked parameter with nothing selected has no space. A disabled button
    that says why beats an error dialog after the click."""
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tuning(True)
    for _, box in panel._choice_boxes["n_components"]:
        box.setChecked(False)
    assert panel.can_search is False
    assert panel.btn_tune.isEnabled() is False


def test_the_form_scrolls_when_the_space_outgrows_the_rail(qtbot):
    panel = ModelPanel()
    qtbot.addWidget(panel)
    panel.set_tuning(True)
    assert panel.form_scroll.widget() is panel.form_host
    assert panel.form_scroll.widgetResizable() is True
```

- [ ] **Step 2: Run to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio_widgets.py -v`
Expected: FAIL — `ImportError: cannot import name 'CLOSED_FORM_NOTE'` in the tests you have not yet replaced, and `AttributeError: 'ModelPanel' object has no attribute 'form_scroll'`.

- [ ] **Step 3: Implement**

In `autofork/ui/widgets/training_studio/model_panel.py`:

**a.** Update imports — add `QFrame`, `QScrollArea` to the `QtWidgets` import; replace `is_iterative` with `is_searchable` in the `hyperparams` import and add `search_unit`; keep everything else.

**b.** Delete the `CLOSED_FORM_NOTE` constant and its comment block entirely.

**c.** In `__init__`, wrap the form host (immediately after `self.form = QFormLayout(self.form_host)` and its `setContentsMargins`):

```python
        # Seven two-line range rows do not fit a 280 px rail. The width is fixed
        # by the attempt table beside it, so the height is what has to give.
        self.form_scroll = QScrollArea()
        self.form_scroll.setWidget(self.form_host)
        self.form_scroll.setWidgetResizable(True)
        self.form_scroll.setFrameShape(QFrame.NoFrame)
        self.form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.form_scroll.setMaximumHeight(460)
```

and in the `layout` block, change `layout.addWidget(self.form_host)` to `layout.addWidget(self.form_scroll)`.

**d.** In `set_enabled_inputs`, change `self.form_host.setEnabled(enabled)` to `self.form_scroll.setEnabled(enabled)`.

**e.** Replace `_refresh_search_controls`:

```python
    def _refresh_search_controls(self) -> None:
        """Show the search controls only where a search has a space to vary,
        and only once the engineer has opened the toggle."""
        searchable = is_searchable(self.tier)
        searching = searchable and self.tuning
        self.tuning_check.setVisible(searchable)
        self.btn_tune.setVisible(searching)
        self.configs_row.setVisible(searching)
        self.btn_tune.setEnabled(self.can_search)
        self._refresh_estimate()
```

**f.** Replace `_refresh_estimate`:

```python
    def _refresh_estimate(self) -> None:
        if not is_searchable(self.tier):
            return
        unit = search_unit(self.tier)
        if self._rate is None:
            self.estimate_label.setText(f"{self.configs} configs · estimating…")
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
            return
        seconds = estimate_seconds(self._rate, self.configs, self.tier)
        text = f"{self.configs} configs · ≈ {seconds:.0f} s ({unit}s)"
        if seconds > WARN_SECONDS:
            # A warning that fires on a 12-second job trains engineers to
            # ignore it, so it only appears once the measured cost earns it.
            self.estimate_label.setText(f"{text} · long run, click twice")
            self.estimate_label.setStyleSheet(f"color:{COLORS['amber']};")
        else:
            self.estimate_label.setText(text)
            self.estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
```

**g.** In `_on_tune_clicked`, add the tier to the estimate call:

```python
        long_run = (
            self._rate is not None
            and estimate_seconds(self._rate, self.configs, self.tier) > WARN_SECONDS
        )
```

**h.** In `_build_form`, replace the `searching` line and append a dependency refresh at the end of the method:

```python
        searching = self.tuning and is_searchable(self.tier)
```

```python
        # Last, so every editor and checkbox this method creates already exists.
        self._refresh_dependencies()
```

**i.** Add `_refresh_dependencies` and `fixed_values`, and extend `can_search` and `search_space`:

```python
    def _refresh_dependencies(self) -> None:
        """Grey what the current head does not call for.

        Two cases, one rule: **a dependent parameter is offered whenever any
        reachable parent value calls for it.** With the parent searched, some
        configurations will call for it and some will not, so the tick stays live
        and `suggest_config` decides per trial. With the parent fixed, the panel
        resolves it against the value in the editor.
        """
        for spec in specs_for(self.tier):
            if spec.depends_on is None:
                continue
            parent, wanted = spec.depends_on
            parent_searched = (
                parent in self.search_checks
                and self.search_checks[parent].isChecked()
            )
            if parent_searched:
                live = True
            else:
                editor = self.editors.get(parent)
                live = editor is not None and editor.currentData() in wanted
            check = self.search_checks.get(spec.name)
            if check is not None:
                check.setEnabled(live)
            editor = self.editors.get(spec.name)
            if editor is not None:
                editor.setEnabled(live)

    def fixed_values(self) -> dict:
        """The parameters the engineer set but is not searching.

        Passed to `quick_tune` so a manual setting survives the search: without
        it the winner would carry the schema default for every unticked
        parameter, silently discarding a pinned head.
        """
        values: dict = {}
        for spec in specs_for(self.tier):
            editor = self.editors.get(spec.name)
            if editor is None:
                # Being searched: it has a range editor, not a value editor.
                continue
            if spec.kind == "choice":
                values[spec.name] = editor.currentData()
            else:
                try:
                    values[spec.name] = float(editor.text().strip())
                except ValueError:
                    # A half-typed field is `values()`'s error to report.
                    continue
        return values
```

**j.** Replace `can_search`:

```python
    @property
    def can_search(self) -> bool:
        """False when the toggle is open but there is nothing to vary.

        Either nothing is ticked, or a ticked choice parameter has every value
        unselected. A disabled button that says why beats an error dialog after
        the click -- and PCR is choice-heavy, four of its seven.
        """
        if not self.tuning:
            return True
        live = [
            spec for spec in searchable_specs(self.tier)
            if self._is_searched(spec.name)
        ]
        if not live:
            return False
        for spec in live:
            if spec.kind == "choice" and not any(
                box.isChecked() for _, box in self._choice_boxes[spec.name]
            ):
                return False
        return True

    def _is_searched(self, name: str) -> bool:
        """Ticked and live -- a greyed dependent tick is not a search dimension."""
        check = self.search_checks.get(name)
        return check is not None and check.isEnabled() and check.isChecked()
```

**k.** In `search_space`, replace the skip condition:

```python
            if not self._is_searched(spec.name):
                continue
```

**l.** In `_add_range_row`, change the checkbox connection so a parent tick re-resolves its dependents:

```python
        check.toggled.connect(self._on_search_tick)
```

and add:

```python
    def _on_search_tick(self) -> None:
        self._refresh_dependencies()
        self._refresh_search_controls()
```

**m.** In `_build_form`, the choice-editor branch already connects `currentIndexChanged` to `_refresh_advisory`. Add the dependency refresh alongside it:

```python
                editor.currentIndexChanged.connect(self._refresh_advisory)
                editor.currentIndexChanged.connect(self._refresh_dependencies)
```

**n.** In `_refresh_advisory`, pass the row count so a kernel head is counted correctly:

```python
            params = n_params(self.tier, self._current_values(), n_train=self._rows)
```

- [ ] **Step 4: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS. `grep -rn "CLOSED_FORM_NOTE" autofork tests` must return nothing.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/training_studio/model_panel.py tests/test_training_studio_widgets.py
git commit -m "feat(studio): the Tuning toggle reaches PCR

The panel gated on is_iterative, which hid the toggle on the default
tier. Dependent rows grey against the current head, the form scrolls
once seven two-line range rows outgrow the rail, and can_search refuses
a ticked choice with nothing selected."
```

---

### Task 10: The dialog reports the right unit

**Files:**
- Modify: `autofork/ui/widgets/training_studio/dialog.py`
- Test: `tests/test_training_studio.py`

**Interfaces:**
- Consumes: `search_unit` (Task 1), `units_run` (Task 7), `fixed_values()` (Task 9), the worker's six-argument `tune` (Task 8).
- Produces: `TrainingStudioDialog.request_tune` gains a sixth argument.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_training_studio.py` (match the file's existing fixture style for building the dialog and its matrix):

```python
def test_a_pcr_search_runs_from_the_studio(qtbot):
    """The whole path: toggle open, search, winner in the value editors."""
    from autofork.core.envelope import Envelope
    from autofork.core.matrix import build_matrix
    from autofork.ui.widgets.training_studio.dialog import TrainingStudioDialog

    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    df = build_matrix(Envelope(30, 150, 10, 0, 100, 20), [100.0] * 10, seed=42)
    dialog.set_matrix(df, 42)
    assert dialog.model_panel.tier == "pcr"

    dialog.model_panel.set_tuning(True)
    # Explicit, so an 80-row fixture does not run the row-scaled budget.
    dialog.model_panel.configs_edit.setText("5")
    dialog._start_tuning(direct=True)

    result = dialog.last_tuning_result
    assert result is not None
    assert result.tier == "pcr"
    assert len(result.trials) == 5
    # The toggle closes and the winner lands in ordinary value editors.
    assert dialog.model_panel.tuning is False
    assert dialog.model_panel.values() == result.hyperparams
    dialog.shutdown()


def test_the_search_summary_counts_configurations_not_epochs(qtbot):
    from autofork.core.envelope import Envelope
    from autofork.core.matrix import build_matrix
    from autofork.ui.widgets.training_studio.dialog import TrainingStudioDialog

    dialog = TrainingStudioDialog()
    qtbot.addWidget(dialog)
    df = build_matrix(Envelope(30, 150, 10, 0, 100, 20), [100.0] * 10, seed=42)
    dialog.set_matrix(df, 42)
    dialog.model_panel.set_tuning(True)
    dialog.model_panel.configs_edit.setText("5")
    dialog._start_tuning(direct=True)

    summary = dialog.tune_status.text()
    assert "5 configs" in summary
    assert "epochs" not in summary
    dialog.shutdown()
```

- [ ] **Step 2: Run to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_training_studio.py -k "pcr_search or summary_counts" -v`
Expected: FAIL — `AttributeError: 'TuningResult' object has no attribute 'epoch_units'` raised from `_on_tuned`.

- [ ] **Step 3: Implement**

In `autofork/ui/widgets/training_studio/dialog.py`:

**a.** Update the `hyperparams` import — add `is_searchable` and `search_unit`, keep `is_iterative` (still used by `_on_finished`).

**b.** Change the signal declaration:

```python
    request_tune = Signal(object, str, int, int, object, object)
```

**c.** In `_maybe_probe`, change the gate:

```python
        if not is_searchable(self.model_panel.tier):
            return
```

**d.** In `_start_tuning`, read and forward the fixed values:

```python
        n_configs = self.model_panel.configs
        fixed = self.model_panel.fixed_values()
        self._set_training(True)
        # No total yet: an iterative ladder runs more trials than n_configs
        # (12 -> 4 -> 2 is 18), and the worker's first trial signal carries the
        # real figure.
        self.tune_status.setText("Searching · starting…")
        if direct:
            self.worker.tune(self._matrix, tier, self._seed, n_configs, specs, fixed)
        else:
            if not self.thread.isRunning():
                self.thread.start()
            self.request_tune.emit(
                self._matrix, tier, self._seed, n_configs, specs, fixed
            )
```

**e.** In `_on_tuned`, replace the summary line:

```python
        ending = "stopped early" if result.cancelled else "done"
        unit = search_unit(result.tier)
        lines = [
            f"Search {ending} · {len(result.trials)} trials · "
            f"{result.units_run} {unit}s · press Train to use it",
            "Best configurations:",
        ]
```

- [ ] **Step 4: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/training_studio/dialog.py tests/test_training_studio.py
git commit -m "feat(studio): report the search budget in its own unit

A closed-form search spends configurations, not epochs. The dialog also
forwards the engineer's untouched values so a pinned head survives."
```

---

### Task 11: Measure tuned PCR against default PCR

The one empirical claim the spec deferred. This task produces a number, not a feature.

**Files:**
- Create: `scripts/measure_pcr_tuning.py`
- Test: none — this is a measurement script, and its output goes into `CLAUDE.md` in Task 12.

**Interfaces:**
- Consumes: `quick_tune` (Task 7), `split_matrix`, `compute_diagnostics`.
- Produces: printed per-seed and mean angle/load MAE for the default and tuned configurations.

- [ ] **Step 1: Write the script**

```python
"""Measure tuned PCR against default PCR on the standard grid.

Not a test: the numbers move with the fold shuffle and pinning them would test
the shuffle. Run it, read it, and record the result in CLAUDE.md.

    ./.venv/Scripts/python.exe scripts/measure_pcr_tuning.py
"""
from autofork.import_bootstrap import preload_science_dependencies

preload_science_dependencies()

from autofork.core.diagnostics import compute_diagnostics  # noqa: E402
from autofork.core.envelope import Envelope  # noqa: E402
from autofork.core.hyperparams import defaults_for, searchable_specs  # noqa: E402
from autofork.core.matrix import build_matrix  # noqa: E402
from autofork.core.model import make_regressor, split_matrix  # noqa: E402
from autofork.core.tuning import quick_tune  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
CONFIGS = 15


def score(tier, hyperparams, split):
    X_train, X_test, y_train, y_test = split
    model = make_regressor(tier, seed=0, **hyperparams)
    model.fit(X_train, y_train)
    metrics = compute_diagnostics(model, X_train, X_test, y_train, y_test).metrics
    return metrics["mae_angle"], metrics["mae_load"]


def main() -> None:
    envelope = Envelope(30, 150, 10, 0, 100, 20)
    rows = []
    for seed in SEEDS:
        df = build_matrix(envelope, [100.0] * 10, seed=seed)
        split = split_matrix(df, seed=seed)
        X_train, _, y_train, _ = split

        base = score("pcr", defaults_for("pcr"), split)
        result = quick_tune(
            "pcr", X_train, y_train, seed=seed,
            n_configs=CONFIGS,
            specs=searchable_specs("pcr"),
            n_train=len(X_train),
        )
        tuned = score("pcr", result.hyperparams, split)
        rows.append((seed, base, tuned, result.hyperparams))
        print(
            f"seed {seed}: "
            f"default angle {base[0]:6.2f}° load {base[1]:5.2f} kN | "
            f"tuned angle {tuned[0]:6.2f}° load {tuned[1]:5.2f} kN | "
            f"{result.hyperparams}"
        )

    for label, index in (("angle", 0), ("load", 1)):
        base_mean = sum(row[1][index] for row in rows) / len(rows)
        tuned_mean = sum(row[2][index] for row in rows) / len(rows)
        print(
            f"mean {label} MAE: default {base_mean:.2f} -> tuned {tuned_mean:.2f} "
            f"({tuned_mean / base_mean:.2f}x)"
        )


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it**

Run: `./.venv/Scripts/python.exe scripts/measure_pcr_tuning.py`
Expected: five per-seed lines and two mean lines. Record the output — Task 12 writes it into `CLAUDE.md`.

> The tuned figure may be **worse** than the default on some seeds. That is a real result, not a bug: the search selects on grouped-CV loss over the training rows while this script scores on the held-out test set, and the CV surface is flat. Record whatever it says.

- [ ] **Step 3: Commit**

```bash
git add scripts/measure_pcr_tuning.py
git commit -m "chore: script measuring tuned PCR against the default

Not a test -- the numbers move with the fold shuffle, and pinning them
would test the shuffle rather than the model."
```

---

### Task 12: Documentation

**Files:**
- Modify: `CLAUDE.md`, `docs/superpowers/specs/2026-08-01-pcr-hyperparameter-tuning-design.md`

- [ ] **Step 1: Amend the spec**

In the spec's testing section, replace the bullet

```
- `component_ceiling` respects the expanded feature count.
```

with

```
- `component_ceiling` stays capped at `MAX_COMPONENTS = 10`. It deliberately
  does **not** follow the expanded feature count: with `poly_degree=2` there
  are 65 features, and following that would make the sweep six times longer
  for components the flat CV surface cannot rank.
```

Add to the spec's section 1, after the "Ripples in the arithmetic" subsection:

```markdown
### `fixed` — non-searched values reach the search

`depends_on` resolves `alpha` against the current `head`. When `head` is not
itself searched, its value lives in the panel's editor, which `suggest_config`
never sees — so an engineer who pins `head = ridge` and searches only `alpha`
would get a winner recorded as `head = linear`.

A `fixed` dict threads from `ModelPanel.fixed_values()` through the worker into
`quick_tune`, which merges it under the winner before validation. This also
fixes the same latent loss on the hybrid tier, where an unticked parameter has
always been replaced by the schema default rather than the engineer's value.
```

- [ ] **Step 2: Update `CLAUDE.md`**

Append a new section after the "Engineer-defined search space (2026-07-31)" paragraph, filling the measured figures from Task 11:

```markdown
PCR is tunable (2026-08-01): the default tier gained a real search space, so the
Tuning toggle is no longer hidden on it. `PCRRegressor` is now a configurable
pipeline — `[scaler] → [poly] → PCA(k, whiten) → [head]` — with seven
hyperparameters whose **defaults reproduce the previous fixed pipeline exactly**,
so a `run_meta.json` written before this change reloads as the same model.
`head` is the point: `CLAUDE.md` already recorded that k=10 scores no better
than k=2, so the limit was the linear head, not PCA truncation, and
`kernel-ridge` plus `poly_degree=2` are the two knobs that can move it.
**Measured:** angle MAE <FILL FROM TASK 11> and load MAE <FILL FROM TASK 11>
across five seeds on the default grid.

Two `HyperparamSpec` fields carry it. `search_exclude=("auto",)` keeps the sweep
sentinel out of every search space — a configuration drawing `"auto"` would
re-run the inner sweep and hand TPE a score for a `k` it did not choose.
`depends_on=("head", (...))` declares that `alpha` and `gamma` belong to
specific heads: `suggest_config` holds them at their defaults otherwise, because
two models differing only in a value neither reads are not two trials, and on a
15-configuration budget that is a third of the search spent on duplicates. **The
parent must be declared before its dependent** — `suggest_config` resolves the
parent from the config it has built so far, and a test pins that ordering.

`is_iterative` no longer means "searchable". It keeps its exact definition
(`tier in TIER_ROLES`, i.e. trains by epochs) and still gates the cost probe's
unit, `suggest_next` and `progress_unit`; a new `is_searchable` gates the
toggle, `searchable_specs`, `search_specs` and `quick_tune`. **`searchable_specs`
used to raise for PCR** — it looked up `TIER_ROLES[tier]["epochs"]`
unconditionally — which is why the toggle could not simply be un-hidden.

`quick_tune` runs **one flat TPE rung** for a closed-form tier rather than the
25/50/100 ladder. The trial body needed no change: with `n_components` pinned,
one `PCRRegressor.fit()` reports the grouped-CV scaled MSE it selects on, so
**one fit is one cross-validated configuration score** and search and fit rank
models by the same yardstick. Halving would buy no wall clock over millisecond
fits while promoting on a fold score the 2026-07-30 audit measured as too noisy
to rank on. `TuningResult.epoch_units` is now `units_run`, with
`search_unit(tier)` naming it; `TrialRecord.epochs*` stay and carry 0.

`quick_tune` gained `fixed`: the parameters the engineer set but did not tick,
merged under the winner before validation. Without it a pinned `head = ridge`
came back as the schema default — a latent loss on the hybrid tier too, fixed
here. The parameter ceiling **goes live for the first time** on this tier
(`budget_applies("pcr", 62)` is True: 122 params against a 620 ceiling), and
prunes exactly the `poly_degree=2` at `k=10` corner at 672.

`MAX_COMPONENTS = 10` names the sweep cap that used to hide inside
`N_FEATURES`. `component_ceiling` deliberately does **not** follow the
polynomial expansion to 65 features: that would make the sweep six times longer
for components the flat CV surface cannot rank. In the panel, the form now sits
in a `QScrollArea` — seven two-line range rows do not fit a 280 px rail, and the
width is fixed by the attempt table beside it, so the height is what gives.
`CLOSED_FORM_NOTE` is deleted; it said no search was needed.
```

Also update the Architecture block's `core/model_pcr.py` line:

```
│   ├── model_pcr.py     # F3.4: PCRRegressor ([scaler]→[poly]→PCA→[head]) — default tier
```

- [ ] **Step 3: Run the full suite one last time**

Run: `./.venv/Scripts/python.exe -m pytest`
Expected: PASS. Record the final count in the commit message.

- [ ] **Step 4: Commit**

```bash
git add CLAUDE.md docs/superpowers/specs/2026-08-01-pcr-hyperparameter-tuning-design.md
git commit -m "docs: record PCR tuning and its measurement

Two spec amendments: component_ceiling deliberately does not follow the
polynomial expansion, and `fixed` was needed for depends_on to be
correct when the parent is not itself searched."
```

---

## Self-Review

**Spec coverage.** Every section maps to a task: seven-parameter schema → Tasks 2–3; `search_exclude` → Task 3 + 5; `depends_on` → Task 3 + 6 + 9; `n_params` kernel/poly → Task 4; `is_searchable` split → Tasks 1, 5, 9, 10; `searchable_specs` epoch-key fix → Task 5; one flat rung → Task 7; `units_run`/`search_unit`/`format_trial` → Tasks 1, 7, 10; probe per-config → Task 8; panel dependencies, scroll, `can_search` guard, `CLOSED_FORM_NOTE` deletion → Task 9; persistence backward compatibility → Task 3's `test_an_old_run_meta_still_validates`; the measurement → Task 11; both spec amendments → Task 12.

**Two spec gaps found and closed here.** `component_ceiling` does not need the expanded feature count (the sweep cap binds first) — amended in Task 12 with the reason. And `depends_on` cannot be correct without the non-searched parameter values, so `fixed` threads panel → dialog → worker → `quick_tune` (Tasks 6, 8, 9, 10) and is documented in Task 12.

**Type consistency.** `units_run` is used consistently after its Task 7 rename (`epoch_units` survives nowhere; Task 7 step 4 greps for it). `ladder_units` replaces `ladder_epoch_units` in both the module and its test import. `search_unit` returns `"epoch"`/`"config"` and every call site suffixes an `s`. `n_params(tier, hyperparams, n_train=None)` — the third argument is keyword at all four call sites (`_refresh_advisory`, `quick_tune`, and two tests). `suggest_config(specs, trial, fixed=None)` — third positional in `quick_tune`, keyword in tests. The pipeline step formerly `"lr"` is `"head"` everywhere. `fixed_values()` is the panel method; `fixed` is the parameter name in the worker, dialog and `quick_tune`.

**Ordering.** Each task leaves the suite green. Task 2 lands the model capability before Task 3 exposes it, so there is never a state where the form offers a parameter the model ignores.
