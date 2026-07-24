# Design — M6: Hybrid MLP+CNN Model Swap-in

| | |
|---|---|
| **Feature** | PRD M6 — Hybrid MLP+CNN (PyTorch) as a second, coexisting model tier |
| **Date** | 2026-07-24 |
| **Depends on** | F1–F4 core (merged 2026-07-22) |
| **Supersedes** | Nothing — additive to the ML-1 seam |
| **PRD refs** | §7 (two-tier model table), ML-1/ML-2 seams, R5 (CNN reshape) |

## Goal

Add a PyTorch **Hybrid MLP+CNN** regressor as a second model tier that coexists
with the existing `SklearnPlaceholder`. The engineer picks the tier per run from
a dropdown in the Train panel. This realizes the PRD's "Target" architecture
(§7) behind the existing `Regressor` seam (ML-1), without touching the sweep,
strain stub, matrix, `recommend`, or `diagnostics` code.

**Unchanged caveat:** strain is still the random stub (M5 not done), so both
tiers produce **structural-placeholder** metrics with no physical meaning. The
Hybrid tier delivers the target *architecture*, not meaningful recommendations.

## Non-goals

- Not replacing `SklearnPlaceholder` — both tiers stay selectable (default sklearn).
- Not replacing the strain stub (that is M5, externally blocked on bench data).
- No run-history browse / model-reload UI (the `load()` path is built but unused).
- No hyperparameter search, no GPU-specific tuning (CPU build is sufficient).

## Architecture

### 1. `core/model_hybrid.py` (new) — `HybridMLPCNN`

Implements the existing `Regressor` protocol (`fit(X, y)` / `predict(X) -> ndarray`)
so every consumer (`split_matrix`, `compute_diagnostics`, `recommend`, worker)
treats it identically to `SklearnPlaceholder`.

**Normalization.** Input SG1–10 are standardized inside the model. Mean and std
are computed on the training `X` at `fit` time and stored as non-trainable torch
buffers, so `predict` applies the identical transform. (Targets `(angle, load)`
are also standardized and un-standardized on output for stable training.)

**Reshape (PRD R5).** A single module-level constant governs the CNN input grid:

```python
SG_GRID_SHAPE = (2, 5)   # 10 gauges → 2×5; one-line change to switch layout later
```

`predict`/`fit` reshape `(N, 10)` → `(N, 1, 2, 5)`. The SG order carries no real
spatial meaning while stubbed; isolating the shape as a constant makes a future
real gauge map (M5) a one-line edit.

**Network.**

- **CNN branch:** `Conv2d(1, 8, kernel_size=2, padding=1)` → ReLU →
  `Conv2d(8, 16, kernel_size=2)` → ReLU → flatten.
- **MLP branch:** `Linear(10, 32)` → ReLU → `Linear(32, 16)` → ReLU.
- **Head:** `concat(cnn_flat, mlp_16)` → `Linear(_, 32)` → ReLU → `Linear(32, 2)`
  → `(angle, load)` (in standardized space; un-standardized on output).

**Training.** MSE loss, Adam optimizer. Seeded via `torch.manual_seed(seed)` +
`numpy` seed for the train/val split → NFR-2 reproducibility. An internal
validation slice (e.g. 15% of the training X) drives early stopping (patience on
val loss). Emits progress through the worker's existing `progress` signal at
coarse intervals (about every 10% of epochs).

**Hyperparameters** (constructor args, defaults tuned for small matrices):
`epochs=200`, `lr=0.01`, plus fixed internals (batch size, patience, hidden dims).

### 2. `core/model.py` (refactor) — registry + factory

```python
MODEL_TIERS = {
    "sklearn-placeholder": SklearnPlaceholder,   # existing, default
    "hybrid-mlp-cnn": HybridMLPCNN,
}

def make_regressor(tier: str, seed: int, **hyperparams) -> Regressor:
    try:
        cls = MODEL_TIERS[tier]
    except KeyError:
        raise ValueError(f"unknown model tier: {tier!r}")
    return cls(seed=seed, **hyperparams)
```

`SklearnPlaceholder.__init__` gains `**_` to ignore hybrid-only hyperparams.
`Regressor` protocol, `split_matrix`, and the module's tier constants stay in
`core/model.py`. `MODEL_TIER`/`MODEL_TYPE` module constants remain for the
sklearn tier; each model instance already carries its own `.tier` attribute.

### 3. Persistence — `Regressor.save(folder)` / `load(folder)`

Each tier owns its on-disk format; `RunStore` stays tier-agnostic by delegating.

- `SklearnPlaceholder.save` → `joblib.dump(self, folder/"model.joblib")` (current behavior).
- `HybridMLPCNN.save` → `torch.save(state_dict, folder/"model.pt")` **plus**
  `folder/"model_arch.json"` recording `SG_GRID_SHAPE`, layer dims, scaler
  mean/std, and hyperparams — so `load` reconstructs without guessing.
- `RunStore.save_training` branches on `metrics["model_tier"]` (already threaded
  through) — or, cleaner, calls `model.save(folder)` and lets the model choose.
  Chosen: **`model.save(folder)`** — RunStore holds no tier knowledge.

`load(folder)` is implemented for both tiers now (save is asymmetric without it)
but no screen consumes it yet.

> `ponytail:` reload path built now because save/load belong together; a
> "load past run" UI is the upgrade point — add when run-history browse lands.

### 4. Worker seam — widen `train`

`IterationWorker.train(seed)` → `train(tier, seed, hyperparams)`:

```python
model = make_regressor(tier, seed=seed, **hyperparams)   # was SklearnPlaceholder(seed=seed)
```

The `request_train` signal widens to carry `(tier: str, seed: int, hp: dict)`.
Everything downstream (`compute_diagnostics`, `metrics["model_tier"]`, `trained`
signal) is unchanged; `model_tier` now reflects the chosen tier and flows to
`run_meta.json` as it already does. Hybrid `fit` failures (NaN loss, etc.) are
caught and reported via the existing `failed` signal.

### 5. UI — Train & Predict panel (`main_window.py`)

Above the Train button:

- **Model-tier dropdown** (`QComboBox`): "Placeholder (sklearn)" /
  "Hybrid MLP+CNN (PyTorch)". Default: sklearn.
- **Hyperparam row** (Epochs + Learning-rate `QLineEdit`s), visible only when
  Hybrid is selected — toggled on `currentIndexChanged`. Defaults: epochs 200,
  lr 0.01.
- `_on_train` reads tier + hyperparams and emits the widened `request_train`.
  Invalid hyperparams (non-numeric, epochs ≤ 0, lr ≤ 0) are reported inline in
  the existing error-label style; the app never trains on broken input (NFR-4).
- Metric cards + training-report dialog are unchanged — they render whatever
  `metrics`/`diagnostics` arrive. The PLACEHOLDER caption stays for both tiers
  (strain still stubbed).

### 6. Dependencies

- Add `torch` (CPU build) to `pyproject.toml` main dependencies (hard dep, per
  decision). The base app import path is unaffected — `HybridMLPCNN` is imported
  through the registry, and torch is present at install time.

## Data flow (unchanged except the seam)

```
F1 envelope ─┐
             ├─> build_matrix ─> matrix (SG1..10, angle, load)
F2 target ───┘                        │
                                      ├─ split_matrix ─> make_regressor(tier).fit
                                      │                        │
target vector ────────────────────────────────────> .predict ─> recommend ─> F4
                                      └─ compute_diagnostics ─> metrics + charts
```

Only `make_regressor(tier)` is new in this path; the arrows are identical to the
current build.

## Error handling

- Unknown tier → `ValueError` from `make_regressor`, surfaced via `failed`.
- Invalid hyperparams → inline UI validation before dispatch (NFR-4).
- Hybrid training divergence (NaN/inf loss) → caught in worker `train`, reported
  via `failed` with a clear message; UI stays responsive.
- torch absent at runtime → out of scope (hard dep guarantees presence); a broken
  torch build surfaces as a normal import error at launch.

## Testing

Existing 42 tests must stay green. New/extended:

- **`test_model_hybrid.py`** (new): `predict` returns shape `(N, 2)`;
  `isinstance(HybridMLPCNN(...), Regressor)`; same seed → identical prediction
  (NFR-2); `SG_GRID_SHAPE == (2, 5)` and reshape is correct; `save`/`load`
  round-trips (reloaded model predicts identically).
- **`test_model.py`** (extend): `make_regressor` returns the right class for both
  tiers; unknown tier raises `ValueError`; `SklearnPlaceholder` tolerates extra
  hyperparams.
- **`test_iteration_worker.py`** (extend): `train("hybrid-mlp-cnn", seed, {epochs:5,…})`
  emits `trained` with `model_tier == "hybrid-mlp-cnn"`; sklearn path still works.
- **`test_run_store.py`** (extend): hybrid `save_training` writes `model.pt` +
  `model_arch.json`; sklearn path still writes `model.joblib`.
- **UI test** (`test_widgets`/window): dropdown toggles the hyperparam row;
  invalid hyperparams report inline and do not dispatch.

Hybrid tests use tiny epoch counts (~5) so the suite stays fast.

## Out of scope / deferred

- Real strain data (M5) — the caveat that both tiers are structural placeholders
  stands until then.
- Run-history / model-reload UI (the `load()` path exists but is unused).
- 3D visualization (PRD §10) — a separate future spec.
- Hyperparameter tuning UI beyond epochs + lr.

## File-change summary

| File | Change |
|---|---|
| `core/model_hybrid.py` | **new** — `HybridMLPCNN` + `SG_GRID_SHAPE` |
| `core/model.py` | `MODEL_TIERS` registry, `make_regressor` factory, `SklearnPlaceholder.save/load` + `**_` ctor |
| `workers/iteration_worker.py` | `train(tier, seed, hp)`; use `make_regressor` |
| `data/run_store.py` | delegate to `model.save(folder)` (tier-agnostic) |
| `ui/main_window.py` | tier dropdown + hyperparam row + widened `request_train` + validation |
| `pyproject.toml` | add `torch` (CPU) |
| `tests/…` | new `test_model_hybrid.py`; extend model/worker/run_store/widget tests |
