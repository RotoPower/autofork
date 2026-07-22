# AutoFork — Design Spec

**Date:** 2026-07-22
**Status:** Approved (brainstorming complete)
**Source:** `PRD.md` Draft v2.0; `DESIGN.md` (visual system); `CLAUDE.md` (scope boundaries)

---

## 1. Summary

AutoFork is a desktop **analysis and recommendation** app (PySide6, native Qt Widgets)
for a front-fork durability test bench. It implements the PRD v2.0 in-app training flow
end-to-end:

1. **F1** — user enters angle & load envelope (min / max / increment).
2. **F2** — user enters the 10-point target strain vector (SG1–SG10, με).
3. **F3** — three explicit steps, each off the GUI thread:
   - **Generate Matrix** — sweep the angle × load grid, populate SG1–SG10 per node via
     `generate_strain()` (stub), assemble the matrix table.
   - **Train** — fit an ML regressor on the matrix (X = SG1–SG10, y = angle, load),
     produce metrics + diagnostic charts + saved model artifact.
   - **Predict** — feed the F2 target vector to the trained model → optimum (angle, load).
4. **F4** — recommendation with envelope check / snap-to-increment + fit metrics.

**Out of scope (hard constraints, project decisions 2026-07-16):** no hardware
communication (no pymodbus/pyserial/PLC I/O/live monitoring), no calibration features,
no auth screens. See `CLAUDE.md` and memory `autofork-no-hardware-comm`,
`autofork-no-calibration-feature`.

**First build scope:** F1–F4 core with matrix table, CSV/Excel export, training
diagnostics (matplotlib), and run log. **No 3D visualization** (deferred to PRD M6).

---

## 2. Key decisions (from brainstorming)

| Decision | Choice |
|---|---|
| UI toolkit | **Native Qt Widgets** (not QWebEngine) |
| Styling | **Design-token module → global QSS** generated from `DESIGN.md` tokens; emil-design-eng polish applied via QSS + `QPropertyAnimation` + subtle `QGraphicsDropShadowEffect` |
| F3 flow | **Three explicit buttons**: Generate Matrix → Train → Predict, each enabled only after the previous step completes |
| Concurrency | **QThread + worker QObject with signals** (approach A); core science is pure Python, Qt-free |
| Persistence | **File-based, one folder per run** (`matrix.csv`, `model.joblib`, `metrics.json`, `diagnostics.png`, `run_meta.json`) |
| Training output | Persist trained model artifact + full metrics + diagnostic charts |
| Diagnostic charts | **matplotlib** via `FigureCanvasQTAgg` |
| First-build 3D | **Excluded** (PRD M6) |

---

## 3. Architecture & project structure

Science (pure functions) is fully decoupled from Qt so it is unit-testable and matches
the PRD's swappable-seams requirement (ML-1, ML-2). `core/` and `data/` **never import Qt**.

```
autofork/
├── pyproject.toml                  # Poetry, Python 3.12
├── autofork/
│   ├── __main__.py                 # entry point: poetry run autofork
│   ├── app.py                      # QApplication, load fonts, apply global QSS, main window
│   │
│   ├── core/                       # SCIENCE — pure Python, NO Qt imports (unit-testable)
│   │   ├── envelope.py             # Envelope: F1 validation, grid enumeration, snap-to-increment
│   │   ├── strain.py               # generate_strain(angle, load, target, rng) — SEAM #1 (stub)
│   │   ├── matrix.py               # build_matrix(envelope, target, seed) -> DataFrame
│   │   ├── model.py                # Regressor interface fit(X,y)/predict(X) — SEAM #2 (sklearn)
│   │   ├── recommend.py            # predict + envelope check/snap -> Recommendation
│   │   └── diagnostics.py          # metrics + plot data from model + test split
│   │
│   ├── data/
│   │   └── run_store.py            # per-run folder persistence; list/reload runs
│   │
│   ├── workers/
│   │   └── iteration_worker.py     # QObject on QThread; orchestrates core, emits signals
│   │
│   ├── ui/
│   │   ├── theme.py                # DESIGN.md tokens (color/type/spacing/radius) -> global QSS
│   │   ├── fonts/                  # Geist / Geist Mono (fallback Inter / JetBrains Mono)
│   │   ├── main_window.py          # layout: input column left, results column right
│   │   ├── widgets/                # reusable: MetricCard, StrainGrid, EnvelopeForm, StatusPill, TrainingCharts
│   │   └── panels/                 # EnvelopePanel, TargetPanel, MatrixPanel, RecommendationPanel, RunLogPanel
│   └── ...
└── tests/                          # pytest — focus on core/ and data/
```

**Rules:**
- `core/` and `data/` are Qt-free → testable without a GUI.
- Two isolated seams: `strain.generate_strain()` and `model.Regressor`. Swapping the stub
  or the model touches neither the worker nor the UI.
- `IterationWorker` only orchestrates and emits signals; it holds no science logic.
- All heavy work (generate matrix, train, predict) runs off the GUI thread (NFR-1).

---

## 4. Data model & persistence

### In-memory (from `core/`)

```python
Envelope:                          # F1 — built & validated in envelope.py
  angle_min, angle_max, angle_inc  # float, degrees
  load_min,  load_max,  load_inc   # float, kN
  # validate() -> raises with offending field (NFR-4)
  # grid() -> list[(angle, load)]  (all nodes)
  # snap(angle, load) -> nearest achievable increment (F1.4)

TargetVector:                      # F2 — 10 values SG1..SG10 (με), float
  # validate() -> raises if empty/non-numeric/negative, naming the gauge (NFR-4)

Matrix:                            # F3 — pandas DataFrame
  # columns: index, angle, load, SG1..SG10

Recommendation:                    # F4
  angle, load                      # after snap to envelope
  raw_angle, raw_load              # raw prediction before snap
  in_envelope: bool                # False -> warning (F1.4)
  metrics: {...}                   # fit metrics, labeled PLACEHOLDER
```

### File-based persistence — `data/run_store.py`

Runs are stored under the repository-local `<repo>/runs/` directory (ignored by Git).
Each **Generate Matrix** creates one run folder:

```
runs/
└── 2026-07-22T14-30-05_a1b2c3/
    ├── matrix.csv          # Generate Matrix — full table index,angle,load,SG1..SG10
    ├── model.joblib        # Train — sklearn artifact (joblib.dump)
    ├── metrics.json        # Train — full training metrics
    ├── diagnostics.png     # Train — actual vs predicted + residual + error bars
    └── run_meta.json       # updated at each step
```

`run_meta.json`:
```json
{
  "run_id": "2026-07-22T14-30-05_a1b2c3",
  "created_at": "2026-07-22T14:30:05",
  "envelope": { "angle": [30,150,10], "load": [0,100,20] },
  "target":   [120, 90, "..."],
  "seed": 42,
  "matrix_rows": 91,
  "model_tier": "sklearn-placeholder",
  "trained": false,
  "recommendation": null
}
```

`metrics.json` (written at **Train**):
```json
{
  "model_tier": "sklearn-placeholder",
  "model_type": "MLPRegressor",
  "n_rows": 91,
  "train_test_split": { "train": 72, "test": 19 },
  "metrics": {
    "r2_train": 0.98, "r2_test": 0.91,
    "mae_angle": 3.2, "mae_load": 4.1,
    "rmse_angle": 4.0, "rmse_load": 5.3
  },
  "note": "PLACEHOLDER — strain stubbed, metrics have no physical meaning",
  "trained_at": "2026-07-22T14:31:10"
}
```

**File-update flow (mirrors the three buttons):**
- **Generate Matrix** → write run folder + `matrix.csv` + `run_meta.json`
  (`trained:false`, `recommendation:null`).
- **Train** → write `model.joblib`, `metrics.json`, `diagnostics.png`; update
  `run_meta.json` (`trained:true`, embed metrics summary).
- **Predict** → update `run_meta.json` `recommendation` (angle/load, raw, in_envelope).

**Run log (F3.6 / NFR-3):** `RunLogPanel` reads run folders, parses each `run_meta.json`,
shows history as a table. Clicking a run reloads its matrix + recommendation.

**Reproducibility (NFR-2):** seed stored in `run_meta.json`; same envelope + target + seed
regenerates an identical matrix, model, and recommendation.

**Export (F3.3):** `matrix.csv` is the CSV export; "Export Excel" writes `.xlsx` from the
same DataFrame via pandas/openpyxl.

---

## 5. F3 pipeline & swappable seams

### Seam #1 — `core/strain.py`

```python
def generate_strain(angle, load, target, rng):
    # STUB: per gauge k -> rng.uniform(0, target[k])
    # The single place real machine data enters later (M5).
    # rng = numpy Generator seeded for reproducibility (NFR-2).
    return [rng.uniform(0, target[k]) for k in range(10)]
```

Signature is locked. Replacing the stub with real bench measurements changes only this
function's body; sweep/matrix are untouched.

### Seam #2 — `core/model.py`

```python
class Regressor(Protocol):
    def fit(self, X, y): ...
    def predict(self, X): ...

class SklearnPlaceholder:          # "current" tier
    # multi-output regressor (default: MLPRegressor or RandomForest)
    # wraps StandardScaler on X; y = (angle, load)
```

The Hybrid MLP+CNN (PyTorch) later implements the same `Regressor` interface (M6) — F3 is
untouched (ML-1). The two seams are independent (ML-2).

### Orchestration in `IterationWorker` (off-thread), driven by three buttons

| Button | Worker job | Core called | Output |
|---|---|---|---|
| Generate Matrix | `build_matrix` | `envelope.grid()` → loop `generate_strain()` → DataFrame | Matrix + write run folder |
| Train | `train` | split → `Regressor.fit()` → `diagnostics` | model.joblib, metrics.json, diagnostics.png |
| Predict | `predict` | `Regressor.predict(target)` → `envelope.snap()` | Recommendation |

**Worker signals → UI:** `started`, `progress(pct, msg)`, `matrix_ready(df)`,
`trained(metrics, fig_data)`, `predicted(recommendation)`, `failed(error_msg, field)`.
UI enables/disables buttons by state (Train after matrix; Predict after trained).

**Fail-safe validation (NFR-4):** before any job, `Envelope.validate()` &
`TargetVector.validate()` run; errors return the offending field (e.g. "load_inc must be
> 0", "SG7 empty") via `failed` → the app never trains/predicts on broken input.

**Reproducibility (NFR-2/3):** seed from user input (or auto), stored in `run_meta.json`;
same envelope + target + seed → identical matrix, model, recommendation.

---

## 6. UI layout & theme system

### Theme — `ui/theme.py`

One token module from `DESIGN.md` generates the global QSS once at startup (`app.py`).

- **Colors:** Deep Slate `#0F172A` (core text), Signal Blue `#2563EB` (the only "act"
  color — primary buttons, focus ring), Cool Fog `#F4F5F7` (canvas), White (panels),
  Hairline `#E5E7EB` (borders), Live Teal `#14B8A6` (live/in-progress status),
  Access Green `#16A34A` (success).
- **Typography:** Geist (fallback Inter) for UI/headings/metrics; Geist Mono (fallback
  JetBrains Mono) UPPERCASE wide-tracking for eyebrow labels ("ENVELOPE", "TARGET STRAIN",
  "RECOMMENDATION"). Loaded via `QFontDatabase`.
- **Shape/space:** radii 6/10/14/full; spacing 4/8/16/24/32. Panels = hairline border +
  near-invisible shadow (subtle `QGraphicsDropShadowEffect`), not heavy shadow.
- Tokens are used consistently by all widgets; changing one token restyles the whole app.

### MainWindow layout (workspace light theme; no auth / live-monitor — out of scope)

```
┌───────────────────────────────────────────────────────────────────────┐
│  AUTOFORK          Automatic Front Fork Iteration Bench          [seed] │  header
├──────────────────────────────┬────────────────────────────────────────┤
│  INPUT (left column, ~380px) │  RESULTS (right column, flexible)       │
│                              │                                          │
│  ┌ ENVELOPE ──────────────┐ │  ┌ MATRIX ───────────────────────────┐  │
│  │ Angle  min max inc      │ │  │ index angle load SG1 … SG10  (tbl) │  │
│  │ Load   min max inc      │ │  │ [Export CSV] [Export Excel]        │  │
│  └────────────────────────┘ │  └────────────────────────────────────┘  │
│  ┌ TARGET STRAIN ─────────┐ │  ┌ TRAINING ─────────────────────────┐  │
│  │ SG1..SG10 (grid 2×5)    │ │  │ metric cards: R² · MAE (PLACEHOLDER)│ │
│  │ (με)                    │ │  │ [charts: actual/pred · residual]   │  │
│  └────────────────────────┘ │  └────────────────────────────────────┘  │
│                              │  ┌ RECOMMENDATION ───────────────────┐  │
│  [ Generate Matrix ]         │  │  Optimal Angle  °   Optimal Load kN │ │
│  [ Train ]  (disabled)       │  │  envelope: ✓ in-range / ⚠ snapped   │ │
│  [ Predict ] (disabled)      │  └────────────────────────────────────┘  │
│                              │  ┌ RUN LOG (history, click to load) ─┐  │
│                              │  └────────────────────────────────────┘  │
└──────────────────────────────┴────────────────────────────────────────┘
```

- **Panels** live in `ui/panels/`; **reusable widgets** (metric-first `MetricCard`,
  `StrainGrid` 2×5, `EnvelopeForm`, `StatusPill`, `TrainingCharts`) in `ui/widgets/`.
- **Sequential buttons** with clear state: Train disabled until matrix exists; Predict
  disabled until model trained. Primary button = Signal Blue.
- **Progress/off-thread:** while the worker runs, buttons enter a loading state with a thin
  progress bar; the UI never freezes (NFR-1).
- **Polish (emil-design-eng at implementation):** Signal-Blue focus ring, subtle button
  state transitions (`QPropertyAnimation`), recommendation appears with a brief fade,
  consistent spacing rhythm. Applied with restraint (DESIGN.md).

### Training diagnostics (matplotlib)

- `core/diagnostics.py` (pure Python) produces plot data (actual/predicted/residual arrays,
  MAE/RMSE) from the model + test split — Qt-free, testable.
- `ui/widgets/training_charts.py` draws three charts via `FigureCanvasQTAgg`, styled from
  `theme.py` (matplotlib rcParams set from DESIGN.md colors/fonts):
  - **Actual vs Predicted** — scatter for angle and for load, with a y=x reference line.
  - **Residual plot** — residual (actual − predicted) vs predicted.
  - **Error per target** — MAE/RMSE bars for angle & load.
- The figure is saved as `diagnostics.png` in the run folder.
- Shown in the results panel after **Train**, clearly labeled **PLACEHOLDER** (F4.2).

---

## 7. Testing & error handling

### Testing (pytest, focused on Qt-free `core/` & `data/`)

| Area | Test |
|---|---|
| `envelope.py` | grid count = n_angle × n_load; `validate()` rejects max<min, inc≤0, empty grid with the right field; `snap()` to nearest increment + documented tie-break (snap down on ties, R6) |
| `strain.py` | `generate_strain()` yields 10 values in `[0, target[k]]`; same seed → identical output (NFR-2) |
| `matrix.py` | DataFrame columns & shape (`index,angle,load,SG1..SG10`); same seed → identical matrix |
| `model.py` | `SklearnPlaceholder` satisfies fit/predict; output shape (n,2); fit→predict round-trip |
| `recommend.py` | prediction snapped & envelope-checked; `in_envelope` correct when out of range |
| `diagnostics.py` | metrics (R²/MAE/RMSE) computed correctly from actual/predicted arrays |
| `run_store.py` | run folder written correctly; write→read round-trip of `run_meta.json`; list & reload |

UI/worker get light smoke tests (worker signals via `pytest-qt` where easy); core logic
needs no GUI. TDD during implementation (`test-driven-development` skill).

### Error handling (NFR-4, fail-safe)

- Input validated **before** worker jobs; errors return `(message, field)` → shown inline at
  the offending field + a banner; the app **never** trains/predicts on broken input.
- Worker exceptions caught → `failed(msg, field)` signal; UI returns to a safe state
  (buttons re-enabled), no crash.
- Very small grid (R2) → warning "matrix too few rows for a meaningful model"; still allowed
  (placeholder degrades gracefully).
- All metrics & recommendations labeled **PLACEHOLDER** while strain is stubbed (R1).
- File I/O failures (export, run_store) → clear message, app keeps running.

---

## 8. Dependencies (Poetry, Python 3.12)

**Runtime:** `pyside6`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `matplotlib`,
`openpyxl` (Excel export).
**Dev:** `pytest`, `pytest-qt`.

Deferred (PRD M6): `torch` (Hybrid MLP+CNN swap-in); `pyqtgraph` / `pyopengl` / `pyvista` /
`pyvistaqt` (3D visualization).

---

## 9. Traceability to PRD

| PRD | Covered by |
|---|---|
| F1 Iteration Parameters | `core/envelope.py`, `EnvelopePanel` |
| F2 Target Strain Input | `TargetVector`, `TargetPanel` / `StrainGrid` |
| F3.1 Sweep | `envelope.grid()` |
| F3.2 generate_strain (stub, seam) | `core/strain.py` |
| F3.3 Matrix (display + export) | `core/matrix.py`, `MatrixPanel`, CSV/Excel export |
| F3.4 Train off-thread | `IterationWorker` + `core/model.py` |
| F3.5 Predict | `core/recommend.py` |
| F3.6 Log run | `data/run_store.py`, `RunLogPanel` |
| F4.1 Recommendation display | `RecommendationPanel` |
| F4.2 Fit metrics (labeled) | `core/diagnostics.py`, `TrainingCharts`, PLACEHOLDER labels |
| NFR-1 UI responsiveness | QThread worker |
| NFR-2 Reproducibility | seeded `generate_strain`, seed in run_meta |
| NFR-3 Traceability | per-run folder with envelope/target/seed/model/metrics/prediction |
| NFR-4 Fail-safe input | pre-job validation with offending field |
| ML-1/ML-2/ML-3 | two isolated seams; train-per-run, no offline bundle |
```

