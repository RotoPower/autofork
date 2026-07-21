# PRD — AutoFork: Automatic Front Fork Iteration Bench

| | |
|---|---|
| **Project** | AutoFork — Automatic Front Fork Bench (Auto Iteration Bench) |
| **Document status** | Draft v2.0 — matrix-sweep + in-app training flow (2026-07-22) |
| **Date** | 2026-07-22 |
| **Sources** | `Mockup Auto Iteration Bench.pptx`; training pipeline `(day_2)_02_introduction_mlp_cnn_kan.py` |

---

## 1. Executive Summary

AutoFork is a desktop application (PySide6) that finds the front fork durability bench **angle and load** settings that reproduce real road-stress conditions. Today this is a manual, multi-day trial-and-error process on the physical bench, analyzed in Excel.

The application implements this flow end-to-end **inside the app**:

1. **User inputs the iteration parameters** — min / max / increment for angle and load, defining the bench's achievable envelope.
2. **User inputs the strain target** — the target strain feature vector (SG1–SG10, με) from road data.
3. **User presses "Run Calibrated Matrix Iteration"** — the app sweeps the angle × load grid from the min/max/increment parameters. Each grid node becomes one **matrix row**: `angle, load, SG1…SG10`. The SG1–SG10 values are what the physical machine would measure at that setting; **for now they are produced by a stubbed generator** (random in `[0, target]`) that will later be replaced by real machine data.
4. **The app trains an ML model on that matrix** — features = SG1–SG10, targets = (angle, load). The freshly generated matrix is the training set.
5. **The app gives a recommendation** — the trained model is fed the **target vector** (SG1–SG10 from step 2) and predicts the optimum `(angle, load)`, validated/snapped against the envelope.

No hardware communication and no calibration features (both excluded 2026-07-16). The physical bench's role is producing the real per-setting strain measurements that will replace the stub, and verifying the recommended setting afterward.

### Expected impact (from project background)

| Process stage | Before (manual) | After (target) |
|---|---|---|
| Bench angle & load setting (iteration) | 5 days | Minutes (matrix sweep + in-app training + inference) + verification on bench |

---

## 2. Background

Setting the bench today means disassembling and re-assembling the jig per attempt and processing measurement data manually in Excel. AutoFork moves the search into software.

Machine operation flow (from the deck), mapped to the implementation:

| Step | Where |
|---|---|
| User calibrates / span-adjusts angle and load | ❌ Removed from scope (2026-07-16) |
| **User inputs iteration parameters (start / end / increment for load and angle)** | ✅ **AutoFork — F1** (bench envelope) |
| **User inputs strain target** | ✅ **AutoFork — F2** |
| **User presses Iterate; matrix sweep runs, model trains, prediction produced** | ✅ **AutoFork — F3** |
| **Recommendation of optimum angle and load** | ✅ **AutoFork — F4** |

### How the recommendation works (concept)

A bench setting is judged by the strain **pattern** it produces: the road measurement gives a target strain value per gauge location on the fork, and a candidate (angle, load) setting produces a different strain at each location.

AutoFork builds a dataset on the fly and learns the mapping from it:

1. **Sweep** — enumerate every (angle, load) node in the F1 grid.
2. **Populate strain** — for each node, obtain the SG1–SG10 vector the machine would measure. Today this comes from a **stubbed generator** (§6, F3.2); later it comes from real bench measurements at each node.
3. **Train** — fit an ML regressor on the resulting matrix: input = SG1–SG10, output = (angle, load). The matrix *is* the training set.
4. **Predict** — run the target strain vector through the trained model to get the optimum (angle, load).

This replaces the earlier v1.7 design (a pre-trained inverse model shipped as an offline artifact bundle, inference-only). The app now **generates its own training data and trains its own model per run.**

The reference training pipeline (`(day_2)_02_introduction_mlp_cnn_kan.py`) — features = strain columns, targets = `load_angle`, `target_load`, Hybrid MLP+CNN selected — remains the **target architecture** for the in-app trainer. The current build uses a **lightweight placeholder regressor** (scikit-learn) so training runs fast and synchronously with the UI; it is swappable for the Hybrid MLP+CNN later (§7).

---

## 3. Scope

### In scope — the four features

| # | Feature | Description |
|---|---|---|
| F1 | **Iteration Parameters (bench envelope)** | Angle and load as min / max / increment; defines the sweep grid and the achievable settings the recommendation must respect |
| F2 | **Target Strain Input** | Enter the target strain feature vector (SG1–SG10, με) — the model's input at prediction time |
| F3 | **Run Calibrated Matrix Iteration** | Sweep the angle × load grid → build the matrix (`angle, load, SG1…SG10`, strain via the stubbed generator) → train the ML model on the matrix → predict from the target vector |
| F4 | **Recommendation** | Display the predicted optimum angle (°) and load (kN), validated/snapped against the F1 envelope |

### Out of scope

- **Calibration features** — removed 2026-07-16; sensor scaling is handled in the PLC / conditioner hardware.
- **Hardware communication** (`pymodbus`, `pyserial`, PLC I/O, live readouts) — removed 2026-07-16. The physical bench is operated separately; its measurements enter the app only as the future replacement for the stubbed strain generator.
- Campaign management, report generation.
- The strain gauge signal conditioner (separate hardware workstream).

---

## 4. Users

| Persona | Role in AutoFork |
|---|---|
| **Test engineer** | Enters bench envelope and target strain, presses Iterate, reads the recommendation, verifies it on the physical bench, approves durability run. |
| **Technician / operator** | Produces per-setting strain measurements on the physical bench (the future replacement for the stubbed strain generator). |

---

## 5. System Architecture

```mermaid
flowchart TB
    subgraph App ["AutoFork Desktop App (PySide6)"]
        direction TB
        F1["F1 · Envelope<br/>angle/load min/max/inc"]
        F2["F2 · Target Strain<br/>Input SG1–SG10"]

        subgraph F3 ["F3 · Run Calibrated Matrix Iteration"]
            direction TB
            S1["1 · Sweep angle × load grid (from F1)"]
            S2["2 · Per node → generate_strain()<br/>STUB: random [0, target] — swappable"]
            S3[["3 · Matrix rows: angle, load, SG1…SG10"]]
            S4["4 · Train regressor · X=SG1–10, y=(angle,load)"]
            S5["5 · Predict on F2 target vector → (angle, load)"]
            S1 --> S2 --> S3 --> S4 --> S5
        end

        F4["F4 · Recommendation<br/>envelope check / snap"]
        Data[("Data Layer<br/>matrix table · run log · targets")]

        F1 --> S1
        F2 -.target vector.-> S5
        S5 --> F4
        F3 -.persist.-> Data
        F4 -.log.-> Data
    end

    Bench["Physical bench (PLC, servo/stepper, ball-screw rig)<br/>gauges → signal conditioner 0–10 V → PLC"]
    Bench -. "real per-setting strain<br/>(future — replaces generate_strain())" .-> S2
    F4 -. "verify recommended setting" .-> Bench

    classDef stub fill:#fff3cd,stroke:#d39e00,color:#000;
    classDef ext fill:#e7e7e7,stroke:#888,color:#000;
    class S2 stub;
    class Bench ext;
```

> The physical bench is **outside application scope** (grey): it will supply the real per-node strain that replaces the `generate_strain()` stub (highlighted), and it verifies the recommendation before the durability run.

---

## 6. Functional Requirements

### F1 — Iteration Parameters (bench envelope)
- **F1.1** Angle: **min / max / increment** (e.g., 30° → 150°, step 10°).
- **F1.2** Load: **min / max / increment** (e.g., 0 → 100 kN, step 20 kN).
- **F1.3** These define the sweep grid enumerated in F3 (every combination of angle-step × load-step).
- **F1.4** The envelope constrains the recommendation: warn if the prediction falls outside min/max, and **snap the continuous prediction to the nearest achievable increment** (the bench moves in discrete steps).

### F2 — Target Strain Input
- **F2.1** Input fields for the target strain vector: **10 strain gauge points (SG1–SG10), in με** — as in the mockup. This is the model's input at prediction time and (currently) the upper bound of the stubbed strain generator.

### F3 — Run Calibrated Matrix Iteration
- **F3.1 Sweep** — enumerate every (angle, load) node across the F1 grid: `angle ∈ {min, min+inc, …, max}` × `load ∈ {min, min+inc, …, max}`.
- **F3.2 Populate strain (stubbed)** — for each node, generate the SG1–SG10 vector via a **dedicated, replaceable function** `generate_strain(angle, load, target) → [SG1…SG10]`. The current stub returns, for each gauge *k*, a random value in `[0, target[k]]`. This function is the single seam where **real machine measurements** will later be plugged in; nothing else in F3 changes when it is replaced. Malformed/empty target must be reported, never silently defaulted (NFR-4).
- **F3.3 Matrix** — assemble the rows into a table: `index, angle, load, SG1…SG10`. Displayed to the user and retained as the training set (persisted, exportable CSV/Excel).
- **F3.4 Train** — fit the ML model on the matrix: features `X = SG1…SG10`, targets `y = (angle, load)`. Training runs **off the GUI thread** (NFR-1). The current build uses a **lightweight placeholder regressor** (scikit-learn) behind a swappable interface; the Hybrid MLP+CNN (PyTorch) is the intended replacement (§7).
- **F3.5 Predict** — feed the F2 target vector (SG1–SG10) to the trained model → predicted `(angle, load)`.
- **F3.6 Log** — record each run: index, timestamp, F1 envelope, target strain vector, matrix size, predicted angle, predicted load, envelope status.

### F4 — Recommendation (Optimal Prediction Vector)
- **F4.1** Display: **Optimal Angle (°), Optimal Load (kN)** — the model prediction after F1 envelope check/snap.
- **F4.2** Display available fit context: the trained model's in-run metrics (e.g., R² / MAE on the matrix, or train/validation split) as a confidence indicator. ⚠️ While strain is stubbed, these metrics reflect the stub's structure, not physical reality — label them accordingly.

### Operation flow

```mermaid
flowchart TD
    Start([Start]) --> F1["F1 · Bench envelope<br/>angle & load min/max/increment"]
    F1 --> F2["F2 · Target strain vector<br/>SG1–SG10 (με)"]
    F2 --> Iterate{{"Press: Run Calibrated<br/>Matrix Iteration"}}

    subgraph F3 ["F3 · Run Calibrated Matrix Iteration"]
        direction TB
        Sweep["Sweep angle × load grid<br/>(from F1)"] --> Gen["generate_strain(angle, load, target)<br/>per node — STUB: random [0, target]"]
        Gen --> Matrix[["Matrix / table<br/>index, angle, load, SG1…SG10"]]
        Matrix --> Train["Train model off-thread<br/>X = SG1–SG10, y = (angle, load)<br/>placeholder sklearn regressor"]
        Train --> Predict["Predict on F2 target vector<br/>→ (angle, load)"]
    end

    Iterate --> Sweep
    Predict --> F4["F4 · Recommendation<br/>envelope check / snap to increment<br/>Optimal Angle °, Optimal Load kN"]
    F4 --> Verify([Verify on physical bench<br/>→ durability run])

    classDef stub fill:#fff3cd,stroke:#d39e00,color:#000;
    class Gen stub;
```

> The **`generate_strain()`** node (highlighted) is the single swappable seam: replaced by real bench measurements later, nothing else in F3 changes.

### F3 sequence (per Iterate press)

```mermaid
sequenceDiagram
    actor Eng as Test engineer
    participant UI as GUI (main thread)
    participant W as Worker (off-thread)
    participant G as generate_strain() [stub]
    participant M as Model (sklearn placeholder)

    Eng->>UI: Run Calibrated Matrix Iteration
    UI->>W: dispatch(envelope, target, seed)
    loop each (angle, load) node in grid
        W->>G: generate_strain(angle, load, target)
        G-->>W: [SG1…SG10] random in [0, target]
    end
    W->>W: assemble matrix (angle, load, SG1…SG10)
    W->>M: fit(X = SG1–10, y = angle,load)
    M-->>W: trained model
    W->>M: predict(target vector)
    M-->>W: (angle, load)
    W-->>UI: matrix + prediction + fit metrics
    UI-->>Eng: F4 recommendation (envelope-checked)
```

---

## 7. ML Model (trained in-app, per run)

The model is trained inside the app on the F3 matrix each time Iterate runs. Two tiers:

| Tier | Model | Status |
|---|---|---|
| **Current (placeholder)** | Lightweight scikit-learn regressor (e.g., multi-output linear / random-forest / MLPRegressor) — fast, synchronous-friendly, no artifact bundle needed | **In use** |
| **Target** | Hybrid MLP+CNN (PyTorch), per `(day_2)_02_introduction_mlp_cnn_kan.py` — CNN branch over SG1–10 reshaped to a small 2D grid + MLP branch → regression head → (angle, load) | Planned swap-in |

Design rules:

- **ML-1** The trainer sits behind a **swappable interface** (fit(X, y) / predict(X)). Replacing the placeholder with the Hybrid MLP+CNN must not touch F3's sweep, stub, or matrix code.
- **ML-2** The strain generator `generate_strain()` is likewise swappable (F3.2). Placeholder model and stubbed strain are **independent seams**: either can be replaced without the other.
- **ML-3** Training is triggered by the user (Iterate) on the freshly generated matrix — there is no offline pre-trained artifact bundle in the current design. (This supersedes v1.7's inference-only / offline-bundle model.)

> ⚠️ **Data-quality caveat:** while SG1–SG10 come from the random stub, the matrix carries no real physical relationship between (angle, load) and strain, so the trained model and its metrics are **structural placeholders only**. Meaningful recommendations require the stub to be replaced with real bench measurements (or a physics-based generator).

---

## 8. Non-Functional Requirements

| # | Requirement |
|---|---|
| NFR-1 | **UI responsiveness** — matrix sweep, `generate_strain()`, model training, and prediction run off the GUI thread (large grids must not block the UI). |
| NFR-2 | **Reproducibility** — with a fixed random seed for `generate_strain()`, the same envelope + target + seed reproduce the same matrix, model, and recommendation. The seed is part of the run record. |
| NFR-3 | **Traceability** — every logged run records its envelope, target vector, matrix (or a reference to it), seed, model tier, and prediction. |
| NFR-4 | **Fail-safe input** — invalid envelope (max < min, increment ≤ 0), empty/malformed target vector, or an empty grid are reported clearly with the offending field; the app never trains or predicts on broken input. |

---

## 9. Technical Environment

> The project uses **Poetry**, targeting **Python 3.12**. (`pyserial`/`pymodbus` removed 2026-07-16 with hardware-communication scope.) The current build trains with **scikit-learn**; **PyTorch** remains a dependency for the target Hybrid MLP+CNN swap-in.

```toml
[tool.poetry.dependencies]
python = "^3.12"

# GUI & Front-End Core Framework
pyside6 = "^6.8.2.1"
pyside6-webengine = "^6.8.2.1"

# Data Science & Core Numerical Engine
pandas = "^2.2.3"
numpy = "^2.2.3"
scikit-learn = "^1.6.1"
scipy = "^1.15.2"

# Machine Learning & Deep Learning Ecosystem (target model swap-in)
torch = "^2.6"
```

| Layer | Package(s) | Use in the app |
|---|---|---|
| GUI | `pyside6`, `pyside6-webengine` | Input forms, matrix table, run log, recommendation display |
| Numerics | `numpy`, `pandas` | Grid sweep, matrix, run history, export |
| Model (current) | `scikit-learn` | Train placeholder regressor on the matrix, predict from target |
| Model (target) | `torch` (CPU build sufficient) | Hybrid MLP+CNN swap-in |

---

## 10. 3D Visualization — Recommendation

| Visualization | Tool | Install |
|---|---|---|
| **Matrix cloud + recommendation**: 3D scatter of the swept matrix (angle, load, a chosen strain channel) with the recommended (angle, load) highlighted inside the F1 envelope — shows where the recommendation sits relative to the generated grid | `pyqtgraph.opengl` — lightweight, Qt-native; team has prior pyqtgraph experience | `poetry add pyqtgraph pyopengl` |
| Target strain pattern mapped onto the fork CAD mesh (report-grade context for F2) | **PyVista** + `pyvistaqt` | `poetry add pyvista pyvistaqt` |

---

## 11. Milestones

| # | Milestone | Depends on | Status |
|---|---|---|---|
| M1 | App F1 + F2: bench envelope input, target strain input | — | Planned |
| M2 | App F3 core: grid sweep + `generate_strain()` stub + matrix table (display + export) | M1 | Planned |
| M3 | App F3 model: train placeholder regressor on matrix, predict from target | M2 | Planned |
| M4 | App F4: recommendation display, envelope check/snap, run log | M3 | Planned |
| M5 | Replace `generate_strain()` stub with real bench measurements (interface defined at M2) | Physical bench | Blocked on bench data |
| M6 | Swap placeholder regressor → Hybrid MLP+CNN (PyTorch); optional 3D visualization | M4, M5 | Proposed |

---

## 12. Risks & Open Questions

| # | Risk / question | Notes |
|---|---|---|
| R1 | **Stubbed strain has no physical meaning** — random SG in `[0, target]` gives the model nothing real to learn; recommendations are structural placeholders until M5 | Isolate the stub behind `generate_strain()` (F3.2) so the real-data swap is a one-function change; label all metrics as placeholder |
| R2 | **Training per run on a small grid** — a coarse envelope produces few matrix rows, too few to train a meaningful model | Warn on very small grids; the placeholder regressor should degrade gracefully. Grid density is the M2/M3 tuning knob |
| R3 | **Reproducibility vs. randomness** — the stub is random, so runs vary unless seeded | Seed `generate_strain()` and record the seed in the run log (NFR-2/3) |
| R4 | **Per-gauge vs. global target bound for the stub** — random range per gauge `[0, target[k]]` assumed | Confirm; trivial to switch to a single global bound if preferred |
| R5 | **Placeholder → Hybrid MLP+CNN parity** — the 10-input CNN reshape (2×5 grid or zero-pad) and flatten sizes must be worked out at swap-in (was v1.7 R1) | Keep the model behind the fit/predict interface (ML-1) so F3 is untouched by the swap |
| R6 | Envelope snap ambiguity — a continuous prediction between two increments | Snap to nearest achievable step (F1.4); document tie-breaking |

---

## 13. Glossary

| Term | Meaning |
|---|---|
| Iteration parameters / bench envelope | The achievable (angle, load) region defined by F1's min/max/increment; also the sweep grid |
| Matrix / iteration table | The F3 output: one row per swept (angle, load) node with its SG1–SG10 strain — the model's training set |
| `generate_strain()` | The swappable function that produces SG1–SG10 for a given node; currently a random stub in `[0, target]`, later real bench measurements |
| Strain feature vector | The 10 strain gauge values SG1–SG10 (με) — matrix columns during training, and the model's input at prediction time |
| με (microstrain) | Unit of strain used for the target vector |
| Placeholder regressor | The lightweight scikit-learn model trained in-app now; swappable for the Hybrid MLP+CNN |
| Hybrid MLP+CNN | The target architecture: a CNN branch over SG1–10 reshaped to a small 2D grid, concatenated with an MLP branch, into a shared regression head |
| Optimal Prediction Vector | The recommended (angle, load) pair the trained model predicts for the target strain vector |
