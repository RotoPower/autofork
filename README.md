# AutoFork

[![PyPI version](https://img.shields.io/pypi/v/autofork)](https://pypi.org/project/autofork/)

Analysis and recommendation for a front-fork durability test bench, as a
desktop app and as a Python library (`pip install autofork`).
The engineer describes the machine's envelope and the strain they want to hit;
AutoFork sweeps the grid, trains a model on it, and recommends the angle and
load to set.

**Documentation:** <https://autofork-docs.pages.dev/> (quickstart, guides, safety
and data contract, API reference).

**PyPI:** <https://pypi.org/project/autofork/>

## Demo

[![AutoFork: target strain and envelope in, matrix generated, model trained, angle and load recommended](https://cdn.loom.com/sessions/thumbnails/98d33da4df0643679f4d0636b3f38779-f60643c9756d9c53.gif)](https://www.loom.com/share/98d33da4df0643679f4d0636b3f38779)

A three-minute walkthrough — click to play it on Loom.

Strain readings are still a synthetic rosette (`generate_strain()`), so the R²
and the recommendation in the video describe that formula rather than a
measured fork. Real bench data replaces it at PRD M5.

`scripts/make_demo_gif.py` converts a screen recording into an inline GIF, for
when the demo should live in the repo rather than on Loom.

## What it does

1. **Envelope** — angle and load min/max/increment: the sweep grid, and the
   settings the recommendation must stay inside.
2. **Target strain** — the 10-point vector SG1–SG10, in microstrain.
3. **Generate** — sweep the angle × load grid and populate SG1–SG10 per node.
   A matrix can also be **imported** from CSV/XLSX instead, envelope and all.
4. **Train** — the Training Studio: pick a model tier, set or search its
   hyperparameters, watch the loss curve, read the convergence verdict, and
   choose which attempt to keep.
5. **Predict** — feed the target vector to the trained model, snap the answer
   to the envelope's increments, and report whether it landed inside.

Every run is one folder under `runs/<run_id>/` — `matrix.csv`, `model.joblib`,
`metrics.json`, `diagnostics.png`, `run_meta.json`. The strain generator is
seeded, so the same envelope, target and seed reproduce the matrix, the model
and the recommendation.

Two model tiers ship: **PCR** (`[scaler] → [poly] → PCA → [head]`, the default,
fits in one closed-form step) and a **hybrid MLP+CNN** in PyTorch. Both are
tunable, and Auto-tune searches with Optuna's TPE sampler on a
successive-halving ladder.

## Not in scope

Deliberate project decisions, not gaps:

- **No hardware communication** — no Modbus/serial, no PLC registers, no
  actuator commands, no live monitoring. AutoFork reads and writes files.
- **No calibration** — raw-to-engineering-unit conversion belongs to the PLC
  and the signal conditioner.

## Use it as a library

The same core is importable, without the window:

```python
import autofork

matrix = autofork.load_matrix("bench.csv")
result = autofork.train(matrix)
rec = autofork.recommend(result.model, target, matrix.envelope)
```

`pip install autofork` installs the core (PCR tier) from
[PyPI](https://pypi.org/project/autofork/). PyTorch, Optuna and the
desktop app are the extras `hybrid`, `tune` and `gui`. The user documentation
— quickstart, guides, safety and data contract, API reference — lives in
`userdocs/` and is published at <https://autofork-docs.pages.dev/>. To build it
locally:

```bash
poetry install --only docs     # zensical + mkdocstrings-python, nothing else
poetry run zensical serve      # live preview on localhost:8000
poetry run zensical build      # writes ./site
```

The library recommends; the caller's system acts. It never talks to hardware.

## Dev

Needs Python 3.12 or 3.13, Poetry 2.x, and Windows (see the note on macOS
below).

```bash
poetry install --all-extras
```

`--all-extras` is not optional for development: the package installs in
layers, and a plain `poetry install` leaves out (and removes) torch, Optuna and
the Qt stack.

| Install | Adds | For |
|---|---|---|
| `pip install autofork` | numpy, pandas, scipy, scikit-learn, joblib, openpyxl | training and predicting with the PCR tier |
| `autofork[hybrid]` | torch | the Hybrid MLP+CNN tier |
| `autofork[tune]` | optuna | hyperparameter search |
| `autofork[gui]` | pyside6, matplotlib | the desktop app (`autofork` command) |

```bash
poetry run autofork
```

Tests run fastest through the venv interpreter directly, which skips Poetry's
environment resolution:

```bash
./.venv/Scripts/python.exe -m pytest
```

That is the daily loop, and it is **not** a full-suite green: tests marked
`slow` (full model fits, real searches) show as skipped. Add `--runslow` before
merging.

Layout is in `CLAUDE.md`; the science lives in `autofork/core/` and imports no
Qt. `tests/library/` holds the library tests, which must pass on an install with no
extras at all.

## Build a Windows .exe

```bash
poetry run pyinstaller autofork.spec --noconfirm
```

Produces `dist/AutoFork/AutoFork.exe` (onedir, ~690 MB — torch and Qt). Ship
the whole `dist/AutoFork` folder; the exe does not run without its `_internal`
sibling. Pushing a `v*` tag builds and publishes the same zip through
`.github/workflows/release.yml`.

Set `AUTOFORK_CONSOLE=1` before building to keep a console window attached. The
windowed build discards stderr, so this is the only way to see a traceback from
a missing hidden import.

Notes:

- **Let the zip finish extracting before launching it.** `socket` travels
  inside the exe while `_socket.pyd` is a separate file in `_internal`, so a
  half-extracted bundle dies with `No module named '_socket'` — a message that
  names neither the zip nor the extraction.
- **First launch takes minutes**, later ones about 10 s. matplotlib builds its
  font cache once; nothing is wrong.
- A frozen build writes its runs to `%LOCALAPPDATA%\AutoFork\runs`, not beside
  the executable — the install directory is read-only.
- The exe is unsigned, so SmartScreen warns on first run ("More info" → "Run
  anyway"). Silencing it needs a code-signing certificate.
- macOS is not supported yet: PyInstaller cannot cross-compile, and no part of
  the app has been run on a Mac.

## Docs

| File | What it holds |
|---|---|
| `PRD.md` | requirements and milestones |
| `DESIGN.md` | design tokens and the UI language |
| `CLAUDE.md` | architecture, and the reasoning behind each decision |
| `userdocs/` | the published user documentation (config: `zensical.toml`) |
| `CHANGELOG.md` | what changed in each release |
| `docs/superpowers/specs/` | one design doc per change, dated — internal, never published |

Licensed under the Apache License 2.0 — see `LICENSE` and `NOTICE`.
Copyright 2026 PT Rotopower.
