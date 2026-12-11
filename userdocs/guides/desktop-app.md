# Desktop app

The desktop app is an optional extra. It runs the same functions as the
library from a window, one run at a time, without writing code.

Use the library when the work is scripted, repeated, or part of another
system. Use the app to explore a data set, compare a few training attempts by
eye, or show someone the flow.

## Install and start

```bash
pip install "autofork[gui]"
autofork
```

`gui` is enough to open the desktop app and train the default tier, which it
lists as "Principal Component Regression". Add the other extras for the rest:

```bash
pip install "autofork[gui,hybrid,tune]"
```

| Extra | Adds to the desktop app |
|---|---|
| `hybrid` | training with the "Hybrid MLP+CNN (PyTorch)" tier |
| `tune` | the hyperparameter search |

Both tiers are always listed. Choosing one whose extra is missing reports the
extra to install instead of training.

### Windows, without Python

Each release on the
[Releases page](https://github.com/RotoPower/autofork/releases) carries
`AutoFork-windows-x64.zip`, a standalone build that needs no Python and
includes every extra.

1. Download the zip and extract **all of it**. `AutoFork.exe` does not run
   without the `_internal` folder beside it, and a half-extracted folder fails
   with `No module named '_socket'`.
2. Run `AutoFork.exe`. The build is unsigned, so Windows SmartScreen warns on
   the first run: choose "More info", then "Run anyway".
3. Wait. The first launch takes a few minutes while a font cache is built;
   later launches take about ten seconds.

## The flow

[![AutoFork desktop app walkthrough](https://cdn.loom.com/sessions/thumbnails/98d33da4df0643679f4d0636b3f38779-f60643c9756d9c53.gif)](https://www.loom.com/share/98d33da4df0643679f4d0636b3f38779)

A three-minute walkthrough — click to play it on Loom.

The desktop app follows the same steps as the [Quickstart](../quickstart.md):

| In the desktop app | In the library |
|---|---|
| Enter the envelope: angle and load min, max, increment | `Envelope(...)` |
| Enter the target strain, SG1..SG10 | the `target` list |
| **Generate Matrix**, or **Import…** a CSV or XLSX | `generate_matrix`, `load_matrix` |
| **Open Training Studio →**, then train there | `train`, `tune` |
| **Predict** | `recommend(..., snap=True)` |

Two differences from the library. The desktop app reads only the `SG1` ..
`SG10` layout; a bench export with other gauge columns is loaded with the
library. And **Predict** snaps the answer to the envelope grid, where the
library returns it rounded to a whole number unless asked to snap.

The Training Studio is where the desktop app adds something the library leaves
to you:
a live loss curve, a history of training attempts side by side, and a button
that adopts the attempt you select.

!!! warning "A generated matrix is synthetic"

    **Generate Matrix** fills the matrix from a formula, not from a fork. A model
    trained on it, and its R², describe that formula. Import measured bench
    data before acting on a recommendation. See
    [Safety and data contract](../safety.md).

## Where runs are stored

Each run is one folder holding `matrix.csv`, the model files, `metrics.json`,
`diagnostics.png` and `run_meta.json`.

| Started from | Runs folder |
|---|---|
| a source checkout | `runs/` at the top of the repository |
| `pip install` | `runs/` beside the installed package, inside the environment's `site-packages` |
| the Windows standalone build | `%LOCALAPPDATA%\AutoFork\runs` |

A pip-installed desktop app therefore keeps its runs inside the Python environment:
deleting or rebuilding the environment deletes them. Copy a run folder out
before doing so.

## Using a desktop app run from the library

A run folder is a model folder. `load_model` reads it directly:

```text
model = autofork.load_model("runs/<run_id>")
```

Such a folder has no `model_meta.json`, so it loads with a
`ModelVersionWarning` and reconstructed metadata. See
[Saving and loading models](model-files.md#folders-written-by-the-desktop-app).
