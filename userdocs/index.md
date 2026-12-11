# Getting started

AutoFork is a Python library for a front-fork durability test bench. You give
it bench data — an angle, a load, and the strain-gauge readings they
produced — and it trains a model of the opposite direction: from a strain
vector you want to reach, to the angle and load that should produce it.

```text
strain readings (SG1..SG10, or la1_max, la1_min, …)  ──►  model  ──►  angle, load
```

Install it from [PyPI](https://pypi.org/project/autofork/) and call it from
your own code. An optional
[desktop app](guides/desktop-app.md) runs the same functions from a window.

!!! warning "The library recommends; your system acts"

    AutoFork never talks to a machine. A recommendation is advice from a
    statistical model. The machine or its PLC must enforce its own limits.
    Read [Safety and data contract](safety.md) before connecting the output to
    anything that moves.

## Install

AutoFork needs Python 3.12 or 3.13.

```bash
pip install autofork
```

That installs the core: everything needed to load data, train the default
model, fine-tune it, and get recommendations. Three optional extras add the
rest:

| Extra | Adds | Needed for |
|---|---|---|
| `autofork[hybrid]` | PyTorch | the `hybrid-mlp-cnn` model tier |
| `autofork[tune]` | Optuna | `autofork.tune()`, the hyperparameter search |
| `autofork[gui]` | PySide6, matplotlib | the [desktop app](guides/desktop-app.md) (`autofork` command) |

```bash
pip install "autofork[hybrid,tune]"
```

Calling something whose extra is missing raises `MissingExtraError`, and the
message names the extra to install.

## Check the install

```bash
python -c "import autofork; print(autofork.__version__)"
```

`import autofork` is cheap — it loads nothing until you use it.

## Units

The library assumes these units everywhere and never converts:

| Quantity | Unit |
|---|---|
| Strain, every gauge column | microstrain |
| Load | kN |
| Angle | degrees |

## Where to go next

- [Quickstart](quickstart.md) — load data, train, get a recommendation, save
  the model. Ten minutes.
- [Bench data format](guides/bench-data.md) — what your CSV or XLSX must look
  like.
- [Safety and data contract](safety.md) and [Limitations](limitations.md) —
  what the numbers do and do not mean.
- [API reference](reference.md) — every function and its arguments.
- [Desktop app](guides/desktop-app.md) — the same functions, from a window.
