# AutoFork

[![PyPI version](https://img.shields.io/pypi/v/autofork)](https://pypi.org/project/autofork/)
[![Python versions](https://img.shields.io/pypi/pyversions/autofork)](https://pypi.org/project/autofork/)
[![License](https://img.shields.io/pypi/l/autofork)](https://github.com/RotoPower/autofork/blob/main/LICENSE)
[![CI](https://github.com/RotoPower/autofork/actions/workflows/ci.yml/badge.svg)](https://github.com/RotoPower/autofork/actions/workflows/ci.yml)

**AutoFork** is a Python library for front-fork durability test benches, built
on scikit-learn and distributed under the Apache 2.0 license.

It learns the inverse mapping of a bench: from the strain-gauge readings you
want to reach, to the angle and load that produce them. It reads bench exports
as they are — any number of gauges, a cycle maximum and minimum per gauge. The default model
is a principal component regression (PCR); a hybrid neural network and a
desktop app are available as optional extras.

Website: <https://autofork-docs.pages.dev/>

## Installation

### Dependencies

AutoFork requires:

- Python (>= 3.12, < 3.14)
- NumPy (>= 2.2.3)
- pandas (>= 2.2.3)
- SciPy (>= 1.15.2)
- scikit-learn (>= 1.6.1)
- joblib (>= 1.4)
- openpyxl (>= 3.1)

Three optional extras add the rest:

| Extra | Requires | Needed for |
|---|---|---|
| `autofork[hybrid]` | PyTorch (>= 2.6) | the hybrid model tier, `hybrid-mlp-cnn` |
| `autofork[tune]` | Optuna (>= 4.9.0) | hyperparameter search, `autofork.tune()` |
| `autofork[gui]` | PySide6 (>= 6.8.2.1), Matplotlib (>= 3.9) | the desktop app |

### User installation

```bash
pip install -U autofork
```

or, with extras:

```bash
pip install -U "autofork[hybrid,tune]"
```

Calling something whose extra is missing raises `MissingExtraError`, and the
message names the extra to install.

## Quickstart

```python
import autofork

# Columns: angle, load, then SG1..SG10 or one per gauge reading (la1_max, la1_min, ...).
matrix = autofork.load_matrix("bench.csv")
result = autofork.train(matrix)
assert result.verdict.beats_baseline, result.message   # else do not use it

envelope = autofork.Envelope(
    angle_min=0.0, angle_max=60.0, angle_inc=5.0,    # degrees
    load_min=0.0, load_max=10.0, load_inc=2.0,       # kN
)
# The strain to reach, in microstrain: one value per column in matrix.features,
# as a list in that order or as a {column: value} mapping.
target = [120.0, 135.0, 150.0, 165.0, 180.0, 195.0, 210.0, 225.0, 240.0, 255.0]

rec = autofork.recommend(result.model, target, envelope)
print(rec.angle, rec.load)          # the model's answer, rounded to whole numbers
print(rec.raw_angle, rec.raw_load)  # the same answer, unrounded
print(rec.in_envelope, rec.out_of_range)   # check both before acting on it
```

The documentation has the full
[Quickstart](https://autofork-docs.pages.dev/quickstart/), guides for
[bench data](https://autofork-docs.pages.dev/guides/bench-data/),
[tuning](https://autofork-docs.pages.dev/guides/tuning/) and
[fine-tuning](https://autofork-docs.pages.dev/guides/fine-tuning/), and the
[API reference](https://autofork-docs.pages.dev/reference/).

AutoFork recommends a setting; it never communicates with a machine. Read
[Safety and data contract](https://autofork-docs.pages.dev/safety/) before
connecting its output to anything that moves.

## Desktop app

The desktop app runs the same functions from a window.

```bash
pip install -U "autofork[gui]"
autofork
```

On Windows, each
[release](https://github.com/RotoPower/autofork/releases) also carries a zip
with a standalone build that needs no Python. See the
[Desktop app](https://autofork-docs.pages.dev/guides/desktop-app/) page for
how to run it and a walkthrough.

## Changelog

See the [changelog](https://autofork-docs.pages.dev/changelog/) for a history
of notable changes to AutoFork.

## Development

### Important links

- Official source code repo: <https://github.com/RotoPower/autofork>
- Download releases: <https://pypi.org/project/autofork/>
- Issue tracker and support: <https://github.com/RotoPower/autofork/issues>

### Source code

```bash
git clone https://github.com/RotoPower/autofork.git
```

### Setup and testing

AutoFork is developed with Poetry 2.x. Install every extra, then run the
tests:

```bash
poetry install --all-extras
poetry run pytest
```

Tests marked `slow` are skipped unless `--runslow` is given. See
[CONTRIBUTING.md](https://github.com/RotoPower/autofork/blob/main/CONTRIBUTING.md)
for the repository layout, building the documentation and building the Windows
`.exe`.

## License

Apache License 2.0. See
[LICENSE](https://github.com/RotoPower/autofork/blob/main/LICENSE) and
[NOTICE](https://github.com/RotoPower/autofork/blob/main/NOTICE).
Copyright 2026 RotoPower.
