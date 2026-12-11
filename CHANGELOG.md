# Changelog

All notable changes to the AutoFork library are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

AutoFork is at version 0.x: the public API may still change between minor
versions. Changes that break existing code are listed under **Changed** or
**Removed** and marked **Breaking**.

## Deprecation policy

Nothing in the public API (the names exported by `import autofork`) is removed
or changes meaning without warning. A function, argument or field that is on
its way out first spends **at least one minor version** emitting
`DeprecationWarning`, naming the version it will be removed in and what to use
instead. So code that runs without a `DeprecationWarning` on 0.N keeps working
on 0.N+1.

Python hides `DeprecationWarning` outside `__main__` by default. Run your
tests with `-W error::DeprecationWarning` to see them before an upgrade does.

Not covered: anything under `autofork.core`, `autofork.ui`, `autofork.workers`
or `autofork.data`, and any name starting with an underscore. Those are
internals of the library and the desktop app and may change in any release.

## Unreleased

## 0.3.0

Bench data in its own layout, a recommendation that is the regression itself,
and data that is validated before it loads. Two breaking changes: `recommend`
no longer snaps by default, and `load_matrix` refuses some files it used to
accept.

### Added

- **Bench data in its own layout.** `load_matrix` and `Matrix.from_dataframe`
  read files whose strain columns are one per gauge reading (`la1_max`,
  `la1_min`, …) in any number from two up, with `load_angle` / `target_load`
  accepted for `angle` / `load`. Files with `SG1` .. `SG10` are read exactly
  as before. `Matrix.features` and `ModelMeta.features` name the strain
  columns a matrix carries and a model reads.
- **Shared gauges.** A strain column that is empty in some rows is dropped
  with a warning naming it, so sets of bench data with different gauge counts
  can be concatenated and train one model on the gauges every row has.
- `recommend` accepts the target as a mapping `{column: value}` as well as a
  list. `Recommendation.out_of_range` names the model's own columns.
- **`validate_matrix(path_or_dataframe)`** checks bench data without loading
  it and returns a `ValidationReport`: `ok`, `errors`, `warnings`, `notes`,
  `rows`, `features` and a printable `summary()`. It runs exactly the checks
  `load_matrix` runs and never raises for what the data contains.
- **Every finding has a `check` code** (`"negative_load"`, `"outlier"`, …) on
  `ImportIssue`, now exported, so findings can be filtered without matching
  message text. `MatrixError.issues` carries the same objects.
- **New warnings** in `matrix.warnings`: an angle × load combination with no
  row, and strain values far from the rest of their column.

### Changed

- **Breaking.** `recommend` returns the regression answer rounded to the
  nearest whole number in `angle` / `load`, where it used to snap to the
  envelope grid. An answer outside the envelope is returned as predicted, with
  `in_envelope` False, not pulled to the edge. Pass `snap=True` for the
  previous behaviour. `raw_angle` / `raw_load` are unchanged. The desktop app
  still snaps.
- A model trained on measured data accepts zero and negative target values
  (a cycle minimum is routinely negative). A model trained on generated data
  keeps the rule of ten positive values.
- `Model.predict` raises `ValueError` for rows of the wrong width instead of
  passing them to the estimator.
- `finetune` raises `MatrixError` when the new data lacks a strain column the
  model reads.
- A file with some but not all of `SG1` .. `SG10` is read as a layout with
  that many gauges, where it used to raise `MatrixError` for the missing
  columns. A file with all ten is unchanged, an empty cell still an error.
- Hybrid models record their input width in `model_arch.json`. Models saved
  by earlier versions load unchanged.
- **Breaking: more data is refused.** `load_matrix`,
  `Matrix.from_dataframe` and the desktop app's Import now raise or report an
  error for a negative load, a row repeated value for value, a cycle maximum
  below its minimum (`la1_max < la1_min`), a strain column holding one value
  in every row, a column header typed twice, and an empty row between data
  rows. Each was loaded silently before. Rows that repeat an angle and load
  with different strain are still kept and noted.
- An empty row is reported once, by row, instead of once per column, and no
  longer shifts the row numbers of later findings. Empty rows at the end of a
  file are ignored.
- Clearer messages for an empty file, a semicolon- or tab-separated CSV, and a
  number written with a decimal comma.

## 0.2.1

A documentation and packaging release. No behaviour changes.

### Changed

- **Docs.** The README and the package description now present AutoFork as a
  library first, with the desktop app as an optional extra. The README follows
  the layout of scikit-learn's; developer notes moved to `CONTRIBUTING.md`.
  The user documentation gains a Desktop app page, and the API reference now
  documents `TuningResult` and `TrialRecord`.
- The copyright holder is written `RotoPower` in `NOTICE`, the source headers
  and the documentation (previously `PT Rotopower`).

## 0.2.0

The first version published as a library.

### Added

- **Library API.** `import autofork` now exposes the core as a typed API:
  `load_matrix`, `generate_matrix`, `train`, `tune`, `finetune`, `recommend`,
  `save_model` and `load_model`, with the types `Matrix`, `Model`,
  `ModelMeta`, `TrainResult`, `Envelope`, `Recommendation` and `EpochUpdate`.
- **Fine-tuning.** `finetune` adapts a trained model to new data and keeps the
  result only when it beats the base model on held-out new data and passes
  the baseline gate on both targets. Lineage is recorded in the model
  metadata.
- **Model metadata.** Every saved model carries `model_meta.json`: id, tier,
  hyperparameters, data source and hash, training range, parent model, and
  the library versions it was trained with.
- **Version warnings.** `load_model` warns when a model was saved with a
  different major or minor version of scikit-learn (PCR) or torch (hybrid).
- **Data-source flag.** A matrix is `measured` or `synthetic`; the flag
  travels into the model and onto every recommendation. Training on synthetic
  data emits `SyntheticDataWarning`.
- **Out-of-range flag.** `Recommendation.out_of_range` names gauges whose
  target lies outside the training data.
- **Optional extras.** `autofork[hybrid]` (PyTorch), `autofork[tune]`
  (Optuna) and `autofork[gui]` (PySide6, matplotlib). A missing extra raises
  `MissingExtraError` naming the extra to install.
- **Releases.** Each tagged release carries the wheel and the sdist beside
  the Windows bundle and uploads both to PyPI, and CI tests the core-only
  install on Windows and Linux under Python 3.12 and 3.13.
- **Error base class.** `AutoForkError`, shared by `MatrixError`,
  `EnvelopeError`, `TargetError`, `HyperparamError` and `MissingExtraError`.

### Changed

- **Breaking for installs:** `pip install autofork` now installs the core
  only. PyTorch, Optuna and the desktop app's dependencies moved to extras.
  For the previous behaviour install `autofork[hybrid,tune,gui]`; for
  development use `poetry install --all-extras`.
- **Licence:** AutoFork is now licensed under the Apache License 2.0
  (previously MIT). `LICENSE` and `NOTICE` ship in the wheel, the sdist and
  the Windows bundle.
- Hybrid model weights are loaded with `weights_only=True`.
- `run_meta.json` recommendations written by the desktop app gain
  `synthetic` and `out_of_range`.
