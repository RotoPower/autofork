# Changelog

All notable changes to the AutoFork library are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

AutoFork is at version 0.x: the public API may still change between minor
versions. Changes that break existing code are listed under **Changed** or
**Removed** and marked **Breaking**.

## Unreleased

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
