# Saving and loading models

```python
folder = autofork.save_model(result.model, "fork-model")
model = autofork.load_model("fork-model")
```

!!! danger "Only load model folders you trust"

    A PCR model is saved as `model.joblib`, which is a Python pickle. Loading
    a pickle runs code from the file. A model folder from an untrusted source
    can run anything on your machine. Load only folders you or your own
    systems wrote.

    Hybrid weights (`model.pt`) are loaded in a mode that accepts tensors
    only, and are not exposed to this.

## What is in the folder

| File | Tier | Contents |
|---|---|---|
| `model.joblib` | PCR | The fitted pipeline (a pickle) |
| `model.pt` | hybrid | The network weights |
| `model_arch.json` | hybrid | The architecture and the input/output scaling |
| `model_meta.json` | both | What the model is and where it came from |
| `training_matrix.csv` | both, optional | The training data, only if you asked for it |

## The metadata

`model_meta.json` is plain JSON, readable without the library. In Python it is
`model.meta`:

| Field | Meaning |
|---|---|
| `model_id` | Unique id of this model |
| `tier` | `"pcr"` or `"hybrid-mlp-cnn"` |
| `hyperparameters` | What it was trained with |
| `seed` | The training seed |
| `data_source` | `"measured"` or `"synthetic"` |
| `data_hash` | SHA-256 of the training data |
| `n_rows` | Rows of training data |
| `feature_range` | Minimum and maximum of each gauge in the training data |
| `parent_model_id` | The model it was fine-tuned from, if any |
| `lineage` | The fine-tuning record |
| `versions` | autofork, scikit-learn, torch and numpy versions at training time |
| `created_at` | UTC timestamp |

`feature_range` is what `recommend` checks a target against to fill
`out_of_range`.

## Version warnings

A saved model depends on the library that wrote it. `load_model` compares the
recorded version with the installed one and emits a `ModelVersionWarning` when
the major or minor number differs — scikit-learn for a PCR model, torch for a
hybrid one.

It is a warning, not a refusal: the model is still loaded. But scikit-learn
makes no promise that a pickle from one minor version behaves the same in
another. The dependable fix is to retrain with the installed version, or to
install the version the model was saved with.

To treat the warning as an error in a pipeline:

```python
import warnings
import autofork

with warnings.catch_warnings():
    warnings.simplefilter("error", autofork.ModelVersionWarning)
    model = autofork.load_model("fork-model")
```

## Keeping the training data with the model

```python
autofork.save_model(model, "fork-model", include_training_data=True)
```

This writes `training_matrix.csv`, so the model can later be
[fine-tuned](fine-tuning.md) without supplying the base data. It is off by
default: the folder would carry bench data wherever it is copied.

Saving again into the same folder without the option removes an earlier copy.

On load, the file is checked against the recorded hash. A file that does not
match is ignored with a warning.

## Folders written by the desktop app

`load_model` also reads a run folder written by the AutoFork desktop app.
Those have no `model_meta.json`, so:

- A `ModelVersionWarning` says the metadata is missing.
- The metadata is rebuilt from what the folder does hold (`run_meta.json`,
  `matrix.csv`). `model.meta.lineage["kind"]` is `"reconstructed"`.
- The library versions are unknown, so version drift cannot be checked.
- The data is treated as synthetic unless the run recorded an imported
  matrix.

Hybrid models saved before the tier moved to a 1-D convolution cannot be
loaded and must be retrained; the error says so.
