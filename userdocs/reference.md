# API reference

Import every name on this page from the package root:

```python
import autofork

autofork.train(...)
```

The root is the supported surface. Modules under `autofork.core` are internal
and may change without notice.

## Data

::: autofork.api.load_matrix
    options:
      heading: "autofork.load_matrix"
      toc_label: "load_matrix"

::: autofork.api.validate_matrix
    options:
      heading: "autofork.validate_matrix"
      toc_label: "validate_matrix"

::: autofork.api.ValidationReport
    options:
      heading: "autofork.ValidationReport"
      toc_label: "ValidationReport"

::: autofork.core.matrix_import.ImportIssue
    options:
      heading: "autofork.ImportIssue"
      toc_label: "ImportIssue"

::: autofork.api.generate_matrix
    options:
      heading: "autofork.generate_matrix"
      toc_label: "generate_matrix"

::: autofork.api.Matrix
    options:
      heading: "autofork.Matrix"
      toc_label: "Matrix"
      members:
        - from_dataframe

::: autofork.core.envelope.Envelope
    options:
      heading: "autofork.Envelope"
      toc_label: "Envelope"
      members:
        - validate
        - axis_values
        - grid
        - row_count
        - snap
        - contains

## Training

::: autofork.api.train
    options:
      heading: "autofork.train"
      toc_label: "train"

::: autofork.api.tune
    options:
      heading: "autofork.tune"
      toc_label: "tune"

::: autofork.api.finetune
    options:
      heading: "autofork.finetune"
      toc_label: "finetune"

::: autofork.core.tuning.TuningResult
    options:
      heading: "TuningResult"
      toc_label: "TuningResult"
      members: false

::: autofork.core.tuning.TrialRecord
    options:
      heading: "TrialRecord"
      toc_label: "TrialRecord"
      members: false

::: autofork.api.TrainResult
    options:
      heading: "autofork.TrainResult"
      toc_label: "TrainResult"

::: autofork.core.training.EpochUpdate
    options:
      heading: "autofork.EpochUpdate"
      toc_label: "EpochUpdate"

## Recommending

::: autofork.api.recommend
    options:
      heading: "autofork.recommend"
      toc_label: "recommend"

::: autofork.core.recommend.Recommendation
    options:
      heading: "autofork.Recommendation"
      toc_label: "Recommendation"
      members: false

## Models

::: autofork.api.save_model
    options:
      heading: "autofork.save_model"
      toc_label: "save_model"

::: autofork.api.load_model
    options:
      heading: "autofork.load_model"
      toc_label: "load_model"

::: autofork.api.Model
    options:
      heading: "autofork.Model"
      toc_label: "Model"

::: autofork.api.ModelMeta
    options:
      heading: "autofork.ModelMeta"
      toc_label: "ModelMeta"

## Errors and warnings

Every error the library raises on purpose derives from `AutoForkError`. The
validation errors are also `ValueError`s, and `MissingExtraError` is also an
`ImportError`, so existing handlers keep working.

::: autofork.core.errors.AutoForkError
    options:
      heading: "autofork.AutoForkError"
      toc_label: "AutoForkError"

::: autofork.core.errors.MatrixError
    options:
      heading: "autofork.MatrixError"
      toc_label: "MatrixError"

::: autofork.core.envelope.EnvelopeError
    options:
      heading: "autofork.EnvelopeError"
      toc_label: "EnvelopeError"

::: autofork.core.strain.TargetError
    options:
      heading: "autofork.TargetError"
      toc_label: "TargetError"

::: autofork.core.hyperparams.HyperparamError
    options:
      heading: "autofork.HyperparamError"
      toc_label: "HyperparamError"

::: autofork.core.errors.MissingExtraError
    options:
      heading: "autofork.MissingExtraError"
      toc_label: "MissingExtraError"

::: autofork.api.SyntheticDataWarning
    options:
      heading: "autofork.SyntheticDataWarning"
      toc_label: "SyntheticDataWarning"

::: autofork.api.ModelVersionWarning
    options:
      heading: "autofork.ModelVersionWarning"
      toc_label: "ModelVersionWarning"
