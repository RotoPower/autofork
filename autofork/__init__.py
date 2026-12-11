# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""AutoFork — a library for front-fork durability test benches.

Train, fine-tune and query a model that maps ten strain-gauge readings to
an angle and a load. A desktop app is an optional extra (``autofork[gui]``).

The library API is exported from here::

    import autofork

    matrix = autofork.load_matrix("bench.csv")
    result = autofork.train(matrix)

Names are resolved on first use (PEP 562), so ``import autofork`` itself
imports nothing — not pandas, not scikit-learn, and none of the optional
extras. That is load-bearing for the desktop app as well as for start-up time:
`import_bootstrap` must import the six/dateutil chain *before* PySide6, and
`autofork.app` is the first thing to run in the package, so nothing here may
get ahead of it.
"""
from __future__ import annotations

__all__ = [
    "AutoForkError",
    "Envelope",
    "EnvelopeError",
    "EpochUpdate",
    "HyperparamError",
    "ImportIssue",
    "Matrix",
    "MatrixError",
    "MissingExtraError",
    "Model",
    "ModelMeta",
    "ModelVersionWarning",
    "Recommendation",
    "SyntheticDataWarning",
    "TargetError",
    "TrainResult",
    "ValidationReport",
    "__version__",
    "finetune",
    "generate_matrix",
    "load_matrix",
    "load_model",
    "recommend",
    "save_model",
    "train",
    "tune",
    "validate_matrix",
]


def __getattr__(name: str):
    if name == "__version__":
        from importlib import metadata

        try:
            return metadata.version("autofork")
        except metadata.PackageNotFoundError:  # running from an uninstalled tree
            return "0+unknown"
    if name in __all__:
        # A literal import statement, so PyInstaller can follow it.
        from autofork import api

        value = getattr(api, name)
        globals()[name] = value  # resolve once
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
