# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Library-level error types, and the one place an optional extra is named.

The package installs in layers: the core trains and predicts with the PCR tier
on numpy/pandas/scikit-learn alone, and `torch`, `optuna` and the Qt stack
arrive through the extras `hybrid`, `tune` and `gui`. A missing extra must say
which one to install — a bare ``No module named 'torch'`` sends an engineer to
a search engine instead of to pip.
"""
from __future__ import annotations


class AutoForkError(Exception):
    """Base class for errors raised by the AutoFork library itself."""


class MissingExtraError(AutoForkError, ImportError):
    """An optional dependency is not installed.

    Subclasses ``ImportError`` so existing ``except ImportError`` handlers keep
    working. ``extra`` is the name to install, as in ``autofork[extra]``.
    """

    def __init__(self, module: str, extra: str, feature: str) -> None:
        self.module = module
        self.extra = extra
        self.feature = feature
        super().__init__(
            f"{feature} needs {module}, which is not installed. "
            f"Install it with: pip install autofork[{extra}]",
            name=module,
        )


def missing_extra(
    exc: ModuleNotFoundError, module: str, extra: str, feature: str
) -> BaseException:
    """Translate a failed import of `module` into a MissingExtraError.

    Returns `exc` unchanged when something *else* was missing: torch being
    installed but one of its own imports failing is a broken environment, and
    telling the engineer to install an extra they already have would hide it.
    """
    missing = (exc.name or "").split(".")[0]
    if missing != module:
        return exc
    return MissingExtraError(module, extra, feature)


class MatrixError(AutoForkError, ValueError):
    """A matrix cannot be used: a file that fails validation, or too few rows.

    ``issues`` carries the individual problems (``ImportIssue`` objects with
    ``message``, ``row`` and ``column``) when the error came from parsing a
    file or a DataFrame; it is empty otherwise.
    """

    def __init__(self, message: str, issues=()) -> None:
        self.issues = tuple(issues)
        super().__init__(message)
