# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""A missing extra says which extra to install, at the moment it is needed."""
import importlib.util

import pytest

from tests.library.blocked import run_blocked

HYBRID_WITHOUT_TORCH = """
from autofork.core.errors import MissingExtraError
from autofork.core.model import make_regressor

try:
    make_regressor("hybrid-mlp-cnn", seed=0)
except MissingExtraError as exc:
    assert isinstance(exc, ImportError)
    assert exc.extra == "hybrid", exc.extra
    print(exc)
else:
    raise SystemExit("make_regressor did not raise")
"""

PARAM_COUNT_WITHOUT_TORCH = """
from autofork.core.errors import MissingExtraError
from autofork.core.hyperparams import n_params

try:
    n_params("hybrid-mlp-cnn", {})
except MissingExtraError as exc:
    print(exc)
else:
    raise SystemExit("n_params did not raise")
"""

TUNE_WITHOUT_OPTUNA = """
import numpy as np

from autofork.core.errors import MissingExtraError
from autofork.core.tuning import configs_for_rows, quick_tune

# The budget helpers the model panel reads need no sampler.
assert configs_for_rows(78) > 0

rng = np.random.default_rng(0)
X, y = rng.uniform(1, 100, (40, 10)), rng.uniform(0, 60, (40, 2))
try:
    quick_tune("pcr", X, y, seed=0, n_configs=5)
except MissingExtraError as exc:
    assert exc.extra == "tune", exc.extra
    print(exc)
else:
    raise SystemExit("quick_tune did not raise")
"""

RUN_THE_APP = """
from autofork.__main__ import main

main()
"""


def test_hybrid_tier_without_torch_names_the_hybrid_extra():
    result = run_blocked(HYBRID_WITHOUT_TORCH, blocked=("torch",))

    assert result.returncode == 0, result.stderr
    assert "pip install autofork[hybrid]" in result.stdout


def test_hybrid_parameter_count_without_torch_names_the_hybrid_extra():
    result = run_blocked(PARAM_COUNT_WITHOUT_TORCH, blocked=("torch",))

    assert result.returncode == 0, result.stderr
    assert "pip install autofork[hybrid]" in result.stdout


def test_search_without_optuna_names_the_tune_extra():
    result = run_blocked(TUNE_WITHOUT_OPTUNA, blocked=("optuna",))

    assert result.returncode == 0, result.stderr
    assert "pip install autofork[tune]" in result.stdout


def test_gui_command_without_pyside6_names_the_gui_extra():
    result = run_blocked(RUN_THE_APP, blocked=("PySide6", "shiboken6"))

    assert result.returncode == 1
    assert "pip install autofork[gui]" in result.stderr
    assert "Traceback" not in result.stderr


def test_gui_command_without_matplotlib_names_the_gui_extra():
    result = run_blocked(RUN_THE_APP, blocked=("matplotlib",))

    assert result.returncode == 1
    assert "pip install autofork[gui]" in result.stderr


def test_an_unrelated_missing_module_is_not_reported_as_a_missing_extra():
    """`pip install autofork[gui]` is the wrong advice for a real defect."""
    # Only meaningful with the gui extra installed: without it the first
    # missing module really is a GUI one, and the advice is correct.
    # find_spec, not importorskip — this folder must not import PySide6.
    if any(importlib.util.find_spec(name) is None for name in ("PySide6", "matplotlib")):
        pytest.skip("needs the gui extra")
    result = run_blocked(RUN_THE_APP, blocked=("pandas",))

    assert result.returncode != 0
    assert "autofork[gui]" not in result.stderr
    assert "Traceback" in result.stderr


# python-dateutil 4.0 dropped six, so a fresh install has none. The stand-in
# dateutil modules keep the check independent of which dateutil is installed
# here: an older one would itself fail to import with six blocked.
PRELOAD_WITHOUT_SIX = """
import sys, types
for name in ("dateutil", "dateutil.rrule", "dateutil.tz"):
    sys.modules[name] = types.ModuleType(name)
from autofork.import_bootstrap import preload_six_consumers
preload_six_consumers()
preload_six_consumers()
print("preloaded")
"""


def test_the_import_guard_tolerates_an_install_without_six():
    result = run_blocked(PRELOAD_WITHOUT_SIX, blocked=("six",))

    assert result.returncode == 0, result.stderr
    assert "preloaded" in result.stdout
