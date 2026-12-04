# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Pytest bootstrap — preload science imports before pytest-qt loads PySide6.

The production bootstrap is deliberately shared here so tests exercise the same
order-sensitive dependency setup as ``python -m autofork``. PySide6's Shiboken
signature hook otherwise crashes when pandas/dateutil later imports the
synthetic ``six.moves`` module.
"""
import os
from importlib.util import find_spec

import pytest

# A core-only install (no `gui` extra) has neither matplotlib nor PySide6, and
# nothing to order: the library tests in tests/library must still collect there.
# `find_spec` asks without importing, so the order below is undisturbed.
HAS_GUI = find_spec("matplotlib") is not None and find_spec("PySide6") is not None

if HAS_GUI:
    from autofork.import_bootstrap import preload_science_dependencies

    preload_science_dependencies()

    # Load the Qt matplotlib backend only after every six.moves consumer is ready.
    import matplotlib  # noqa: E402

    matplotlib.use("QtAgg")
    import matplotlib.backends.backend_qtagg  # noqa: F401,E402

# Under xdist, N workers x torch's default BLAS threads oversubscribes every
# core and makes the parallel run slower than the serial one. A plain run
# keeps torch's own defaults.
if os.environ.get("PYTEST_XDIST_WORKER") and find_spec("torch") is not None:
    import torch

    torch.set_num_threads(1)


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False,
        help="also run tests marked slow (full model fits, real searches)",
    )


def pytest_collection_modifyitems(config, items):
    """`pytest` is the daily loop; `pytest --runslow` is the full verification.

    A plain-`pytest` pass is NOT a full-suite green — the skipped tests show
    as `s` with this reason so the gap stays visible.
    """
    if config.getoption("--runslow"):
        return
    skip_slow = pytest.mark.skip(reason="need --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
