# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Library tests — everything here must pass on a core-only install.

The core-only CI job installs the package without extras and runs this folder,
so nothing in it may import PySide6, matplotlib, torch or optuna at module top.
A test that needs an extra asks for it with `pytest.importorskip`.
"""
