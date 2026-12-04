# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Run a snippet in a fresh interpreter where chosen packages cannot be imported.

A fresh process, not `monkeypatch`, because by the time any test runs the
parent has already imported torch, optuna, matplotlib and PySide6 (the root
conftest loads the last two before collection). Hiding them from `sys.modules`
in-process would leave half-initialised C extensions behind; a subprocess with
an import blocker is what an install without the extra actually looks like.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

OPTIONAL_MODULES = ("torch", "optuna", "PySide6", "shiboken6", "matplotlib")

_BLOCKER = """
import sys

BLOCKED = {blocked!r}


class _BlockOptional:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
        return None


sys.meta_path.insert(0, _BlockOptional())
"""


def run_blocked(code: str, blocked=OPTIONAL_MODULES, args=None):
    """Execute `code` with every module in `blocked` made un-importable."""
    script = _BLOCKER.format(blocked=frozenset(blocked)) + "\n" + code
    return subprocess.run(
        [sys.executable, "-c", script, *(args or [])],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )
