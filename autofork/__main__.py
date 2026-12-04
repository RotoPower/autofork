# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Entry point: poetry run autofork."""
from __future__ import annotations

import sys

# The desktop app is the `gui` extra; the library installs without it.
_GUI_MODULES = frozenset({"PySide6", "shiboken6", "matplotlib"})
GUI_EXTRA_MESSAGE = (
    "The AutoFork desktop app needs its GUI dependencies. "
    "Install them with: pip install autofork[gui]"
)


def main() -> None:
    try:
        from autofork.app import run
    except ModuleNotFoundError as exc:
        # Only a missing GUI package means "wrong install"; anything else is a
        # real defect and must keep its traceback.
        if (exc.name or "").split(".")[0] not in _GUI_MODULES:
            raise
        print(GUI_EXTRA_MESSAGE, file=sys.stderr)
        sys.exit(1)
    sys.exit(run())


if __name__ == "__main__":
    main()
