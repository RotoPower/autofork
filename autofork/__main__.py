"""Entry point: poetry run autofork."""
from __future__ import annotations

import sys

from autofork.app import run


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
