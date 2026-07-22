"""Resolve science dependencies before PySide6 installs its import hook.

PySide6's Shiboken signature loader crashes when it inspects the synthetic
``six.moves`` importer. Pandas and matplotlib import that module through
python-dateutil, so those dependencies must be resolved before importing any
PySide6 module.
"""
from __future__ import annotations

_preloaded = False


def preload_science_dependencies() -> None:
    """Import all ``six.moves`` consumers before PySide6 activates Shiboken."""
    global _preloaded
    if _preloaded:
        return

    import six.moves  # noqa: F401
    from six.moves import _thread, range  # noqa: F401

    import dateutil.rrule  # noqa: F401
    import dateutil.tz  # noqa: F401
    import matplotlib  # noqa: F401
    import matplotlib.dates  # noqa: F401
    import pandas  # noqa: F401

    _preloaded = True
