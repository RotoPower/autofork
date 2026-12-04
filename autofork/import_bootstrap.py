# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Resolve science dependencies before PySide6 installs its import hook.

PySide6's Shiboken signature loader crashes when it inspects the synthetic
``six.moves`` importer. Pandas and matplotlib import that module through
python-dateutil, so those dependencies must be resolved before importing any
PySide6 module.
"""
from __future__ import annotations

_six_preloaded = False
_preloaded = False


def preload_six_consumers() -> None:
    """Import the synthetic ``six.moves`` modules before Shiboken can see them.

    This is the part that must happen before PySide6 is imported, and it is
    the whole of it: measured, ``six.moves`` alone is not enough (dateutil
    reaches further into it), while these four leave pandas and matplotlib
    safe to import afterwards.

    Split out from :func:`preload_science_dependencies` because a frozen build
    cannot rely on ``app.py`` running first — PyInstaller's own PySide6
    runtime hook beats it to the interpreter — so the packaged app calls this
    from a custom runtime hook instead. Keeping one definition keeps the two
    entry points from drifting apart.

    The guard is load-bearing, not an optimisation. In the packaged app this
    runs twice: once from the runtime hook, then again when ``app.py`` calls
    :func:`preload_science_dependencies`. By then Shiboken is installed, and
    it wraps ``__import__`` — so it re-inspects six's synthetic importer every
    time the ``from six.moves import ...`` *statement* executes, even though
    the modules are already in ``sys.modules``. Running the statement a second
    time is what crashes, so it must not run a second time.
    """
    global _six_preloaded
    if _six_preloaded:
        return

    # six is not a dependency of ours: it arrived through python-dateutil,
    # which dropped it in 4.0. With no six there is no synthetic importer for
    # Shiboken to trip over, so there is nothing to preload — and requiring it
    # would crash every fresh install with "No module named 'six'".
    try:
        import six.moves  # noqa: F401
        from six.moves import _thread, range  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "six":
            raise

    import dateutil.rrule  # noqa: F401
    import dateutil.tz  # noqa: F401

    _six_preloaded = True


def preload_science_dependencies() -> None:
    """Import all ``six.moves`` consumers before PySide6 activates Shiboken."""
    global _preloaded
    if _preloaded:
        return

    preload_six_consumers()

    import matplotlib  # noqa: F401
    import matplotlib.dates  # noqa: F401
    import pandas  # noqa: F401

    _preloaded = True
