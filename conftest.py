"""Pytest bootstrap.

Import heavy third-party libraries (pandas -> dateutil -> six.moves, and
matplotlib) BEFORE pytest-qt imports PySide6. PySide6's shiboken signature
loader installs an import hook that crashes when it later inspects the
``six.moves`` lazy meta-path importer ("'_SixMetaPathImporter' object has no
attribute '_path'"). Pre-importing resolves those modules first so the hook
never inspects them.
"""
import six.moves  # noqa: F401  (resolve the lazy importer before the Qt hook)
import dateutil.tz  # noqa: F401
import pandas  # noqa: F401
import matplotlib  # noqa: F401
