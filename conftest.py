"""Pytest bootstrap — order-sensitive imports.

PySide6's shiboken signature loader installs an import hook that inspects every
subsequently-imported module. It crashes ("'_SixMetaPathImporter' object has no
attribute '_path'") when it inspects a module imported via ``from six.moves
import …`` — because ``six.moves`` is a synthetic meta-path importer, not a real
module.

``matplotlib.dates`` imports ``dateutil.rrule``, which does ``from six.moves
import _thread, range``. If that runs *after* the Qt backend has pulled in
PySide6, the hook is active and collection crashes.

Fix: resolve every ``six.moves`` consumer BEFORE importing anything that loads
PySide6 (the matplotlib Qt backend, pytest-qt). Import order below is deliberate.
"""
# 1. Fully resolve the six.moves lazy importer and its submodules first.
import six.moves  # noqa: F401
from six.moves import _thread, range  # noqa: F401

# 2. dateutil consumers of six.moves (rrule is the one matplotlib.dates pulls in).
import dateutil.tz  # noqa: F401
import dateutil.rrule  # noqa: F401

# 3. pandas (also pulls dateutil) and matplotlib core + dates.
import pandas  # noqa: F401
import matplotlib  # noqa: F401

matplotlib.use("QtAgg")
import matplotlib.dates  # noqa: F401,E402

# 4. Only now load the Qt backend (imports PySide6 and installs the hook) — every
#    six.moves import above has already executed.
import matplotlib.backends.backend_qtagg  # noqa: F401,E402
