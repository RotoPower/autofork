"""Pytest bootstrap — preload science imports before pytest-qt loads PySide6.

The production bootstrap is deliberately shared here so tests exercise the same
order-sensitive dependency setup as ``python -m autofork``. PySide6's Shiboken
signature hook otherwise crashes when pandas/dateutil later imports the
synthetic ``six.moves`` module.
"""
from autofork.import_bootstrap import preload_science_dependencies

preload_science_dependencies()

# Load the Qt matplotlib backend only after every six.moves consumer is ready.
import matplotlib  # noqa: E402

matplotlib.use("QtAgg")
import matplotlib.backends.backend_qtagg  # noqa: F401,E402
