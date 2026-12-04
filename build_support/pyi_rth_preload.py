# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""PyInstaller runtime hook: win the import race against PySide6.

From source, ``app.py`` imports the six/dateutil chain before PySide6 so that
Shiboken's signature loader never inspects six's synthetic importer (which has
no ``_path``, and crashes ``inspect.getsource``). A frozen build cannot use
that ordering: PyInstaller runs ``pyi_rth_pyside6.py`` before the program
script, so PySide6 is already loaded by the time ``app.py`` starts and the
bootstrap crashes inside itself.

Custom runtime hooks are placed ahead of the built-in ones
(``PyiModuleGraph.analyze_runtime_hooks`` prepends them), so this runs first
and the chain is in ``sys.modules`` before Shiboken exists.

Deliberately narrow: it stops before matplotlib, which must not be imported
until ``pyi_rth_mplconfig.py`` has isolated ``MPLCONFIGDIR``.
"""
from autofork.import_bootstrap import preload_six_consumers

preload_six_consumers()
