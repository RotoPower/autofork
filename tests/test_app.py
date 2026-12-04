# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys

import autofork.app as app_module
from autofork.app import default_run_root, user_data_root


def test_default_run_root_is_repository_runs_directory():
    expected_repository_root = Path(app_module.__file__).resolve().parent.parent
    assert default_run_root() == expected_repository_root / "runs"


def test_default_run_root_does_not_depend_on_cwd(tmp_path, monkeypatch):
    expected = default_run_root()
    monkeypatch.chdir(tmp_path)
    assert default_run_root() == expected


def test_frozen_run_root_leaves_the_read_only_bundle(tmp_path, monkeypatch):
    """A PyInstaller build cannot write beside its own executable."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    root = default_run_root()

    assert root == user_data_root() / "runs"
    bundle_dir = Path(app_module.__file__).resolve().parent.parent
    assert bundle_dir not in root.parents


def test_user_data_root_is_per_user_and_named(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))

    assert user_data_root().name == "AutoFork"
    assert user_data_root().parent == tmp_path or sys.platform == "darwin"


def test_app_imports_in_clean_python_process():
    result = subprocess.run(
        [sys.executable, "-c", "import autofork.app; print('APP_IMPORT_OK')"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "APP_IMPORT_OK"


def test_six_preload_alone_survives_pyside6_loading_first():
    """The narrow preload is what the packaged app's runtime hook can do.

    A frozen build cannot import matplotlib and pandas ahead of PySide6 —
    PyInstaller's mplconfig hook has to run before matplotlib. So the
    pre-PySide6 half must be sufficient on its own: everything after it is
    imported once Shiboken is already installed. Narrow it further and the
    packaged app crashes on launch with `'_SixMetaPathImporter' object has no
    attribute '_path'`, which no other test would catch.
    """
    script = (
        "from autofork.import_bootstrap import preload_six_consumers\n"
        "preload_six_consumers()\n"
        "import PySide6.QtWidgets\n"
        "import dateutil.rrule, dateutil.tz\n"
        "import matplotlib.dates, matplotlib.backends.backend_qtagg\n"
        "import pandas\n"
        "print('PRELOAD_OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("PRELOAD_OK")


def test_preload_repeated_after_pyside6_is_a_no_op():
    """The packaged app preloads twice — hook first, then app.py.

    Shiboken wraps ``__import__``, so it re-inspects six's synthetic importer
    every time the ``from six.moves import ...`` statement runs, cached or
    not. Without the idempotence guard the second call crashes the app on
    launch; this is that exact sequence.
    """
    script = (
        "from autofork.import_bootstrap import"
        " preload_six_consumers, preload_science_dependencies\n"
        "preload_six_consumers()\n"          # build_support/pyi_rth_preload.py
        "import PySide6.QtWidgets\n"         # pyi_rth_pyside6.py
        "preload_science_dependencies()\n"   # autofork/app.py
        "print('REPEAT_OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("REPEAT_OK")


def test_spec_registers_the_preload_runtime_hook():
    """Dropping the hook from the spec breaks only the packaged app."""
    spec = (Path(app_module.__file__).resolve().parent.parent / "autofork.spec").read_text(
        encoding="utf-8"
    )

    assert "runtime_hooks=[\"build_support/pyi_rth_preload.py\"]" in spec
