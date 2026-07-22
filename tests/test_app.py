from pathlib import Path
import subprocess
import sys

import autofork.app as app_module
from autofork.app import default_run_root


def test_default_run_root_is_repository_runs_directory():
    expected_repository_root = Path(app_module.__file__).resolve().parent.parent
    assert default_run_root() == expected_repository_root / "runs"


def test_default_run_root_does_not_depend_on_cwd(tmp_path, monkeypatch):
    expected = default_run_root()
    monkeypatch.chdir(tmp_path)
    assert default_run_root() == expected


def test_app_imports_in_clean_python_process():
    result = subprocess.run(
        [sys.executable, "-c", "import autofork.app; print('APP_IMPORT_OK')"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "APP_IMPORT_OK"
