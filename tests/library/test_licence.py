# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Apache 2.0: the licence text, the NOTICE, and a header on every source file."""
import hashlib
import subprocess

import pytest

from tests.library.blocked import REPO_ROOT

HEADER = ("# Copyright 2026 PT Rotopower", "# SPDX-License-Identifier: Apache-2.0")
# SHA-256 of https://www.apache.org/licenses/LICENSE-2.0.txt (LF line endings).
# The licence must ship unmodified; the copyright line belongs in NOTICE.
APACHE_2_0_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
SKIPPED_DIRS = {".venv", "build", "dist", "site", "runs", ".git", "__pycache__"}


def python_sources() -> list[str]:
    """Tracked .py files; every .py outside build output when git is absent."""
    try:
        listed = subprocess.run(
            ["git", "ls-files", "*.py"],
            capture_output=True, text=True, check=True, cwd=REPO_ROOT,
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        listed = []
    if listed:
        return listed
    return sorted(
        path.relative_to(REPO_ROOT).as_posix()
        for path in REPO_ROOT.rglob("*.py")
        if not SKIPPED_DIRS.intersection(path.relative_to(REPO_ROOT).parts)
        and not any(part.startswith(".") for part in path.relative_to(REPO_ROOT).parts)
    )


def test_there_are_sources_to_check():
    assert len(python_sources()) > 50


@pytest.mark.parametrize("name", python_sources())
def test_every_python_file_carries_the_spdx_header(name):
    lines = (REPO_ROOT / name).read_text(encoding="utf-8").splitlines()
    assert tuple(lines[:2]) == HEADER, name


def test_the_licence_is_the_unmodified_apache_text():
    text = (REPO_ROOT / "LICENSE").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == APACHE_2_0_SHA256


def test_the_notice_names_the_product_and_the_owner():
    notice = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert notice.splitlines()[:2] == [
        "AutoFork — Automatic Front Fork Iteration Bench",
        "Copyright 2026 PT Rotopower",
    ]
    assert "This product includes software developed at PT Rotopower." in notice


def test_packaging_declares_the_licence_and_ships_both_files():
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = "Apache-2.0"' in pyproject
    assert 'license-files = ["LICENSE", "NOTICE"]' in pyproject

    spec = (REPO_ROOT / "autofork.spec").read_text(encoding="utf-8")
    assert '("LICENSE", ".")' in spec and '("NOTICE", ".")' in spec
