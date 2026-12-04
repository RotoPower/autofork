# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""The published Quickstart runs as written, on the core install alone.

A Quickstart that has drifted from the code is worse than none: it is the
first thing a new user copies. Every ``python`` block of the page is executed
in order, in one namespace, in an empty directory, with the optional extras
blocked — which is what the page promises.
"""
import re

import pytest

from tests.library.blocked import REPO_ROOT, run_blocked

USERDOCS = REPO_ROOT / "userdocs"
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)


def python_blocks(page: str) -> list[str]:
    return PYTHON_BLOCK.findall((USERDOCS / page).read_text(encoding="utf-8"))


def test_the_quickstart_has_code_to_run():
    """Guards the test below: zero blocks would execute nothing and pass."""
    assert len(python_blocks("quickstart.md")) >= 5


def test_the_quickstart_runs_as_written(tmp_path):
    code = (
        "import os, warnings\n"
        f"os.chdir({str(tmp_path)!r})\n"
        # The page trains on a stand-in file it writes itself; a warning about
        # anything else is a defect in the page.
        "warnings.simplefilter('error')\n"
        "warnings.filterwarnings('ignore', category=DeprecationWarning)\n"
        + "\n".join(python_blocks("quickstart.md"))
        + "\nprint('QUICKSTART_OK')\n"
    )

    result = run_blocked(code)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("QUICKSTART_OK")


@pytest.mark.parametrize(
    "page",
    sorted(path.relative_to(USERDOCS).as_posix() for path in USERDOCS.rglob("*.md")),
)
def test_every_python_block_in_the_docs_compiles(page):
    """The guides are not executed (they need files and extras), but a block
    that does not even parse is a typo a reader will copy."""
    for number, block in enumerate(python_blocks(page), start=1):
        compile(block, f"{page} block {number}", "exec")


def test_the_safety_page_keeps_its_required_statements():
    text = (USERDOCS / "safety.md").read_text(encoding="utf-8").lower()
    for phrase in (
        "advisory",
        "plc must enforce its own limits",
        "same physical gauge positions",
        "microstrain",
        "kn",
        "degrees",
        "one model per fork type and jig setup",
        ".joblib is pickle",
        "trusted",
    ):
        assert phrase in text, phrase


def test_the_limitations_page_keeps_its_required_statements():
    text = (USERDOCS / "limitations.md").read_text(encoding="utf-8").lower()
    for phrase in (
        "synthetic",
        "m5",
        "three times",
        "physical gauge order",
    ):
        assert phrase in text, phrase
