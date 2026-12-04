# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Release hygiene: the deprecation helper, the version, and the changelog."""
import re
import warnings

import pytest

import autofork
from autofork.api import deprecated
from tests.library.blocked import REPO_ROOT


def pyproject_version() -> str:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "([^"]+)"', text, flags=re.MULTILINE).group(1)


def test_a_deprecated_function_warns_and_still_runs():
    @deprecated(since="0.3", removed_in="0.4", instead="autofork.train")
    def fit(x, scale=1):
        """Old name."""
        return x * scale

    with pytest.warns(DeprecationWarning) as caught:
        assert fit(3, scale=2) == 6
    message = str(caught[0].message)
    assert "0.3" in message and "0.4" in message and "autofork.train" in message
    # The warning must point at the caller, the line that has to change.
    assert caught[0].filename == __file__
    assert fit.__name__ == "fit" and fit.__doc__ == "Old name."


def test_removal_needs_at_least_one_minor_version_of_warning():
    with pytest.raises(ValueError):
        deprecated(since="0.3", removed_in="0.3")
    with pytest.raises(ValueError):
        deprecated(since="0.10", removed_in="0.9")
    deprecated(since="0.9", removed_in="0.10")  # numeric, not string, order


def test_nothing_public_is_deprecated_yet():
    """Importing and listing the public API emits no DeprecationWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for name in autofork.__all__:
            getattr(autofork, name)


def test_the_version_is_still_zero_point_x():
    assert pyproject_version().startswith("0.")


def test_the_changelog_has_an_entry_for_the_version_and_the_policy():
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## {pyproject_version()}" in changelog
    assert "## Deprecation policy" in changelog
    assert "at least one minor version" in changelog
