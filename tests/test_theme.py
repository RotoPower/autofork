# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
from matplotlib import font_manager

from autofork.ui.theme import COLORS, FONT_MONO, FONT_UI, build_qss, matplotlib_rc


def test_signal_blue_present():
    assert COLORS["signal_blue"] == "#2563EB"


def test_qss_is_nonempty_string_with_tokens():
    qss = build_qss()
    assert isinstance(qss, str)
    assert "#2563EB" in qss           # signal blue drives primary buttons
    assert "QPushButton" in qss


def test_matplotlib_rc_has_face_and_font():
    rc = matplotlib_rc()
    assert "axes.edgecolor" in rc
    assert "font.family" in rc


def test_theme_fonts_are_installed():
    assert font_manager.findfont(FONT_UI, fallback_to_default=False)
    assert font_manager.findfont(FONT_MONO, fallback_to_default=False)
