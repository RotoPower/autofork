# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""The app carries the Rotopower mark: a packaged .ico plus bootstrap wiring."""
import ctypes
import sys
from pathlib import Path

import pytest

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QWidget

import autofork
from autofork.app import ICON_PATH, apply_app_icon, refresh_taskbar_icon


def test_icon_file_ships_inside_the_package():
    assert ICON_PATH.exists()
    assert ICON_PATH.suffix == ".ico"
    # Inside the package, so __file__-relative resolution survives any cwd.
    assert Path(autofork.__file__).resolve().parent in ICON_PATH.resolve().parents


def test_apply_app_icon_sets_a_multi_size_window_icon(qapp):
    apply_app_icon(qapp)
    icon = qapp.windowIcon()
    assert not icon.isNull()
    sizes = icon.availableSizes()
    # The .ico must carry small and large renditions: 16 px for the title
    # bar, 128+ for the taskbar/alt-tab, or Windows scales one blurrily.
    assert len(sizes) >= 3
    assert any(s.width() <= 32 for s in sizes)
    assert any(s.width() >= 128 for s in sizes)


def test_refresh_taskbar_icon_reapplies_after_the_button_exists(qtbot):
    # A slow start lets Windows settle the taskbar button on a generic
    # placeholder before our window appears; it never re-reads the window
    # icon on its own, so the icon has to be sent a second time.
    window = QWidget()
    qtbot.addWidget(window)
    window.setWindowIcon(QIcon())
    assert window.windowIcon().isNull()

    refresh_taskbar_icon(window)

    qtbot.waitUntil(lambda: not window.windowIcon().isNull(), timeout=5000)


@pytest.mark.skipif(sys.platform != "win32", reason="AppUserModelID is a Windows shell concept")
def test_apply_app_icon_registers_the_taskbar_identity(qapp):
    # Without an explicit AppUserModelID the taskbar groups the app under
    # python.exe and shows the Python icon instead of the window's.
    apply_app_icon(qapp)
    buf = ctypes.c_wchar_p()
    res = ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID(ctypes.byref(buf))
    assert res == 0
    value = buf.value
    ctypes.windll.ole32.CoTaskMemFree(buf)
    assert value == "Rotopower.AutoFork"
