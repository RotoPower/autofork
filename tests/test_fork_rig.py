# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Tests for the 3D front fork rig view (replaces the matrix cloud)."""
import math

import numpy as np
import pytest
from autofork.core.envelope import Envelope
from autofork.core.recommend import Recommendation
from autofork.ui.widgets.fork_rig_3d import PIVOT, ForkRig3D, build_rig


def _env(load_min=0.0, load_max=100.0):
    return Envelope(
        angle_min=30.0, angle_max=90.0, angle_inc=5.0,
        load_min=load_min, load_max=load_max, load_inc=10.0,
    )


def _rec(angle=45.0, load=40.0):
    return Recommendation(
        angle=angle, load=load, raw_angle=angle, raw_load=load, in_envelope=True,
    )


def _part(parts, name):
    for part_name, faces, _color in parts:
        if part_name == name:
            return faces
    raise AssertionError(f"part {name!r} not in rig")


def _vertices(faces):
    return np.concatenate([np.asarray(f, dtype=float) for f in faces])


# ---- pure geometry -------------------------------------------------------

def test_build_rig_names_six_parts():
    names = [name for name, _faces, _color in build_rig(30.0, 0.0)]
    assert names == ["bed", "pedestal", "portal", "fork", "barrel", "rod"]


@pytest.mark.parametrize("alpha", [0.0, 15.0, 32.5, 60.0])
def test_fork_lies_on_the_arm_axis_at_alpha(alpha):
    # The fork tube + crown are symmetric about the arm axis, so the mean of
    # their vertices sits on the axis exactly: atan2 back to the pivot is α.
    verts = _vertices(_part(build_rig(alpha, 0.0), "fork"))
    mean = verts.mean(axis=0)
    measured = math.degrees(math.atan2(PIVOT[2] - mean[2], PIVOT[0] - mean[0]))
    assert measured == pytest.approx(alpha, abs=0.5)


@pytest.mark.parametrize("alpha", [0.0, 32.5, 60.0])
def test_actuator_extends_opposite_the_fork(alpha):
    verts = _vertices(_part(build_rig(alpha, 0.5), "rod"))
    mean = verts.mean(axis=0)
    measured = math.degrees(math.atan2(mean[2] - PIVOT[2], mean[0] - PIVOT[0]))
    assert measured == pytest.approx(alpha, abs=0.5)


def test_rod_length_is_monotonic_in_stroke():
    alpha = 30.0
    u = np.array([math.cos(math.radians(alpha)), 0.0, math.sin(math.radians(alpha))])
    reach = []
    for frac in (0.0, 0.5, 1.0):
        verts = _vertices(_part(build_rig(alpha, frac), "rod"))
        reach.append(float(((verts - PIVOT) @ u).max()))
    assert reach[0] < reach[1] < reach[2]


# ---- widget --------------------------------------------------------------

def test_hidden_widget_does_not_render(qtbot):
    w = ForkRig3D()
    qtbot.addWidget(w)
    w.set_envelope(_env())
    assert len(w.ax.collections) == 0


def test_envelope_alone_renders_neutral_pose_with_note(qtbot):
    w = ForkRig3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    w.set_envelope(_env())
    assert len(w.ax.collections) == len(build_rig(0.0, 0.0))
    texts = [t.get_text() for t in w.ax.texts]
    assert any("α" in t for t in texts)          # the neutral pose is labelled
    assert not any("kN" in t for t in texts)     # but claims no load
    assert not w.note.isHidden()
    assert "Run Predict" in w.note.text()


def test_recommendation_poses_the_rig_and_labels_load(qtbot):
    w = ForkRig3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    w.set_envelope(_env())
    w.set_recommendation(_rec(angle=45.0, load=40.0))
    texts = [t.get_text() for t in w.ax.texts]
    assert any("α = 45" in t for t in texts)
    assert any("40 kN" in t for t in texts)
    assert w.note.isHidden()


def test_zero_load_max_does_not_divide(qtbot):
    w = ForkRig3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    w.set_envelope(_env(load_min=0.0, load_max=0.0))
    w.set_recommendation(_rec(angle=30.0, load=0.0))  # frac guard, no crash
    assert len(w.ax.collections) == len(build_rig(0.0, 0.0))


def test_camera_preset_changes_the_view(qtbot):
    w = ForkRig3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    w.set_envelope(_env())
    before = (w.ax.elev, w.ax.azim)
    w.camera_combo.setCurrentIndex(w.camera_combo.findText("Top"))
    assert (w.ax.elev, w.ax.azim) != before


def test_clear_empties_the_axes(qtbot):
    w = ForkRig3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    w.set_envelope(_env())
    w.set_recommendation(_rec())
    w.clear()
    assert len(w.ax.collections) == 0
    assert w.note.isHidden()
