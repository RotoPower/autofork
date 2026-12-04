# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""3D front fork rig posed at the recommendation — PRD section 10 / M6.

Replaces the matrix cloud scatter. The scene is a parametric schematic of the
test bench (bed, pedestal, portal, fork specimen, actuator) built from boxes
and cylinders — no CAD asset, no new dependency. The fork/actuator arm rotates
to the recommended angle α; the actuator rod length maps the recommended load
onto 0..load_max. `build_rig()` is the seam where a real CAD mesh would land.

The geometry layer (constants, `_box`, `_cylinder`, `_rotate_y`, `build_rig`)
is pure Python/numpy — testable without rendering.
"""
from __future__ import annotations

import math

import matplotlib
import numpy as np

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from autofork.ui.theme import COLORS, matplotlib_rc

# ---- geometry (pure — no Qt) --------------------------------------------

# Schematic units, not millimetres. The arm group (fork, barrel, rod) is built
# in local coordinates along +X from the origin, rotated once about Y by α,
# then translated to PIVOT — the trunnion in the portal's head beam.
PIVOT = np.array([0.3, 0.0, 2.3])
ROD_MIN = 0.45     # rod length at zero load — the neutral pose
ROD_TRAVEL = 0.95  # additional length at load_max
_BARREL_END = 2.0  # where the rod emerges, along the arm axis from the pivot

_BODY, _BODY_TOP = COLORS["instrument_gray"], "#94A3B8"
_BED, _BED_TOP = "#CBD5E1", "#E2E8F0"
_FORK, _FORK_TOP = COLORS["deep_slate"], "#334155"
_BARREL = COLORS["signal_blue"]
_ROD, _ROD_TOP = "#93C5FD", "#BFDBFE"
_EDGE = "#334155"
_REFLINE = "#DC2626"


def _box(center, size) -> list[np.ndarray]:
    """Axis-aligned box as 6 quads, ordered [bottom, top, -y, +y, -x, +x]."""
    cx, cy, cz = center
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
    x0, x1, y0, y1, z0, z1 = cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz
    quads = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],  # bottom
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],  # top
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],  # -y
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],  # +y
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],  # -x
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],  # +x
    ]
    return [np.array(q, dtype=float) for q in quads]


def _shade6(base: str, top: str) -> list[str]:
    """Face colors matching `_box` order — a lighter top fakes overhead light."""
    return [base, top, base, base, base, base]


def _cylinder(p0, p1, r: float, n: int = 14) -> list[np.ndarray]:
    """Cylinder from p0 to p1 as n side quads plus two end-cap fans.

    Cap fans use degenerate quads (the center repeated), which keeps every
    face a quad for one Poly3DCollection. Ring and center vertices all sit
    symmetrically about the axis, so the mean of all vertices stays ON the
    axis — the property the pose tests measure.
    """
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    axis = p1 - p0
    axis_u = axis / np.linalg.norm(axis)
    # Any perpendicular basis: pick the world axis least aligned with `axis_u`.
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis_u[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b1 = np.cross(axis_u, helper)
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(axis_u, b1)
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    ring = (np.outer(np.cos(theta), b1) + np.outer(np.sin(theta), b2)) * r
    r0, r1 = p0 + ring, p1 + ring
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append(np.array([r0[i], r0[j], r1[j], r1[i]]))
        faces.append(np.array([p0, r0[i], r0[j], p0]))  # cap fan at p0
        faces.append(np.array([p1, r1[i], r1[j], p1]))  # cap fan at p1
    return faces


def _rotate_y(faces: list[np.ndarray], deg: float) -> list[np.ndarray]:
    """Rotate about the Y axis through the origin; +X goes to (cos α, 0, sin α)."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    m = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return [f @ m.T for f in faces]


def _translate(faces: list[np.ndarray], vec) -> list[np.ndarray]:
    return [f + np.asarray(vec, dtype=float) for f in faces]


def build_rig(alpha_deg: float, stroke_frac: float) -> list[tuple[str, list[np.ndarray], list[str]]]:
    """The whole machine as (name, quad faces, per-face colors) parts.

    X runs along the bed (pedestal at -X, as in the reference photo), Z up.
    The fork extends along -arm-axis, the actuator along +arm-axis; the rod
    grows with `stroke_frac` (0..1 over the envelope's 0..load_max).
    """
    parts: list[tuple[str, list[np.ndarray], list[str]]] = []

    bed = _box((-0.2, 0.0, -0.11), (8.6, 2.2, 0.22))
    parts.append(("bed", bed, _shade6(_BED, _BED_TOP)))

    # Close enough that the fork tip hovers near its top at typical α (30–45°);
    # a static support cannot track the tip across the whole sweep.
    pedestal = _box((-2.7, 0.0, 0.09), (1.2, 0.9, 0.18)) + _box((-2.7, 0.0, 0.64), (0.55, 0.65, 0.92))
    parts.append(("pedestal", pedestal, _shade6(_BODY, _BODY_TOP) * 2))

    portal = (
        _box((-0.25, 0.0, 1.05), (0.38, 0.85, 2.1))
        + _box((0.85, 0.0, 1.05), (0.38, 0.85, 2.1))
        + _box((0.3, 0.0, 2.25), (1.9, 0.95, 0.3))
        + _box((0.3, 0.0, 0.16), (2.1, 1.05, 0.32))
    )
    parts.append(("portal", portal, _shade6(_BODY, _BODY_TOP) * 4))

    # Arm group — local frame, +X toward the actuator, origin at the pivot.
    # Fork reach (2.30) equals the pivot height, so a vertical arm grazes the
    # bed instead of sinking through it.
    fork = _cylinder((-0.25, 0.0, 0.0), (-1.95, 0.0, 0.0), 0.11) + _box(
        (-2.12, 0.0, 0.0), (0.36, 0.36, 0.36)
    )
    barrel = _cylinder((0.3, 0.0, 0.0), (_BARREL_END, 0.0, 0.0), 0.21)
    rod_end = _BARREL_END + ROD_MIN + stroke_frac * ROD_TRAVEL
    rod = _cylinder((_BARREL_END, 0.0, 0.0), (rod_end, 0.0, 0.0), 0.085) + _box(
        (rod_end + 0.13, 0.0, 0.0), (0.26, 0.26, 0.26)
    )
    for name, faces, colors in (
        ("fork", fork, [_FORK] * (len(fork) - 6) + _shade6(_FORK, _FORK_TOP)),
        ("barrel", barrel, [_BARREL] * len(barrel)),
        ("rod", rod, [_ROD] * (len(rod) - 6) + _shade6(_ROD, _ROD_TOP)),
    ):
        parts.append((name, _translate(_rotate_y(faces, alpha_deg), PIVOT), colors))
    return parts


# ---- widget --------------------------------------------------------------

_CAMERAS = {
    "Isometric": (18.0, -60.0),
    "Side (α view)": (0.0, -90.0),
    "Top": (89.0, -90.0),
}


class ForkRig3D(QWidget):
    """The rig scene. Renders only while visible and with an envelope stored."""

    def __init__(self) -> None:
        super().__init__()
        matplotlib.rcParams.update(matplotlib_rc())
        self._env = None
        self._rec = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.camera_combo = QComboBox()
        for name in _CAMERAS:
            self.camera_combo.addItem(name)
        self.camera_combo.currentIndexChanged.connect(self._on_camera)
        layout.addWidget(self.camera_combo)

        self._fig = Figure(figsize=(6, 4.5), tight_layout=True)
        self._canvas = FigureCanvasQTAgg(self._fig)
        layout.addWidget(self._canvas)
        self._ax = self._fig.add_subplot(111, projection="3d")

        self.note = QLabel("Run Predict to see the recommended pose")
        self.note.setObjectName("Eyebrow")
        self.note.setVisible(False)
        layout.addWidget(self.note)

    @property
    def ax(self):
        return self._ax

    def set_envelope(self, env) -> None:
        self._env = env
        self.render_if_needed()

    def set_recommendation(self, rec) -> None:
        self._rec = rec
        self.render_if_needed()

    def render_if_needed(self) -> None:
        if self.isVisible() and self._env is not None:
            self._render()

    def clear(self) -> None:
        self._env = None
        self._rec = None
        self._ax.clear()
        self.note.setVisible(False)
        self._canvas.draw()

    # ---- internals ------------------------------------------------------

    def _on_camera(self, *_args) -> None:
        elev, azim = _CAMERAS[self.camera_combo.currentText()]
        self._ax.view_init(elev=elev, azim=azim)
        self._canvas.draw()

    def _render(self, *_args) -> None:
        if self._env is None:
            return
        if self._rec is not None:
            alpha, load = self._rec.angle, self._rec.load
            # Against 0..load_max, not min..max: mapped from the minimum, a
            # recommendation at exactly load_min would pose an unloaded machine.
            frac = load / self._env.load_max if self._env.load_max > 0 else 0.0
            frac = min(max(frac, 0.0), 1.0)
        else:
            alpha, load, frac = self._env.angle_min, None, 0.0
        self.note.setVisible(self._rec is None)

        ax = self._ax
        ax.clear()
        elev, azim = _CAMERAS[self.camera_combo.currentText()]
        ax.view_init(elev=elev, azim=azim)

        parts = build_rig(alpha, frac)
        for _name, faces, colors in parts:
            ax.add_collection3d(
                # Alpha on the edges softens the radial cap-fan spokes the
                # cylinders would otherwise show on their end faces.
                Poly3DCollection(faces, facecolors=colors, edgecolors=(0.2, 0.25, 0.33, 0.35), linewidths=0.3)
            )

        # Annotations — what makes the pose readable as numbers, not a guess.
        # All on a plane in front of the machine (y = -0.6): inside the body's
        # y-extent the depth sort buries the arc behind the nearest faces.
        ann_y = -0.6
        ax.plot(
            [-4.3, 3.9], [ann_y, ann_y], [PIVOT[2], PIVOT[2]],
            linestyle="--", color=_REFLINE, linewidth=1.2,
        )
        theta = np.radians(np.linspace(0.0, alpha, 32))
        ax.plot(
            PIVOT[0] + 1.15 * np.cos(theta), np.full_like(theta, ann_y), PIVOT[2] + 1.15 * np.sin(theta),
            color=COLORS["deep_slate"], linewidth=1.4,
        )
        mid = math.radians(alpha / 2)
        ax.text(
            PIVOT[0] + 1.8 * math.cos(mid), ann_y, PIVOT[2] + 1.8 * math.sin(mid),
            f"α = {alpha:g}°", color=COLORS["deep_slate"], fontsize=11,
        )
        if load is not None:
            # The label is what keeps the rod length from being read as a
            # displacement value — stroke is not force on a real machine. It
            # sits past the rod tip, along the axis: beyond the tip is free
            # space at every α, where a perpendicular offset collides with the
            # barrel once the arm steepens.
            a = math.radians(alpha)
            u = np.array([math.cos(a), 0.0, math.sin(a)])
            pos = PIVOT + (_BARREL_END + ROD_MIN + frac * ROD_TRAVEL + 0.9) * u
            ax.text(pos[0], ann_y, pos[2], f"{load:g} kN", color=_BARREL, fontsize=11, ha="center")

        verts = np.concatenate([f for _n, faces, _c in parts for f in faces])
        lo, hi = verts.min(axis=0) - 0.25, verts.max(axis=0) + 0.25
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(tuple(hi - lo))  # without it the machine stretches and α reads wrong
        ax.set_axis_off()
        self._canvas.draw()


class ForkRigDialog(QDialog):
    """Non-blocking window hosting the 3D fork rig.

    Created once by MainWindow and shown/raised on demand — state is pushed
    into `self.rig` whenever an envelope/recommendation lands, and the
    deferred render fires on show (ForkRig3D only renders while visible).
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AutoFork — 3D Front Fork")
        self.resize(760, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(14)

        # No PLACEHOLDER badge or spec-reference subtitle: the UI copy cleanup
        # (2026-08-10) removed that vocabulary from every window; the α and kN
        # labels inside the scene say what the pose is.
        title = QLabel("3D FRONT FORK")
        title.setObjectName("Eyebrow")
        layout.addWidget(title)

        self.rig = ForkRig3D()
        layout.addWidget(self.rig, 1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        close_row.addWidget(close_btn)
        layout.addLayout(close_row)

    def showEvent(self, event) -> None:  # noqa: N802 — Qt override
        super().showEvent(event)
        self.rig.render_if_needed()
