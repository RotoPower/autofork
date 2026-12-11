# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""F3.2 — strain generator (SEAM #1).

A synthetic strain rosette: the 10 gauges sit at different positions around the
tube, so each has its own axial sensitivity, bending sensitivity, and angular
phase. This is invented physics, not bench data — everything downstream stays
labelled PLACEHOLDER — but unlike the previous uniform-random stub it makes
(angle, load) recoverable from the gauge pattern, so a regressor can converge.
Readings never fall to zero: a small angle-dependent preload represents the fork's
own weight in the fixture, so even a zero-load node identifies its angle.
This is the single place real bench measurements replace the stub (PRD M5).
Nothing else in F3 changes when this function's body is swapped.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

from autofork.core.errors import AutoForkError

N_GAUGES = 10

# Reference load at which a gauge reads its target value (l == 1).
LOAD_REF = 10.0
# Multiplicative measurement noise, 2 %.
NOISE_FRAC = 0.02
# Static residual with the actuator at zero: the fork's own weight and the fixture
# clamping still strain the structure, and how much depends on inclination. This is
# what keeps load = 0 rows non-zero AND angle-bearing rather than one identical
# zero vector repeated per angle.
PRELOAD_FRAC = 0.15
# Per-gauge bending share. All < 0.5, which keeps shape_k > 0 without clamping.
GAUGE_BEND = tuple(0.15 + 0.30 * k / (N_GAUGES - 1) for k in range(N_GAUGES))
# Per-gauge angular position around the tube.
GAUGE_PHASE = tuple(2.0 * math.pi * k / N_GAUGES for k in range(N_GAUGES))


class TargetError(AutoForkError, ValueError):
    """Target-vector validation error carrying the offending gauge (NFR-4)."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


def validate_target(target: list[float]) -> None:
    if target is None or len(target) != N_GAUGES:
        raise TargetError(
            f"SG{N_GAUGES}",
            f"target must have exactly {N_GAUGES} values (SG1..SG{N_GAUGES})",
        )
    for k, value in enumerate(target):
        gauge = f"SG{k + 1}"
        if value is None or isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TargetError(gauge, f"{gauge} must be a number")
        if not math.isfinite(value):
            raise TargetError(gauge, f"{gauge} must be a finite number")
        if value <= 0:
            raise TargetError(gauge, f"{gauge} must be > 0")


def validate_reading(values, names: list[str]) -> None:
    """Check a measured strain vector against the columns a model was trained on.

    The counterpart of `validate_target` for bench data: one finite number per
    column, and nothing about its sign. A measured reading is a cycle's maximum
    or minimum, and a minimum is routinely negative -- positivity is a property
    of the synthetic generator's inputs, not of strain.
    """
    if values is None or len(values) != len(names):
        got = "none" if values is None else str(len(values))
        raise TargetError(
            names[-1] if names else "target",
            f"target must have exactly {len(names)} values "
            f"({names[0]}..{names[-1]}), got {got}" if names
            else "the model records no strain columns",
        )
    for name, value in zip(names, values):
        if value is None or isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TargetError(name, f"{name} must be a number")
        if not math.isfinite(value):
            raise TargetError(name, f"{name} must be a finite number")


def generate_strain(
    angle: float, load: float, target: list[float], rng: np.random.Generator
) -> list[float]:
    """Return SG1..SG10 for one (angle, load) node. STUB: synthetic rosette."""
    load_ratio = load / LOAD_REF
    theta = math.radians(angle)
    readings: list[float] = []
    for k in range(N_GAUGES):
        bend = GAUGE_BEND[k]
        swing = math.sin(theta + GAUGE_PHASE[k])
        # Preload blends in rather than adding on top, so shape is still exactly
        # 1.0 at the reference point (load_ratio == 1, swing == 1) and the
        # SG_k ~= target_k contract holds. It carries `swing`, the same per-gauge
        # phase term that encodes angle, so a zero-load row still identifies angle.
        preload = PRELOAD_FRAC * (1.0 + 0.5 * swing)
        applied = (1.0 - bend) * load_ratio + bend * load_ratio * swing
        shape = preload + (1.0 - preload) * applied
        noise = 1.0 + NOISE_FRAC * float(rng.standard_normal())
        # max() is a numerical floor for an absurd noise draw, not a structural
        # clamp: shape >= preload >= 0.075 > 0 for every angle and load.
        readings.append(max(0.0, float(target[k] * shape * noise)))
    return readings
