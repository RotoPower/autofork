# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""F1 — bench envelope: validation, grid enumeration, snap-to-increment."""
from __future__ import annotations

import math
from dataclasses import dataclass

from autofork.core.errors import AutoForkError

LOW_ROW_ADVISORY = 25  # rows below this are few for training; advisory only


class EnvelopeError(AutoForkError, ValueError):
    """Validation error carrying the offending field name (NFR-4)."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


def parse_envelope_value(text: str, field: str) -> float:
    """Parse one envelope form field, naming the field on failure (NFR-4)."""
    text = text.strip()
    if not text:
        raise EnvelopeError(field, f"{field} must not be empty")
    try:
        return float(text)
    except ValueError:
        raise EnvelopeError(field, f"{field} must be a number") from None


@dataclass(frozen=True)
class Envelope:
    angle_min: float
    angle_max: float
    angle_inc: float
    load_min: float
    load_max: float
    load_inc: float

    def validate(self) -> None:
        for field, value in (
            ("angle_min", self.angle_min), ("angle_max", self.angle_max),
            ("angle_inc", self.angle_inc), ("load_min", self.load_min),
            ("load_max", self.load_max), ("load_inc", self.load_inc),
        ):
            if not math.isfinite(value):
                raise EnvelopeError(field, f"{field} must be a finite number")
        for axis, lo, hi, inc in (
            ("angle", self.angle_min, self.angle_max, self.angle_inc),
            ("load", self.load_min, self.load_max, self.load_inc),
        ):
            if inc <= 0:
                raise EnvelopeError(f"{axis}_inc", f"{axis} increment must be > 0")
            if hi < lo:
                raise EnvelopeError(f"{axis}_max", f"{axis} max must be >= {axis} min")
        if not self.grid():
            raise EnvelopeError("angle_min", "envelope produces an empty grid")

    def axis_values(self, kind: str) -> list[float]:
        if kind == "angle":
            lo, hi, inc = self.angle_min, self.angle_max, self.angle_inc
        elif kind == "load":
            lo, hi, inc = self.load_min, self.load_max, self.load_inc
        else:
            raise ValueError(f"unknown axis kind: {kind}")
        if inc <= 0 or hi < lo:
            return []
        values: list[float] = []
        v = lo
        # Guard against float drift: stop when strictly past hi + tiny epsilon.
        eps = inc * 1e-9
        while v <= hi + eps:
            values.append(round(v, 9))
            v += inc
        return values

    def grid(self) -> list[tuple[float, float]]:
        angles = self.axis_values("angle")
        loads = self.axis_values("load")
        return [(a, l) for a in angles for l in loads]

    def row_count(self) -> int:
        return len(self.axis_values("angle")) * len(self.axis_values("load"))

    def _snap_axis(self, value: float, kind: str) -> float:
        values = self.axis_values(kind)
        if not values:
            return value
        # Nearest; on tie choose the smaller (toward min).
        best = values[0]
        best_dist = abs(value - best)
        for candidate in values[1:]:
            dist = abs(value - candidate)
            if dist < best_dist:
                best, best_dist = candidate, dist
        return best

    def snap(self, angle: float, load: float) -> tuple[float, float]:
        return self._snap_axis(angle, "angle"), self._snap_axis(load, "load")

    def contains(self, angle: float, load: float) -> bool:
        return (
            self.angle_min <= angle <= self.angle_max
            and self.load_min <= load <= self.load_max
        )
