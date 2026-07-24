"""F3.2 — strain generator (SEAM #1).

Currently a random stub: per gauge k, a value in [0, target[k]]. This is the
single place real bench measurements will replace the stub later (PRD M5).
Nothing else in F3 changes when this function's body is swapped.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

N_GAUGES = 10


class TargetError(ValueError):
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
        if value < 0:
            raise TargetError(gauge, f"{gauge} must be >= 0")


def generate_strain(
    angle: float, load: float, target: list[float], rng: np.random.Generator
) -> list[float]:
    """Return SG1..SG10 for one (angle, load) node. STUB: uniform [0, target[k]]."""
    return [float(rng.uniform(0.0, target[k])) for k in range(N_GAUGES)]
