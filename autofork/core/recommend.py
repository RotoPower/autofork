"""F3.5 + F4 — predict from the target vector, snap and envelope-check."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autofork.core.envelope import Envelope


@dataclass
class Recommendation:
    angle: float
    load: float
    raw_angle: float
    raw_load: float
    in_envelope: bool


def recommend(model, target: list[float], envelope: Envelope) -> Recommendation:
    x = np.asarray([target], dtype=float)
    pred = np.atleast_2d(model.predict(x))
    raw_angle = float(pred[0, 0])
    raw_load = float(pred[0, 1])
    in_env = envelope.contains(raw_angle, raw_load)
    angle, load = envelope.snap(raw_angle, raw_load)
    return Recommendation(
        angle=angle,
        load=load,
        raw_angle=raw_angle,
        raw_load=raw_load,
        in_envelope=in_env,
    )
