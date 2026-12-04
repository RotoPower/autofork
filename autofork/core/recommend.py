# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""F3.5 + F4 — predict from the target vector, snap and envelope-check."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from autofork.core.envelope import Envelope
from autofork.core.matrix import SG_COLUMNS


@dataclass
class Recommendation:
    """The machine setting recommended for one target strain vector.

    Attributes:
        angle: Recommended angle in degrees, snapped to the envelope grid.
        load: Recommended load in kN, snapped to the envelope grid.
        raw_angle: The model's prediction before snapping.
        raw_load: The model's prediction before snapping.
        in_envelope: Whether the raw prediction lay inside the envelope.
        synthetic: True when the model was trained on synthetic strain, so the
            recommendation describes the generator's formula, not a real fork.
        out_of_range: Names of the gauges ("SG3") whose target value lies
            outside the range that gauge covered in the training data. The
            model is extrapolating on those gauges; the snapped values are
            still returned, never silently replaced.
    """

    angle: float
    load: float
    raw_angle: float
    raw_load: float
    in_envelope: bool
    synthetic: bool = False
    out_of_range: list[str] = field(default_factory=list)


def feature_range_of(df) -> dict[str, list[float]]:
    """Per-gauge [min, max] of a matrix: what its model can interpolate over."""
    return {
        name: [float(df[name].min()), float(df[name].max())]
        for name in SG_COLUMNS
    }


def out_of_range_gauges(
    target: list[float], feature_range: dict[str, list[float]] | None
) -> list[str]:
    """Gauges whose target value falls outside its training [min, max]."""
    if not feature_range:
        return []
    flagged = []
    for name, value in zip(SG_COLUMNS, target):
        bounds = feature_range.get(name)
        if bounds is None:
            continue
        low, high = bounds
        if not (low <= float(value) <= high):
            flagged.append(name)
    return flagged


def recommend(
    model,
    target: list[float],
    envelope: Envelope,
    *,
    synthetic: bool = False,
    feature_range: dict[str, list[float]] | None = None,
) -> Recommendation:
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
        synthetic=synthetic,
        out_of_range=out_of_range_gauges(target, feature_range),
    )
