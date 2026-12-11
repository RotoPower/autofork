# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""F3.5 + F4 — predict from the target vector, snap and envelope-check."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from autofork.core.envelope import Envelope
from autofork.core.matrix import SG_COLUMNS, feature_columns


@dataclass
class Recommendation:
    """The machine setting recommended for one target strain vector.

    Attributes:
        angle: Recommended angle in degrees: the model's prediction rounded
            to the nearest whole number, or snapped to the envelope grid when
            snapping was asked for.
        load: Recommended load in kN, rounded or snapped the same way.
        raw_angle: The model's prediction, untouched.
        raw_load: The model's prediction, untouched.
        in_envelope: Whether the raw prediction lay inside the envelope.
        synthetic: True when the model was trained on synthetic strain, so the
            recommendation describes the generator's formula, not a real fork.
        out_of_range: Names of the strain columns ("SG3", "la3_min") whose
            target value lies outside the range that column covered in the
            training data. The
            model is extrapolating on those gauges; the values are still
            returned, never silently replaced.
    """

    angle: float
    load: float
    raw_angle: float
    raw_load: float
    in_envelope: bool
    synthetic: bool = False
    out_of_range: list[str] = field(default_factory=list)


def round_half_up(value: float) -> float:
    """Nearest whole number, a half going up (2.5 -> 3, -2.5 -> -2).

    Python's `round` sends a half to the even neighbour (2.5 -> 2), which reads
    as an error on a bench sheet.
    """
    return float(np.floor(value + 0.5))


def feature_range_of(df) -> dict[str, list[float]]:
    """Per-column [min, max] of a matrix: what its model can interpolate over.

    Keyed in the matrix's own column order, which is the order a model trained
    on it reads its inputs in.
    """
    return {
        name: [float(df[name].min()), float(df[name].max())]
        for name in feature_columns(df)
    }


def out_of_range_gauges(
    target: list[float],
    feature_range: dict[str, list[float]] | None,
    names: list[str] | None = None,
) -> list[str]:
    """Columns whose target value falls outside its training [min, max].

    `names` is the model's column order; without it the range's own keys are
    used when they account for every target value, else SG1..SG10.
    """
    if not feature_range:
        return []
    if names is None:
        names = (list(feature_range) if len(feature_range) == len(target)
                 else SG_COLUMNS)
    flagged = []
    for name, value in zip(names, target):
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
    names: list[str] | None = None,
    snap: bool = True,
) -> Recommendation:
    """Predict, then make the answer a setting.

    `snap=True` (the desktop app) moves it to the nearest envelope grid point.
    `snap=False` (the library's default) keeps the regression and rounds it to
    the nearest whole number -- the envelope then only answers `in_envelope`,
    and an answer outside it is returned as predicted, not pulled to the edge.
    """
    x = np.asarray([target], dtype=float)
    pred = np.atleast_2d(model.predict(x))
    raw_angle = float(pred[0, 0])
    raw_load = float(pred[0, 1])
    in_env = envelope.contains(raw_angle, raw_load)
    if snap:
        angle, load = envelope.snap(raw_angle, raw_load)
    else:
        angle, load = round_half_up(raw_angle), round_half_up(raw_load)
    return Recommendation(
        angle=angle,
        load=load,
        raw_angle=raw_angle,
        raw_load=raw_load,
        in_envelope=in_env,
        synthetic=synthetic,
        out_of_range=out_of_range_gauges(target, feature_range, names),
    )
