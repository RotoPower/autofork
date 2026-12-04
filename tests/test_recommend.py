# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
import numpy as np
from autofork.core.envelope import Envelope
from autofork.core.recommend import recommend, Recommendation


class StubModel:
    def __init__(self, out):
        self._out = np.array([out], dtype=float)
    def fit(self, X, y):
        pass
    def predict(self, X):
        return self._out


def env():
    return Envelope(angle_min=30, angle_max=150, angle_inc=10,
                   load_min=0, load_max=100, load_inc=20)


def test_in_envelope_prediction_is_snapped():
    model = StubModel([63.0, 51.0])
    rec = recommend(model, [100.0] * 10, env())
    assert isinstance(rec, Recommendation)
    assert (rec.raw_angle, rec.raw_load) == (63.0, 51.0)
    assert (rec.angle, rec.load) == (60.0, 60.0)
    assert rec.in_envelope is True


def test_out_of_envelope_flagged():
    model = StubModel([200.0, 51.0])
    rec = recommend(model, [100.0] * 10, env())
    assert rec.in_envelope is False
    # still snapped to nearest achievable value (clamped by axis values)
    assert rec.angle == 150.0
