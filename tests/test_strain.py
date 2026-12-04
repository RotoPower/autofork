# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
import math

import numpy as np
import pytest
from autofork.core.strain import (
    GAUGE_BEND,
    GAUGE_PHASE,
    LOAD_REF,
    N_GAUGES,
    TargetError,
    generate_strain,
    validate_target,
)


def test_n_gauges_is_ten():
    assert N_GAUGES == 10


def test_generate_returns_ten_non_negative_values():
    target = [float(k + 1) * 10 for k in range(10)]
    rng = np.random.default_rng(42)
    out = generate_strain(90, 50, target, rng)
    assert len(out) == 10
    assert all(v >= 0.0 for v in out)


def test_zero_load_is_nonzero_and_angle_dependent():
    """Preload: the fork's own weight and the fixture strain the structure even
    with the actuator at zero, and how much depends on inclination -- so load=0
    rows stay informative instead of collapsing to one identical zero vector."""
    target = [100.0] * 10
    at_30 = generate_strain(30, 0.0, target, np.random.default_rng(1))
    at_90 = generate_strain(90, 0.0, target, np.random.default_rng(1))
    assert all(v > 0.0 for v in at_30)
    assert any(abs(a - b) > 1e-6 for a, b in zip(at_30, at_90))


def test_preload_keeps_shape_positive():
    """max(0.0, ...) in generate_strain must stay a numerical guard against an
    absurd noise draw, never a structural clamp. shape >= preload > 0 always."""
    target = [100.0] * 10
    rng = np.random.default_rng(11)
    for angle in range(0, 360, 15):
        for load in (0.0, 10.0, 50.0, 100.0):
            readings = generate_strain(angle, load, target, rng)
            assert all(v > 0.0 for v in readings), f"clamped at angle={angle} load={load}"


def test_angle_changes_the_reading():
    target = [100.0] * 10
    a = generate_strain(0, 5.0, target, np.random.default_rng(1))
    b = generate_strain(45, 5.0, target, np.random.default_rng(1))
    assert any(abs(x - y) > 1e-6 for x, y in zip(a, b))


def test_load_changes_the_reading():
    target = [100.0] * 10
    a = generate_strain(30, 2.0, target, np.random.default_rng(1))
    b = generate_strain(30, 8.0, target, np.random.default_rng(1))
    assert any(abs(x - y) > 1e-6 for x, y in zip(a, b))


def test_gauges_respond_differently_to_angle():
    """Distinct phases are what make angle recoverable from the pattern."""
    target = [100.0] * 10
    rng = np.random.default_rng(0)
    at_0 = generate_strain(0, 5.0, target, rng)
    at_60 = generate_strain(60, 5.0, target, rng)
    deltas = [b - a for a, b in zip(at_0, at_60)]
    assert max(deltas) - min(deltas) > 1.0


def test_gauge_constants_keep_readings_positive():
    assert len(GAUGE_BEND) == 10 and len(GAUGE_PHASE) == 10
    assert all(0.0 < b < 0.5 for b in GAUGE_BEND)
    assert LOAD_REF > 0.0


def test_reading_reaches_target_at_reference_load():
    """shape_k == 1 when l == 1 and sin(theta + phi_k) == 1, so SG_k ~= target_k."""
    target = [100.0] * 10
    k = 0
    angle = math.degrees(math.pi / 2 - GAUGE_PHASE[k])
    out = generate_strain(angle, LOAD_REF, target, np.random.default_rng(3))
    assert 90.0 < out[k] < 110.0


def test_same_seed_reproduces_output():
    target = [100.0] * 10
    a = generate_strain(90, 50, target, np.random.default_rng(7))
    b = generate_strain(90, 50, target, np.random.default_rng(7))
    assert a == b


def test_validate_target_rejects_wrong_length():
    with pytest.raises(TargetError) as ei:
        validate_target([1.0] * 9)
    assert ei.value.field == "SG10"


def test_validate_target_rejects_negative_with_gauge_name():
    bad = [1.0] * 10
    bad[6] = -5.0
    with pytest.raises(TargetError) as ei:
        validate_target(bad)
    assert ei.value.field == "SG7"


def test_validate_target_rejects_zero():
    """target[k] is a per-gauge scale factor; 0 yields an all-zero SG_k column."""
    bad = [100.0] * 10
    bad[2] = 0.0
    with pytest.raises(TargetError) as ei:
        validate_target(bad)
    assert ei.value.field == "SG3"


def test_validate_target_rejects_non_numeric():
    bad = [1.0] * 10
    bad[0] = None
    with pytest.raises(TargetError) as ei:
        validate_target(bad)
    assert ei.value.field == "SG1"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_validate_target_rejects_non_finite(bad):
    target = [100.0] * 10
    target[2] = bad
    with pytest.raises(TargetError) as ei:
        validate_target(target)
    assert ei.value.field == "SG3"
