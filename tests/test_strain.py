import math

import numpy as np
import pytest
from autofork.core.strain import generate_strain, validate_target, TargetError, N_GAUGES


def test_n_gauges_is_ten():
    assert N_GAUGES == 10


def test_generate_returns_ten_values_in_range():
    target = [float(k + 1) * 10 for k in range(10)]
    rng = np.random.default_rng(42)
    out = generate_strain(90, 50, target, rng)
    assert len(out) == 10
    for k in range(10):
        assert 0.0 <= out[k] <= target[k]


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
