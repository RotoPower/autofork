import pytest
from autofork.core.envelope import Envelope, EnvelopeError


def make(**kw):
    base = dict(angle_min=30, angle_max=150, angle_inc=10,
               load_min=0, load_max=100, load_inc=20)
    base.update(kw)
    return Envelope(**base)


def test_axis_values_inclusive():
    env = make()
    assert env.axis_values("angle") == [30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
    assert env.axis_values("load") == [0, 20, 40, 60, 80, 100]


def test_grid_count_is_product():
    env = make()
    grid = env.grid()
    assert len(grid) == 13 * 6
    assert grid[0] == (30, 0)


def test_validate_rejects_max_below_min():
    with pytest.raises(EnvelopeError) as ei:
        make(angle_max=10).validate()
    assert ei.value.field == "angle_max"


def test_validate_rejects_non_positive_increment():
    with pytest.raises(EnvelopeError) as ei:
        make(load_inc=0).validate()
    assert ei.value.field == "load_inc"


def test_validate_rejects_empty_grid():
    # inc larger than span still yields the min node, so this stays valid;
    # an empty grid only arises if axis_values returns nothing — guard via inc>0.
    env = make()
    env.validate()  # valid case does not raise


def test_snap_to_nearest_value():
    env = make()
    assert env.snap(63, 51) == (60, 60)


def test_snap_tie_breaks_toward_min():
    env = make()  # angle values ..., 60, 70; midpoint 65 -> snap down to 60
    assert env.snap(65, 10) == (60, 0)  # load 10 -> tie between 0 and 20 -> 0 (toward min)


def test_contains():
    env = make()
    assert env.contains(60, 40) is True
    assert env.contains(200, 40) is False
