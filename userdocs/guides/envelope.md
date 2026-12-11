# Envelope and snapping

An `Envelope` describes the settings a machine can take: a minimum, a maximum
and an increment, for angle and for load.

```python
import autofork

envelope = autofork.Envelope(
    angle_min=0.0, angle_max=60.0, angle_inc=5.0,   # degrees
    load_min=0.0, load_max=10.0, load_inc=2.0,      # kN
)
envelope.validate()                 # raises EnvelopeError naming the bad field
print(envelope.axis_values("angle"))    # [0.0, 5.0, 10.0, ... 60.0]
print(envelope.row_count())             # 13 angles x 6 loads = 78
```

It has two jobs.

## 1. The grid a synthetic matrix sweeps

`generate_matrix(envelope, target)` produces one row per grid point.

## 2. The settings a recommendation must respect

A model's own answer is a pair of arbitrary numbers, such as 23.7 degrees and
6.4 kN. By default `recommend` returns that regression answer **rounded to the
nearest whole number**, and uses the envelope only to say whether the answer
is reachable.

```python
rec = autofork.recommend(model, target, envelope)

rec.raw_angle, rec.raw_load     # what the model said:    23.7, 6.4
rec.angle, rec.load             # rounded:                24.0, 6.0
rec.in_envelope                 # was the raw answer inside the envelope?
```

- A half rounds up: 2.5 becomes 3.
- An answer outside the envelope is **not** pulled back. It is returned as
  predicted, with `in_envelope` `False`.

### Snapping to the grid

A machine that moves in steps of 5 degrees cannot be set to 24. Ask for the
nearest grid point with `snap=True`:

```python
rec = autofork.recommend(model, target, envelope, snap=True)
rec.angle, rec.load             # nearest grid point:     25.0, 6.0
```

- Each axis snaps to its nearest increment.
- On an exact tie between two increments, it snaps **down**, toward the
  minimum.
- An answer outside the envelope is pulled to the nearest edge, and
  `in_envelope` is `False`.

Only snap to increments the machine really has. The envelope `load_matrix`
guesses holds the spacing of the *test sweep*, and snapping to it throws away
precision for no physical reason.

## Read `in_envelope`

`in_envelope == False` means the model wanted a setting the machine cannot
reach, and the target strain is probably not reachable inside this envelope.
With `snap=True` the value returned is the closest reachable one, which is not
what the model asked for. Treat it as "no good answer here", not as a recommendation.

## The envelope is not a safety limit

Snapping keeps a recommendation on the grid you described. It knows nothing
about what is safe for the fork, the jig or the actuator. The machine or its
PLC must enforce its own limits independently. See
[Safety and data contract](../safety.md).

## Use the machine's envelope, not the data's

`matrix.envelope` from a loaded file is a description of the data: its range
is exact, its increment is estimated. For `recommend`, pass an envelope built
from what the machine can actually be set to.
