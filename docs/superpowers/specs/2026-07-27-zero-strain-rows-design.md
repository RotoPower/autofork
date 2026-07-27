# Design — All-zero strain rows in the generated matrix

**Date:** 2026-07-27
**Status:** Approved for planning
**PRD refs:** F3.2 (strain generation, SEAM #1), F3.1/F3.3 (matrix sweep), NFR-2
(reproducibility), NFR-4 (input validation).

## The defect

With the default envelope, `build_matrix()` produces 78 rows of which **13 have
SG1–SG10 identically zero** — one per angle, all at `load = 0`:

```
rows: 78, all-zero rows: 13
index  angle  load
    0     30     0
    6     40     0
   12     50     0
  ...
   72    150     0
```

### Root cause

In `core/strain.generate_strain()` every term of `shape` carries `load_ratio`,
and the noise is multiplicative:

```python
load_ratio = load / LOAD_REF                                   # load = 0  ->  0
shape = (1 - bend) * load_ratio + bend * load_ratio * sin(...)  #           ->  0
noise = 1.0 + NOISE_FRAC * rng.standard_normal()                # multiplicative
readings.append(max(0.0, target[k] * shape * noise))            # 0 * anything = 0
```

At `load = 0` the whole row collapses to exact zero, and the multiplicative noise
cannot lift it. The default envelope ships with `load_min = 0`, so an engineer
sees this without changing anything. The behaviour is currently pinned by
`tests/test_strain.py::test_zero_load_gives_zero_strain`.

### Why it is more than a cosmetic blemish

Those 13 rows share one identical feature vector (all zeros) but carry 13
different labels (angle 30…150). That is mutually contradictory training data:
the regressor is asked to map one input to thirteen outputs. Measured on the
default envelope with the placeholder tier:

| | all-zero rows | unique X at `load = 0` | MAE angle @`load>0` | R² angle |
|---|---|---|---|---|
| current | 13 / 78 | **1 / 13** | 5.61° | 0.81 |

### Secondary cause — zero columns

`validate_target()` accepts `0`, and `target[k]` is the per-gauge scale factor.
A target of `SG_k = 0` therefore yields a **column** of zeros across every row —
a different symptom (column, not row) with the same appearance in the table.

## Decisions

1. **`load = 0` gets an angle-dependent baseline preload**, not merely a noise
   floor. A noise floor would make the rows non-zero but keep them uninformative,
   leaving the contradictory-label defect intact.
2. **`validate_target()` rejects `0`** — a gauge target of zero has no meaning as
   a scale factor.
3. **Preload amplitude = 0.15** of target at the reference point.

### Rejected alternatives

| Option | Why not |
|---|---|
| Additive noise floor only | Rows become random rather than informative; contradictory labels remain |
| Drop `load = 0` from the grid | Zero load is a legitimate bench setting; silently discarding data is worse than fixing the physics |
| Keep zeros, flag them in the table | Leaves the training defect in place |
| Preload 0.30 | Best metrics (R² angle 0.94) but indefensible as a *residual* — reads as a number chosen for the metric |
| Preload 0.05 | Removes the structural defect but the signal stays unlearnable (MAE @`load=0` unchanged at ~31°) |

## Change 1 — preload floor in `core/strain.py`

New constant:

```python
# Static residual with the actuator at zero: the fork's own weight and the fixture
# clamping still strain the structure, and how much depends on inclination.
PRELOAD_FRAC = 0.15
```

`shape` changes from a pure product to a **blend**:

```python
swing   = math.sin(theta + GAUGE_PHASE[k])
preload = PRELOAD_FRAC * (1.0 + 0.5 * swing)          # in [0.075, 0.225]
applied = (1.0 - bend) * load_ratio + bend * load_ratio * swing
shape   = preload + (1.0 - preload) * applied
```

Three properties drive this form, each verified numerically:

- **`preload` is strictly positive** at every angle (minimum 0.075), so the
  minimum `shape` across the whole sweep is 0.025 > 0. `max(0.0, …)` therefore
  stays a pure numerical guard against an extreme noise draw rather than becoming
  a structural clamp — a property the module already documents.
- **Blend, not addition.** `preload + (1 - preload) * applied` keeps the
  reference point exact: at `load_ratio = 1, swing = 1` we get `applied = 1`, so
  `shape = preload + (1 - preload) = 1.0` precisely. The contract "SG_k ≈ target_k
  at reference load" survives untouched and
  `test_reading_reaches_target_at_reference_load` passes unchanged. Plain
  addition would push the reference reading to ~112 and force that test to be
  weakened.
- **`preload` carries `swing`** — the same per-gauge phase term that encodes
  angle. This is what keeps `load = 0` rows informative rather than merely
  non-zero.

`generate_strain()` remains one pure function with its signature locked. SEAM #1
does not move; no other module needs to know.

### Preload must be a fixed constant

`PRELOAD_FRAC` is a module constant, never derived from the envelope. If the
preload scaled with the envelope, the same `(angle, load)` would produce
different strain depending on what the engineer typed, breaking NFR-2.

## Change 2 — `validate_target()` rejects zero

One line in `core/strain.py`: `value < 0` becomes `value <= 0`, message
`"SG3 must be > 0"`. This closes the zero-column cause at the input gate,
consistent with NFR-4: the offending field travels on `TargetError.field`, and
the app never trains on broken input. The F2 panel already highlights the field
from `exc.field`, so no UI change is needed.

No existing test or code path constructs a target containing `0` (verified), so
this tightening breaks nothing.

## Change 3 — tests

| Test | Action |
|---|---|
| `test_zero_load_gives_zero_strain` | **Replaced** by `test_zero_load_is_nonzero_and_angle_dependent` — every reading > 0, and two different angles give different patterns |
| `test_preload_keeps_shape_positive` | New — sweep the whole grid, assert no reading reaches the clamp |
| `test_matrix_has_no_all_zero_rows` | New — matrix level, envelope with `load_min = 0` |
| `test_zero_load_rows_differ_per_angle` | New — all 13 `load = 0` rows are distinct (regression test for the identical-X defect) |
| `test_validate_target_rejects_zero` | New — asserts `field == "SG3"` |

Existing tests that pass unchanged: `test_reading_reaches_target_at_reference_load`,
`test_gauge_constants_keep_readings_positive`, `test_same_seed_reproduces_output`
(the noise draw order is unchanged — still one draw per gauge), and every other
target-validation test.

## Expected outcome

| | all-zero rows | unique X at `load = 0` | MAE angle @`load>0` | R² angle |
|---|---|---|---|---|
| before | 13 / 78 | 1 / 13 | 5.61° | 0.81 |
| after | **0 / 78** | **13 / 13** | **3.53°** | **0.86** |

### Known limitation

Angle at `load = 0` remains hard to recover (MAE ~28°). The 15% preload signal is
still small next to readings at 100 kN. The matrix is correct and the model
improves, but predictions on zero-load rows specifically should not be trusted.
Closing that gap requires changing `LOAD_REF`, which is deliberately out of scope.

## Out of scope

- **`LOAD_REF` is untouched.** It is the underlying reason a small preload gets
  swamped (10 kN reference against a 0–100 kN envelope), but changing it rescales
  every reading in every stored run.
- **The default `load_min = 0` stays.** After this fix, zero load is a valid and
  informative test point, so there is no reason to hide it.
- No other refactoring in `strain.py`.
