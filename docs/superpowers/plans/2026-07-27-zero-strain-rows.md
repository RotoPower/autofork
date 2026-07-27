# Zero Strain Rows Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stop `generate_strain()` from collapsing every gauge to exact zero at `load = 0`, and reject a zero gauge target at the input gate.

**Architecture:** Two independent changes inside `autofork/core/strain.py`. First, `shape` gains an angle-dependent preload floor blended in as `preload + (1 - preload) * applied` — the blend form keeps `shape` exactly `1.0` at the reference point, so the "SG_k ≈ target_k at reference load" contract survives untouched. Second, `validate_target()` tightens `value < 0` to `value <= 0`. No other module changes: `generate_strain()`'s signature is locked (SEAM #1).

**Tech Stack:** Python 3.12, numpy, pandas, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-07-27-zero-strain-rows-design.md`

## Global Constraints

- `PRELOAD_FRAC = 0.15` exactly — the value was chosen from a measured sweep; do not "tune" it.
- `PRELOAD_FRAC` is a **module constant**, never derived from the envelope. If preload scaled with the envelope, the same `(angle, load)` would give different strain depending on what the engineer typed — that breaks NFR-2 (reproducibility).
- `generate_strain(angle, load, target, rng)`'s signature is **locked** (SEAM #1). Only its body changes.
- Exactly **one** `rng.standard_normal()` draw per gauge, in the same position in the loop. Changing the draw count or order breaks seed reproducibility (NFR-2).
- `LOAD_REF` is **not** touched. Out of scope.
- The default envelope `load_min = 0` **stays**. Out of scope.
- No other refactoring in `strain.py`. Out of scope.
- NFR-4: `TargetError.field` must carry the offending gauge name (`"SG3"`, not `"target"`).

## Baseline before starting

The baseline is **269 passed** — already measured on this branch (150s). Re-run
only if you suspect the working tree has drifted.

```bash
./.venv/Scripts/python.exe -m pytest -q
```

The suite takes over two minutes. Per-file runs during the tasks are much faster;
only the final step of each task needs the whole suite.

## Correction to the spec's test table

The spec's test table lists **one** existing test that pins the old zero
behaviour. There are actually **two** — a sweep of `tests/` found a second
assertion inside a matrix-level test:

| File | What pins the old behaviour |
|---|---|
| `tests/test_strain.py:28` | `test_zero_load_gives_zero_strain` — the whole test |
| `tests/test_matrix.py:44-45` | `assert (at_zero_load == 0).all()` inside `test_strain_scales_with_load_up_to_the_reference` |

Both are handled in Task 1. Everything else in the spec is unchanged.

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `autofork/core/strain.py` | SEAM #1 — synthetic strain rosette + target validation | Modify: add `PRELOAD_FRAC`, rework `shape` in `generate_strain()`, tighten `validate_target()` |
| `tests/test_strain.py` | Unit tests for the strain seam | Modify: replace one test, add three |
| `tests/test_matrix.py` | Tests for the grid sweep | Modify: fix one assertion, add two regression tests |

No new files. No other module imports anything that changes shape here.

---

### Task 1: Preload floor at zero load

**Files:**
- Modify: `autofork/core/strain.py:1-10` (module docstring), `:20-27` (constants), `:54-70` (`generate_strain`)
- Test: `tests/test_strain.py:28-31` (replace), `tests/test_matrix.py:33-46` (fix + extend)

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces: `PRELOAD_FRAC: float = 0.15`, a new module-level constant in `autofork.core.strain`, importable by tests. `generate_strain`'s signature is unchanged: `generate_strain(angle: float, load: float, target: list[float], rng: np.random.Generator) -> list[float]`.

- [ ] **Step 1: Replace the test that pins zero-at-zero-load**

In `tests/test_strain.py`, delete `test_zero_load_gives_zero_strain` (lines 28-31) entirely and put this in its place:

```python
def test_zero_load_is_nonzero_and_angle_dependent():
    """Preload: the fork's own weight and the fixture strain the structure even
    with the actuator at zero, and how much depends on inclination -- so load=0
    rows stay informative instead of collapsing to one identical zero vector."""
    target = [100.0] * 10
    at_30 = generate_strain(30, 0.0, target, np.random.default_rng(1))
    at_90 = generate_strain(90, 0.0, target, np.random.default_rng(1))
    assert all(v > 0.0 for v in at_30)
    assert any(abs(a - b) > 1e-6 for a, b in zip(at_30, at_90))
```

- [ ] **Step 2: Add the clamp-guard test**

Append to `tests/test_strain.py`:

```python
def test_preload_keeps_shape_positive():
    """max(0.0, ...) in generate_strain must stay a numerical guard against an
    absurd noise draw, never a structural clamp. shape >= preload > 0 always."""
    target = [100.0] * 10
    rng = np.random.default_rng(11)
    for angle in range(0, 360, 15):
        for load in (0.0, 10.0, 50.0, 100.0):
            readings = generate_strain(angle, load, target, rng)
            assert all(v > 0.0 for v in readings), f"clamped at angle={angle} load={load}"
```

- [ ] **Step 3: Run the strain tests to verify they fail**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_strain.py -q
```

Expected: 2 failures. `test_zero_load_is_nonzero_and_angle_dependent` fails on
`assert all(v > 0.0 for v in at_30)` because every reading is exactly `0.0`.
`test_preload_keeps_shape_positive` fails the same way at `load=0.0`.

- [ ] **Step 4: Add the PRELOAD_FRAC constant**

In `autofork/core/strain.py`, immediately after the `NOISE_FRAC` line (currently line 23), insert:

```python
# Static residual with the actuator at zero: the fork's own weight and the fixture
# clamping still strain the structure, and how much depends on inclination. This is
# what keeps load = 0 rows non-zero AND angle-bearing rather than one identical
# zero vector repeated per angle.
PRELOAD_FRAC = 0.15
```

- [ ] **Step 5: Rework `shape` in `generate_strain`**

Replace the body of the `for k in range(N_GAUGES):` loop (currently lines 61-69) with:

```python
    for k in range(N_GAUGES):
        bend = GAUGE_BEND[k]
        swing = math.sin(theta + GAUGE_PHASE[k])
        # Preload blends in rather than adding on top, so shape is still exactly
        # 1.0 at the reference point (load_ratio == 1, swing == 1) and the
        # SG_k ~= target_k contract holds. It carries `swing`, the same per-gauge
        # phase term that encodes angle, so a zero-load row still identifies angle.
        preload = PRELOAD_FRAC * (1.0 + 0.5 * swing)
        applied = (1.0 - bend) * load_ratio + bend * load_ratio * swing
        shape = preload + (1.0 - preload) * applied
        noise = 1.0 + NOISE_FRAC * float(rng.standard_normal())
        # max() is a numerical floor for an absurd noise draw, not a structural
        # clamp: shape >= preload >= 0.075 > 0 for every angle and load.
        readings.append(max(0.0, float(target[k] * shape * noise)))
```

Note the `noise` line stays exactly where it was — one draw per gauge, same
position — so seeded runs still reproduce (NFR-2).

- [ ] **Step 6: Update the module docstring**

In `autofork/core/strain.py`, the module docstring currently ends with a sentence
about `(angle, load)` being recoverable. Add one sentence after it:

```
Readings never fall to zero: a small angle-dependent preload represents the fork's
own weight in the fixture, so even a zero-load node identifies its angle.
```

- [ ] **Step 7: Run the strain tests to verify they pass**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_strain.py -q
```

Expected: all pass. In particular `test_reading_reaches_target_at_reference_load`
must **still** pass unchanged — it asserts `90.0 < out[0] < 110.0` and the blend
form puts it at ~104. If it fails, the blend was written as plain addition
(`preload + applied`) instead of `preload + (1.0 - preload) * applied`.

- [ ] **Step 8: Fix the second test that pins zero-at-zero-load**

In `tests/test_matrix.py`, inside `test_strain_scales_with_load_up_to_the_reference`, replace lines 44-45:

```python
    at_zero_load = df[df["load"] == 0][SG_COLUMNS].to_numpy()
    assert (at_zero_load == 0).all()
```

with:

```python
    at_zero_load = df[df["load"] == 0][SG_COLUMNS].to_numpy()
    assert (at_zero_load > 0).all()
```

Also update that test's docstring, which currently claims a node at twice the
reference load reads about twice the target. With the blend that node now reads
about 1.8x the target, because preload eats into the applied term. Replace the
docstring with:

```python
    """Readings are non-negative and scale with load / LOAD_REF, not capped at the
    target: a node at twice the reference load reads a bit under twice the target,
    since the preload blend takes a slice of the applied term.
    """
```

- [ ] **Step 9: Add the two matrix-level regression tests**

Append to `tests/test_matrix.py`:

```python
def full_env():
    """The default envelope from the UI -- 13 angles x 6 loads = 78 rows."""
    return Envelope(angle_min=30, angle_max=150, angle_inc=10,
                    load_min=0, load_max=100, load_inc=20)


def test_matrix_has_no_all_zero_rows():
    """Regression: load = 0 used to collapse every gauge to exact zero, giving
    13 of 78 rows with SG1..SG10 all zero."""
    df = build_matrix(full_env(), [100.0] * 10, seed=42)
    sg = df[SG_COLUMNS].to_numpy()
    assert not (sg == 0).all(axis=1).any()


def test_zero_load_rows_differ_per_angle():
    """Regression: the 13 load = 0 rows shared ONE feature vector but carried 13
    different angle labels -- mutually contradictory training data."""
    df = build_matrix(full_env(), [100.0] * 10, seed=42)
    at_zero = df[df["load"] == 0][SG_COLUMNS].round(6).drop_duplicates()
    assert len(at_zero) == 13
```

- [ ] **Step 10: Run the matrix tests to verify they pass**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_matrix.py -q
```

Expected: all pass, including `test_same_seed_reproduces_matrix` (the noise draw
order did not change) and `test_strain_scales_with_load_up_to_the_reference`
(the ceiling assertion has headroom — readings got smaller, not larger).

- [ ] **Step 11: Run the full suite**

```bash
./.venv/Scripts/python.exe -m pytest -q
```

Expected: 272 passed. The baseline is 269 (measured, 150s); Task 1 adds three
tests — `test_preload_keeps_shape_positive`, `test_matrix_has_no_all_zero_rows`,
`test_zero_load_rows_differ_per_angle` — while
`test_zero_load_is_nonzero_and_angle_dependent` replaces a test in place and
`full_env()` is a helper, not a test. Takes over two minutes. If anything outside `test_strain.py` / `test_matrix.py` fails, stop
and report it rather than adjusting the failing test — nothing else should depend
on zero-load readings.

- [ ] **Step 12: Commit**

```bash
git add autofork/core/strain.py tests/test_strain.py tests/test_matrix.py
git commit -m "fix(strain): preload floor so load=0 rows are non-zero and angle-bearing"
```

---

### Task 2: Reject a zero gauge target

**Files:**
- Modify: `autofork/core/strain.py:50-51` (inside `validate_target`)
- Test: `tests/test_strain.py` (append one test)

**Interfaces:**
- Consumes: `TargetError(field, message)` from `autofork.core.strain` — already exists, unchanged.
- Produces: no new symbols. `validate_target(target: list[float]) -> None` now raises `TargetError` for `0` as well as for negatives.

Background: `target[k]` is the per-gauge scale factor in `generate_strain`, so a
target of `0` produces a **column** of zeros across every row — the same visual
symptom as Task 1's zero rows, but a different cause. A gauge target of zero has
no meaning as a scale factor.

A sweep of `tests/` and `autofork/` confirmed **no** existing test or code path
constructs a target containing `0`, so this tightening breaks nothing.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_strain.py`:

```python
def test_validate_target_rejects_zero():
    """target[k] is a per-gauge scale factor; 0 yields an all-zero SG_k column."""
    bad = [100.0] * 10
    bad[2] = 0.0
    with pytest.raises(TargetError) as ei:
        validate_target(bad)
    assert ei.value.field == "SG3"
```

- [ ] **Step 2: Run it to verify it fails**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_strain.py::test_validate_target_rejects_zero -q
```

Expected: FAIL — `DID NOT RAISE <class 'autofork.core.strain.TargetError'>`.

- [ ] **Step 3: Tighten the check**

In `autofork/core/strain.py`, replace lines 50-51:

```python
        if value < 0:
            raise TargetError(gauge, f"{gauge} must be >= 0")
```

with:

```python
        if value <= 0:
            raise TargetError(gauge, f"{gauge} must be > 0")
```

No UI change is needed: the F2 panel already highlights the offending field from
`exc.field`.

- [ ] **Step 4: Run the strain tests to verify they pass**

```bash
./.venv/Scripts/python.exe -m pytest tests/test_strain.py -q
```

Expected: all pass. `test_validate_target_rejects_negative_with_gauge_name` must
still pass — it uses `-5.0`, which `value <= 0` also rejects, with the same
`field == "SG7"`.

- [ ] **Step 5: Run the full suite**

```bash
./.venv/Scripts/python.exe -m pytest -q
```

Expected: 273 passed (272 after Task 1, plus this one).

- [ ] **Step 6: Commit**

```bash
git add autofork/core/strain.py tests/test_strain.py
git commit -m "fix(strain): reject a zero gauge target, which yields an all-zero column"
```

---

## Verification after both tasks

Confirm the spec's expected outcome with a real measurement rather than trusting
the tests alone. Run:

```bash
./.venv/Scripts/python.exe -c "from autofork.core.envelope import Envelope; from autofork.core.matrix import build_matrix, SG_COLUMNS; df = build_matrix(Envelope(30,150,10,0,100,20), [100.0]*10, 42); sg = df[SG_COLUMNS].to_numpy(); print('all-zero rows:', int((sg==0).all(axis=1).sum())); print('unique X at load=0:', len(df[df['load']==0][SG_COLUMNS].round(6).drop_duplicates()))"
```

Expected output:

```
all-zero rows: 0
unique X at load=0: 13
```

Then update `CLAUDE.md`'s Status section with a short paragraph noting the
preload floor, and commit that separately.
