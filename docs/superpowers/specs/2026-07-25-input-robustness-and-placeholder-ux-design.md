# Design — Input Robustness, Small-Grid Advisory & PLACEHOLDER UX

| | |
|---|---|
| **Status** | Draft — 2026-07-25 |
| **Type** | Polish / hardening of existing F1–F4 build (no new PRD feature) |
| **Depends on** | F1–F4 core (merged 2026-07-22), M6 Hybrid tier (merged 2026-07-24) |
| **Related** | PRD R1 (stub has no physical meaning), R2 (small grid), NFR-4 (fail-safe input) |

## 1. Goal

Harden the shipped app in three focused ways, without adding a new PRD feature:

1. **Input robustness** — reject malformed envelope/target input (blank, non-numeric,
   `nan`, `inf`) with a per-field message, so the app never trains or predicts on
   broken input (NFR-4).
2. **Small-grid advisory (R2)** — warn, non-blocking, when the envelope produces
   few matrix rows.
3. **PLACEHOLDER UX (R1)** — a permanent, unmissable marker that metrics and the
   recommendation have no physical meaning while strain is stubbed.

Non-goals: no new model tier, no hardware, no 3D, no step-badge/gating changes, no
hard row threshold, no reusable banner component.

## 2. Scope by file

| File | Change |
|---|---|
| `core/envelope.py` | Finite-value validation; `row_count()`; `LOW_ROW_ADVISORY` constant |
| `core/strain.py` | Reject non-finite (`nan`/`inf`) in `validate_target()` |
| `ui/main_window.py` | Per-field parse; call `validate()`/`validate_target()` pre-emit; amber row estimate; permanent PLACEHOLDER banner; pill wording |
| `ui/theme.py` | One amber style helper (shared by advisory + banner) |
| `tests/test_envelope.py` | Finite validation + `row_count`/advisory boundary |
| `tests/test_strain.py` | Non-finite target rejection |

## 3. Part 1 — Input robustness (NFR-4)

### 3.1 Core: finite validation

`core/envelope.py` — in `Envelope.validate()`, before the existing inc/max checks,
reject any non-finite field:

```python
import math
...
def validate(self) -> None:
    for field, value in (
        ("angle_min", self.angle_min), ("angle_max", self.angle_max),
        ("angle_inc", self.angle_inc), ("load_min", self.load_min),
        ("load_max", self.load_max), ("load_inc", self.load_inc),
    ):
        if not math.isfinite(value):
            raise EnvelopeError(field, f"{field} must be a finite number")
    # ... existing inc<=0 / hi<lo / empty-grid checks unchanged ...
```

`core/strain.py` — in `validate_target()`, after the existing Real/bool check and
before the `< 0` check, add:

```python
import math
...
if not math.isfinite(value):
    raise TargetError(gauge, f"{gauge} must be a finite number")
```

Both raise the existing typed errors carrying `.field`, so the UI's existing
`_on_failed` per-field routing (main_window.py:613) applies unchanged.

### 3.2 UI: per-field parse + pre-emit validation

`ui/main_window.py`:

- Add helper `_parse_float(text, field) -> float` that raises
  `EnvelopeError(field, "<field> must be a number")` on blank/`ValueError`. Replace
  the bare `float(...)` in `_read_envelope()` with it (field = the env key).
- In `_on_generate()`, replace the generic `try/except ValueError → QMessageBox`
  with:
  1. `envelope = self._read_envelope()` (raises `EnvelopeError` per field),
  2. `envelope.validate()` (finite/inc/max/grid),
  3. `target = self._read_target()` then `validate_target(target)` (raises
     `TargetError` per gauge),
  4. wrap all in one `except (EnvelopeError, TargetError) as exc:
     self._on_failed(str(exc), exc.field); return`.

This routes blank/`abc`/`nan`/`inf`/out-of-order input to the existing inline
per-field error label (envelope fields) or the field-tagged MessageBox (gauges),
naming the culprit (e.g. `angle_max`, `SG3`) — instead of the current generic
"Envelope and target must be numbers."

`_read_target()`: keep returning `None` for blank entries; `validate_target()`
already rejects `None` with the gauge name, so blank SG fields report correctly.

Worker-side validation is unchanged (defense in depth): `build_matrix` still runs
`validate()`/`validate_target()`, and the worker still catches typed errors.

## 4. Part 2 — Small-grid advisory (R2), non-blocking

### 4.1 Core

`core/envelope.py`:

```python
LOW_ROW_ADVISORY = 25  # rows below this are few for training; advisory only

def row_count(self) -> int:
    return len(self.axis_values("angle")) * len(self.axis_values("load"))
```

No hard threshold — Generate/Train stay enabled at any positive row count
(per decision 2026-07-25). If an extreme-small grid later makes `split_matrix`
fail, the worker's existing `failed` path reports it; the advisory only removes
the surprise.

### 4.2 UI

`_update_row_estimate()` (main_window.py:454) already computes `total`. Change the
non-zero branch to three cases:

- `total >= LOW_ROW_ADVISORY` → current blue label: `"{n_angle} × {n_load} = {total} rows"`.
- `0 < total < LOW_ROW_ADVISORY` → amber label + suffix:
  `"{n_angle} × {n_load} = {total} rows · few for training"`.
- `total == 0` → `"—"` (empty envelope; handled by Part 1 validation on Generate).

Color is set by swapping the label stylesheet between the existing
`signal_blue` and the shared amber helper (§6). Non-blocking: no button is
disabled by this state.

## 5. Part 3 — PLACEHOLDER UX (R1)

### 5.1 Permanent banner

In `_build_results_column()`, insert one `QLabel` **above the hero**, always
visible:

> ⚠ PLACEHOLDER — strain is a random stub (PRD M5). Metrics & recommendation have no physical meaning yet.

Styled with the shared amber helper (§6), word-wrapped, full width. It is static
(never hidden/toggled) so the caveat cannot be scrolled away or missed after a run.

### 5.2 Recommendation pill wording

`_on_predicted()` (main_window.py:597) — append " · placeholder" to both pill
strings:

- in-envelope: `"✓ In envelope · snapped · placeholder"`
- snapped/out: `"⚠ Snapped to envelope · placeholder"`

No other UX change. Step badges, gating, hero layout, and the existing
`card_r2` "PLACEHOLDER — no physical meaning" subtitle stay as-is.

## 6. Shared amber style

`ui/theme.py` — add one helper the advisory label and the banner both use, so
the amber treatment is defined once:

```python
def amber_style() -> str:
    return (
        "color:#B45309; background:#FFFBEB; border:1px solid #FDE68A;"
        " border-radius:8px; padding:6px 8px; font-size:11px;"
    )
```

The row-estimate label is inline (no background) — it reuses only the amber
foreground `#B45309`; the banner uses the full box. (Keep both from the same
color constant so they read as one system.)

## 7. Error handling

- All invalid input raises a typed error (`EnvelopeError`/`TargetError`) carrying
  `.field`; the UI routes it to the per-field label/dialog. No bare-`float`
  `ValueError` reaches the user as a generic message.
- Non-finite values are rejected at the core boundary, so grid/snap math never
  sees `nan`/`inf`.
- Advisory and banner are display-only; they never block or raise.

## 8. Testing

Assert-based, in the existing pytest suite (no new framework):

- `test_envelope.py`:
  - `validate()` raises `EnvelopeError` with correct `.field` for `nan`/`inf` in
    each of the six fields.
  - `row_count()` equals `len(grid())` for a known envelope.
  - boundary: an envelope yielding exactly `LOW_ROW_ADVISORY` rows is *not* flagged
    low; one yielding `LOW_ROW_ADVISORY - 1` *is* (test the pure comparison, not the
    label).
- `test_strain.py`:
  - `validate_target()` raises `TargetError` with the right gauge for `nan`/`inf`.
- Existing 42 tests stay green (no behavior removed).

UI wiring (label color, banner text, pill suffix) is verified by running the app;
the pure policy (`row_count`, finite validation) carries the automated coverage.

## 9. Out of scope / deferred

- Hard minimum row block (decided against — advisory only).
- Reusable banner/toast component (one static label suffices; YAGNI).
- Any change to step badges, gating, worker signals, model tiers, persistence,
  export, or 3D.
