# Input Robustness, Small-Grid Advisory & PLACEHOLDER UX Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Harden the shipped AutoFork F1–F4 app: reject malformed input per-field, warn (non-blocking) on small grids, and make the PLACEHOLDER caveat permanent.

**Architecture:** Validation policy lives in the pure `core/` layer (unit-tested); the PySide6 UI consumes typed errors through the existing `_on_failed` per-field routing. Advisory and PLACEHOLDER markers are display-only Qt labels sharing one amber style.

**Tech Stack:** Python 3.12, PySide6, numpy/pandas, pytest. Poetry via `python -m poetry`.

## Global Constraints

- No new dependencies; use stdlib `math` for finite checks.
- `core/` imports NO Qt (keep it unit-testable).
- Advisory + banner are non-blocking: never disable a button, never raise.
- No hard row threshold — Generate/Train stay enabled at any positive row count.
- Existing 42 tests must stay green.
- Run tests with: `python -m poetry run pytest`
- Typed errors carry `.field` (`EnvelopeError.field` / `TargetError.field`); the UI routes on it.
- Amber color constant `#B45309` foreground; banner/advisory box `background:#FFFBEB; border:1px solid #FDE68A`.

---

### Task 1: Finite-value validation in core

**Files:**
- Modify: `autofork/core/envelope.py` (add `import math`; extend `validate()`)
- Modify: `autofork/core/strain.py` (add `import math`; extend `validate_target()`)
- Test: `tests/test_envelope.py`, `tests/test_strain.py`

**Interfaces:**
- Consumes: existing `EnvelopeError(field, message)`, `TargetError(field, message)`.
- Produces: `Envelope.validate()` raises `EnvelopeError` with `.field` set to the
  offending field name for any non-finite (`nan`/`inf`) of the six envelope fields;
  `validate_target(target)` raises `TargetError` with `.field == "SG{k+1}"` for any
  non-finite gauge value.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_envelope.py`:

```python
import math


@pytest.mark.parametrize("field", [
    "angle_min", "angle_max", "angle_inc", "load_min", "load_max", "load_inc",
])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_validate_rejects_non_finite(field, bad):
    with pytest.raises(EnvelopeError) as ei:
        make(**{field: bad}).validate()
    assert ei.value.field == field
```

Add to `tests/test_strain.py` (match its existing import style — it imports from
`autofork.core.strain`):

```python
import math

import pytest

from autofork.core.strain import TargetError, validate_target


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_validate_target_rejects_non_finite(bad):
    target = [100.0] * 10
    target[2] = bad
    with pytest.raises(TargetError) as ei:
        validate_target(target)
    assert ei.value.field == "SG3"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m poetry run pytest tests/test_envelope.py::test_validate_rejects_non_finite tests/test_strain.py::test_validate_target_rejects_non_finite -v`
Expected: FAIL — `nan`/`inf` currently pass validation (no assertion raised).

- [ ] **Step 3: Implement finite checks**

In `autofork/core/envelope.py`, add `import math` at the top (after `from __future__ import annotations`). In `validate()`, insert this loop as the FIRST thing inside the method, before the existing `for axis, lo, hi, inc ...` loop:

```python
    def validate(self) -> None:
        for field, value in (
            ("angle_min", self.angle_min), ("angle_max", self.angle_max),
            ("angle_inc", self.angle_inc), ("load_min", self.load_min),
            ("load_max", self.load_max), ("load_inc", self.load_inc),
        ):
            if not math.isfinite(value):
                raise EnvelopeError(field, f"{field} must be a finite number")
        # existing inc/max/grid checks follow unchanged
```

In `autofork/core/strain.py`, add `import math` (after `import numbers`). In `validate_target()`, inside the `for k, value in enumerate(target):` loop, after the existing Real/bool check and before the `if value < 0:` check, add:

```python
        if not math.isfinite(value):
            raise TargetError(gauge, f"{gauge} must be a finite number")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m poetry run pytest tests/test_envelope.py tests/test_strain.py -v`
Expected: PASS (new tests green, existing envelope/strain tests still green).

- [ ] **Step 5: Commit**

```bash
git add autofork/core/envelope.py autofork/core/strain.py tests/test_envelope.py tests/test_strain.py
git commit -m "feat(core): reject non-finite envelope/target values (NFR-4)"
```

---

### Task 2: `row_count()` and advisory constant in core

**Files:**
- Modify: `autofork/core/envelope.py` (add `LOW_ROW_ADVISORY`; add `row_count()`)
- Test: `tests/test_envelope.py`

**Interfaces:**
- Consumes: existing `Envelope.axis_values(kind)`.
- Produces: module constant `LOW_ROW_ADVISORY = 25`; method
  `Envelope.row_count() -> int` returning `len(angle_values) * len(load_values)`
  (equal to `len(self.grid())`).

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_envelope.py`:

```python
from autofork.core.envelope import LOW_ROW_ADVISORY


def test_row_count_matches_grid():
    env = make()
    assert env.row_count() == len(env.grid()) == 13 * 6


def test_advisory_boundary():
    # 25 rows (angle 0..24 step 1) × 1 load -> not low; 24 rows -> low.
    at_threshold = make(angle_min=0, angle_max=24, angle_inc=1,
                        load_min=0, load_max=0, load_inc=1)
    below = make(angle_min=0, angle_max=23, angle_inc=1,
                load_min=0, load_max=0, load_inc=1)
    assert at_threshold.row_count() == 25
    assert below.row_count() == 24
    assert at_threshold.row_count() >= LOW_ROW_ADVISORY
    assert below.row_count() < LOW_ROW_ADVISORY
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m poetry run pytest tests/test_envelope.py::test_row_count_matches_grid tests/test_envelope.py::test_advisory_boundary -v`
Expected: FAIL — `ImportError` on `LOW_ROW_ADVISORY` / `AttributeError` on `row_count`.

- [ ] **Step 3: Implement**

In `autofork/core/envelope.py`, add the constant at module level (after the imports, before `class EnvelopeError`):

```python
LOW_ROW_ADVISORY = 25  # rows below this are few for training; advisory only
```

Add this method to `Envelope` (e.g. after `grid()`):

```python
    def row_count(self) -> int:
        return len(self.axis_values("angle")) * len(self.axis_values("load"))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m poetry run pytest tests/test_envelope.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add autofork/core/envelope.py tests/test_envelope.py
git commit -m "feat(core): add row_count() and LOW_ROW_ADVISORY (R2)"
```

---

### Task 3: Shared amber style helper

**Files:**
- Modify: `autofork/ui/theme.py` (add `amber_style()`; add amber color to `COLORS`)

**Interfaces:**
- Produces: `COLORS["amber"] = "#B45309"`; function `amber_style() -> str`
  returning the full amber box QSS (used by the banner and — foreground only —
  the advisory label in Tasks 4 & 5).

This task has no standalone test (pure style string); it is verified by the UI
tasks that consume it. Commit it with Task 4 if preferred, or standalone here.

- [ ] **Step 1: Add the color and helper**

In `autofork/ui/theme.py`, add to the `COLORS` dict:

```python
    "amber": "#B45309",
```

Add this function after the `COLORS`/`RADIUS`/`SPACING` block (before `_first_installed_font`):

```python
def amber_style() -> str:
    """Amber advisory box — shared by the small-grid label and PLACEHOLDER banner."""
    return (
        f"color:{COLORS['amber']}; background:#FFFBEB; border:1px solid #FDE68A;"
        " border-radius:8px; padding:6px 8px; font-size:11px;"
    )
```

- [ ] **Step 2: Verify it imports**

Run: `python -m poetry run python -c "from autofork.ui.theme import amber_style, COLORS; print(COLORS['amber']); print(amber_style())"`
Expected: prints `#B45309` and the QSS string (no import error).

- [ ] **Step 3: Commit**

```bash
git add autofork/ui/theme.py
git commit -m "feat(ui): shared amber_style() token"
```

---

### Task 4: Per-field input validation in the UI

**Files:**
- Modify: `autofork/ui/main_window.py` (`_read_envelope`, `_on_generate`; add `_parse_float`; import `validate_target`, `LOW_ROW_ADVISORY` not needed here)

**Interfaces:**
- Consumes: `EnvelopeError`, `TargetError` (typed, with `.field`); `Envelope.validate()`;
  `validate_target(target)`; existing `self._on_failed(message, field)` handler.
- Produces: on any blank/non-numeric/non-finite/out-of-order input, `_on_generate`
  calls `self._on_failed(str(exc), exc.field)` and returns without emitting to the
  worker.

- [ ] **Step 1: Add imports and the `_parse_float` helper**

In `autofork/ui/main_window.py`, extend the core imports near the top:

```python
from autofork.core.envelope import Envelope, EnvelopeError
from autofork.core.strain import TargetError, validate_target
```

Add this method to `MainWindow` (near `_read_envelope`):

```python
    @staticmethod
    def _parse_float(text: str, field: str) -> float:
        text = text.strip()
        if not text:
            raise EnvelopeError(field, f"{field} must not be empty")
        try:
            return float(text)
        except ValueError:
            raise EnvelopeError(field, f"{field} must be a number")
```

- [ ] **Step 2: Route `_read_envelope` through `_parse_float`**

Replace the `val` closure in `_read_envelope` (main_window.py ~432) so each field parses with its own name:

```python
    def _read_envelope(self) -> Envelope:
        def val(name: str) -> float:
            return self._parse_float(self.env_inputs[name].text(), name)

        return Envelope(
            angle_min=val("angle_min"), angle_max=val("angle_max"), angle_inc=val("angle_inc"),
            load_min=val("load_min"), load_max=val("load_max"), load_inc=val("load_inc"),
        )
```

- [ ] **Step 3: Rewrite `_on_generate` validation**

Replace the current `try/except ValueError → QMessageBox` block at the top of `_on_generate` (main_window.py ~482) with:

```python
    def _on_generate(self) -> None:
        self.env_error_label.setVisible(False)
        try:
            envelope = self._read_envelope()
            envelope.validate()
            target = self._read_target()
            validate_target(target)
        except (EnvelopeError, TargetError) as exc:
            self._on_failed(str(exc), exc.field)
            return
        self.seed = self._read_seed()
        self._set_busy("Sweeping angle × load grid…")
        self._pending_target = target
        self.request_generate.emit(envelope, target, self.seed)
```

(Keep the rest of the method — `self.seed = ...` onward — as shown above; it is unchanged from the original after the validation block.)

- [ ] **Step 4: Manual smoke test**

Run: `python -m poetry run autofork`
Verify each of these shows a per-field error and does NOT generate a matrix:
- clear the `angle_max` field → error names `angle_max`.
- type `abc` in `load_inc` → error names `load_inc`.
- type `nan` in `angle_min` → error names `angle_min`.
- clear `SG3` (F2) → MessageBox names `SG3`.
- set `angle_max` below `angle_min` → error names `angle_max`.
Then restore valid values and confirm Generate works.

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/main_window.py
git commit -m "feat(ui): per-field validation before generate (NFR-4)"
```

---

### Task 5: Small-grid advisory label

**Files:**
- Modify: `autofork/ui/main_window.py` (`_update_row_estimate`; import `LOW_ROW_ADVISORY`, `amber_style`)

**Interfaces:**
- Consumes: `Envelope.row_count()` is available, but `_update_row_estimate` already
  computes `n_angle`/`n_load`/`total` — reuse those. `LOW_ROW_ADVISORY`, `amber_style`.
- Produces: label is blue for `total >= LOW_ROW_ADVISORY`, amber-foreground with
  `· few for training` suffix for `0 < total < LOW_ROW_ADVISORY`, `—` for `0`.
  Non-blocking (no button state change).

- [ ] **Step 1: Add imports**

In `autofork/ui/main_window.py`, extend imports:

```python
from autofork.core.envelope import Envelope, EnvelopeError, LOW_ROW_ADVISORY
from autofork.ui.theme import BADGE_STATES, COLORS, amber_style
```

- [ ] **Step 2: Update `_update_row_estimate`**

Replace the non-zero branch of `_update_row_estimate` (main_window.py ~454) so it colors by row count:

```python
    def _update_row_estimate(self) -> None:
        try:
            env = self._read_envelope()
        except (ValueError, EnvelopeError):
            self.row_estimate_label.setText("—")
            return
        n_angle = len(env.axis_values("angle"))
        n_load = len(env.axis_values("load"))
        total = n_angle * n_load
        if total == 0:
            self.row_estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
            self.row_estimate_label.setText("—")
            return
        base = f"{n_angle} × {n_load} = {total} rows"
        if total < LOW_ROW_ADVISORY:
            self.row_estimate_label.setStyleSheet(f"color:{COLORS['amber']};")
            self.row_estimate_label.setText(f"{base} · few for training")
        else:
            self.row_estimate_label.setStyleSheet(f"color:{COLORS['signal_blue']};")
            self.row_estimate_label.setText(base)
```

(Note: `_parse_float` raises `EnvelopeError`; the `except (ValueError, EnvelopeError)` catches both the bare-float legacy path and the new typed error so a half-typed field just shows `—`.)

- [ ] **Step 3: Manual smoke test**

Run: `python -m poetry run autofork`
- Default envelope (78 rows) → blue `13 × 6 = 78 rows`.
- Set angle `0/23/1`, load `0/0/1` → amber `24 × 1 = 24 rows · few for training`.
- Set angle `0/24/1`, load `0/0/1` → blue `25 × 1 = 25 rows` (no suffix).

- [ ] **Step 4: Commit**

```bash
git add autofork/ui/main_window.py
git commit -m "feat(ui): amber small-grid advisory on row estimate (R2)"
```

---

### Task 6: Permanent PLACEHOLDER banner + pill wording

**Files:**
- Modify: `autofork/ui/main_window.py` (`_build_results_column`, `_on_predicted`; uses `amber_style`)

**Interfaces:**
- Consumes: `amber_style()` (Task 3).
- Produces: a static `QLabel` above the hero, always visible; `_on_predicted` pill
  text ends in `· placeholder`.

- [ ] **Step 1: Add the banner at the top of the results column**

In `_build_results_column` (main_window.py ~305), immediately after `layout.setSpacing(16)` and before the `# --- Recommendation hero (F4) ---` block, insert:

```python
        placeholder_banner = QLabel(
            "⚠ PLACEHOLDER — strain is a random stub (PRD M5). "
            "Metrics & recommendation have no physical meaning yet."
        )
        placeholder_banner.setWordWrap(True)
        placeholder_banner.setStyleSheet(amber_style())
        layout.addWidget(placeholder_banner)
```

- [ ] **Step 2: Append `· placeholder` to the recommendation pill**

In `_on_predicted` (main_window.py ~597), change the `setText` call:

```python
        self.hero_status.setText(
            "✓ In envelope · snapped · placeholder"
            if rec.in_envelope else "⚠ Snapped to envelope · placeholder"
        )
```

- [ ] **Step 3: Manual smoke test**

Run: `python -m poetry run autofork`
- The amber PLACEHOLDER banner is visible above the recommendation hero on launch and stays visible after Generate/Train/Predict.
- After a full Generate → Train → Predict, the hero pill reads `… · placeholder`.

- [ ] **Step 4: Commit**

```bash
git add autofork/ui/main_window.py
git commit -m "feat(ui): permanent PLACEHOLDER banner + pill wording (R1)"
```

---

### Task 7: Full regression + docs note

**Files:**
- Modify: `CLAUDE.md` (Status line — note the polish pass)

- [ ] **Step 1: Run the whole suite**

Run: `python -m poetry run pytest`
Expected: all tests pass (the original 42 plus the new envelope/strain cases).

- [ ] **Step 2: Update the Status note in `CLAUDE.md`**

Append to the Status section (after the existing F1–F4 line):

```markdown
Polish pass (2026-07-25): per-field input validation incl. non-finite rejection
(NFR-4), non-blocking small-grid advisory (R2), permanent PLACEHOLDER banner (R1).
See `docs/superpowers/specs/2026-07-25-input-robustness-and-placeholder-ux-design.md`.
```

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: note input-robustness / advisory / PLACEHOLDER polish pass"
```
