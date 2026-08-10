# Design — 3D Front Fork Rig View (replaces the Matrix Cloud)

**Date:** 2026-08-10
**Status:** Approved (brainstormed with the engineer; implementation inline)
**PRD refs:** section 10 (3D Visualization — Recommendation), M6.
**Supersedes:** the *view* of `2026-07-25-3d-matrix-cloud-design.md` — the window,
its wiring pattern, and its tests carry over; the scatter content does not.

## Goal

Replace the 3D matrix cloud (angle × load × strain scatter) with a **3D schematic
of the test rig itself**, posed at the recommendation: the fork/actuator arm
rotated to the recommended angle α against a horizontal reference line, with the
actuator stroke reflecting the recommended load. The message changes from "where
the recommendation sits in the swept grid" to **"this is how the machine should
be set"** — matching the engineer's reference image of the bench.

Decisions from brainstorming:

- **Content:** rig pose at the recommendation (not a strain map on a fork mesh —
  PRD section 10 row B stays deferred; no CAD asset exists).
- **Placement:** total replacement — `matrix_cloud_3d.py` is deleted, not kept
  alongside. One 3D window, same button slot on the results column.
- **Geometry source:** parametric schematic built from boxes and cylinders in
  code. Zero new dependencies, exact α, silhouette *resembling* the machine; a
  real CAD mesh can replace `build_rig()` later through that one seam.
- **Load display:** actuator stroke — the rod extends with load. Stroke is
  displacement, not force, on a real machine, so the scene **must** carry an
  explicit `kN` label next to the actuator; the label is what keeps the rod
  length from being read as a displacement value.
- **Before Predict:** rig shown at a neutral pose (α = envelope `angle_min`,
  stroke 0) with a note "Run Predict to see the recommended pose". The button
  stays gated on a matrix existing, exactly as today.

## Scene and geometry

Coordinate frame: X along the bed (left–right as in the reference photo),
Y depth, Z up. All dimensions are module constants in schematic units, not real
millimetres.

Two primitives, each returning a list of quads for one `Poly3DCollection`:
`_box(center, size)` and `_cylinder(p0, p1, r, n)`. Six parts:

| Part | Primitives | Static / moving |
|---|---|---|
| Bed (bench floor) | 1 box | static |
| Left pedestal + gusset | 2 boxes | static |
| Centre portal (2 columns + 2 crossbars) | 4 boxes | static |
| Fork specimen (tube + crown) | 1 cylinder + 1 box | **rotates α** |
| Actuator barrel | 1 cylinder | **rotates α** |
| Actuator rod + clevis | 1 cylinder + 1 box | **rotates α, length ∝ load** |

The three moving parts form one arm group: built in local coordinates along +X
from the pivot, then one single Y-axis rotation by α, then translated to the
pivot point on the portal. One rotation function (`_rotate_y`), used by all —
no angle is computed twice.

**Stroke:** `frac = load / load_max` (envelope), rod length
`ROD_MIN + frac * ROD_TRAVEL`. Deliberately against **0..load_max**, not
min..max of the envelope: mapped from min, a recommendation at exactly the
minimum load would show zero stroke — an unloaded machine. Load 0 → short rod,
which is also exactly the neutral state before Predict. Guard: `load_max <= 0`
(single load level 0) → `frac = 0`, no division.

**Annotations** (what makes the pose readable as numbers, not a guess): a red
dashed horizontal reference line through the pivot, an α arc with label
`α = 32.5°`, and a `42.0 kN` label just past the rod tip **along the arm
axis** — beyond the tip is free space at every α, where a perpendicular offset
collides with the barrel once the arm steepens. Annotations live on a plane in
front of the machine (y = −0.6): inside the body's y-extent the depth sort
buries the arc behind the nearest faces.

**Camera:** preset combo replacing the SG-channel combo — `Isometric` (default,
elev 18°, azim −60°), `Side (α view)` reproducing the reference image exactly
(elev 0°, azim −90°), `Top`. `ax.set_box_aspect` from the geometry extents —
without it matplotlib stretches the machine and α reads wrong.

**Colors** from `theme.COLORS`: machine body `instrument_gray` with a lighter
top face, actuator `signal_blue`, reference line red, α arc `deep_slate`.

**Accepted cost:** matplotlib's `Poly3DCollection` depth-sorts per polygon and
can mis-order where two solids intersect at certain view angles. A schematic
rig accepts these small artifacts; parts are spaced so they do not
interpenetrate much.

## Code structure

### New file — `autofork/ui/widgets/fork_rig_3d.py` (deletes `matrix_cloud_3d.py`)

Layered so geometry is testable without rendering:

- **Pure-geometry layer** (no Qt imports): dimension constants, `_box()`,
  `_cylinder()`, `_rotate_y(faces, deg, pivot)`, and
  `build_rig(alpha_deg, stroke_frac) -> list[(name, faces, color)]`. Pose and
  stroke tests hit this function directly — e.g. the fork tip really sits at
  angle α via `atan2`, and rod length is monotonic in load.
- **`ForkRig3D(QWidget)`** — API: `set_envelope(env)`, `set_recommendation(rec)`,
  `clear()`, `render_if_needed()`. Camera preset combo. Annotations drawn in
  `_render`. Deferred-render pattern kept: `_render` is a no-op unless
  `isVisible()` and an envelope is stored.
- **`ForkRigDialog(QDialog)`** — title "AutoFork — 3D Front Fork".
  `showEvent` → `render_if_needed()`. *(Amended during implementation:* this
  design originally kept the PLACEHOLDER badge and a spec-reference subtitle;
  the same-day UI copy cleanup — `2026-08-10-ui-copy-cleanup-design.md`,
  approved while this was being built — removed that vocabulary from every
  window, so the dialog carries neither.*)*

### Widget states

| State | Display |
|---|---|
| No envelope (fresh / reset) | empty canvas |
| Envelope, no recommendation | pose α = `angle_min`, stroke 0, note "Run Predict to see the recommended pose" (QLabel below the canvas, not axes text) |
| Recommendation | pose α = `rec.angle` (**snapped** value — the message is "set the machine like this", so the settable value), stroke = `rec.load / load_max`, α and kN labels |

### Changes — `autofork/ui/main_window.py`

Attributes renamed honestly (`self.rig`, `self.rig_dialog`, `self.btn_rig`,
`_on_open_rig`); deleted, not aliased.

- Import (line 34) and construction (lines 90–91).
- Viz card: caption "Front fork rig · pose at recommendation", button
  "Open 3D Fork →".
- `_on_matrix_ready` pushes the **envelope**, not the matrix — the rig never
  needs the DataFrame. `env = self._read_envelope()` already happens there for
  the run store; move that read above the rig push and hand the same object
  over. The widget must never read the form itself at render time: an engineer
  editing fields after Generate would see the rig posed for an envelope that is
  not the active matrix's.
- `_on_predicted` → `self.rig.set_recommendation(rec)` — the `target` argument
  is gone (no strain channel in the rig).
- `_on_reset` → `rig.clear()`, close dialog, disable button.

Gating unchanged: button enabled when a matrix arrives.

## Data flow

```
Envelope        ──(read in _on_matrix_ready)──> rig.set_envelope   (neutral pose)
Recommendation  ──(_on_predicted)─────────────> rig.set_recommendation (posed)
camera preset   ──> _render (view angles only)
```

## Error handling & edge cases

- **No envelope** — `_render` no-op; `clear()` empties axes.
- **`load_max <= 0`** — `frac = 0`, no ZeroDivisionError.
- **Recommendation without envelope** — cannot happen through the app (Predict
  is gated behind a matrix), but `set_recommendation` before `set_envelope`
  simply stores; render waits for the envelope.
- **α outside 0–90°** — the rotation handles any angle; the arc label just
  reports it. No clamp: the envelope validated the range already (NFR-4).

## Testing

`tests/test_fork_rig.py` replaces `tests/test_matrix_cloud.py` (pytest-qt, Agg,
artist introspection — headless-safe):

1. Hidden widget does not render (pattern preserved from the cloud).
2. `set_envelope` alone → neutral pose rendered, "Run Predict" note visible.
3. Pose honors α — via `build_rig`: fork-tip `atan2` ≈ requested α.
4. Stroke monotonic — higher load → longer rod (pure `build_rig` test).
5. `load_max = 0` guard does not crash.
6. Camera preset changes elev/azim.
7. `clear()` empties the axes.

`tests/test_widgets.py`: the two cloud tests adapt to the new attribute names
and envelope-based state (`_env`/`_rec` instead of `_df`).

## Non-goals (YAGNI)

- No CAD/STL loading (PRD section 10 row B — still blocked on an asset; the
  `build_rig()` seam is where it would land).
- No animation between poses; a pose is drawn, not tweened.
- No strain overlay on the rig; strain lives in the training report.
- No real machine dimensions; schematic units only.

## Dependencies

None added. `pyproject.toml` unchanged.
