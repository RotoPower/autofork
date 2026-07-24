# 3D Matrix Cloud Visualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a toggle-able 3D matrix-cloud panel (angle × load × chosen strain channel) with the recommendation highlighted, off the main 2D view (PRD §10 row A / M6).

**Architecture:** One new matplotlib canvas widget (`MatrixCloud3D`, `FigureCanvasQTAgg` + `Axes3D`), mirroring the existing `training_charts.py` pattern. It lives in a collapsible panel below the matrix table in `main_window.py`, hidden by default and lazy-rendered. It reads state `MainWindow` already holds (matrix `DataFrame`, `Recommendation`, target vector) — no changes to `core/`, `workers/`, `data/`, or the two swappable seams.

**Tech Stack:** PySide6 (Qt Widgets), matplotlib (`mpl_toolkits.mplot3d`, QtAgg backend), pandas, pytest-qt.

## Global Constraints

- **No new dependencies.** `pyproject.toml` MUST stay unchanged. Render engine is matplotlib only (already a dependency) — no `pyqtgraph`, `pyopengl`, or `pyvista`.
- **No large assets.** No CAD mesh; PRD §10 row B (PyVista fork mesh) is out of scope.
- **Do not touch the swappable seams** (`core/strain.generate_strain`, `core/model.Regressor`) or the sweep/matrix/worker code.
- **Off the main view.** Panel is collapsible, unchecked (hidden) by default, lazy-rendered (no render work until visible with a matrix).
- **PLACEHOLDER labeling.** The panel carries a placeholder label consistent with the results-column amber banner (strain is a random stub, PRD M5).
- **Theme.** Use `autofork.ui.theme.COLORS` and `matplotlib_rc()`; do not hardcode colors already in the token module.
- **Matrix column names:** `MATRIX_COLUMNS = ["index", "angle", "load", "SG1"…"SG10"]` from `autofork.core.matrix`; `SG_COLUMNS = ["SG1"…"SG10"]`. `Recommendation` (from `autofork.core.recommend`) has fields `angle, load, raw_angle, raw_load, in_envelope`.
- **Testing note:** tests import via `conftest.py` which runs `import_bootstrap` then loads the matplotlib Qt backend. Assert on matplotlib artists (`ax.collections`, `ax.lines`), never pixels — headless/Agg-safe.

---

### Task 1: `MatrixCloud3D` widget — scatter of the matrix

**Files:**
- Create: `autofork/ui/widgets/matrix_cloud_3d.py`
- Test: `tests/test_matrix_cloud.py`

**Interfaces:**
- Consumes: `MATRIX_COLUMNS`, `SG_COLUMNS` from `autofork.core.matrix`; `COLORS`, `matplotlib_rc` from `autofork.ui.theme`.
- Produces: `MatrixCloud3D(QWidget)` with:
  - `channel_combo: QComboBox` (10 items, data = column name `"SG1"`…`"SG10"`)
  - `set_matrix(df: pandas.DataFrame) -> None`
  - `render_if_needed() -> None`
  - `clear() -> None`
  - `ax` property returning the current `Axes3D`
  - internal `_render() -> None`, `_df`, `_rec`, `_target` attributes

- [ ] **Step 1: Write the failing test**

```python
# tests/test_matrix_cloud.py
import pandas as pd
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.ui.widgets.matrix_cloud_3d import MatrixCloud3D


def _matrix(n=6):
    rows = []
    for i in range(n):
        rows.append([i, 30 + i * 10, i * 20, *[float(i + k) for k in range(10)]])
    return pd.DataFrame(rows, columns=MATRIX_COLUMNS)


def test_channel_combo_has_ten_gauges(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    assert w.channel_combo.count() == 10
    assert w.channel_combo.itemData(0) == "SG1"
    assert w.channel_combo.itemData(9) == "SG10"


def test_set_matrix_renders_scatter(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    df = _matrix(6)
    w.set_matrix(df)
    # one scatter collection with one point per matrix row
    assert len(w.ax.collections) == 1
    assert w.ax.collections[0]._offsets3d[0].shape[0] == 6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m poetry run pytest tests/test_matrix_cloud.py -v`
Expected: FAIL — `ModuleNotFoundError: autofork.ui.widgets.matrix_cloud_3d`

- [ ] **Step 3: Write minimal implementation**

```python
# autofork/ui/widgets/matrix_cloud_3d.py
"""3D matrix cloud (angle × load × strain channel) embedded in Qt — PRD §10/M6."""
from __future__ import annotations

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers the 3d projection
from PySide6.QtWidgets import QComboBox, QVBoxLayout, QWidget

from autofork.core.matrix import SG_COLUMNS
from autofork.ui.theme import COLORS, matplotlib_rc


class MatrixCloud3D(QWidget):
    def __init__(self) -> None:
        super().__init__()
        matplotlib.rcParams.update(matplotlib_rc())
        self._df = None
        self._rec = None
        self._target = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.channel_combo = QComboBox()
        for col in SG_COLUMNS:
            self.channel_combo.addItem(col, col)
        self.channel_combo.currentIndexChanged.connect(self._render)
        layout.addWidget(self.channel_combo)

        self._fig = Figure(figsize=(6, 4.5), tight_layout=True)
        self._canvas = FigureCanvasQTAgg(self._fig)
        layout.addWidget(self._canvas)
        self._ax = self._fig.add_subplot(111, projection="3d")

    @property
    def ax(self):
        return self._ax

    def set_matrix(self, df) -> None:
        self._df = df
        self.render_if_needed()

    def render_if_needed(self) -> None:
        if self.isVisible() and self._df is not None:
            self._render()

    def clear(self) -> None:
        self._df = None
        self._rec = None
        self._target = None
        self._ax.clear()
        self._canvas.draw()

    def _render(self, *_args) -> None:
        if self._df is None:
            return
        col = self.channel_combo.currentData()
        self._ax.clear()
        x = self._df["angle"].to_numpy()
        y = self._df["load"].to_numpy()
        z = self._df[col].to_numpy()
        self._ax.scatter(x, y, z, c=z, cmap="viridis", s=24, depthshade=True)
        self._ax.set_xlabel("angle (°)")
        self._ax.set_ylabel("load (kN)")
        self._ax.set_zlabel(f"{col} (µε)")
        self._canvas.draw()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m poetry run pytest tests/test_matrix_cloud.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/matrix_cloud_3d.py tests/test_matrix_cloud.py
git commit -m "feat(ui): MatrixCloud3D widget — angle×load×strain scatter (PRD §10)"
```

---

### Task 2: Channel switch re-renders Z; lazy render honored

**Files:**
- Modify: `autofork/ui/widgets/matrix_cloud_3d.py` (already correct from Task 1 — this task adds the tests that pin the behavior)
- Test: `tests/test_matrix_cloud.py`

**Interfaces:**
- Consumes: `MatrixCloud3D` from Task 1.
- Produces: no new API — verifies `render_if_needed` no-ops while hidden and channel change swaps the Z column.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_matrix_cloud.py
def test_hidden_widget_does_not_render(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    # not shown → isVisible() is False → no scatter built
    w.set_matrix(_matrix(6))
    assert len(w.ax.collections) == 0


def test_channel_change_updates_z(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    w.set_matrix(_matrix(6))
    z_first = w.ax.collections[0]._offsets3d[2].copy()
    w.channel_combo.setCurrentIndex(9)  # SG10
    z_last = w.ax.collections[0]._offsets3d[2]
    assert len(w.ax.collections) == 1        # still a single scatter
    assert not (z_first == z_last).all()     # Z data actually changed
```

- [ ] **Step 2: Run test to verify it passes (behavior already implemented in Task 1)**

Run: `python -m poetry run pytest tests/test_matrix_cloud.py -v`
Expected: PASS (4 tests). If `test_hidden_widget_does_not_render` fails, confirm `render_if_needed` guards on `self.isVisible()`; if `test_channel_change_updates_z` fails, confirm `currentIndexChanged` is connected to `_render`.

- [ ] **Step 3: Commit**

```bash
git add tests/test_matrix_cloud.py
git commit -m "test(ui): pin lazy-render + channel-switch behavior for MatrixCloud3D"
```

---

### Task 3: Recommendation highlight (Option A — target-height marker + drop line)

**Files:**
- Modify: `autofork/ui/widgets/matrix_cloud_3d.py`
- Test: `tests/test_matrix_cloud.py`

**Interfaces:**
- Consumes: `MatrixCloud3D` from Task 1; `Recommendation` from `autofork.core.recommend`.
- Produces: `set_recommendation(rec, target: list[float]) -> None` on `MatrixCloud3D`; `_render` overlays a highlight scatter at `(rec.angle, rec.load, target[channel_index])` plus a vertical drop line to the Z floor.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_matrix_cloud.py
from autofork.core.recommend import Recommendation


def test_recommendation_adds_highlight_and_dropline(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    w.set_matrix(_matrix(6))
    rec = Recommendation(angle=70.0, load=40.0, raw_angle=71.0, raw_load=39.0, in_envelope=True)
    target = [float(k) for k in range(10)]  # SG1..SG10 = 0..9
    w.set_recommendation(rec, target)
    # base scatter + highlight scatter = 2 collections; drop line = 1 line
    assert len(w.ax.collections) == 2
    assert len(w.ax.lines) == 1


def test_recommendation_survives_channel_change(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    w.set_matrix(_matrix(6))
    rec = Recommendation(angle=70.0, load=40.0, raw_angle=70.0, raw_load=40.0, in_envelope=True)
    w.set_recommendation(rec, [float(k) for k in range(10)])
    w.channel_combo.setCurrentIndex(4)  # SG5
    assert len(w.ax.collections) == 2  # highlight re-drawn after re-render
    assert len(w.ax.lines) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m poetry run pytest tests/test_matrix_cloud.py::test_recommendation_adds_highlight_and_dropline -v`
Expected: FAIL — `AttributeError: 'MatrixCloud3D' object has no attribute 'set_recommendation'`

- [ ] **Step 3: Write minimal implementation**

Add the method and extend `_render`. Insert `set_recommendation` after `set_matrix`:

```python
    def set_recommendation(self, rec, target) -> None:
        self._rec = rec
        self._target = list(target)
        self.render_if_needed()
```

Append to the end of `_render`, before `self._canvas.draw()`:

```python
        if self._rec is not None and self._target is not None:
            ch_idx = self.channel_combo.currentIndex()
            zr = self._target[ch_idx]
            z_floor = float(z.min())
            self._ax.plot(
                [self._rec.angle, self._rec.angle],
                [self._rec.load, self._rec.load],
                [z_floor, zr],
                color=COLORS["signal_blue"], linewidth=1.5,
            )
            self._ax.scatter(
                [self._rec.angle], [self._rec.load], [zr],
                color=COLORS["signal_blue"], s=140, marker="*",
                edgecolors="white", linewidths=1.0, depthshade=False,
            )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m poetry run pytest tests/test_matrix_cloud.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/widgets/matrix_cloud_3d.py tests/test_matrix_cloud.py
git commit -m "feat(ui): highlight recommendation in 3D cloud at target-channel height (F4)"
```

---

### Task 4: Collapsible panel wired into MainWindow

**Files:**
- Modify: `autofork/ui/main_window.py`
- Test: `tests/test_widgets.py`

**Interfaces:**
- Consumes: `MatrixCloud3D` (Tasks 1–3); existing `MainWindow` handlers `_on_matrix_ready`, `_on_predicted`, `_on_reset`; existing `self._pending_target`.
- Produces: on `MainWindow`: `self.cloud: MatrixCloud3D`, `self.cloud_toggle: QCheckBox`, method `_on_toggle_cloud(checked: bool)`. Toggle hidden→shown lazy-renders; matrix/predict feed the cloud; reset clears and unchecks it.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_widgets.py
import pandas as pd
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.recommend import Recommendation


def _demo_matrix(n=6):
    rows = [[i, 30 + i * 10, i * 20, *[float(i + k) for k in range(10)]] for i in range(n)]
    return pd.DataFrame(rows, columns=MATRIX_COLUMNS)


def test_cloud_hidden_by_default_and_toggles(qtbot, tmp_path):
    w = MainWindow(tmp_path)
    qtbot.addWidget(w)
    try:
        assert w.cloud_toggle.isChecked() is False
        assert w.cloud.isVisibleTo(w) is False
        w.cloud_toggle.setChecked(True)
        assert w.cloud.isVisibleTo(w) is True
    finally:
        w.close()


def test_cloud_receives_matrix_and_recommendation(qtbot, tmp_path):
    w = MainWindow(tmp_path)
    qtbot.addWidget(w)
    try:
        w.cloud_toggle.setChecked(True)
        w._pending_target = [float(k) for k in range(10)]
        w._on_matrix_ready(_demo_matrix(6))
        assert w.cloud._df is not None
        rec = Recommendation(angle=70.0, load=40.0, raw_angle=70.0, raw_load=40.0, in_envelope=True)
        w._on_predicted(rec)
        assert w.cloud._rec is rec
        w._on_reset()
        assert w.cloud._df is None
        assert w.cloud_toggle.isChecked() is False
    finally:
        w.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m poetry run pytest tests/test_widgets.py::test_cloud_hidden_by_default_and_toggles -v`
Expected: FAIL — `AttributeError: 'MainWindow' object has no attribute 'cloud_toggle'`

- [ ] **Step 3: Write minimal implementation**

3a. Add the import near the other widget imports at the top of `autofork/ui/main_window.py`:

```python
from autofork.ui.widgets.matrix_cloud_3d import MatrixCloud3D
```

Also add `QCheckBox` to the existing `PySide6.QtWidgets` import block.

3b. In `_build_results_column`, immediately before `return col`, add the panel:

```python
        # --- 3D matrix cloud (PRD §10 / M6) — collapsible, off by default ---
        self.cloud_toggle = QCheckBox("Show 3D")
        cloud_panel, cloud_l = _panel("3D Matrix Cloud", trailing=self.cloud_toggle)
        cloud_sub = QLabel("PLACEHOLDER — strain is a random stub (PRD M5)")
        cloud_sub.setObjectName("Eyebrow")
        cloud_l.addWidget(cloud_sub)
        self.cloud = MatrixCloud3D()
        self.cloud.setVisible(False)
        cloud_l.addWidget(self.cloud)
        self.cloud_toggle.toggled.connect(self._on_toggle_cloud)
        layout.addWidget(cloud_panel)
```

3c. Add the handler among the other button handlers (e.g. after `_on_open_report`):

```python
    def _on_toggle_cloud(self, checked: bool) -> None:
        self.cloud.setVisible(checked)
        if checked:
            self.cloud.render_if_needed()
```

3d. Feed the cloud from the existing handlers. In `_on_matrix_ready`, after `self._populate_table(df)`:

```python
        self.cloud.set_matrix(df)
```

In `_on_predicted`, after `self.hero_status.setVisible(True)`:

```python
        self.cloud.set_recommendation(rec, self._pending_target)
```

In `_on_reset`, after `self.table.setRowCount(0)`:

```python
        self.cloud.clear()
        self.cloud_toggle.setChecked(False)
```

- [ ] **Step 4: Run the new tests, then the full suite**

Run: `python -m poetry run pytest tests/test_widgets.py -v`
Expected: PASS (new + existing widget tests)

Run: `python -m poetry run pytest`
Expected: PASS (all prior tests + 8 new — 6 in `test_matrix_cloud.py`, 2 in `test_widgets.py`)

- [ ] **Step 5: Commit**

```bash
git add autofork/ui/main_window.py tests/test_widgets.py
git commit -m "feat(ui): collapsible 3D matrix-cloud panel wired into MainWindow (PRD §10)"
```

---

### Task 5: Docs — mark M6 matrix-cloud done

**Files:**
- Modify: `CLAUDE.md`

**Interfaces:** none (documentation only).

- [ ] **Step 1: Update the architecture tree and status**

In `CLAUDE.md`, under the `ui/widgets/` list in the architecture tree, add:

```
│   │   ├── matrix_cloud_3d.py         # PRD §10/M6: collapsible 3D angle×load×strain cloud
```

And append to the Status section:

```
3D matrix cloud (2026-07-25): collapsible, off-by-default matplotlib Axes3D panel
(angle × load × chosen strain channel) with the recommendation highlighted — PRD §10
row A / M6. Row B (PyVista fork mesh) remains deferred (no CAD asset). See
`docs/superpowers/specs/2026-07-25-3d-matrix-cloud-design.md`.
```

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: note 3D matrix-cloud panel (PRD §10/M6) is implemented"
```

---

## Self-Review

**Spec coverage:**
- New file `matrix_cloud_3d.py` → Tasks 1–3. ✓
- matplotlib engine, no new deps → Global Constraints + all tasks use matplotlib only. ✓
- Collapsible panel below matrix table, "Show 3D" checkbox, off default, lazy build → Task 4. ✓
- `set_matrix` / `set_recommendation` / `render_if_needed` / `clear` API → Tasks 1, 3. ✓
- Option A highlight (target-channel height + drop line) → Task 3. ✓
- Channel dropdown SG1–SG10, default SG1 → Task 1. ✓
- Wiring into `_on_matrix_ready` / `_on_predicted` / `_on_reset` → Task 4. ✓
- Edge cases (no matrix, not predicted, hidden) → Tasks 1–2 tests + `_render` guard. ✓
- PLACEHOLDER label → Task 4 subtitle. ✓
- Testing via artist introspection → all test steps. ✓
- No touch to core/worker/seams → confirmed; only `main_window.py` (UI) modified. ✓

**Placeholder scan:** No TBD/TODO; every code step has concrete code. ✓

**Type consistency:** `set_matrix(df)`, `set_recommendation(rec, target)`, `render_if_needed()`, `clear()`, `channel_combo`, `cloud`, `cloud_toggle`, `_on_toggle_cloud` used identically across tasks. `Recommendation(angle, load, raw_angle, raw_load, in_envelope)` matches `core/recommend.py`. ✓

**Note for implementer:** matplotlib's private `_offsets3d` is used in tests only to read back scatter data — this is a test-time assertion convenience, acceptable here and isolated to the test file.
