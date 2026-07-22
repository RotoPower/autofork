# Project-Local Run Storage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Store all generated AutoFork run artifacts in `<repository-root>/runs/<run_id>/` and exclude the runtime output folder from Git.

**Architecture:** Add a pure `default_run_root()` helper to `autofork/app.py` that resolves the repository root from `__file__`, independent of the process working directory. Keep `MainWindow(run_root)` and `RunStore(root)` dependency injection unchanged; only the bootstrap default changes.

**Tech Stack:** Python 3.12, pathlib, PySide6, Poetry, pytest.

## Global Constraints

- Default run root MUST be `<repository-root>/runs`.
- Path resolution MUST NOT depend on `Path.cwd()`.
- Existing `RunStore` artifact names and formats MUST remain unchanged.
- Existing `MainWindow(run_root)` and `RunStore(root)` interfaces MUST remain unchanged.
- Add `runs/` to `.gitignore` without removing the existing local `.vscode/` ignore change.
- Preserve the untracked project-local `poetry.toml`; do not stage or commit it as part of this feature.
- Do not migrate data from `~/AutoFork/runs/`.
- Run the complete test suite after implementation.

---

## File Structure

- Modify `autofork/app.py` — define and consume the deterministic default run root.
- Create `tests/test_app.py` — verify repository-local, CWD-independent path resolution.
- Modify `.gitignore` — ignore generated `runs/` output while preserving `.vscode/`.
- Modify `CLAUDE.md` — document `<repo>/runs/<run_id>/` as the active persistence location.
- Modify `docs/superpowers/specs/2026-07-22-autofork-design.md` — keep the main design spec aligned with current behavior.

The historical implementation plan is not modified: it records the original implementation steps rather than current operating guidance.

---

### Task 1: Move Default Run Storage Into Repository

**Files:**
- Modify: `autofork/app.py:11-18`
- Create: `tests/test_app.py`
- Modify: `.gitignore:197-204` and append runtime-output entry
- Modify: `CLAUDE.md:82-85`
- Modify: `docs/superpowers/specs/2026-07-22-autofork-design.md:120-130`

**Interfaces:**
- Consumes: existing `MainWindow(run_root: Path)` and `RunStore(root: Path)` interfaces.
- Produces: `default_run_root() -> pathlib.Path`, returning `<repository-root>/runs` regardless of process current working directory.

- [ ] **Step 1: Write the failing path tests**

Create `tests/test_app.py`:

```python
from pathlib import Path

import autofork.app as app_module
from autofork.app import default_run_root


def test_default_run_root_is_repository_runs_directory():
    expected_repository_root = Path(app_module.__file__).resolve().parent.parent
    assert default_run_root() == expected_repository_root / "runs"


def test_default_run_root_does_not_depend_on_cwd(tmp_path, monkeypatch):
    expected = default_run_root()
    monkeypatch.chdir(tmp_path)
    assert default_run_root() == expected
```

- [ ] **Step 2: Run the focused test and verify it fails**

Run:

```powershell
python -m poetry run pytest tests/test_app.py -q
```

Expected: collection error containing:

```text
ImportError: cannot import name 'default_run_root' from 'autofork.app'
```

- [ ] **Step 3: Implement the deterministic repository-local default**

Change `autofork/app.py` to:

```python
"""QApplication bootstrap: apply global QSS, open MainWindow."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication

from autofork.ui.main_window import MainWindow
from autofork.ui.theme import build_qss


def default_run_root() -> Path:
    """Return the repository-local directory for generated run artifacts."""
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "runs"


def run() -> int:
    app = QApplication([])
    app.setStyleSheet(build_qss())
    window = MainWindow(default_run_root())
    window.show()
    return app.exec()
```

- [ ] **Step 4: Run the focused test and verify it passes**

Run:

```powershell
python -m poetry run pytest tests/test_app.py -q
```

Expected:

```text
2 passed
```

- [ ] **Step 5: Ignore generated repository-local output**

Ensure the Visual Studio Code section in `.gitignore` retains:

```gitignore
.vscode/
```

Append this focused runtime section near the end of `.gitignore`:

```gitignore
# AutoFork generated run artifacts
runs/
```

Do not add `.vscode/settings.json` separately and do not remove the existing `.venv` ignore.

- [ ] **Step 6: Update active documentation**

In `CLAUDE.md`, replace:

```markdown
- **NFR-3:** each run is one folder under `~/AutoFork/runs/<run_id>/` — `matrix.csv`,
```

with:

```markdown
- **NFR-3:** each run is one folder under `<repo>/runs/<run_id>/` — `matrix.csv`,
```

In `docs/superpowers/specs/2026-07-22-autofork-design.md`, replace:

```markdown
Runs are stored under a user app-data folder (e.g. `~/AutoFork/runs/`). Each **Generate
Matrix** creates one run folder:
```

with:

```markdown
Runs are stored under the repository-local `<repo>/runs/` directory (ignored by Git).
Each **Generate Matrix** creates one run folder:
```

Do not alter the artifact tree immediately below that paragraph.

- [ ] **Step 7: Run the complete verification suite**

Run:

```powershell
python -m poetry run pytest -q
```

Expected:

```text
44 passed
```

Three existing sklearn `ConvergenceWarning` messages are acceptable; there must be no test failures.

- [ ] **Step 8: Verify Git ignores runtime and editor output while preserving Poetry config**

Run:

```bash
git check-ignore -v runs/example/run_meta.json .vscode/settings.json
git status --short
```

Expected:

- `runs/example/run_meta.json` is ignored by the new `runs/` rule.
- `.vscode/settings.json` is ignored by the existing `.vscode/` rule.
- `poetry.toml` remains untracked and is not staged.
- Changed feature files are `autofork/app.py`, `tests/test_app.py`, `.gitignore`, `CLAUDE.md`, and the active design spec.

- [ ] **Step 9: Commit only the feature files**

```bash
git add autofork/app.py tests/test_app.py .gitignore CLAUDE.md \
  docs/superpowers/specs/2026-07-22-autofork-design.md
git commit -m "fix: store run artifacts inside repository

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

Do not stage `poetry.toml`.

---

## Self-Review

- **Spec coverage:** deterministic `<repo>/runs` helper, Git ignore, active docs, no migration, and complete verification are all covered by Task 1.
- **Placeholder scan:** no TBD/TODO or vague error-handling instructions.
- **Type consistency:** `default_run_root() -> Path` is defined once and consumed directly by `MainWindow(Path)`; existing persistence interfaces are unchanged.
- **Scope:** no environment override, user-selectable path, artifact format change, or historical-data migration.
