# Project-Local Run Storage Design

**Date:** 2026-07-22
**Status:** Approved
**Scope:** Move generated run artifacts from the user's home directory into the AutoFork repository.

## Goal

Store every generated run under `<repository-root>/runs/<run_id>/` and exclude the entire runtime output directory from Git.

## Current Behavior

`autofork/app.py` currently creates the application run store at:

```python
Path.home() / "AutoFork" / "runs"
```

`MainWindow` and `RunStore` already receive the path through dependency injection, so no persistence-layer redesign is required.

## Design

### Deterministic repository-relative path

`autofork/app.py` will expose a small pure helper:

```python
def default_run_root() -> Path:
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "runs"
```

`run()` will pass `default_run_root()` to `MainWindow`.

Resolving from `__file__` is intentional: generated artifacts stay in the repository even when AutoFork is launched from a different working directory. `Path.cwd()` will not be used.

### Persistence behavior

The existing `RunStore(root)` behavior remains unchanged:

- It creates `runs/` automatically when missing.
- Each run is stored under `runs/<run_id>/`.
- Each run continues to contain:
  - `matrix.csv`
  - `model.joblib`
  - `metrics.json`
  - `diagnostics.png`
  - `run_meta.json`

No artifact format, run ID, model, worker, or UI-flow change is included.

### Git exclusion

Add this repository-root pattern to `.gitignore`:

```gitignore
runs/
```

This excludes generated run artifacts while keeping source-controlled package data unaffected.

### Documentation

Update the active project guidance and design spec from `~/AutoFork/runs/` to `<repo>/runs/`. The historical implementation plan will remain unchanged because it records the original implementation steps rather than current operating guidance.

## Testing

Add a focused test for `default_run_root()`:

- the result ends with `runs`;
- the parent equals the repository root derived from `autofork/app.py`;
- changing the process current working directory does not change the result.

Run the complete test suite after implementation.

## Error Handling

`RunStore` continues to create the directory with `mkdir(parents=True, exist_ok=True)`. Filesystem permission or I/O errors retain the existing behavior and are not silently redirected to another location.

## Non-Goals

- No environment-variable override.
- No user-selectable output directory.
- No migration of existing data from `~/AutoFork/runs/`.
- No change to file formats or artifact names.
