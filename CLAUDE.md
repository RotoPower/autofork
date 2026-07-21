# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

Greenfield. Only `PRD.md` exists — no source code, no `pyproject.toml`, no git yet. When starting implementation, scaffold a Poetry project (Python 3.12) per the stack below before writing app code.

## What AutoFork Is

Desktop **analysis and recommendation** app (PySide6) for a front-fork durability test bench. It is the **data side** of the loop only:

1. Engineer enters a 10-point target strain vector (SG01–SG10, microstrain) from road data — *FR-1*
2. Plans an angle × load sweep matrix (min/max/increment each) — *FR-2*
3. Machine (outside this app) runs the sweep, logs strain per node
4. Engineer **imports** the result file (CSV/Excel); app validates + logs — *FR-3, FR-4*
5. App recommends the (angle, load) whose measured strain vector is closest to target — *FR-5*

The recommendation is the minimum error-norm match across SG01–SG10, optionally interpolated between grid nodes via scikit-learn.

## Scope Boundaries (hard constraints — do not cross)

These are explicit project decisions (2026-07-16), not oversights:

- **NO hardware communication.** No `pymodbus`, `pyserial`, PLC register I/O, actuator commands, or live sensor readouts. The app only consumes exported data files. No real-time monitoring, no in-app machine start/stop. See `.claude/.../memory/autofork-no-hardware-comm.md`.
- **NO calibration features.** No angle/load calibration studio, sample registration, regression fitting, or zero/span adjustment. Raw→engineering-unit conversion is owned by the PLC/conditioner hardware. See `memory/autofork-no-calibration-feature.md`.

The machine/PLC owns all control, data acquisition, safety, and sensor scaling. AutoFork ⇄ machine interface is a **file** (schema TBD — see PRD R2, blocks milestone M2).

## Architecture (planned, per PRD §6)

```
PySide6 GUI ── Target Input/Log ─ Sweep Planner ─ Recommendation Engine
     │                                                 (scikit-learn/scipy)
Data Layer (pandas/numpy: import, validation, persistence, logging)
     │  file import/export (CSV/Excel)
Iteration result files exported by the bench (machine-side)
```

Key design rules from NFRs:
- **NFR-1:** file import, validation, ML fitting, and 3D rendering run **off the GUI thread** (large datasets must not block UI).
- **NFR-2/3:** persist imported datasets + recommendations; every recommendation traceable to source file + target vector + params; re-opening a campaign reproduces results.
- **NFR-4:** malformed rows reported with line numbers, **never silently dropped**.

## Stack (Poetry, Python 3.12)

| Layer | Packages |
|---|---|
| GUI | `pyside6`, `pyside6-webengine` |
| Numerics | `numpy`, `pandas`, `scipy` |
| ML | `scikit-learn` |
| 3D (planned) | `pyvista`+`pyvistaqt` for fork strain map; `pyqtgraph`+`pyopengl` for angle×load response surface |

Commands once scaffolded: `poetry install`, `poetry run <app>`, `poetry run pytest`, single test `poetry run pytest path::test_name`.

## Data Model Reference

Iteration result row (FR-3.1): `index, set_angle, set_load, SG1…SG10`. Log adds `status` (`Valid`, `Flagged: noise`). Prior ML work used Gaussian-Copula synthetic data over channels: `load_angle, target_load, pipe_r/l_front/rear_max, bridge_r/l_front/rear_max`.
