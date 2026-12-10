# Contributing to AutoFork

This page covers working on AutoFork itself. To use the library, see the
[documentation](https://autofork-docs.pages.dev/).

## Setup

Needs Python 3.12 or 3.13 and Poetry 2.x. The library is tested on Windows
and Ubuntu. The desktop app and its `.exe` build are developed on Windows
only; macOS is not supported yet.

```bash
git clone https://github.com/RotoPower/autofork.git
cd autofork
poetry install --all-extras
```

`--all-extras` is not optional for development: the package installs in
layers, and a plain `poetry install` leaves out (and removes) PyTorch, Optuna
and the Qt stack.

Start the desktop app from the checkout with:

```bash
poetry run autofork
```

## Layout

| Path | What it holds |
|---|---|
| `autofork/api.py` | the public library API |
| `autofork/core/` | the science; imports no Qt |
| `autofork/ui/`, `autofork/workers/` | the desktop app |
| `tests/library/` | library tests, which must pass on an install with no extras |
| `userdocs/` | the published user documentation (config: `zensical.toml`) |
| `docs/superpowers/specs/` | one dated design note per change |

`CLAUDE.md` records the architecture and the reasoning behind each decision.
`PRD.md` holds requirements and milestones, `DESIGN.md` the UI design tokens,
and `CHANGELOG.md` what changed in each release.

## Testing

Tests run fastest through the venv interpreter directly, which skips Poetry's
environment resolution:

```bash
./.venv/Scripts/python.exe -m pytest
```

That is the daily loop, and it is **not** a full-suite green: tests marked
`slow` (full model fits, real searches) show as skipped. Add `--runslow` before
merging.

A test under `tests/library/` must never import an extra at module top. One
that needs an extra asks for it with `pytest.importorskip`.

## Public API changes

The eight functions exported by `import autofork` are frozen. Change one only
through the deprecation policy in `CHANGELOG.md`: at least one minor version of
`DeprecationWarning` first.

## Documentation

The user documentation lives in `userdocs/` and is published at
<https://autofork-docs.pages.dev/> from `main`.

```bash
poetry install --only docs     # zensical + mkdocstrings-python, nothing else
poetry run zensical serve      # live preview on localhost:8000
poetry run zensical build      # writes ./site
```

The code blocks on the Quickstart page are run by the test suite, so keep them
runnable from top to bottom.

`scripts/make_demo_gif.py` converts a screen recording into an inline GIF, for
when the demo should live in the repository rather than on Loom.

## Building the Windows .exe

```bash
poetry run pyinstaller autofork.spec --noconfirm
```

Produces `dist/AutoFork/AutoFork.exe` (onedir, about 690 MB with PyTorch and
Qt). Ship the whole `dist/AutoFork` folder; the exe does not run without its
`_internal` sibling. Pushing a `v*` tag builds and publishes the same zip
through `.github/workflows/release.yml`.

Set `AUTOFORK_CONSOLE=1` before building to keep a console window attached. The
windowed build discards stderr, so this is the only way to see a traceback from
a missing hidden import.

Notes:

- **Let the zip finish extracting before launching it.** A half-extracted
  bundle dies with `No module named '_socket'`, a message that names neither
  the zip nor the extraction. The Desktop app page in `userdocs/` tells users
  the same; keep the two in step.
- **First launch takes minutes**, later ones about 10 s. Matplotlib builds its
  font cache once; nothing is wrong.
- A frozen build writes its runs to `%LOCALAPPDATA%\AutoFork\runs`, not beside
  the executable, because the install directory is read-only.
- The exe is unsigned, so SmartScreen warns on first run ("More info", then
  "Run anyway"). Silencing it needs a code-signing certificate.
- macOS is not supported yet: PyInstaller cannot cross-compile, and no part of
  the app has been run on a Mac.

## License

Contributions are licensed under the Apache License 2.0. Every Python source
file starts with the two-line SPDX header; a test enforces it.
