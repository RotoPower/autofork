# AutoFork

Desktop analysis & recommendation app for a front-fork durability test bench.
See `docs/superpowers/specs/` for the design and `PRD.md` for requirements.

## Dev

    poetry install
    poetry run autofork      # launch the app
    poetry run pytest        # run tests

## Build a Windows .exe

    poetry run pyinstaller autofork.spec --noconfirm

Produces `dist/AutoFork/AutoFork.exe` (onedir, ~690 MB — torch and Qt).
Ship the whole `dist/AutoFork` folder; the exe does not run without its
`_internal` sibling.

Set `AUTOFORK_CONSOLE=1` before building to keep a console window attached.
The windowed build discards stderr, so this is the only way to see a
traceback from a missing hidden import.

Notes:

- **First launch takes minutes**, later ones about 10 s. matplotlib builds
  its font cache once; nothing is wrong.
- A frozen build writes its runs to `%LOCALAPPDATA%\AutoFork\runs`, not
  beside the executable — the install directory is read-only.
- The exe is unsigned, so SmartScreen warns on first run ("More info" →
  "Run anyway"). Silencing it needs a code-signing certificate.
- macOS is not supported yet: PyInstaller cannot cross-compile, and no part
  of the app has been run on a Mac.
