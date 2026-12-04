# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build for AutoFork.

    poetry run pyinstaller autofork.spec --noconfirm

Onedir, not onefile: the bundle is around a gigabyte (torch and Qt), and
onefile would unpack all of it to a temp directory on every launch, on top of
the several seconds AutoFork already spends importing torch/sklearn/matplotlib.

Set AUTOFORK_CONSOLE=1 to build a variant that keeps a console window, which
is the only way to see a traceback from a missing hidden import.
"""
import os

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

console = bool(os.environ.get("AUTOFORK_CONSOLE"))

# app.py reads the icon as `Path(__file__).parent / "assets"`, which inside the
# bundle resolves under sys._MEIPASS — so the tree has to keep its package path.
datas = [("autofork/assets", "autofork/assets")]
# Apache 2.0 asks that the licence and the NOTICE travel with every copy,
# and the bundle is a copy: both land at the top of the install folder.
datas += [("LICENSE", "."), ("NOTICE", ".")]
datas += collect_data_files("optuna")  # alembic revision scripts for its storage layer

hiddenimports = [
    # import_bootstrap.py imports these before PySide6 to keep Shiboken away
    # from six's synthetic importer; six.moves has no static import to follow.
    # See build_support/pyi_rth_preload.py for why a runtime hook is needed too.
    "six.moves",
    "six.moves._thread",
    "matplotlib.backends.backend_qtagg",
    # sklearn and scipy reach several extension modules only through strings.
    "sklearn.utils._typedefs",
    "sklearn.utils._heap",
    "sklearn.utils._sorting",
    "sklearn.utils._vector_sentinel",
    "sklearn.neighbors._partition_nodes",
    "openpyxl",
    # The hybrid tier is imported lazily (torch is an optional extra of the
    # library). The import is a literal statement PyInstaller can follow, so
    # this is insurance, not the mechanism: a bundle without the hybrid tier
    # would only fail when an engineer picks it in the Studio.
    "autofork.core.model_hybrid",
]
hiddenimports += collect_submodules("optuna")

excludes = [
    "tkinter",
    "pytest",
    "IPython",
    "notebook",
    # Qt modules AutoFork never imports. The PySide6 hook is conservative and
    # pulls the whole family in otherwise; WebEngine alone is ~300 MB.
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtDesigner",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtWebSockets",
    "PySide6.QtWebChannel",
    "PySide6.QtSql",
    "PySide6.QtTest",
]

a = Analysis(
    ["autofork/__main__.py"],
    pathex=[SPECPATH],  # noqa: F821 — injected by PyInstaller
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    # Prepended to PyInstaller's own runtime hooks, so it beats pyi_rth_pyside6.
    runtime_hooks=["build_support/pyi_rth_preload.py"],
    # scipy.stats ends its module body with a `dir()` sweep that deletes its
    # own `_doc_*` temporaries, then `del obj`. Run through PyInstaller's
    # frozen importer that raises `NameError: name 'obj' is not defined`, and
    # sklearn imports scipy.stats, so the app dies before its first window.
    # Collecting it as real .py files hands it to Python's normal file
    # importer, where it behaves. Reproduced with nothing but
    # `import scipy.stats` in a default PyInstaller bundle — not our config.
    module_collection_mode={"scipy.stats": "py"},
    noarchive=False,
)

pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(
    pyz,
    a.scripts,
    exclude_binaries=True,
    name="AutoFork",
    console=console,
    icon="autofork/assets/autofork.ico",
    upx=False,  # UPX corrupts Qt's DLLs
)

coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    upx=False,
    name="AutoFork",
)
