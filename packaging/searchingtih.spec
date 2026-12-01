# PyInstaller spec: Windows desktop build of Searchingtih (one folder, no console).
# Build with packaging/build_app.ps1; output: dist/Searchingtih/Searchingtih.exe
import os

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = collect_data_files("searchingtih")          # locales, rules.yaml, report templates, theme.qss
hiddenimports = collect_submodules("searchingtih")  # algorithm/rule registries are imported by module
# Report charts are rendered to SVG/PNG; these backends are imported lazily and missed by the analysis.
hiddenimports += ["matplotlib.backends.backend_svg", "matplotlib.backends.backend_agg"]

# Qt modules the app never uses; WebEngine alone is several hundred MB.
excludes = [
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel", "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtQml",
    "PySide6.QtQuick", "PySide6.Qt3DCore", "PySide6.QtMultimedia", "PySide6.QtCharts",
    "PySide6.QtDataVisualization", "tkinter", "pytest",
]

a = Analysis(
    [os.path.join(SPECPATH, "launcher.py")],
    pathex=[os.path.join(SPECPATH, "..")],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Searchingtih",
    console=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Searchingtih")
