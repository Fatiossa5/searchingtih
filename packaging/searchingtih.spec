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

# Executable icon: the app icon (searchingtih/gui/assets/icon.png) converted to .ico with Pillow.
# Pillow is a build-time dependency only (installed by build_app.ps1); the app itself never uses it.
from PIL import Image

icon_file = os.path.join(workpath, "searchingtih.ico")
os.makedirs(workpath, exist_ok=True)
Image.open(os.path.join(SPECPATH, "..", "searchingtih", "gui", "assets", "icon.png")).save(
    icon_file, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    bitmap_format="bmp")   # PNG-compressed small entries render as noise in some Windows shells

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
    icon=icon_file,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Searchingtih")
