"""GUI entry point: ``python -m searchingtih`` (no arguments) or ``run_gui()``.

Only Qt is imported here; the window's own modules (and the libraries behind them) are loaded while
the start screen is already visible, because the first start after a reboot reads them from disk.
"""

from __future__ import annotations

import sys
import threading

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QSplashScreen

from searchingtih.gui.pictures import app_icon, asset

#: Height of the logo on the start screen (px).
SPLASH_PX = 100
#: Delay before the chart library is loaded in the background (ms).
CHARTS_DELAY_MS = 800


def _splash() -> QSplashScreen:
    """The logo, shown while the application loads."""
    ratio = QGuiApplication.primaryScreen().devicePixelRatio()
    picture = asset("logo.png").scaledToHeight(round(SPLASH_PX * ratio), Qt.TransformationMode.SmoothTransformation)
    picture.setDevicePixelRatio(ratio)
    return QSplashScreen(picture)


def _load_charts() -> None:
    """Import matplotlib ahead of the first chart."""
    import matplotlib.backends.backend_qtagg  # noqa: F401, PLC0415


def run_gui(argv: list[str] | None = None) -> int:
    """Start the desktop application (maximized; the window applies the saved theme); returns the Qt exit code."""
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Searchingtih")
    app.setDesktopFileName("searchingtih")   # Linux/Wayland: links the window to searchingtih.desktop (icon)
    app.setWindowIcon(app_icon())
    splash = _splash()
    splash.show()
    app.processEvents()

    from searchingtih.gui.logs import setup_logging  # noqa: PLC0415 - loaded behind the start screen
    from searchingtih.gui.main_window import MainWindow  # noqa: PLC0415
    from searchingtih.gui.persistence import app_settings, restore_state  # noqa: PLC0415

    setup_logging()
    settings = app_settings()
    window = MainWindow(restore_state(settings), settings, analyze_on_start=True, prewarm=True)
    window.showMaximized()
    splash.finish(window)
    QTimer.singleShot(CHARTS_DELAY_MS, window, lambda: threading.Thread(target=_load_charts, daemon=True).start())
    return app.exec()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run_gui())
