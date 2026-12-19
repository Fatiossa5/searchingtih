"""GUI entry point: ``python -m searchingtih`` (no arguments) or ``run_gui()``."""

from __future__ import annotations

import sys
from importlib import resources

import matplotlib

matplotlib.use("QtAgg")   # before any figure is created

from PySide6.QtWidgets import QApplication  # noqa: E402

from searchingtih.gui.logs import setup_logging  # noqa: E402
from searchingtih.gui.main_window import app_icon  # noqa: E402
from searchingtih.gui.main_window import MainWindow  # noqa: E402
from searchingtih.gui.persistence import app_settings, restore_state  # noqa: E402


def stylesheet() -> str:
    """The dark theme (theme.qss shipped with the package)."""
    return resources.files("searchingtih.gui").joinpath("theme.qss").read_text(encoding="utf-8")


def run_gui(argv: list[str] | None = None) -> int:
    """Start the desktop application; returns the Qt exit code."""
    setup_logging()
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Searchingtih")
    app.setDesktopFileName("searchingtih")   # Linux/Wayland: links the window to searchingtih.desktop (icon)
    app.setStyleSheet(stylesheet())
    app.setWindowIcon(app_icon())
    settings = app_settings()
    window = MainWindow(restore_state(settings), settings, analyze_on_start=True)
    window.show()
    return app.exec()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run_gui())
