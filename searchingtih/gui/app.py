"""GUI entry point: ``python -m searchingtih`` (no arguments) or ``run_gui()``."""

from __future__ import annotations

import logging
import sys
from importlib import resources

import matplotlib

matplotlib.use("QtAgg")   # before any figure is created

from PySide6.QtWidgets import QApplication  # noqa: E402

from searchingtih.gui.main_window import MainWindow  # noqa: E402


def stylesheet() -> str:
    """The dark theme (theme.qss shipped with the package)."""
    return resources.files("searchingtih.gui").joinpath("theme.qss").read_text(encoding="utf-8")


def run_gui(argv: list[str] | None = None) -> int:
    """Start the desktop application; returns the Qt exit code."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Searchingtih")
    app.setStyleSheet(stylesheet())
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run_gui())
