"""Pictures shipped in ``searchingtih/gui/assets`` (light module: the start screen uses it)."""

from __future__ import annotations

from importlib import resources

from PySide6.QtGui import QIcon, QPixmap


def asset(name: str) -> QPixmap:
    """The picture ``name`` (null pixmap if missing)."""
    return QPixmap(str(resources.files("searchingtih.gui").joinpath("assets", name)))


def app_icon() -> QIcon:
    """Window / taskbar icon (the logo's mark)."""
    return QIcon(asset("icon.png"))
