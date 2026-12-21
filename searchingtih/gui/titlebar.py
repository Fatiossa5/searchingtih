"""Window title bars in the interface colors (Windows 10 20H1+ / 11; a no-op elsewhere).

Windows draws the title bar itself, light by default, so a dark interface got a white strip on
top. The colors are set through the Desktop Window Manager for every window of the application:
the main window, its dialogs and message boxes (each when it first gets focus).
"""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtGui import QGuiApplication, QWindow
from PySide6.QtWidgets import QWidget

from searchingtih.gui.theme import UiPalette

# DwmSetWindowAttribute attribute ids (dwmapi.h). Older Windows versions ignore the ones they lack.
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_BORDER_COLOR = 34
DWMWA_CAPTION_COLOR = 35
DWMWA_TEXT_COLOR = 36

_palette: UiPalette | None = None
_connected = False


def _native() -> bool:
    """True on Windows with the native window system (not e.g. the offscreen one of the tests)."""
    return sys.platform == "win32" and QGuiApplication.platformName() == "windows"


def _colorref(color: str) -> int:
    """``#rrggbb`` as a Windows COLORREF (0x00bbggrr)."""
    value = int(color.lstrip("#")[-6:], 16)
    return ((value & 0xFF) << 16) | (value & 0xFF00) | (value >> 16)


def paint(window: QWindow, palette: UiPalette) -> None:
    """Give ``window``'s title bar the colors of ``palette``."""
    if not _native():
        return
    dwm = ctypes.windll.dwmapi
    hwnd = ctypes.c_void_p(int(window.winId()))
    for attribute, value in ((DWMWA_USE_IMMERSIVE_DARK_MODE, int(palette.name == "dark")),
                             (DWMWA_CAPTION_COLOR, _colorref(palette.bar)),
                             (DWMWA_TEXT_COLOR, _colorref(palette.text)),
                             (DWMWA_BORDER_COLOR, _colorref(palette.line))):
        data = ctypes.c_int(value)
        dwm.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(data), ctypes.sizeof(data))   # result ignored


def paint_widget(widget: QWidget, palette: UiPalette) -> None:
    """:func:`paint` for a top-level widget, creating its native window first if it was not shown yet
    (so the title bar has the right colors from the first frame)."""
    if _native():
        widget.winId()
        paint(widget.windowHandle(), palette)


def follow(palette: UiPalette) -> None:
    """Use ``palette`` for the title bars of all open windows and of every window opened later."""
    global _palette, _connected
    _palette = palette
    app = QGuiApplication.instance()
    if app is None or not _native():
        return
    if not _connected:
        app.focusWindowChanged.connect(_on_focus_window)    # dialogs and message boxes
        _connected = True
    for window in app.topLevelWindows():
        if window.isVisible():
            paint(window, palette)


def _on_focus_window(window: QWindow | None) -> None:
    if window is not None and _palette is not None:
        paint(window, _palette)
