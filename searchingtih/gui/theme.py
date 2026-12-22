"""Interface themes: dark, light or follow the operating system.

``theme.qss`` is a template: ``@token@`` placeholders are filled from a :class:`UiPalette`, and
``@ASSETS@`` with the shipped assets folder. Charts use the matching ``report.theme`` palette.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication

from searchingtih.report.theme import DARK, LIGHT, ChartTheme

#: Theme choices offered in the settings (i18n: ``gui.theme.<value>``).
THEMES = ("dark", "light", "system")
DEFAULT_THEME = "dark"


@dataclass(frozen=True)
class UiPalette:
    """Colors of one interface mode (QSS tokens and inline HTML colors)."""

    name: str
    page: str            # window background
    bar: str             # top and status bars
    line: str            # bar / sidebar separators
    sidebar: str
    panel: str
    panel_border: str
    field: str           # cards, inputs, tables
    field_alt: str       # alternate table rows
    border: str          # inputs, buttons
    card_border: str
    button: str
    text: str
    text_strong: str
    text_soft: str       # headings, nav, table headers
    muted: str
    disabled: str
    accent: str
    accent_hover: str
    accent_ink: str      # text on the accent color
    accent_soft: str     # selected rows, hovered spin buttons
    accent_bg: str       # selected cards / nav
    hover_bg: str
    hover_border: str
    indicator: str       # unchecked check box border
    primary_off_bg: str
    primary_off_text: str
    note_bg: str         # disclaimer box behind model advice
    backdrop: str        # dimmed window behind the analysis overlay (RGBA hex)
    arrow: str           # spin-box arrow image suffix ("" or "_light")
    error: str           # severity / status colors, readable on ``field`` (WCAG AA in the light theme)
    warning: str
    info: str
    pending: str         # status dot of a dataset that has no result yet


DARK_UI = UiPalette(
    name="dark", page="#08090b", bar="#050607", line="#16191d", sidebar="#0b0d10", panel="#0f1216",
    panel_border="#1b1f25", field="#0b0e11", field_alt="#0f1317", border="#262c33", card_border="#22272e",
    button="#14181d", text="#e6e8eb", text_strong="#f2f4f6", text_soft="#c3c9cf", muted="#8b939c",
    disabled="#59616a", accent="#3bc4db", accent_hover="#58d0e3", accent_ink="#041014", accent_soft="#10303a",
    accent_bg="#0f1a1e", hover_bg="#10141a", hover_border="#2a7d8c", indicator="#3a424b",
    primary_off_bg="#1d4a52", primary_off_text="#5d7f86", note_bg="#2a2410", backdrop="#b0050607", arrow="",
    error="#ec6263", warning="#e0a326", info="#3b8eea", pending="#6b737c")

LIGHT_UI = UiPalette(
    name="light", page="#f3f5f7", bar="#ffffff", line="#e2e6ea", sidebar="#fbfcfd", panel="#ffffff",
    panel_border="#e1e5e9", field="#ffffff", field_alt="#f6f8fa", border="#cfd5db", card_border="#dde2e7",
    button="#f6f8fa", text="#1d2329", text_strong="#0e1317", text_soft="#3b444d", muted="#69737d",
    disabled="#a3abb3", accent="#1594aa", accent_hover="#1aa7bf", accent_ink="#ffffff", accent_soft="#d6f0f5",
    accent_bg="#e9f7fa", hover_bg="#eef2f5", hover_border="#7fc6d3", indicator="#aeb6be",
    primary_off_bg="#b9dfe6", primary_off_text="#ffffff", note_bg="#fff3d1", backdrop="#a0e9edf1",
    arrow="_light", error="#c62828", warning="#8a5a00", info="#1f62d0", pending="#7b858f")


def system_is_dark() -> bool:
    """True when the operating system uses a dark color scheme (unknown → dark)."""
    app = QGuiApplication.instance()
    if app is None:
        return True
    return app.styleHints().colorScheme() != Qt.ColorScheme.Light


def mix_color(old: str, new: str, progress: float) -> str:
    """The color ``progress`` (0–1) of the way from ``old`` to ``new`` (``#rrggbb``)."""
    a, b = QColor(old).getRgb()[:3], QColor(new).getRgb()[:3]
    return QColor(*(round(x + (y - x) * progress) for x, y in zip(a, b))).name()


def mixed(old: UiPalette, new: UiPalette, progress: float, tokens: Iterable[str]) -> UiPalette:
    """The nearer of two palettes with ``tokens`` mixed (one frame of a theme transition)."""
    return dataclasses.replace(new if progress >= 0.5 else old,
                               **{name: mix_color(getattr(old, name), getattr(new, name), progress) for name in tokens})


def resolve(theme: str) -> UiPalette:
    """The palette for a theme choice (``system`` follows the OS)."""
    if theme == "light" or (theme == "system" and not system_is_dark()):
        return LIGHT_UI
    return DARK_UI


def chart_theme(palette: UiPalette) -> ChartTheme:
    """Chart colors matching the interface mode."""
    return LIGHT if palette.name == "light" else DARK


def assets_dir() -> Path:
    """Folder of the pictures shipped with the GUI."""
    return Path(str(resources.files("searchingtih.gui").joinpath("assets"))).resolve()


def stylesheet(palette: UiPalette = DARK_UI) -> str:
    """theme.qss filled with ``palette`` and absolute image paths."""
    sheet = resources.files("searchingtih.gui").joinpath("theme.qss").read_text(encoding="utf-8")
    sheet = sheet.replace("@ASSETS@", assets_dir().as_posix())
    for field in dataclasses.fields(palette):
        sheet = sheet.replace(f"@{field.name}@", str(getattr(palette, field.name)))
    return sheet
