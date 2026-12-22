"""Interface themes: dark, light or follow the operating system. Colors: ``docs/ARAYUZ.md`` (section 1).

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
    accent_text: str     # accent-colored text and links (darker / lighter than the accent: readable)
    track: str           # empty part of rings and bars
    amber: str           # readiness gauge, suspicious cells of the scan
    side_text: str       # left panel: text, rows, selected row
    side_muted: str      # small texts there
    side_card: str
    side_on: str
    toast: str           # the same dark surface in both themes, with ``toast_text`` on it
    toast_text: str
    shadow: str          # soft shadow below a raised card (RGBA hex)


DARK_UI = UiPalette(
    name="dark", page="#0b1817", bar="#0b1817", line="#1f3a38", sidebar="#08130f", panel="#132726",
    panel_border="#1f3a38", field="#0f2120", field_alt="#132726", border="#2b4d4a", card_border="#1f3a38",
    button="#132726", text="#e4f3f0", text_strong="#e4f3f0", text_soft="#e4f3f0", muted="#8ba9a5",
    disabled="#56736f", accent="#16a89b", accent_hover="#4fd8c8", accent_ink="#04211e", accent_soft="#183634",
    accent_bg="#183634", hover_bg="#0f2120", hover_border="#16a89b", indicator="#2b4d4a",
    primary_off_bg="#21403d", primary_off_text="#8ba9a5", note_bg="#183634", backdrop="#b80a2422", arrow="",
    error="#f08080", warning="#f0a03a", info="#6aabf1", pending="#56736f", accent_text="#4fd8c8", track="#21403d",
    amber="#f0a03a", side_text="#dff3f0", side_muted="#8ba9a5", side_card="#102524", side_on="#173b38", toast="#0f2f2d",
    toast_text="#ffffff", shadow="#59000000")

LIGHT_UI = UiPalette(
    name="light", page="#e9f2f1", bar="#e9f2f1", line="#d3e3e1", sidebar="#d3e6e3", panel="#ffffff",
    panel_border="#d3e3e1", field="#f7fbfa", field_alt="#ffffff", border="#c3d6d3", card_border="#d3e3e1",
    button="#ffffff", text="#12302f", text_strong="#12302f", text_soft="#12302f", muted="#5d7977",
    disabled="#9db3b0", accent="#0e9488", accent_hover="#0b766d", accent_ink="#ffffff", accent_soft="#e1f4f1",
    accent_bg="#e1f4f1", hover_bg="#f7fbfa", hover_border="#0e9488", indicator="#c3d6d3",
    primary_off_bg="#e6efee", primary_off_text="#5d7977", note_bg="#e1f4f1", backdrop="#b80a2422",
    arrow="_light", error="#c62828", warning="#8a5a00", info="#1f62d0", pending="#9db3b0", accent_text="#0b766d",
    track="#e6efee", amber="#e08a1e", side_text="#12302f", side_muted="#42605d", side_card="#e8f3f1", side_on="#f6fbfa", toast="#0f2f2d",
    toast_text="#ffffff", shadow="#590f4640")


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
