"""Algorithm selection cards and title bars in the theme colors."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from searchingtih.core.algorithms import get_algorithm, list_algorithms  # noqa: E402
from searchingtih.gui import titlebar  # noqa: E402
from searchingtih.gui.theme import DARK_UI, LIGHT_UI, assets_dir, stylesheet  # noqa: E402
from searchingtih.gui.widgets.algorithms import AlgorithmCard  # noqa: E402
from searchingtih.i18n import Translator  # noqa: E402

_APP = QApplication.instance() or QApplication([])
T = Translator("tr").t


def _click(widget, button=Qt.MouseButton.LeftButton) -> None:
    event = QMouseEvent(QMouseEvent.Type.MouseButtonPress, QPointF(4, 4), QPointF(4, 4), button, button,
                        Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, event)


def test_click_anywhere_on_the_card_toggles_it_and_shows_its_parameters() -> None:
    card = AlgorithmCard(get_algorithm("kmeans"), T, checked=False)
    toggled, focused = [], []
    card.toggled.connect(lambda algorithm_id, on: toggled.append((algorithm_id, on)))
    card.focused.connect(focused.append)
    _click(card)
    assert card.check.isChecked() and card.property("selected") == "true"
    assert toggled == [("kmeans", True)] and focused == ["kmeans"]
    _click(card.findChild(QLabel, "algoDesc"))          # labels pass the click on to the card
    assert not card.check.isChecked() and card.property("selected") == "false"


def test_card_shows_what_a_finding_means_instead_of_a_covering_tooltip() -> None:
    card = AlgorithmCard(get_algorithm("isolation_forest"), T, checked=True)
    footer = card.findChild(QLabel, "algoFooter")
    assert footer.text() == T("gui.algo.finding_line", finding=T("algo.isolation_forest.finding"))
    assert card.toolTip() == ""


def test_card_of_a_missing_package_cannot_be_toggled_and_shows_how_to_install(monkeypatch) -> None:
    import searchingtih.gui.widgets.algorithms as module
    monkeypatch.setattr(module, "is_available", lambda algorithm: False)
    algorithm = list_algorithms()[0]
    card = AlgorithmCard(algorithm, T, checked=True)
    _click(card)
    assert not card.check.isChecked() and card.property("available") == "false"
    footer = card.findChild(QLabel, "algoFooter").text()
    assert footer == T("gui.algo.not_installed", package=algorithm.pip_name or algorithm.requires)


@pytest.mark.parametrize("palette, suffix", [(DARK_UI, ""), (LIGHT_UI, "_light")])
def test_checked_box_draws_a_check_mark_in_the_theme_ink(palette, suffix) -> None:
    sheet = stylesheet(palette)
    assert f"/check{suffix}.png" in sheet
    assert (assets_dir() / f"check{suffix}.png").is_file()


def test_colorref_is_windows_byte_order() -> None:
    assert titlebar._colorref("#112233") == 0x332211
    assert titlebar._colorref("#050607") == 0x070605


def test_title_bar_is_left_alone_outside_the_native_windows_platform(monkeypatch) -> None:
    """The tests' offscreen platform (and Linux) never reach the Windows API."""
    monkeypatch.setattr(titlebar.ctypes, "windll", None, raising=False)    # any use would raise
    titlebar.follow(DARK_UI)
    titlebar.paint(_APP.topLevelWindows()[0] if _APP.topLevelWindows() else None, DARK_UI)
    assert titlebar._palette is DARK_UI


def test_paint_sets_dark_mode_and_caption_colors(monkeypatch) -> None:
    calls: list[tuple[int, int]] = []

    class Dwm:
        @staticmethod
        def DwmSetWindowAttribute(hwnd, attribute, data, size):  # noqa: N802 - Windows API name
            calls.append((attribute, data._obj.value))
            return 0

    monkeypatch.setattr(titlebar, "_native", lambda: True)
    monkeypatch.setattr(titlebar.ctypes, "windll", type("W", (), {"dwmapi": Dwm})(), raising=False)

    class Window:
        @staticmethod
        def winId() -> int:  # noqa: N802 - Qt API name
            return 1234

    titlebar.paint(Window(), DARK_UI)
    assert dict(calls) == {titlebar.DWMWA_USE_IMMERSIVE_DARK_MODE: 1,
                           titlebar.DWMWA_CAPTION_COLOR: titlebar._colorref(DARK_UI.bar),
                           titlebar.DWMWA_TEXT_COLOR: titlebar._colorref(DARK_UI.text),
                           titlebar.DWMWA_BORDER_COLOR: titlebar._colorref(DARK_UI.line)}
    calls.clear()
    titlebar.paint(Window(), LIGHT_UI)
    assert dict(calls)[titlebar.DWMWA_USE_IMMERSIVE_DARK_MODE] == 0
