"""The interface follows docs/ARAYUZ.md: colors, skeleton, one-screen algorithms page, figures, drawer, toast."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QAbstractAnimation, QPoint, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from searchingtih.core.config import AlgorithmSelection, AnalysisConfig  # noqa: E402
from searchingtih.core.pipeline import run_analysis  # noqa: E402
from searchingtih.gui.main_window import NAV_INDEX, SIDEBAR_PX, MainWindow  # noqa: E402
from searchingtih.gui.state import AppState  # noqa: E402
from searchingtih.gui.theme import DARK_UI, LIGHT_UI, UiPalette, stylesheet  # noqa: E402
from searchingtih.gui.widgets.animation import set_reduced_motion  # noqa: E402
from searchingtih.gui.widgets.gauges import BarList, Donut, Gauge, ShareStrip, Slice, TerminalLine, class_slices  # noqa: E402
from searchingtih.gui.widgets.toast import Toast  # noqa: E402
from searchingtih.report.theme import CSS_DARK, CSS_LIGHT  # noqa: E402
from tests.fixtures.synthetic import DatasetSpec, build_dataset  # noqa: E402

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
DESIGN = (Path(__file__).parents[1] / "docs" / "ARAYUZ.md").read_text(encoding="utf-8")
_APP = QApplication.instance() or QApplication([])


@pytest.fixture
def window(tmp_path: Path):
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a", "b"], {
        "train": {f"t{i}": [f"{i % 2} 0.5 0.5 0.2 0.2"] for i in range(6)}, "val": {"v": ["0 0.4 0.5 0.2 0.2"]}}))
    state = AppState(FAST, "tr")
    entry = state.add_dataset(root)
    entry.result, entry.status = run_analysis(root, FAST), "done"
    window = MainWindow(state)
    window.resize(1536, 800)
    window.show()
    _spin(0.05)
    yield window
    set_reduced_motion(False)
    window.close()


def _spin(seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        _APP.processEvents()
        time.sleep(0.002)


def _wait(condition: Callable[[], bool], what: str) -> None:
    """Run the event loop until ``condition`` holds: animations take longer than their duration on a slow machine."""
    end = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < end, f"timed out: {what}"
        _APP.processEvents()
        time.sleep(0.002)


def _ended(animation: QAbstractAnimation) -> bool:
    return animation.state() == QAbstractAnimation.State.Stopped


def _when_open(window: MainWindow, action: Callable[[], None]) -> None:
    """Run ``action`` inside the event loop of the settings as soon as the drawer has slid in completely."""
    def look() -> None:
        dialog = window._settings_dialog
        if dialog is None:                                      # closed too early: ``action`` never runs
            return
        if dialog._shade == 1.0:
            action()
        else:
            QTimer.singleShot(5, look)

    QTimer.singleShot(0, look)


# ------------------------------------------------------------------------------------------ colors
def _variables(selector: str) -> dict[str, str]:
    block = DESIGN[DESIGN.index(selector):]
    values = dict(re.findall(r"--(\w+):\s*(#[0-9a-fA-F]+)", block[:block.index("}")]))
    return {name: "#" + "".join(c * 2 for c in color[1:]) if len(color) == 4 else color for name, color in values.items()}


@pytest.mark.parametrize("selector, palette, css", [(":root {", LIGHT_UI, CSS_LIGHT),
                                                    ("html[data-theme=dark] {", DARK_UI, CSS_DARK)], ids=["light", "dark"])
def test_colors_are_the_ones_of_the_design(selector: str, palette: UiPalette, css: dict[str, str]) -> None:
    """Every variable of the design file has exactly that value in the application and in the reports."""
    design = _variables(selector)
    fields = {"bg": "page", "ink": "text", "mut": "muted", "line": "line", "card": "panel", "tint": "accent_soft",
              "soft": "hover_bg", "track": "track", "teal": "accent", "teal2": "accent_text", "amber": "amber",
              "sb": "sidebar", "sbink": "side_text", "sbc": "side_card", "sbc2": "side_on"}
    assert set(design) == set(fields)
    for name, color in design.items():
        assert getattr(palette, fields[name]) == color, name
        assert css.get(name, color) == color, name


def _luminance(color: str) -> float:
    parts = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


@pytest.mark.parametrize("ink", ["text", "muted", "accent_text", "error", "warning", "info"])
@pytest.mark.parametrize("surface", ["page", "panel", "field"])
def test_dark_theme_text_contrast(ink: str, surface: str) -> None:
    a, b = sorted((_luminance(getattr(DARK_UI, ink)), _luminance(getattr(DARK_UI, surface))), reverse=True)
    assert (a + 0.05) / (b + 0.05) >= 4.5


def test_stylesheet_has_no_fixed_color() -> None:
    source = (Path(__file__).parents[1] / "searchingtih" / "gui" / "theme.qss").read_text(encoding="utf-8")
    assert not re.search(r"#[0-9a-fA-F]{3,8}\s*[;,)]|rgba?\(", source) and "@" not in stylesheet(DARK_UI)


# ------------------------------------------------------------------------------------------ skeleton
def test_left_panel_and_sliding_pill(window: MainWindow) -> None:
    assert SIDEBAR_PX == 272
    slide = window.nav._slide
    window._go(NAV_INDEX["datasets"])
    _wait(lambda: _ended(slide), "end of the slide")
    assert window.nav.indicator.geometry() == window.nav.button(NAV_INDEX["datasets"]).geometry()
    window._go(NAV_INDEX["results"])
    assert not _ended(slide)
    slide.setCurrentTime(120)                                   # a frame at this moment, however fast the machine is
    between = window.nav.indicator.x()
    _wait(lambda: _ended(slide), "end of the slide")
    assert window.nav.button(0).x() < between < window.nav.indicator.x()
    assert window.nav.indicator.geometry() == window.nav.button(NAV_INDEX["results"]).geometry()


@pytest.mark.parametrize("language", ["tr", "en"])
def test_algorithms_page_is_one_screen(real_font, window: MainWindow, language: str) -> None:
    """1536 × 800 (a 1080p screen at 125 %): cards, panels and the start bar are visible without scrolling."""
    window.state.set_language(language)
    window._go(NAV_INDEX["algorithms"])
    for card in window.dashboard._cards:
        window.dashboard._on_focus(card.algorithm_id)
        _spin(0.03)
        area = window.pages.currentWidget()
        assert (area.verticalScrollBar().maximum(), area.horizontalScrollBar().maximum()) == (0, 0), card.algorithm_id
    dock = window.dashboard.dock
    assert dock.isVisible() and dock.geometry().bottom() == area.height() - 1


def test_buttons_move_below_the_tabs_in_a_narrow_window(real_font, window: MainWindow) -> None:
    assert window._top_grid.itemAtPosition(0, 2) is not None
    window.resize(1136, 700)                                    # a small laptop, or 1080p at 150 %
    _spin(0.05)
    assert window.width() == 1136 and window.theme_switch.isVisible()
    actions, nav = window._actions, window.nav
    assert actions.y() >= nav.geometry().bottom() and actions.geometry().right() <= window.top_bar.width()
    for index in range(len(NAV_INDEX)):
        window._go(index)
        _spin(0.02)
        assert window.pages.currentWidget().horizontalScrollBar().maximum() == 0, index


# ------------------------------------------------------------------------------------------ figures
def test_figures_grow_when_shown_and_keep_their_values() -> None:
    gauge = Gauge(DARK_UI)
    gauge.set_score(67)
    gauge.show()
    _wait(lambda: 0 <= gauge.grown < 1, "first frame")
    set_reduced_motion(True)
    try:
        gauge.set_score(80)
        assert gauge.grown == 1.0 and gauge.accessibleName() == "80/100"
        gauge.set_score(None)
        gauge.grab()
        strip = ShareStrip(DARK_UI)
        strip.set_slices([Slice("s", 0.0, "#112233"), Slice("m", 40.0, "#112233"), Slice("l", 60.0, "#445566")])
        assert [s.label for s in strip.slices] == ["m", "l"]
        strip.grab()
    finally:
        set_reduced_motion(False)


def test_donut_knows_the_slice_under_the_pointer() -> None:
    donut = Donut(DARK_UI, [Slice("a", 3, "#112233"), Slice("b", 1, "#445566")], "train", "4")
    donut.resize(120, 120)
    assert donut.slice_at(60 + 46, 60) == 0 and donut.slice_at(60 - 33, 60 - 33) == 1
    assert donut.slice_at(60, 60) == -1 and donut.slice_at(2, 2) == -1
    donut._hover(1)
    donut.grab()
    Donut(DARK_UI, [], "test", "0").grab()                       # an empty split has no slices


def test_small_classes_become_one_slice(tmp_path: Path) -> None:
    root = build_dataset(tmp_path / "ds", DatasetSpec([f"c{i}" for i in range(12)], {
        "train": {"t": [f"{c} 0.5 0.5 0.1 0.{1 + c % 8}" for c in range(12)]}, "val": {"v": ["0 0.5 0.5 0.2 0.2"]}}))
    boxes = run_analysis(root, FAST).distribution.class_boxes
    slices = class_slices(boxes, [f"c{i}" for i in range(12)], ["train", "valid"], ["#111111"] * 8, "#999999",
                          lambda count: f"other {count}")
    assert [s.label for s in slices["train"]] == [*(f"c{i}" for i in range(7)), "other 5"]
    assert sum(s.value for s in slices["train"]) == 12 and slices["train"][-1].value == 5


def test_bars_are_relative_to_the_largest() -> None:
    bars = BarList(LIGHT_UI)
    bars.set_rows([("a <b>x</b>", 10, "10"), ("b", 5, "5"), ("c", 0, "0")])
    from searchingtih.gui.widgets.gauges import _Bar
    assert [bar.share for bar in bars.findChildren(_Bar)][-3:] == [1.0, 0.5, 0.0]
    bars.set_rows([("only", 0, "0")])
    assert bars.rows == [("only", 0, "0")]


def test_terminal_types_but_text_is_complete_at_once() -> None:
    line = TerminalLine()
    line.setText("yolo detect train data=x.yaml")
    line.show()
    _spin(0.03)
    assert line.text() == "yolo detect train data=x.yaml"
    height = line.heightForWidth(150)
    _wait(lambda: line._typed == len(line.text()), "end of the typing")
    assert line.heightForWidth(150) == height     # the page does not jump
    from PySide6.QtWidgets import QLabel
    assert height >= QLabel.heightForWidth(line, 150) > 0       # nothing is cut off
    line._cursor = True
    QTest.mouseClick(line, Qt.MouseButton.LeftButton)
    line.setSelection(0, len(line.text()))
    assert line.selectedText() == line.text()                   # the cursor is painted, never copied


# ------------------------------------------------------------------------------------------ toast and drawer
def test_toast_slides_in_and_leaves(window: MainWindow) -> None:
    window._show_banner(("gui.banner.finished", {"name": "x", "count": 1, "errors": 0, "score": 50}))
    toast: Toast = window.toast
    _wait(lambda: _ended(toast._slide), "way in")
    assert toast.isVisible() and toast.geometry().right() < window.centralWidget().width()
    assert toast.y() >= window.top_bar.height()                # never over the theme switch and the buttons
    toast.action.click()
    assert window._banner_message is None and window.pages.currentIndex() == NAV_INDEX["results"]
    _wait(lambda: not toast.isVisible(), "way out")
    window._status("gui.status.copied_path")
    assert toast.isVisible() and not toast.action.isVisible()


def test_settings_slide_over_the_window_and_close_by_a_click_beside_them(window: MainWindow) -> None:
    seen: list[object] = []

    def look() -> None:
        dialog = window._settings_dialog
        seen.append((dialog.isWindow(), dialog.size() == window.size(), dialog.drawer.width(),
                     dialog.drawer.geometry().right() == dialog.width() - 1, window.shortcuts["start"].isEnabled()))
        for _ in range(12):                                     # Tab never leaves the drawer
            QTest.keyClick(window.focusWidget(), Qt.Key.Key_Tab)
            seen.append(dialog.drawer.isAncestorOf(window.focusWidget()))
        QTest.mouseClick(dialog, Qt.MouseButton.LeftButton, pos=QPoint(20, 300))

    _when_open(window, look)
    window.open_settings()
    assert seen[0] == (False, True, 420, True, False) and all(seen[1:]) and len(seen) == 13
    assert window._settings_dialog is None and window.shortcuts["start"].isEnabled()


def test_scan_shows_the_stages(window: MainWindow) -> None:
    overlay = window.overlay
    overlay.show_running("x", 0.0)
    overlay.set_progress(0.5, "…", "leakage")
    _wait(lambda: bool(overlay._hits), "first box found")
    assert [key for key, _ in overlay._stages].index("leakage") == 4
    assert overlay._card().contains(overlay.cancel_button.geometry().toRectF())
    overlay.grab()
    overlay.dismiss()


def test_long_class_names_do_not_widen_the_results(real_font) -> None:
    from searchingtih.gui.widgets.gauges import DonutRow
    row = DonutRow(DARK_UI)
    row.set_donuts([("train", "5", [Slice("n" * 200 + str(i), 1, "#112233") for i in range(5)])])
    assert row.minimumSizeHint().width() < 480


def test_shown_score_is_never_rounded_up() -> None:
    from searchingtih.core.advisor.readiness import whole_points
    assert [whole_points(s) for s in (0.0, 64.53, 99.5, 100.0, 66.99999999999999)] == [0, 64, 99, 100, 67]


def test_double_click_on_settings_leaves_them_open_and_focus_returns(window: MainWindow) -> None:
    field = window.validation_page.search
    window._go(NAV_INDEX["validation"])
    field.setFocus()
    seen: list[bool] = []

    def second_click() -> None:
        QTest.mouseClick(window._settings_dialog, Qt.MouseButton.LeftButton, pos=QPoint(20, 30))

    def look() -> None:
        seen.append(window._settings_dialog._result is None and window._settings_dialog._shade == 1.0)
        window._settings_dialog.accept()

    QTimer.singleShot(0, second_click)                          # the drawer has just begun to slide in
    _when_open(window, look)
    window.open_settings()
    assert seen == [True] and window.focusWidget() is field


def test_tab_stays_in_the_analysis_window_and_shortcuts_rest(window: MainWindow) -> None:
    overlay = window.overlay
    overlay.show_running("x", 0.0)
    overlay.setFocus()
    seen = []
    for _ in range(4):
        QTest.keyClick(window.focusWidget(), Qt.Key.Key_Tab)
        seen.append(window.focusWidget())
    assert seen == [overlay.cancel_button, overlay.background_button] * 2
    page = window.pages.currentIndex()
    window.shortcuts["page7"].activated.emit()
    assert window.pages.currentIndex() == page
    overlay.dismiss()


def test_wheel_over_the_message_and_the_start_bar_scrolls_the_page(window: MainWindow) -> None:
    from PySide6.QtCore import QPointF
    window.resize(1500, 560)
    window._go(NAV_INDEX["algorithms"])
    window._status("gui.status.report_written", path="C:/" + "folder/" * 40 + "report.html")
    _wait(lambda: _ended(window.toast._slide), "way in")
    bar = window.pages.currentWidget().verticalScrollBar()
    assert window.toast.label.text().endswith("report.html") and "folder" in window.toast.label.toolTip()
    for widget in (window.toast.label, window.dashboard.dock_info):
        bar.setValue(0)
        QTest.wheelEvent(window.windowHandle(), QPointF(widget.mapTo(window, widget.rect().center())), QPoint(0, -120))
        _APP.processEvents()
        assert bar.value() > 0
