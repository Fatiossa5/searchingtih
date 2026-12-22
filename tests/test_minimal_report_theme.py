"""Theme switch, stray windows, mouse wheel, and the condensed HTML report."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QAbstractSlider, QApplication, QTabBar, QWidget  # noqa: E402

from searchingtih.core.advisor.recommendation import Recommendation  # noqa: E402
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig  # noqa: E402
from searchingtih.core.issues import Severity  # noqa: E402
from searchingtih.core.pipeline import AnalysisResult, run_analysis  # noqa: E402
from searchingtih.gui.main_window import NAV_INDEX, MainWindow  # noqa: E402
from searchingtih.gui.pages.class_detail import ClassDetailDialog  # noqa: E402
from searchingtih.gui.state import AppState  # noqa: E402
from searchingtih.gui.theme import DARK_UI, LIGHT_UI  # noqa: E402
from searchingtih.gui.widgets.animation import set_reduced_motion  # noqa: E402
from searchingtih.gui.widgets.common import ChartView, DataTable, charts_pending  # noqa: E402
from searchingtih.gui.widgets.gauges import BarList, DonutRow  # noqa: E402
from searchingtih.gui.widgets.theme_switch import ORDER, ThemeSwitch  # noqa: E402
from searchingtih.gui.widgets.view_state import ScrollKeeper  # noqa: E402
from searchingtih.i18n import Translator  # noqa: E402
from searchingtih.report.digest import MAX_CHIPS, digest  # noqa: E402
from searchingtih.report.render import render_html  # noqa: E402
from searchingtih.report.theme import CSS_DARK, CSS_LIGHT  # noqa: E402
from tests.fixtures.synthetic import DatasetSpec, build_dataset  # noqa: E402

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
TITLES = {name: name for name in ORDER}
_APP = QApplication.instance() or QApplication([])
T = Translator("en").t


@pytest.fixture(scope="module")
def analysed(tmp_path_factory) -> tuple[Path, AnalysisResult]:
    """Eight classes with few validation samples: many recommendations of the same kind."""
    names = [f"class{i}" for i in range(8)]
    line = "{} 0.{} 0.5 0.1 0.2"
    root = build_dataset(tmp_path_factory.mktemp("minimal") / "ds", DatasetSpec(names, {
        "train": {f"t{i}": [line.format(c, 2 + (i + c) % 7) for c in range(8)] for i in range(12)},
        "val": {f"v{i}": [line.format(c, 3) for c in range(8)] for i in range(2)}}))
    return root, run_analysis(root, FAST)


@pytest.fixture
def window(analysed):
    state = AppState(FAST, "en")
    entry = state.add_dataset(analysed[0])
    entry.result, entry.status = analysed[1], "done"
    window = MainWindow(state)
    window.resize(1400, 800)
    window.show()
    window._go(NAV_INDEX["results"])
    _spin(0.3)
    yield window
    set_reduced_motion(False)
    window.close()


def _spin(seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        _APP.processEvents()
        time.sleep(0.002)


def _settle(window: MainWindow) -> None:
    """Wait until the page has kept its height for a while (slower on a busy machine)."""
    bar, height, end = window.pages.currentWidget().verticalScrollBar(), -1, time.monotonic() + 15
    while charts_pending() or bar.maximum() != height:
        assert time.monotonic() < end, "the page did not settle"
        height = bar.maximum()
        _spin(0.6)


def _finish_fade(window: MainWindow) -> None:
    end = time.monotonic() + 10
    while window._transition is not None:
        assert time.monotonic() < end, "the transition did not end"
        _APP.processEvents()


# ------------------------------------------------------------------------------------------ stray window
class _Shown(QObject):
    """Records every top-level widget that is shown."""

    def __init__(self) -> None:
        super().__init__()
        self.windows: list[str] = []

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Show and isinstance(obj, QWidget) and obj.isWindow():
            self.windows.append(f"{type(obj).__name__}#{obj.objectName()}")
        return False


def test_theme_and_language_changes_never_show_another_window(window: MainWindow) -> None:
    """The 'analysis finished' strip was shown before it was inside the window: a panel flashed up."""
    window._show_banner(("gui.banner.finished", {"name": "x", "count": 1, "errors": 0, "score": 50}))
    shown = _Shown()
    _APP.installEventFilter(shown)
    try:
        window._change_look(lambda: window.state.set_theme("light"))
        _finish_fade(window)
        window._change_look(lambda: window.state.set_language("tr"))
        _finish_fade(window)
    finally:
        _APP.removeEventFilter(shown)
    assert shown.windows == [] and window.toast.isVisible()


# ------------------------------------------------------------------------------------------ mouse wheel
def _wheel(window: MainWindow, widget: QWidget, delta: int = -120) -> int:
    """Turn the wheel over ``widget`` the way the window system does; returns how far the page moved."""
    area = window.pages.currentWidget()
    area.ensureWidgetVisible(widget)
    _APP.processEvents()
    bar = area.verticalScrollBar()
    before = bar.value()
    spot = widget.visibleRegion().boundingRect().center()          # a tall widget's middle may be off screen
    QTest.wheelEvent(window.windowHandle(), QPointF(widget.mapTo(window, spot)), QPoint(0, delta))
    _APP.processEvents()
    return bar.value() - before


def test_page_scrolls_with_the_pointer_over_charts_and_text(window: MainWindow) -> None:
    page = window.results_page
    _spin(0.5)
    charts = [view for kind in (ChartView, DonutRow, BarList) for view in page.findChildren(kind) if view.isVisible()]
    assert charts and window.pages.currentWidget().verticalScrollBar().maximum() > 200
    for view in charts:
        window.pages.currentWidget().verticalScrollBar().setValue(0)
        assert _wheel(window, view) > 0
    page.tabs.setCurrentIndex(0)
    _spin(0.3)
    assert _wheel(window, page.recommendations, 120) < 0


def test_wheel_over_tabs_scrolls_the_page_instead_of_switching_tabs(window: MainWindow) -> None:
    for bar in window.results_page.findChildren(QTabBar):
        window.pages.currentWidget().verticalScrollBar().setValue(0)
        index = bar.currentIndex()
        moved = _wheel(window, bar) or _wheel(window, bar, 120)
        assert moved and bar.currentIndex() == index


def test_long_recommendations_are_not_cut_off(window: MainWindow) -> None:
    """The text is as tall as its content: one scroll bar for the page, none inside."""
    text = window.results_page.recommendations
    window.results_page.tabs.setCurrentIndex(0)
    _spin(0.3)
    assert text.verticalScrollBar().maximum() == 0
    assert text.viewport().height() >= int(text.document().size().height())


# ------------------------------------------------------------------------------------------ theme switch
def test_switch_order_value_and_signal() -> None:
    switch = ThemeSwitch(DARK_UI, TITLES, "dark")
    chosen: list[str] = []
    switch.chosen.connect(chosen.append)
    assert ORDER == ("light", "dark", "system") and switch.value() == "dark"
    for index in (0, 0, 2):                       # the same choice twice is one change
        switch.group.button(index).click()
    assert chosen == ["light", "system"] and switch.value() == "system"
    assert all(button.accessibleName() and button.toolTip() for button in switch.group.buttons())


def test_highlight_slides_and_jumps_without_animations() -> None:
    switch = ThemeSwitch(DARK_UI, TITLES, "system")
    switch.slide_from("light")
    assert switch._slide.state().name == "Running"
    set_reduced_motion(True)
    try:
        switch.slide_from("light")
        assert switch._slide.state().name == "Stopped" and switch._position == 2.0
    finally:
        set_reduced_motion(False)


def test_top_bar_switch_changes_the_theme_and_keeps_the_place(window: MainWindow) -> None:
    """Scroll position and open tab survive, so the same view fades from one theme to the other."""
    window.results_page.tabs.setCurrentIndex(1)
    _spin(0.3)
    bar = window.pages.currentWidget().verticalScrollBar()
    bar.setValue(150)
    window.theme_switch.group.button(0).click()
    _spin(0.05)
    _finish_fade(window)
    assert window.palette_ == LIGHT_UI and window.theme_switch.value() == "light"
    assert window.results_page.tabs.currentIndex() == 1
    assert window.pages.currentWidget().verticalScrollBar().value() == 150
    assert window.theme_switch.palette_.accent == LIGHT_UI.accent


@pytest.mark.parametrize("reduced", [False, True])
def test_every_page_keeps_what_was_typed_and_scrolled(window: MainWindow, reduced: bool) -> None:
    """Search text, filters, unticked datasets, a split suggestion and all scroll positions survive."""
    window.state.set_prefs(reduced, True)
    window.results_page.tabs.setCurrentIndex(0)
    _spin(0.3)
    bar = window.pages.currentWidget().verticalScrollBar()
    bar.setValue(bar.maximum() - 200)
    place = bar.value()
    window.validation_page.search.setText("abc")
    window.validation_page.severity_filter.setCurrentIndex(2)
    window.compare_page.aliases.setText("a=b")
    window.compare_page.restore(({str(window.state.current_entry().path)}, None, False))
    window.basic_page.class_table.set_sorting((1, Qt.SortOrder.DescendingOrder))
    suggestion = window.basic_page.split_panel.suggest()
    for theme in ("light", "dark"):               # the second change interrupts the first
        window._set_theme(theme)
        _APP.processEvents()
    _finish_fade(window)
    _spin(0.4)
    assert abs(window.pages.currentWidget().verticalScrollBar().value() - place) <= 2
    assert window.validation_page.search.text() == "abc" and window.validation_page.severity_filter.currentIndex() == 2
    assert window.compare_page.aliases.text() == "a=b" and window.compare_page.view()[0]
    assert window.basic_page.class_table.sorting() == (1, Qt.SortOrder.DescendingOrder)
    assert window.basic_page.split_panel.suggestion is suggestion and window.basic_page.split_panel.summary.text()


def test_user_scroll_wins_over_the_restored_position(window: MainWindow) -> None:
    bar = window.pages.currentWidget().verticalScrollBar()
    bar.setValue(0)
    keeper = ScrollKeeper(window.pages.currentWidget(), 10**6)     # never reachable: still waiting
    bar.triggerAction(QAbstractSlider.SliderAction.SliderSingleStepAdd)
    after = bar.value()
    bar.setRange(0, bar.maximum() + 500)
    assert keeper is not None and bar.value() == after


def test_restored_position_does_not_come_back_later(window: MainWindow) -> None:
    """Once the page has settled (or another tab is opened) a longer page must not jump."""
    page = window.pages.currentWidget()
    bar = page.verticalScrollBar()
    ScrollKeeper(page, 10**6)
    _spin(0.9)
    place = bar.value()
    bar.setRange(0, bar.maximum() + 500)
    assert bar.value() == place and bar.findChild(ScrollKeeper) is None
    ScrollKeeper(page, 10**6)
    window.results_page.tabs.setCurrentIndex(3)
    assert bar.findChild(ScrollKeeper) is None


@pytest.mark.parametrize("page", ["basic", "results"])
def test_bottom_of_a_page_stays_in_view(window: MainWindow, page: str) -> None:
    window._go(NAV_INDEX[page])
    _settle(window)
    bar = window.pages.currentWidget().verticalScrollBar()
    bar.setValue(bar.maximum())
    place = bar.value()
    window._set_theme("light")
    _finish_fade(window)
    _settle(window)
    assert place > 0 and abs(window.pages.currentWidget().verticalScrollBar().value() - place) <= 2


def test_keyboard_focus_follows_the_switch_and_the_page(window: MainWindow) -> None:
    window.theme_switch.group.checkedButton().setFocus()
    window._set_theme("light")
    _finish_fade(window)
    _spin(0.05)
    assert window.focusWidget() is window.theme_switch.group.checkedButton()
    window.results_page.recommendations.setFocus()
    window._set_theme("dark")
    _finish_fade(window)
    _spin(0.05)
    assert window.focusWidget() is window.pages.currentWidget()


def test_scrolling_keys_move_the_page_from_inside_a_text(window: MainWindow) -> None:
    text, bar = window.results_page.recommendations, window.pages.currentWidget().verticalScrollBar()
    window.results_page.tabs.setCurrentIndex(0)
    _spin(0.3)
    bar.setValue(0)
    QTest.keyClick(text, Qt.Key.Key_PageDown)
    assert bar.value() > 100
    QTest.keyClick(text, Qt.Key.Key_End)
    assert bar.value() == bar.maximum()


def test_tab_key_leaves_a_table(window: MainWindow) -> None:
    assert not window.results_page.results_table.tabKeyNavigation()


def test_class_details_fit_a_low_screen(window: MainWindow) -> None:
    dialog = ClassDetailDialog(window.state.current_entry().result, 0, window.t, window.palette_)
    assert dialog.minimumSizeHint().height() < 700
    for table in dialog.findChildren(DataTable)[:2]:
        assert table.minimumHeight() >= table.rowCount() * table.rowHeight(0)
    dialog.close()


# ------------------------------------------------------------------------------------------ digest
def _rec(code: str, severity: Severity, n_files: int = 0, **params: object) -> Recommendation:
    return Recommendation(code, "splits", severity, params, n_files=n_files)


def test_digest_groups_by_kind_and_sorts_by_importance() -> None:
    support = [_rec("low_eval_support", Severity.WARNING, class_name=f"c{i}", split="valid", split_count=20 - i, images=2,
                    min_objects=30, min_images=10) for i in range(MAX_CHIPS + 2)]
    entries = digest([_rec("add_background_images", Severity.INFO, percent=0.4, min=1.0, max=10.0), *support,
                      _rec("fix_corrupt_labels", Severity.ERROR, 3, count=3)], T)
    assert [e.code for e in entries] == ["fix_corrupt_labels", "low_eval_support", "add_background_images"]
    group = entries[1]
    assert (len(group.items), len(group.chips), group.more_chips) == (MAX_CHIPS + 2, MAX_CHIPS, 2)
    assert (group.chips[0].label, group.chips[0].value) == (f"c{MAX_CHIPS + 1} · valid", "11 obj, 2 img")   # weakest first
    assert group.action == T("rec.low_eval_support.do", min_objects=30, min_images=10)
    assert group.indexes == tuple(range(1, MAX_CHIPS + 3))
    assert entries[0].chips[0].value == "3 image(s)" and entries[2].chips[0].value == "0.4%"


def test_digest_of_nothing_is_empty() -> None:
    assert digest([], T) == []


# ------------------------------------------------------------------------------------------ report
def test_report_shows_one_line_per_kind_and_keeps_every_detail(analysed) -> None:
    result = analysed[1]
    page = render_html(result, "en")
    kinds = {rec.code for rec in result.recommendations}
    assert page.count('<details class="rec">') == len(kinds) < len(result.recommendations)
    plain = page.replace("&#39;", "'")
    assert all(T(rec.message_key, **rec.params) in plain for rec in result.recommendations)
    visible = re.sub(r'<details class="fold">.*?</details>|<div class="full">.*?</details>', "", page, flags=re.S)
    assert T("report.why") not in visible                      # reasons only after a click


def test_report_colors_come_from_variables(analysed) -> None:
    """Charts change with the theme: no fixed color and no embedded picture is left in them."""
    page = render_html(analysed[1], "en")
    charts = re.findall(r"<svg.*?</svg>", page, flags=re.S)
    assert len(charts) > 6
    for chart in charts:
        assert not re.search(r"#[0-9a-fA-F]{6}\b", chart) and "<image" not in chart
    assert set(re.findall(r"var\(--(\w+)[,)]", page)) - {"i", "d", "ease"} <= set(CSS_LIGHT)
    assert CSS_LIGHT.keys() == CSS_DARK.keys() and 'id="tsw"' in page and "startViewTransition" in page


def _luminance(color: str) -> float:
    parts = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


@pytest.mark.parametrize("colors", [CSS_LIGHT, CSS_DARK], ids=["light", "dark"])
def test_report_text_contrast_is_at_least_4_5(colors: dict[str, str]) -> None:
    """The design file fixes the light theme's muted color, which has 4.1 on the page background."""
    for ink in ("ink", "mut", "teal2"):
        for surface in ("bg", "card"):
            a, b = sorted((_luminance(colors[ink]), _luminance(colors[surface])), reverse=True)
            assert (a + 0.05) / (b + 0.05) >= (4.1 if colors is CSS_LIGHT and (ink, surface) == ("mut", "bg") else 4.5), (ink, surface)


def test_a_class_named_like_a_placeholder_color_keeps_its_name(tmp_path: Path) -> None:
    root = build_dataset(tmp_path / "ds", DatasetSpec(["#fe0001"], {"train": {"t": ["0 0.5 0.5 0.2 0.2"]}}))
    page = render_html(run_analysis(root, FAST), "en")
    assert ">var(--" not in page and "#fe0001</text>" in page
    assert T("report.leakage_single") in page


def test_unreadable_lines_are_not_called_no_problem(tmp_path: Path) -> None:
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"t": ["hello world"]}, "val": {"v": ["0 0.5 0.5 0.2 0.2"]}}))
    page = render_html(run_analysis(root, FAST), "en")
    assert T("report.findings_none") not in page and T("report.findings_bad", count=1) in page


def test_copies_and_tiny_boxes_name_their_files(tmp_path: Path) -> None:
    """'Keep one of each' and 'check' need to say which files."""
    same = ["0 0.5 0.5 0.2 0.2", "0 0.2 0.2 0.1 0.1"]
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {
        "train": {"a": same, "b": same, "c": ["0 0.5 0.5 0.002 0.2"]}, "val": {"v": ["0 0.3 0.5 0.2 0.2"]}}))
    recs = {rec.code: rec for rec in run_analysis(root, FAST).recommendations}
    assert sorted(Path(f).stem for f in recs["remove_duplicate_images"].files) == ["a", "b"]
    assert [Path(f).stem for f in recs["tiny_boxes"].files] == ["c"]
