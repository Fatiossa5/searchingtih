"""Behaviour of the redesigned interface that test_design.py does not cover: toast, dock, page entrance, icons,
figures, settings drawer, analysis stages, dock text and the ring of the HTML report.

Nothing here depends on how fast the machine is: animations are waited for with a generous limit
(:func:`_wait`), and states that only last a moment are read right after the call that causes them.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QAbstractAnimation, QPoint, QRectF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget  # noqa: E402

from searchingtih.core.advisor.readiness import Readiness  # noqa: E402
from searchingtih.core.algorithms import list_algorithms  # noqa: E402
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig  # noqa: E402
from searchingtih.core.pipeline import AnalysisResult, run_analysis  # noqa: E402
from searchingtih.core.progress import STAGES  # noqa: E402
from searchingtih.gui.main_window import NAV_INDEX, MainWindow  # noqa: E402
from searchingtih.gui.pictures import asset  # noqa: E402
from searchingtih.gui.settings_dialog import DRAWER_PX, SettingsDialog  # noqa: E402
from searchingtih.gui.state import AppState  # noqa: E402
from searchingtih.gui.theme import LIGHT_UI  # noqa: E402
from searchingtih.gui.widgets import animation as motion  # noqa: E402
from searchingtih.gui.widgets import toast as toast_module  # noqa: E402
from searchingtih.gui.widgets.common import FLOAT_PX, DockedArea, FloatingIcon  # noqa: E402
from searchingtih.gui.widgets.gauges import BarList, DonutRow, Legend, Slice, _Bar  # noqa: E402
from searchingtih.gui.widgets.icons import ICONS, draw_icon  # noqa: E402
from searchingtih.gui.widgets.overlay import STAGE_PX, AnalysisOverlay  # noqa: E402
from searchingtih.gui.widgets.toast import ACTION_MS, EDGE_PX, PLAIN_MS, Toast  # noqa: E402
from searchingtih.i18n import Translator  # noqa: E402
from searchingtih.report import render  # noqa: E402
from tests.fixtures.synthetic import DatasetSpec, build_dataset  # noqa: E402

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
LIMIT_S = 60                                    # only an upper limit for a very busy machine
RUNNING = QAbstractAnimation.State.Running
_APP = QApplication.instance() or QApplication([])
TR, EN = Translator("tr").t, Translator("en").t


def _wait(condition: Callable[[], bool], what: str = "condition") -> None:
    """Run the event loop until ``condition`` holds."""
    end = time.monotonic() + LIMIT_S
    while not condition():
        assert time.monotonic() < end, f"timed out: {what}"
        _APP.processEvents()
        time.sleep(0.002)


@pytest.fixture(autouse=True)
def _full_motion() -> Iterator[None]:
    motion.set_reduced_motion(False)
    yield
    motion.set_reduced_motion(False)


class Host(QWidget):
    """A window whose 'active' state the test decides."""

    active = True

    def isActiveWindow(self) -> bool:  # noqa: N802 - Qt API
        return self.active


@pytest.fixture
def host() -> Iterator[Host]:
    host = Host()
    host.resize(1000, 600)
    host.show()
    yield host
    host.close()


@pytest.fixture(scope="module")
def analysed(tmp_path_factory) -> tuple[Path, AnalysisResult]:
    root = build_dataset(tmp_path_factory.mktemp("gaps") / "ds", DatasetSpec(["a", "b"], {
        "train": {f"t{i}": [f"{i % 2} 0.5 0.5 0.2 0.2"] for i in range(6)}, "val": {"v": ["0 0.4 0.5 0.2 0.2"]}}))
    return root, run_analysis(root, FAST)


@pytest.fixture
def window(analysed) -> Iterator[MainWindow]:
    state = AppState(FAST, "tr")
    entry = state.add_dataset(analysed[0])
    entry.result, entry.status = analysed[1], "done"
    window = MainWindow(state)
    window.resize(1536, 800)
    window.show()
    _APP.processEvents()
    yield window
    window.close()


# ------------------------------------------------------------------------------------------ toast
@pytest.fixture
def toast(host: Host) -> Toast:
    toast = Toast(host, "Close")
    toast.underMouse = lambda: False                            # wherever the real pointer is
    return toast


def _settled(toast: Toast) -> bool:
    return toast._slide.state() != RUNNING


def _at_home(toast: Toast) -> bool:
    parent = toast.parentWidget()
    return toast.isVisible() and toast.x() + toast.width() == parent.width() - EDGE_PX and toast.y() == toast.top


def test_toast_leaves_by_itself(toast: Toast, monkeypatch) -> None:
    """A plain message stays 2.8 s, one with an action 8 s; then it slides out and hides."""
    toast.show_message("plain")
    assert toast._timer.interval() == PLAIN_MS == 2800 and not toast.action.isVisible()
    toast.show_message("with action", "Show")
    assert toast._timer.interval() == ACTION_MS == 8000 and toast.action.text() == "Show" and toast.action.isVisible()
    monkeypatch.setattr(toast_module, "PLAIN_MS", 30)
    toast.show_message("short")
    _wait(lambda: not toast.isVisible(), "the toast left")
    assert not toast._timer.isActive()


def test_toast_with_action_waits_for_an_active_window(toast: Toast, host: Host) -> None:
    """Somebody in another window has not seen the message yet: it stays until the window is active."""
    motion.set_reduced_motion(True)
    host.active = False
    toast.show_message("finished", "Show")
    for _ in range(2):
        toast._timer.stop()
        toast._timeout()
        assert toast.isVisible() and toast._timer.isActive()
    host.active = True
    toast._timeout()
    assert not toast.isVisible()
    host.active = False                                          # a plain message is not worth waiting for
    toast.show_message("copied")
    toast._timeout()
    assert not toast.isVisible()


def test_toast_stays_while_it_is_read(toast: Toast) -> None:
    """The pointer on the message holds it."""
    motion.set_reduced_motion(True)
    toast.underMouse = lambda: True
    toast.show_message("text")
    toast._timeout()
    assert toast.isVisible() and toast._timer.isActive()


def test_new_message_replaces_the_one_that_is_leaving(toast: Toast) -> None:
    """The second message is not hidden by the end of the first one's way out, and gets its own time."""
    toast.show_message("first", "Show")
    _wait(lambda: _settled(toast))
    toast.leave()
    assert toast._leaving and not toast._timer.isActive()
    toast.show_message("second")
    assert toast.label.text() == "second" and not toast.action.isVisible() and toast._timer.isActive()
    toast._timer.stop()                                          # only the slide is of interest here
    _wait(lambda: _settled(toast))
    assert _at_home(toast) and not toast._leaving


def test_toast_follows_the_window_size(toast: Toast, host: Host) -> None:
    """It keeps its distance to the right edge, also when the window changes during the slide; one that
    leaves is not called back."""
    toast.show_message("text")
    host.resize(800, 600)
    assert _at_home(toast) and _settled(toast)
    host.resize(1200, 500)
    assert _at_home(toast)
    toast.leave()
    host.resize(1000, 600)
    assert toast._leaving
    _wait(lambda: not toast.isVisible())


@pytest.mark.parametrize("text", ["word " * 60, "C:/" + "folder_name/" * 20 + "report.html"], ids=["words", "path"])
def test_long_toast_is_shown_completely(toast: Toast, host: Host, text: str) -> None:
    """A long message wraps inside the window and no line of it is cut off."""
    motion.set_reduced_motion(True)
    toast.show_message(text)
    _APP.processEvents()
    assert host.rect().contains(toast.geometry())
    label = toast.label
    needed = label.fontMetrics().boundingRect(0, 0, label.width(), 10_000, Qt.TextFlag.TextWordWrap, text)
    assert needed.height() <= label.height() and needed.width() <= label.width()
    toast.show_message("short")
    assert toast.height() < 60 and _at_home(toast)


# ------------------------------------------------------------------------------------------ dock
def test_docked_area_keeps_the_dock_below_the_contents(host: Host) -> None:
    """The dock is as wide as the area and at its bottom; the contents end above it, also when scrolled."""
    dock, page = QWidget(), QWidget()
    QVBoxLayout(dock).addWidget(QLabel("dock"))
    page.setMinimumHeight(2000)
    area = DockedArea(dock)
    area.setWidget(page)
    QVBoxLayout(host).addWidget(area)
    for size in ((900, 500), (500, 700)):
        host.resize(*size)
        _APP.processEvents()
        height = dock.sizeHint().height()
        assert (dock.x(), dock.width(), dock.height()) == (0, area.width(), height) and height > 0
        assert dock.y() == area.height() - height and area.viewport().geometry().bottom() < dock.y()
        area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
        assert page.mapTo(area, QPoint(0, page.height())).y() <= dock.y()


@pytest.mark.parametrize("language", ["tr", "en"])
def test_start_bar_never_covers_the_algorithms_page(window: MainWindow, language: str) -> None:
    """The same with the real dock, whose size depends on the style sheet and the language."""
    window.state.set_language(language)
    window._go(NAV_INDEX["algorithms"])
    _APP.processEvents()
    area = window.pages.currentWidget()
    assert isinstance(area, DockedArea) and area.dock.width() == area.width()
    assert area.viewport().geometry().bottom() < area.dock.y()
    assert area.dock.rect().contains(QRectF(window.dashboard.start_button.geometry()).toRect())


# ------------------------------------------------------------------------------------------ page entrance
def _parts(host: Host, count: int) -> list[QWidget]:
    layout = QVBoxLayout(host)
    parts = [QLabel(str(i)) for i in range(count)]
    for part in parts:
        layout.addWidget(part)
    _APP.processEvents()
    return parts


def test_parts_enter_one_after_the_other(host: Host, monkeypatch) -> None:
    """80 ms between two parts, nine at most; parts that are hidden take no turn."""
    parts = _parts(host, 12)
    parts[1].hide()
    turns: list[tuple[QWidget, int]] = []
    monkeypatch.setattr(motion, "fade_in", lambda widget, slide=False, delay_ms=0: turns.append((widget, delay_ms)))
    motion.enter(host, parts)
    assert [widget for widget, _ in turns] == [parts[0], *parts[2:10]]
    assert [delay for _, delay in turns] == [80 * i for i in range(9)]


def test_delayed_part_is_invisible_until_its_turn_and_loses_the_effect(host: Host) -> None:
    """Waiting parts do not flash up first; afterwards nothing is left that would slow drawing down."""
    parts = _parts(host, 3)
    motion.enter(host, parts)
    assert [part.graphicsEffect().opacity() for part in parts[1:]] == [0.0, 0.0]
    motion.enter(host, parts)                                    # the page is opened again meanwhile
    _wait(lambda: all(part.graphicsEffect() is None for part in parts), "the effects were removed")


def test_entrance_survives_deleted_parts(host: Host) -> None:
    """A part deleted while it waits (theme change right after a page change) is no problem."""
    import shiboken6

    parts = _parts(host, 3)
    motion.enter(host, parts)
    shiboken6.delete(parts[2])
    _wait(lambda: all(part.graphicsEffect() is None for part in parts[:2]))


def test_reduced_motion_shows_pages_at_once(window: MainWindow) -> None:
    """No part of a page gets an effect with 'Reduce animations'; with animations the parts do."""
    page = window.dashboard
    motion.set_reduced_motion(True)
    window._go(NAV_INDEX["algorithms"])
    assert all(part.graphicsEffect() is None for part in page.parts())
    window._go(NAV_INDEX["datasets"])
    motion.set_reduced_motion(False)
    window._go(NAV_INDEX["algorithms"])
    assert all(card.graphicsEffect() is not None for card in page._cards[:4])
    _wait(lambda: all(part.graphicsEffect() is None for part in page.parts()))


# ------------------------------------------------------------------------------------------ icons
def _picture(paint: Callable[[QPainter], None], size: int = 72) -> QImage:
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    paint(painter)
    painter.end()
    return image


def _painted(image: QImage) -> list[tuple[int, int]]:
    return [(x, y) for x in range(image.width()) for y in range(image.height()) if image.pixelColor(x, y).alpha() > 0]


@pytest.mark.parametrize("name", sorted(ICONS))
def test_icon_is_drawn_inside_its_box_in_the_given_color(name: str) -> None:
    """Something visible, only in the requested color, nothing outside the box, painter unchanged."""
    def paint(painter: QPainter) -> None:
        before = (painter.transform(), painter.pen(), painter.brush())
        draw_icon(painter, name, QRectF(12, 12, 48, 48), "#ff0000")
        assert (painter.transform(), painter.pen(), painter.brush()) == before

    image = _picture(paint)
    points = _painted(image)
    assert len(points) > 40
    assert all(12 <= x < 60 and 12 <= y < 60 for x, y in points)
    assert {(c.green(), c.blue()) for c in (image.pixelColor(x, y) for x, y in points)} == {(0, 0)}


def test_every_algorithm_has_its_own_icon_and_unknown_names_get_the_chart() -> None:
    def picture(name: str) -> QImage:
        return _picture(lambda painter: draw_icon(painter, name, QRectF(0, 0, 72, 72), "#ff0000"))

    ids = [algorithm.id for algorithm in list_algorithms()]
    assert set(ids) <= set(ICONS)
    assert all(picture(a) != picture(b) for a in ids for b in ids if a < b)
    assert picture("brand_new_algorithm") == picture("chart")


def test_floating_icon_moves_only_while_visible() -> None:
    """It hovers when shown, rests when hidden, and does not start at all with reduced motion."""
    icon = FloatingIcon(LIGHT_UI, "folder", 40)
    assert (icon.width(), icon.height()) == (40, 40 + FLOAT_PX) and icon._float.state() != RUNNING
    icon.show()
    assert icon._float.state() == RUNNING and icon._float.loopCount() == -1
    icon.hide()
    assert icon._float.state() != RUNNING
    motion.set_reduced_motion(True)
    icon.show()
    assert icon._float.state() != RUNNING
    tops = []
    for lift in (0.0, 1.0):                                      # bottom and top of its way
        icon._on_float(lift)
        image = icon.grab().toImage()
        tile = QColor(LIGHT_UI.accent_bg)
        tops.append(next(y for y in range(image.height()) if image.pixelColor(20, y) == tile))
    icon.hide()
    assert tops == [FLOAT_PX, 0]


# ------------------------------------------------------------------------------------------ figures
def _texts(widget: QWidget) -> list[str]:
    """Texts of the labels that belong to the current contents, in creation order."""
    return [label.text() for label in widget.findChildren(QLabel) if not label.isHidden() and label.text()
            and not (label.parentWidget() is not widget and label.parentWidget().isHidden())]


def test_legend_flows_into_rows_and_shows_names_literally() -> None:
    """Seven entries in rows of five; a class named like HTML is shown as typed."""
    short = Legend(LIGHT_UI, [Slice(name, 1, "#112233") for name in "abcdefg"])
    grid = short.layout()
    assert [grid.getItemPosition(i)[:2] for i in range(grid.count())] == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (1, 1)]
    names = ["<b>bold</b>", *"bcdefg"]
    legend = Legend(LIGHT_UI, [Slice(name, 1, "#112233") for name in names])
    labels = [label for label in legend.findChildren(QLabel) if label.text()]
    assert [label.text() for label in labels] == names
    assert {label.textFormat() for label in labels} == {Qt.TextFormat.PlainText}
    assert Legend(LIGHT_UI, []).layout().count() == 0


def test_bar_list_switches_between_placeholder_and_rows(host: Host) -> None:
    """The hint disappears with the first rows and the rows with the hint."""
    bars = BarList(LIGHT_UI, "nothing yet")
    QVBoxLayout(host).addWidget(bars)
    assert _texts(bars) == ["nothing yet"] and bars.rows == []
    bars.set_rows([("a", 4, "4 pcs"), ("b", 1, "1 pc")])
    assert _texts(bars) == ["a", "4 pcs", "b", "1 pc"]
    assert [bar.share for bar in bars.findChildren(_Bar) if not bar.isHidden()] == [1.0, 0.25]
    bars.set_placeholder("empty again")
    assert _texts(bars) == ["empty again"] and bars.rows == []
    assert all(bar.isHidden() for bar in bars.findChildren(_Bar))


def test_donut_row_replaces_its_contents(host: Host) -> None:
    """Hint → two donuts with one legend → one donut → hint: only the newest contents are in the layout."""
    row = DonutRow(LIGHT_UI)
    QVBoxLayout(host).addWidget(row)
    row.set_placeholder("nothing yet")
    assert _texts(row) == ["nothing yet"] and row.donuts == []
    slices = [Slice("cat", 3, "#112233"), Slice("dog", 1, "#445566")]
    row.set_donuts([("train", "4", slices), ("valid", "4", slices)])
    assert [d.accessibleName() for d in row.donuts] == ["train: 4", "valid: 4"] and _texts(row._body) == ["cat", "dog"]
    old = row._body
    row.set_donuts([("test", "1", slices[:1])])
    assert old.isHidden() and row.layout().count() == 1 and [d.title for d in row.donuts] == ["test"]
    row.set_placeholder("empty again")
    assert row.donuts == [] and row.layout().count() == 1 and row._body.text() == "empty again"
    row.set_donuts([])                                           # no split at all: no donut and no legend
    assert row.donuts == [] and row._body.findChildren(Legend) == []


# ------------------------------------------------------------------------------------------ settings drawer
def _with_settings(window: MainWindow, script: Callable[[SettingsDialog], Iterator[Callable[[], bool]]]) -> None:
    """Open the settings and run ``script`` inside their event loop. It yields conditions to wait for.
    The drawer is closed in any case, so ``exec`` always returns."""
    failures: list[BaseException] = []
    steps: Iterator[Callable[[], bool]] | None = None
    condition: Callable[[], bool] = lambda: window._settings_dialog._shade == 1.0
    end = time.monotonic() + LIMIT_S
    timer = QTimer()

    def tick() -> None:
        nonlocal steps, condition
        try:
            assert time.monotonic() < end, "timed out inside the settings"
            if not condition():
                return
            steps = steps or script(window._settings_dialog)
            condition = next(steps)
            return
        except StopIteration:
            pass
        except BaseException as exc:  # noqa: BLE001 - reported after exec() returned
            failures.append(exc)
        timer.stop()
        motion.set_reduced_motion(True)                          # close at once
        dialog = window._settings_dialog
        if dialog is not None:
            dialog._result = None
            dialog.reject()

    timer.timeout.connect(tick)
    timer.start(5)
    window.open_settings()
    timer.stop()
    motion.set_reduced_motion(False)
    if failures:
        raise failures[0]
    assert window._settings_dialog is None


def _on_top(window: MainWindow, dialog: SettingsDialog) -> bool:
    """The user sees (and clicks) the drawer, not something above it."""
    hit = window.childAt(dialog.drawer.mapTo(window, QPoint(DRAWER_PX // 2, 40)))
    return hit is not None and dialog.isAncestorOf(hit)


def test_esc_closes_the_settings_and_nothing_else(window: MainWindow) -> None:
    """Esc slides the drawer out; the shortcuts of the window rest meanwhile and work again afterwards."""
    def script(dialog: SettingsDialog):
        assert _on_top(window, dialog) and not any(s.isEnabled() for s in window.shortcuts.values())
        QTest.keyClick(window.focusWidget(), Qt.Key.Key_Escape)
        assert dialog._result == SettingsDialog.DialogCode.Rejected.value and dialog._slide.endValue() == 0.0
        QTest.keyClick(window.focusWidget(), Qt.Key.Key_Escape)  # impatient second press
        yield lambda: dialog._shade < 1.0

    _with_settings(window, script)
    assert window.isVisible() and all(s.isEnabled() for s in window.shortcuts.values())


def _change_in_drawer(window: MainWindow, change: Callable[[SettingsDialog], None],
                      check: Callable[[SettingsDialog], None]) -> None:
    def script(dialog: SettingsDialog):
        change(dialog)
        yield lambda: window._transition is None                 # the soft transition is over
        check(dialog)
        assert dialog.isVisible() and dialog._shade == 1.0
        assert _on_top(window, dialog), "the rebuilt window covers the open settings"

    _with_settings(window, script)


def test_theme_change_keeps_the_settings_open_and_visible(window: MainWindow) -> None:
    """Dark → light in the drawer: window and drawer get the new colors, the drawer stays in front."""
    window._set_theme("dark")
    _wait(lambda: window._transition is None)

    def check(dialog: SettingsDialog) -> None:
        assert window.state.theme == "light" and window.palette_ == dialog.palette == LIGHT_UI
        assert dialog.theme.value() == window.theme_switch.value() == "light"

    _change_in_drawer(window, lambda dialog: dialog.theme.group.button(0).click(), check)


def test_language_change_keeps_the_settings_open_and_visible(window: MainWindow) -> None:
    """Turkish → English in the drawer: both are translated, the drawer stays in front."""
    def check(dialog: SettingsDialog) -> None:
        assert window.state.language == "en" and dialog.language.value() == "en"
        assert dialog.windowTitle() == EN("gui.settings.title") != TR("gui.settings.title")
        assert window.dashboard.start_button.text() == EN("gui.dashboard.start")

    _change_in_drawer(window, lambda dialog: dialog.language.group.button(1).click(), check)


def test_settings_follow_the_window_size(window: MainWindow) -> None:
    """The shade covers the whole window and the drawer stays at its right edge."""
    def script(dialog: SettingsDialog):
        for extra in (200, 0):
            window.resize(1900 + extra + window.minimumSizeHint().width(), 700 + extra)
            yield lambda: dialog.size() == window.size()
            assert dialog.pos() == QPoint(0, 0)
            assert dialog.drawer.geometry().getRect() == (window.width() - DRAWER_PX, 0, DRAWER_PX, window.height())

    _with_settings(window, script)


def test_drawer_in_a_narrow_window_and_with_reduced_motion(host: Host) -> None:
    """Never wider than the window; with reduced motion it is open, and closed again, at once."""
    motion.set_reduced_motion(True)
    host.resize(300, 500)
    dialog = SettingsDialog("tr", TR, host)
    dialog.show()
    assert dialog._shade == 1.0 and dialog.drawer.geometry().getRect() == (0, 0, 300, 500)
    host.resize(600, 400)
    assert dialog.drawer.geometry().getRect() == (600 - DRAWER_PX, 0, DRAWER_PX, 400)
    dialog.reject()
    assert not dialog.isVisible() and dialog._shade == 0.0


# ------------------------------------------------------------------------------------------ analysis stages
def _dots(overlay: AnalysisOverlay) -> list[str]:
    """What the dot of each stage shows: ``done`` (filled), ``running`` (accent ring) or ``ahead`` (gray ring)."""
    image, bar = overlay.grab().toImage(), overlay._bar()
    half = (len(overlay._stages) + 1) // 2
    accent = QColor(overlay.palette.accent)
    result = []
    for index in range(len(overlay._stages)):
        x = round(bar.left() + (index // half) * bar.width() / 2 + 6)
        y = round(bar.bottom() + 12 + (index % half) * STAGE_PX + STAGE_PX / 2)
        ring = [image.pixelColor(x + dx, y + dy) for dx in range(-7, 8) for dy in range(-7, 8)]
        result.append("done" if image.pixelColor(x, y) == accent else "running" if accent in ring else "ahead")
    return result


@pytest.fixture
def overlay(host: Host) -> AnalysisOverlay:
    motion.set_reduced_motion(True)
    return AnalysisOverlay(host, LIGHT_UI, "Cancel", stages=[(stage, stage) for stage in STAGES])


def test_stages_fill_in_order(overlay: AnalysisOverlay) -> None:
    """Before the current stage all are done, after it all are ahead; at the end every one is done."""
    overlay.show_running("x")
    assert _dots(overlay) == ["ahead"] * 7
    for index, stage in enumerate(STAGES):
        overlay.set_progress(index / 7, stage, stage)
        assert _dots(overlay) == ["done"] * index + ["running"] + ["ahead"] * (6 - index), stage
    overlay.show_done("done", "")
    assert _dots(overlay) == ["done"] * 7
    overlay.show_running("again")                                # the next analysis begins from the start
    assert _dots(overlay) == ["ahead"] * 7 and overlay._fraction == 0.0


def test_progress_without_a_stage_keeps_the_stage(overlay: AnalysisOverlay) -> None:
    """A report without a stage, or with less progress, does not go back."""
    overlay.show_running("x")
    overlay.set_progress(0.6, "leakage…", "leakage")
    overlay.set_progress(0.4, "still leakage…")
    assert overlay._stage == "leakage" and overlay._fraction == 0.6 and _dots(overlay)[4] == "running"
    overlay.set_progress(0.7, "?", "unknown_stage")
    assert _dots(overlay) == ["ahead"] * 7                       # nothing wrong is claimed, nothing crashes


def test_window_passes_the_running_stage_to_the_overlay(window: MainWindow) -> None:
    """All pipeline stages, in order and translated, and the stage of the last progress report."""
    assert window.overlay._stages == [(stage, TR(f"stage.{stage}")) for stage in STAGES]
    window.overlay.show_running("x")
    window._on_progress("algorithms", 0.5, "kmeans")
    assert window.overlay._stage == "algorithms"
    assert TR("stage.algorithms") in window.overlay._detail and TR("algo.kmeans.name") in window.overlay._detail
    window.overlay.dismiss()


# ------------------------------------------------------------------------------------------ dock text
def test_dock_says_what_will_be_analysed(tmp_path: Path) -> None:
    """Without a dataset: a hint and no start; with one: its name. The number of algorithms follows the cards."""
    state = AppState(FAST, "tr")
    window = MainWindow(state)
    page = window.dashboard
    assert (page.dock_name.text(), page.dock_info.text()) == ("Veri seti seçilmedi", "0 algoritma seçili")
    assert not page.start_button.isEnabled()
    root = build_dataset(tmp_path / "my_set", DatasetSpec(["a"], {"train": {"t": ["0 0.5 0.5 0.2 0.2"]}}))
    entry = state.add_dataset(root)
    assert page.dock_name.text() == "my_set" and page.start_button.isEnabled()
    for count, card in enumerate(page._cards[:2], start=1):
        card.check.toggle()
        assert page.dock_info.text() == f"{count} algoritma seçili"
    page._cards[0].check.toggle()
    assert page.dock_info.text() == "1 algoritma seçili"
    state.set_language("en")
    page = window.dashboard                                      # rebuilt
    assert (page.dock_name.text(), page.dock_info.text()) == ("my_set", EN("gui.dock.selected", count=1))
    page.set_running(True)
    page.refresh()
    assert not page.start_button.isEnabled()
    page.set_running(False)
    state.remove_entry(entry)
    assert page.dock_name.text() == EN("gui.dock.no_dataset") and not page.start_button.isEnabled()
    window.close()


def test_long_dataset_name_is_shortened_in_the_dock(tmp_path: Path) -> None:
    """The name never pushes the start button out, and is never read as HTML."""
    state = AppState(FAST, "tr")
    window = MainWindow(state)
    state.add_dataset(tmp_path / ("very_long_name_" * 12))
    label = window.dashboard.dock_name
    assert "…" in label.text() and label.text().startswith("very") and label.textFormat() == Qt.TextFormat.PlainText
    assert label.fontMetrics().horizontalAdvance(label.text()) <= 420
    window.close()


# ------------------------------------------------------------------------------------------ report
def _report(analysed, monkeypatch, score: float) -> str:
    monkeypatch.setattr(render, "compute_readiness", lambda result: Readiness(score, "ready"))
    monkeypatch.setattr(render, "chart_markup", lambda *args, **kwargs: "")          # charts are tested elsewhere
    return render.render_html(analysed[1], "en")


@pytest.mark.parametrize("score, shown, length", [(0, "0", None), (0.4, "0", None), (1, "1", 0.1), (50, "50", 155.65),
                                                  (66.7, "66", 209.938), (100, "100", 339.3)])
def test_report_ring_matches_the_score(analysed, monkeypatch, score: float, shown: str, length: float | None) -> None:
    """The arc with its two round ends (7 each) is score % of the 339.3 long circle; a score of 0 has no arc."""
    html = _report(analysed, monkeypatch, score)
    ring = re.search(r'<svg class="gw".*?</svg>', html, re.S).group(0)
    assert f">{shown}</text>" in ring and f"{shown}/100" in ring
    arc = re.search(r'class="g"[^>]*stroke-dasharray="([\d.]+) 339\.3"', ring)
    if length is None:
        assert arc is None and 'class="g"' not in ring
    else:
        assert float(arc.group(1)) == pytest.approx(length, abs=0.051)


def test_report_sections_enter_in_reading_order(analysed, monkeypatch) -> None:
    """Every section has a delay step; they start at 0, never go back, and the last waits half a second at most."""
    html = _report(analysed, monkeypatch, 80)
    tags = re.findall(r"<section[^>]*>", html)
    steps = [int(re.search(r"--d:(\d+)", tag).group(1)) for tag in tags]
    assert len(steps) == 7 and steps[:5] == [0, 1, 2, 3, 4] and steps == sorted(steps)
    assert "animation-delay:calc(var(--d,0)*80ms)" in html and steps[-1] * 80 <= 500
    assert re.search(r"prefers-reduced-motion:\s*reduce\)\s*\{\s*\*\s*\{animation:none!important", html)
    assert re.search(r"@media print\{section\{animation:none\}", html)          # a printed page is never half faded


def test_logo_fills_the_sidebar_between_its_margins() -> None:
    """The logo spans the line below it (heading to "+" button), undistorted."""
    window = MainWindow()
    window.show()
    QApplication.processEvents()
    logo = next(label for label in window.findChildren(QLabel) if label.accessibleName() == "Searchingtih")
    heading = window.findChild(QLabel, "sidebarTitle")
    add = next(button for button in window.findChildren(QPushButton) if button.text() == "+")
    picture, source = logo.pixmap(), asset("logo.png")
    left = logo.mapTo(window, logo.contentsRect().topLeft()).x()
    assert left == heading.mapTo(window, QPoint(0, 0)).x()
    width = add.mapTo(window, QPoint(add.width(), 0)).x() - left
    assert picture.width() == round(width * logo.devicePixelRatioF())      # sharp under QT_SCALE_FACTOR too
    assert picture.height() == pytest.approx(picture.width() * source.height() / source.width(), abs=1)
    window.close()


def test_figures_start_empty_not_full(monkeypatch: pytest.MonkeyPatch) -> None:
    """Growing starts from 0 at once: no frame shows the full ring before it grows."""
    from searchingtih.gui.widgets import gauges
    monkeypatch.setattr(gauges, "reduced_motion", lambda: False)
    ring = gauges.Gauge(LIGHT_UI)
    ring.show()
    ring.grown = 1.0
    ring.grow()
    assert ring.grown == 0.0
    ring.close()


def test_counts_of_a_large_dataset_are_not_cut_in_the_sidebar(real_font, tmp_path: Path) -> None:
    """12 345 images and labels take a second line, no number is broken, and the row is high enough."""
    window = MainWindow()
    window.show()
    window.state.add_dataset(tmp_path)
    entry = window.state.current_entry()
    entry.status, entry.summary = "done", {"images": 12345, "labels": 12345, "classes": 80}
    window._refresh_dataset_list()
    QApplication.processEvents()
    row = window.dataset_list.itemWidget(window.dataset_list.item(0))
    detail = next(label for label in row.findChildren(QLabel) if "80" in label.text())
    assert "12\N{NO-BREAK SPACE}345" in detail.text()
    needed = detail.fontMetrics().boundingRect(0, 0, detail.width(), 999, Qt.TextFlag.TextWordWrap, detail.text())
    assert needed.width() <= detail.width() and needed.height() > detail.fontMetrics().height()   # two lines
    assert detail.height() >= needed.height()
    assert row.rect().contains(detail.geometry())
    two_lines = row.height()
    entry.summary = {"images": 1234, "labels": 1234, "classes": 8}      # fits into one line
    window._refresh_dataset_list()
    QApplication.processEvents()
    row = window.dataset_list.itemWidget(window.dataset_list.item(0))
    detail = next(label for label in row.findChildren(QLabel) if "234" in label.text())
    assert detail.height() < 2 * detail.fontMetrics().height() and row.height() < two_lines
    left = detail.x()
    entry.status = "stale"
    window._refresh_dataset_list()
    QApplication.processEvents()
    row = window.dataset_list.itemWidget(window.dataset_list.item(0))
    assert {label.x() for label in row.findChildren(QLabel, "historyInfo")} == {left}      # nothing shifts
    window.close()


def test_every_balancing_choice_is_readable(real_font) -> None:
    """The choice field is wide enough for its longest text next to the arrow."""
    window = MainWindow()
    window.show()
    window._go(NAV_INDEX["algorithms"])
    combo = window.dashboard.balance_combo
    longest = max(combo.fontMetrics().horizontalAdvance(combo.itemText(i)) for i in range(combo.count()))
    for width in (1000, 1190, 1240, 1290, 1536):
        window.resize(width, 860)
        QApplication.processEvents()
        assert combo.width() >= longest + 26 + 10, width      # arrow and left padding
    window.close()
