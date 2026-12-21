"""Unit tests of the redesigned GUI building blocks: analysis overlay, nav tabs, toggle switch,
segmented buttons, settings dialog, theme palettes / QSS, responsive donut chart and animations."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import matplotlib  # noqa: E402
import shiboken6  # noqa: E402

matplotlib.use("QtAgg")

import pandas as pd  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt, qInstallMessageHandler  # noqa: E402
from PySide6.QtGui import QColor, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QTabWidget, QWidget  # noqa: E402

from searchingtih.core.config import AnalysisConfig, load_config  # noqa: E402
from searchingtih.core.errors import SearchingtihError  # noqa: E402
from searchingtih.gui.pages import dashboard as dashboard_module  # noqa: E402
from searchingtih.gui.pages.dashboard import DashboardPage  # noqa: E402
from searchingtih.gui.persistence import restore_state, save_state  # noqa: E402
from searchingtih.gui.settings_dialog import Segmented, SettingsDialog  # noqa: E402
from searchingtih.gui.state import AppState  # noqa: E402
from searchingtih.gui.theme import DARK_UI, LIGHT_UI, THEMES, UiPalette, stylesheet  # noqa: E402
from searchingtih.gui.widgets.animation import COUNT_MS, DURATION_MS, animate_tabs, count_up, fade_in  # noqa: E402
from searchingtih.gui.widgets.common import DONUT_LEGEND_PX, DONUT_MIN_PX, DONUT_ROW_PX, DonutView, StatCard  # noqa: E402
from searchingtih.gui.widgets.nav import NavBar, ToggleSwitch  # noqa: E402
from searchingtih.gui.widgets.overlay import CHECK_MS, DONE_HOLD_MS, FADE_MS, PROGRESS_MS, AnalysisOverlay  # noqa: E402
from searchingtih.i18n import Translator  # noqa: E402
from searchingtih.report import charts  # noqa: E402
from searchingtih.report.theme import DARK  # noqa: E402

T = Translator("en").t


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    application.setStyleSheet(stylesheet())
    return application


@pytest.fixture
def widgets(app):
    """Collects top-level widgets of a test and destroys them afterwards."""
    created: list[QWidget] = []
    yield created
    for widget in created:
        if shiboken6.isValid(widget):
            widget.close()
            shiboken6.delete(widget)
    app.processEvents()


def _settle(app, ms: int) -> None:
    deadline = time.time() + ms / 1000
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)


def _overlay(app, widgets, palette: UiPalette = DARK_UI) -> tuple[QWidget, AnalysisOverlay]:
    parent = QWidget()
    parent.resize(900, 700)
    parent.show()
    widgets.append(parent)
    overlay = AnalysisOverlay(parent, palette, "Cancel")
    app.processEvents()
    return parent, overlay


def _click(widget: QWidget) -> None:
    center = QPointF(widget.width() / 2, widget.height() / 2)
    event = QMouseEvent(QMouseEvent.Type.MouseButtonPress, center, widget.mapToGlobal(center),
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, event)


# ---------------------------------------------------------------------------------------------- overlay
def test_overlay_starts_hidden_and_covers_parent_when_shown(app, widgets) -> None:
    """Hidden until an analysis starts; then it covers the whole parent and shows the cancel button."""
    parent, overlay = _overlay(app, widgets)
    assert overlay.mode == "hidden" and not overlay.isVisible()
    overlay.show_running("x")
    assert overlay.isVisible() and overlay.geometry() == parent.rect() and overlay.cancel_button.isVisible()


def test_overlay_fraction_is_clamped(app, widgets) -> None:
    """Start fractions outside 0–1 are clamped; progress above 1 stops at 1."""
    _, overlay = _overlay(app, widgets)
    overlay.show_running("x", -0.5)
    assert overlay._fraction == 0.0
    overlay.show_running("x", 3.0)
    assert overlay._fraction == 1.0
    overlay.show_running("x", 0.0)
    overlay.set_progress(7.0, "stage")
    _settle(app, PROGRESS_MS + 200)
    assert overlay._fraction == pytest.approx(1.0)


def test_overlay_progress_never_goes_backwards(app, widgets) -> None:
    """A smaller progress value (late signal) never moves the ring back; the stage text still updates."""
    _, overlay = _overlay(app, widgets)
    overlay.show_running("x")
    overlay.set_progress(0.6, "a")
    _settle(app, PROGRESS_MS + 200)
    overlay.set_progress(0.2, "b")
    _settle(app, PROGRESS_MS + 200)
    assert overlay._fraction == pytest.approx(0.6) and overlay._detail == "b"


def test_overlay_follows_parent_resize(app, widgets) -> None:
    """While shown the overlay keeps covering its parent after a resize, cancel button stays inside."""
    parent, overlay = _overlay(app, widgets)
    overlay.show_running("x")
    parent.resize(1300, 900)
    app.processEvents()
    assert overlay.geometry() == parent.rect()
    assert overlay.rect().contains(overlay.cancel_button.geometry())


def test_overlay_click_while_running_keeps_it(app, widgets) -> None:
    """Clicks on the backdrop during a run are swallowed and do not hide the overlay."""
    _, overlay = _overlay(app, widgets)
    overlay.show_running("x")
    _click(overlay)
    _settle(app, FADE_MS + 100)
    assert overlay.mode == "running" and overlay.isVisible()


def test_overlay_click_on_done_skips_the_hold(app, widgets) -> None:
    """A click on the finished circle fades it out without waiting for the full hold time."""
    _, overlay = _overlay(app, widgets)
    overlay.show_running("x")
    overlay.show_done("done", "detail")
    _settle(app, FADE_MS + 50)                    # fade-in finished
    _click(overlay)
    _settle(app, FADE_MS + 250)
    assert overlay.mode == "hidden" and not overlay.isVisible()
    assert FADE_MS * 2 + 300 < CHECK_MS + DONE_HOLD_MS    # i.e. much earlier than the automatic hide


def test_overlay_new_run_during_fade_out_is_fully_opaque(app, widgets) -> None:
    """Starting a new run while the 'done' circle fades out brings it back to full opacity."""
    _, overlay = _overlay(app, widgets)
    overlay.show_done("done", "")
    _settle(app, FADE_MS + 50)
    overlay._fade_out()
    _settle(app, FADE_MS // 2)
    overlay.show_running("again")
    _settle(app, FADE_MS + 200)
    assert overlay.mode == "running" and overlay.isVisible()
    assert overlay._fade.opacity() == pytest.approx(1.0)


def test_overlay_dismiss_is_idempotent_and_stops_auto_hide(app, widgets) -> None:
    """dismiss() hides from any state, twice in a row is harmless, and a later show is not cut short."""
    _, overlay = _overlay(app, widgets)
    overlay.dismiss()
    overlay.show_done("done", "")
    overlay.dismiss()
    overlay.dismiss()
    assert overlay.mode == "hidden" and not overlay.isVisible()
    overlay.show_running("x")
    _settle(app, CHECK_MS + DONE_HOLD_MS + FADE_MS + 200)   # the old done-timer must not hide the new run
    assert overlay.mode == "running" and overlay.isVisible()


@pytest.mark.parametrize("palette", [DARK_UI, LIGHT_UI])
@pytest.mark.parametrize("mode", ["running", "done"])
def test_overlay_paints_in_every_mode_and_palette(app, widgets, palette: UiPalette, mode: str) -> None:
    """Rendering the overlay works for both palettes in both modes (custom percent text included)."""
    parent = QWidget()
    parent.resize(800, 600)
    parent.show()
    widgets.append(parent)
    overlay = AnalysisOverlay(parent, palette, "Cancel", lambda value: f"%{value}")
    overlay.show_running("A very long dataset name " * 5, 0.42)
    overlay.set_progress(0.5, "detail " * 30)
    if mode == "done":
        overlay.show_done("done", "finished")
    _settle(app, 200)
    image = overlay.grab().toImage()
    assert not image.isNull() and image.width() == 800


# ---------------------------------------------------------------------------------------------- nav bar
def test_navbar_emits_index_and_moves_indicator(app, widgets) -> None:
    """Clicking a tab emits its index; set_current checks it and puts the underline below it."""
    nav = NavBar(["One", "Two", "Three"])
    nav.resize(500, 50)
    nav.show()
    widgets.append(nav)
    picked: list[int] = []
    nav.selected.connect(picked.append)
    nav.button(2).click()
    assert picked == [2]
    nav.set_current(2, animate=False)
    app.processEvents()
    button = nav.button(2).geometry()
    indicator = nav.indicator.geometry()
    assert nav.button(2).isChecked() and nav.indicator.isVisible()
    assert button.left() <= indicator.center().x() <= button.right()
    nav.set_current(0)
    _settle(app, DURATION_MS + 200)
    button = nav.button(0).geometry()
    assert button.left() <= nav.indicator.geometry().center().x() <= button.right()


def test_navbar_ignores_unknown_index(app, widgets) -> None:
    """set_current with an index that has no tab leaves the selection unchanged."""
    nav = NavBar(["One", "Two"])
    widgets.append(nav)
    nav.set_current(1, animate=False)
    nav.set_current(99)
    nav.set_current(-1)
    assert nav.button(1).isChecked() and nav.button(99) is None


def test_navbar_tabs_are_exclusive(app, widgets) -> None:
    """Only one tab is checked at a time."""
    nav = NavBar(["One", "Two", "Three"])
    widgets.append(nav)
    for index in (0, 2, 1):
        nav.button(index).click()
        assert [nav.button(i).isChecked() for i in range(3)] == [i == index for i in range(3)]


# ---------------------------------------------------------------------------------------------- toggle switch
def test_toggle_switch_click_animates_and_set_checked_jumps(app, widgets) -> None:
    """A click toggles and slides the knob; setChecked jumps without animation."""
    switch = ToggleSwitch(DARK_UI)
    switch.resize(switch.sizeHint())
    switch.show()
    widgets.append(switch)
    switch.click()
    assert switch.isChecked()
    _settle(app, 400)
    assert switch._position == pytest.approx(1.0)
    switch.setChecked(False)
    assert not switch.isChecked() and switch._position == 0.0
    switch.setChecked(True)
    assert switch._position == 1.0


@pytest.mark.parametrize("palette", [DARK_UI, LIGHT_UI])
def test_toggle_switch_paints_enabled_and_disabled(app, widgets, palette: UiPalette) -> None:
    """Painting works on, off and disabled; the size hint is a small pill."""
    switch = ToggleSwitch(palette)
    widgets.append(switch)
    switch.resize(switch.sizeHint())
    assert switch.sizeHint().width() > switch.sizeHint().height() > 0
    for checked, enabled in ((False, True), (True, True), (True, False)):
        switch.setChecked(checked)
        switch.setEnabled(enabled)
        assert not switch.grab().isNull()


# ---------------------------------------------------------------------------------------------- segmented
def test_segmented_value_follows_clicks_and_falls_back(app, widgets) -> None:
    """value() is the checked option; an unknown initial value selects nothing and reads as the first."""
    seg = Segmented([("a", "A"), ("b", "B"), ("c", "C")], "b")
    widgets.append(seg)
    assert seg.value() == "b"
    seg.group.button(2).click()
    assert seg.value() == "c" and not seg.group.button(1).isChecked()
    unknown = Segmented([("a", "A"), ("b", "B")], "zzz")
    widgets.append(unknown)
    assert unknown.value() == "a"
    assert seg.group.button(0).property("position") == "first"
    assert seg.group.button(2).property("position") == "last"


# ---------------------------------------------------------------------------------------------- settings dialog
def _dialog(widgets, **kwargs) -> SettingsDialog:
    dialog = SettingsDialog("tr", T, **kwargs)
    widgets.append(dialog)
    return dialog


def test_settings_without_changes_keeps_defaults(app, widgets) -> None:
    """Opening and closing the dialog changes no preference and reports no change."""
    dialog = _dialog(widgets, theme="light")
    changes: list = []
    dialog.changed.connect(lambda: changes.append(1))
    dialog.theme.group.button(1).click()          # the current choice again: not a change
    dialog.accept()
    assert not changes
    assert (dialog.result_theme, dialog.result_language) == ("light", "tr")
    assert (dialog.result_reduce_motion, dialog.result_show_overlay) == (False, True)


@pytest.mark.parametrize("theme", THEMES)
def test_settings_theme_buttons_reflect_current_theme(app, widgets, theme: str) -> None:
    """The theme segment starts on the current theme and the language segment on the current language."""
    dialog = _dialog(widgets, theme=theme)
    assert dialog.theme.value() == theme and dialog.language.value() == "tr"


def test_settings_behaviour_switches_reach_the_result(app, widgets) -> None:
    """The animation and analysis-circle switches start on the current values; each click is reported at once."""
    dialog = _dialog(widgets, reduce_motion=True, show_overlay=False)
    changes: list = []
    dialog.changed.connect(lambda: changes.append((dialog.result_reduce_motion, dialog.result_show_overlay)))
    assert dialog.reduce_motion.isChecked() and not dialog.show_overlay.isChecked()
    dialog.reduce_motion.click()
    dialog.show_overlay.click()
    assert changes == [(False, False), (False, True)]
    assert (dialog.result_reduce_motion, dialog.result_show_overlay) == (False, True)


def test_settings_dialog_has_translated_groups_in_both_languages(app, widgets) -> None:
    """Group titles come from the translations (no raw keys shown) in Turkish and English."""
    for language in ("tr", "en"):
        t = Translator(language).t
        dialog = SettingsDialog(language, t)
        widgets.append(dialog)
        texts = {label.text() for label in dialog.findChildren(QLabel)}
        for key in ("gui.settings.group.appearance", "gui.settings.group.behaviour", "gui.settings.theme",
                    "gui.settings.language", "gui.settings.reduce_motion", "gui.settings.show_overlay",
                    "gui.settings.analysis_moved"):
            assert t(key) in texts and t(key) != key


# ---------------------------------------------------------------------------------------------- analysis settings
def _panel(widgets, config: AnalysisConfig | None = None, roots=()) -> tuple[DashboardPage, AppState, list]:
    """The Algorithms page, whose analysis-settings panel replaced the dialog's analysis fields."""
    state = AppState()
    if config is not None:
        state.set_config(config)
    for root in roots:
        state.add_dataset(root)
    page = DashboardPage(state, T)
    errors: list = []
    page.error.connect(errors.append)
    widgets.append(page)
    return page, state, errors


def test_analysis_settings_every_field_reaches_the_config(app, widgets) -> None:
    """Switches and number fields map to the matching configuration values right away."""
    page, state, errors = _panel(widgets)
    defaults = AnalysisConfig()
    page.check_images.click()
    page.run_leakage.click()
    page.iou.setValue(0.75)
    page.ratio.setValue(3.5)
    page.seed.setValue(1234)
    config = state.config
    assert not errors
    assert config.load.check_image_names is (not defaults.load.check_image_names)
    assert config.run_leakage is (not defaults.run_leakage)
    assert config.validation.near_duplicate_iou == 0.75
    assert config.distribution.consistency_ratio == 3.5
    assert config.algorithms.seed == 1234
    assert config.geometry == defaults.geometry and config.advisor == defaults.advisor   # untouched sections


def test_analysis_settings_untouched_keep_loaded_precision(app, widgets) -> None:
    """A configuration loaded from a file keeps its exact thresholds while the fields are not edited."""
    config = AnalysisConfig().replace(
        distribution=dataclasses.replace(AnalysisConfig().distribution, consistency_ratio=2.345))
    page, state, _ = _panel(widgets, config)
    assert page.ratio.value() == 2.345 and state.config == config


def test_analysis_settings_save_and_load_file_round_trip(app, widgets, monkeypatch, tmp_path: Path) -> None:
    """'Save settings' writes the edited values; 'Load settings' replaces the configuration with them."""
    target = tmp_path / "s.json"
    monkeypatch.setattr(dashboard_module.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    monkeypatch.setattr(dashboard_module.QFileDialog, "getOpenFileName", lambda *a, **k: (str(target), ""))
    page, _, errors = _panel(widgets)
    page.seed.setValue(77)
    page.run_leakage.setChecked(False)
    page._save_file()
    assert not errors and load_config(target).algorithms.seed == 77
    other, state, other_errors = _panel(widgets)
    loaded: list = []
    other.config_loaded.connect(lambda: loaded.append(True))
    other._load_file()
    assert loaded and state.config.algorithms.seed == 77 and not state.config.run_leakage and not other_errors


def test_analysis_settings_load_invalid_file_reports_error(app, widgets, monkeypatch, tmp_path: Path) -> None:
    """A broken settings file is reported and the configuration stays as it was."""
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(dashboard_module.QFileDialog, "getOpenFileName", lambda *a, **k: (str(bad), ""))
    page, state, errors = _panel(widgets)
    before = state.config
    page._load_file()
    assert len(errors) == 1 and isinstance(errors[0], SearchingtihError)
    assert errors[0].message_key == "error.config_unreadable" and state.config == before


def test_analysis_settings_load_file_with_invalid_values_reports_error(app, widgets, monkeypatch,
                                                                       tmp_path: Path) -> None:
    """Valid JSON with an out-of-range value is rejected with an invalid_option error."""
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"validation": {"near_duplicate_iou": 5}}), encoding="utf-8")
    monkeypatch.setattr(dashboard_module.QFileDialog, "getOpenFileName", lambda *a, **k: (str(bad), ""))
    page, _, errors = _panel(widgets)
    page._load_file()
    assert [e.message_key for e in errors] == ["error.invalid_option"]


def test_analysis_settings_file_is_never_written_into_a_dataset(app, widgets, monkeypatch, tmp_path: Path) -> None:
    """Saving the settings file inside a loaded dataset folder is refused."""
    dataset = tmp_path / "ds"
    dataset.mkdir()
    target = dataset / "s.json"
    monkeypatch.setattr(dashboard_module.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    page, _, errors = _panel(widgets, roots=[dataset])
    page._save_file()
    assert len(errors) == 1 and not target.exists()


def test_analysis_settings_cancelled_file_dialogs_do_nothing(app, widgets, monkeypatch) -> None:
    """Cancelling the file pickers changes nothing and reports nothing."""
    monkeypatch.setattr(dashboard_module.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    monkeypatch.setattr(dashboard_module.QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    page, state, errors = _panel(widgets)
    page._save_file()
    page._load_file()
    assert not errors and state.config == AnalysisConfig()


# ---------------------------------------------------------------------------------------------- theme
@pytest.mark.parametrize("palette", [DARK_UI, LIGHT_UI])
def test_palette_colors_are_valid(palette: UiPalette) -> None:
    """Every color token parses as a color; the backdrop is translucent so the window shows through."""
    for field in dataclasses.fields(palette):
        if field.name in ("name", "arrow"):
            continue
        assert QColor(getattr(palette, field.name)).isValid(), field.name
    assert 0 < QColor(palette.backdrop).alpha() < 255


def test_every_qss_token_is_a_palette_field() -> None:
    """Each @token@ of theme.qss names a palette field (so both palettes fill the same placeholders)."""
    from importlib import resources

    template = resources.files("searchingtih.gui").joinpath("theme.qss").read_text(encoding="utf-8")
    tokens = set(re.findall(r"@(\w+)@", template)) - {"ASSETS"}
    fields = {f.name for f in dataclasses.fields(UiPalette)}
    assert tokens and tokens <= fields
    assert stylesheet(DARK_UI) != stylesheet(LIGHT_UI)
    assert len(stylesheet(DARK_UI).splitlines()) == len(stylesheet(LIGHT_UI).splitlines())


@pytest.mark.parametrize("palette", [DARK_UI, LIGHT_UI])
def test_stylesheet_parses_without_qt_warnings(app, widgets, palette: UiPalette) -> None:
    """Qt accepts the filled style sheet: no 'Could not parse stylesheet' warning when a window is styled."""
    from searchingtih.gui.main_window import MainWindow

    messages: list[str] = []
    previous = qInstallMessageHandler(lambda mode, context, message: messages.append(message))
    try:
        app.setStyleSheet(stylesheet(palette))
        window = MainWindow()
        widgets.append(window)
        window.show()
        app.processEvents()
    finally:
        qInstallMessageHandler(previous)
        app.setStyleSheet(stylesheet())
    assert not [m for m in messages if "stylesheet" in m.lower() or "style sheet" in m.lower()]


def test_theme_survives_a_session(tmp_path: Path) -> None:
    """The 'system' theme choice is stored and restored like the others."""
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    save_state(settings, AppState(theme="system"))
    assert restore_state(settings).theme == "system"


# ---------------------------------------------------------------------------------------------- donut chart
def _visible(figure) -> list:
    return [ax for ax in figure.axes if ax.get_visible() and ax.get_label() != "<colorbar>"]


@pytest.mark.parametrize("columns, expected_rows", [(None, 1), (0, 1), (1, 3), (2, 2), (3, 1), (10, 1)])
def test_class_donut_column_wrapping(columns, expected_rows: int) -> None:
    """3 splits: columns=None/0/≥3 → one row; 1 → three rows; 2 → two rows with one empty cell hidden."""
    boxes = pd.DataFrame({"train": [50, 30], "valid": [5, 3], "test": [6, 2]}, index=[0, 1])
    figure = charts.class_donut(boxes, ["a", "b"], ["train", "valid", "test"], T, DARK, columns=columns)
    visible = _visible(figure)
    assert len(visible) == 3
    rows = {round(ax.get_position().y0, 2) for ax in visible}
    assert len(rows) == expected_rows
    assert len(figure.axes) - len(visible) == (1 if columns == 2 else 0)


def test_class_donut_handles_no_classes_and_empty_splits() -> None:
    """No classes at all, or a split without objects: a gray ring, no legend, no exception."""
    empty = pd.DataFrame({"train": pd.Series(dtype="int64"), "valid": pd.Series(dtype="int64")})
    figure = charts.class_donut(empty, [], ["train", "valid"], T, DARK, columns=1)
    assert len(_visible(figure)) == 2 and not figure.legends
    zero_valid = pd.DataFrame({"train": [3, 1], "valid": [0, 0]}, index=[0, 1])
    figure = charts.class_donut(zero_valid, ["a", "b"], ["train", "valid"], T, DARK)
    assert len(_visible(figure)) == 2 and figure.legends


def test_donut_view_min_height_grows_with_rows_and_placeholder_resets(app, widgets) -> None:
    """Narrow → one column and 3 rows of height; a placeholder resets to one row and drops the builder."""
    boxes = pd.DataFrame({"train": [50, 30], "valid": [5, 3], "test": [6, 2]}, index=[0, 1])
    splits = ["train", "valid", "test"]
    view = DonutView("empty")
    widgets.append(view)
    view.resize(DONUT_MIN_PX + 10, 400)
    view.set_donuts(lambda columns: charts.class_donut(boxes, ["a", "b"], splits, T, DARK, columns), 3)
    assert view._columns == 0                 # not on screen: nothing drawn yet
    view._relayout()                          # what showing it does
    assert view._columns == 1 and view.minimumHeight() == 3 * DONUT_ROW_PX + DONUT_LEGEND_PX
    view.set_placeholder("nothing")
    assert view._builder is None and view.minimumHeight() == DONUT_ROW_PX + DONUT_LEGEND_PX


def test_donut_view_relayouts_after_resize_event(app, widgets) -> None:
    """A real resize re-lays the donuts out on the next event-loop turn (never inside the resize)."""
    boxes = pd.DataFrame({"train": [50, 30], "valid": [5, 3], "test": [6, 2]}, index=[0, 1])
    splits = ["train", "valid", "test"]
    view = DonutView()
    widgets.append(view)
    view.resize(DONUT_MIN_PX + 10, 400)
    view.show()
    view.set_donuts(lambda columns: charts.class_donut(boxes, ["a", "b"], splits, T, DARK, columns), 3)
    view.resize(DONUT_MIN_PX * 3 + 30, 400)
    _settle(app, 150)
    assert view._columns == 3 and view.minimumHeight() == DONUT_ROW_PX + DONUT_LEGEND_PX


def test_donut_view_zero_count_and_unlaid_widget(app, widgets) -> None:
    """count=0 is treated as one donut; a widget that is not laid out yet does not draw until resized."""
    boxes = pd.DataFrame({"train": [1]}, index=[0])
    view = DonutView()
    widgets.append(view)
    view.resize(10, 10)                       # narrower than half a donut: wait for a real size
    built: list[int] = []
    view.set_donuts(lambda columns: built.append(columns) or charts.class_donut(boxes, ["a"], ["train"], T, DARK,
                                                                                 columns), 0)
    assert not built and view._count == 1
    view.resize(DONUT_MIN_PX * 2, 300)
    view._relayout()
    assert built == [1]


# ---------------------------------------------------------------------------------------------- animations
def test_count_up_restart_ends_at_latest_value(app, widgets) -> None:
    """A second count started mid-way ends at the second value, and counting to 0 shows 0."""
    owner = QWidget()
    widgets.append(owner)
    shown: list[int] = []
    count_up(owner, 500, shown.append)
    _settle(app, COUNT_MS // 3)
    count_up(owner, 40, shown.append)
    _settle(app, COUNT_MS + 300)
    assert shown[-1] == 40
    count_up(owner, 0, shown.append)
    _settle(app, 100)
    assert shown[-1] == 0


def test_stat_card_counts_with_formatter(app, widgets) -> None:
    """StatCard.set_count ends on the formatted final value and sets the label."""
    card = StatCard()
    widgets.append(card)
    card.set_count("Objects", 12345, lambda v: f"{v:,}".replace(",", " "))
    _settle(app, COUNT_MS + 300)
    assert card.value.text() == "12 345" and card.label.text() == "Objects"


def test_fade_in_on_deleted_widget_does_not_crash(app) -> None:
    """A widget destroyed in the middle of its fade-in leaves no dangling timer or animation."""
    widget = QWidget()
    widget.show()
    fade_in(widget, slide=True)
    _settle(app, DURATION_MS // 3)
    shiboken6.delete(widget)
    _settle(app, DURATION_MS + 200)


def test_fade_in_twice_returns_widget_home(app, widgets) -> None:
    """Two quick slide-ins on the same widget still end at its original position."""
    parent = QWidget()
    parent.resize(300, 300)
    child = QWidget(parent)
    child.setGeometry(0, 0, 100, 100)
    parent.show()
    widgets.append(parent)
    app.processEvents()
    fade_in(child, slide=True)
    _settle(app, DURATION_MS // 4)
    fade_in(child, slide=True)
    _settle(app, DURATION_MS * 3)
    assert child.pos() == QPoint(0, 0)


def test_animate_tabs_fades_only_when_visible(app, widgets) -> None:
    """Switching tabs on a visible tab widget fades the new tab in (effect removed after); hidden: no effect."""
    tabs = QTabWidget()
    widgets.append(tabs)
    first, second = QWidget(), QWidget()
    tabs.addTab(first, "1")
    tabs.addTab(second, "2")
    animate_tabs(tabs)
    tabs.setCurrentIndex(1)
    assert second.graphicsEffect() is None          # not shown yet
    tabs.show()
    app.processEvents()
    tabs.setCurrentIndex(0)
    assert first.graphicsEffect() is not None
    _settle(app, DURATION_MS + 300)
    assert first.graphicsEffect() is None
