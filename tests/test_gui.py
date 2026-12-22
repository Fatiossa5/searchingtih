"""Offscreen smoke tests for the PySide6 interface (skipped when PySide6 is not installed)."""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import matplotlib  # noqa: E402

matplotlib.use("QtAgg")

from PySide6.QtWidgets import QApplication  # noqa: E402

from searchingtih.gui import main_window as main_window_module  # noqa: E402
from searchingtih.gui.main_window import MainWindow  # noqa: E402
from searchingtih.gui.theme import DARK_UI, LIGHT_UI, stylesheet  # noqa: E402
from searchingtih.gui.widgets.animation import COUNT_MS  # noqa: E402
from searchingtih.gui.widgets.common import CELL_SLACK_PX, DataTable  # noqa: E402
from tests.fixtures.synthetic import DatasetSpec, random_split  # noqa: E402


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    application.setStyleSheet(stylesheet())
    return application


@pytest.fixture
def errors(monkeypatch) -> list:
    """Capture error dialogs instead of showing modal message boxes."""
    shown: list = []
    monkeypatch.setattr(main_window_module, "show_error", lambda parent, t, exc: shown.append(exc))
    return shown


def _wait(app, window: MainWindow, timeout: float = 120.0) -> None:
    start = time.time()
    while window.runner.busy and time.time() - start < timeout:
        app.processEvents()
        time.sleep(0.02)
    for _ in range(10):
        app.processEvents()


def _settle(app, ms: int) -> None:
    """Let animations run for ``ms`` milliseconds."""
    deadline = time.time() + ms / 1000
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)


def _dataset(make_dataset: Callable[..., Path]) -> Path:
    rng = random.Random(2)
    return make_dataset(DatasetSpec(["a", "b"], {"train": random_split(60, 2, rng), "valid": random_split(15, 2, rng)}))


@pytest.mark.parametrize("language", ["tr", "en"])
def test_window_builds(app, language: str) -> None:
    window = MainWindow()
    window.state.set_language(language)
    window.show()
    app.processEvents()
    assert window.pages.count() == len(main_window_module.NAV) + 1 == 8     # and the feedback page
    assert "Searchingtih" in window.windowTitle()
    window.close()


def test_analysis_runs_in_background_and_updates_pages(app, make_dataset, errors) -> None:
    window = MainWindow()
    window.show()
    window.state.add_dataset(_dataset(make_dataset))
    window.start_analysis()
    assert window.runner.busy                     # work happens off the UI thread
    assert window.pages.currentWidget().widget() is window.results_page   # results shown on their own page
    _wait(app, window)
    entry = window.state.current_entry()
    assert entry.status == "done" and entry.result is not None and not errors
    assert window.overlay.mode == "done"           # the finished circle is shown over the window
    _settle(app, COUNT_MS + 200)
    assert window.results_page.card_images.value.text() == "75"   # counted up to the final value
    assert window.results_page.results_table.rowCount() == len(entry.result.algorithms)
    basic, dist = window.basic_page, entry.result.distribution     # Basic analysis: counts per class
    assert basic.class_table.rowCount() == entry.result.dataset.num_classes
    assert basic.split_table.rowCount() == len(dist.split_summary) + 1  # + total row
    table = basic.class_table
    for r in range(table.rowCount()):
        class_id = int(table.item(r, 0).text().split(" ")[0])
        assert table.item(r, table.columnCount() - 2).data(0) == dist.class_images.at[class_id, "all"]
        assert table.item(r, table.columnCount() - 1).data(0) == dist.class_boxes.at[class_id, "all"]
    assert "batch" in basic.model.toPlainText().lower()       # training advice shown on top
    window.state.set_language("en")                # rebuild keeps results
    app.processEvents()
    assert window.state.current_entry().result is entry.result
    window.close()


def test_cancel(app, make_dataset, errors) -> None:
    window = MainWindow()
    window.state.add_dataset(_dataset(make_dataset))
    window.start_analysis()
    window.runner.cancel()
    _wait(app, window)
    assert window.state.current_entry().status in {"pending", "done"}   # done if it finished first
    assert not errors
    window.close()


def test_missing_folder_reports_error(app, tmp_path: Path, errors) -> None:
    window = MainWindow()
    window.state.add_dataset(tmp_path / "does_not_exist")
    window.start_analysis()
    _wait(app, window)
    assert window.state.current_entry().status == "failed"
    assert errors and errors[0][0] == "error.dataset_not_found"
    window.close()


def test_dashboard_settings_update_config(app) -> None:
    window = MainWindow()
    window.dashboard.width_edit.setValue(1920)
    window.dashboard.height_edit.setValue(1080)
    window.dashboard.vram_edit.setValue(8)
    config = window.state.config
    assert (config.geometry.image_width, config.geometry.image_height) == (1920, 1080)
    assert config.advisor.gpu_vram_gb == 8
    window.dashboard.width_edit.setValue(0)          # unknown again → resolution assumed
    assert window.state.config.geometry.image_width is None
    window.close()


def test_report_creation(app, make_dataset, tmp_path: Path, monkeypatch, errors) -> None:
    window = MainWindow()
    window.state.add_dataset(_dataset(make_dataset))
    window.start_analysis()
    _wait(app, window)
    target = tmp_path / "report.html"
    monkeypatch.setattr(main_window_module, "choose_report_path", lambda *a: target)
    opened: list = []
    monkeypatch.setattr(main_window_module.webbrowser, "open", opened.append)
    window.create_report("en")
    assert target.exists() and opened and not errors
    window.close()


def test_sidebar_highlights_the_selected_dataset(app, tmp_path: Path) -> None:
    window = MainWindow()
    window.state.add_dataset(tmp_path / "first")
    window.state.add_dataset(tmp_path / "second")              # a newly loaded folder becomes the selection
    assert window.dataset_list.currentRow() == window.state.current == 1
    window.state.add_dataset(tmp_path / "first")               # loading it again selects the existing entry
    assert window.dataset_list.currentRow() == window.state.current == 0
    window.dataset_list.setCurrentRow(1)                       # a click in the sidebar still selects
    assert window.state.current == 1
    window.close()


def test_table_columns_leave_room_so_text_is_not_elided(app) -> None:
    table = DataTable()
    text = "Doğrulama (validation)"
    table.fill(["Split", "n"], [[text, 1]])                    # not the last column (that one stretches)
    assert table.columnWidth(0) >= table.fontMetrics().horizontalAdvance(text) + CELL_SLACK_PX


@pytest.mark.parametrize("palette", [DARK_UI, LIGHT_UI])
def test_stylesheet_is_filled_and_images_resolve_to_shipped_files(palette) -> None:
    import re

    sheet = stylesheet(palette)
    assert not re.search(r"@\w+@", sheet)                    # every token replaced
    urls = re.findall(r'url\("([^"]+)"\)', sheet)
    assert urls and all(Path(url).is_file() for url in urls)   # spin-box arrows; a missing file shows nothing


def test_report_without_result_shows_error(app, errors) -> None:
    window = MainWindow()
    window.create_report(None)
    assert errors and errors[0][0] == "gui.error.no_result"
    window.close()


def test_validation_lists_unparseable_lines_and_status_survives_language_change(app, make_dataset, errors) -> None:
    root = _dataset(make_dataset)
    label = sorted((root / "train" / "labels").glob("*.txt"))[0]
    label.write_text(label.read_text(encoding="utf-8") + "1 0.5 0.5 0.3\n", encoding="utf-8")   # 4 values
    window = MainWindow()
    window.state.add_dataset(root)
    window.start_analysis()
    _wait(app, window)
    result = window.state.current_entry().result
    assert result.validation.n_format_errors == 1
    page = window.pages.widget(main_window_module.NAV_INDEX["validation"]).widget()
    files = [page.issues.item(r, 2).text() for r in range(page.issues.rowCount())]
    assert any(f.endswith(f"{label.name}:{len(label.read_text().splitlines())}") for f in files)   # file:line

    finished = window.status_text.accessibleName()                                  # full text (label is elided; the tooltip is the same, HTML-escaped)
    window.state.set_language("en")
    app.processEvents()
    assert window.status_text.accessibleName() != finished                          # re-translated, not reset
    assert window.status_text.accessibleName() == window.t("gui.status.finished", count=len(result.recommendations),
                                                 errors=result.n_errors)
    assert window.overlay.mode == "hidden"            # rebuilt overlay is never stuck on the spinner
    assert not errors
    window.close()


def test_theme_switch_restyles_and_rebuilds(app) -> None:
    window = MainWindow()
    window.state.set_theme("light")
    assert LIGHT_UI.page in app.styleSheet() and window.palette_ == LIGHT_UI
    assert window.results_page.palette == LIGHT_UI                      # pages rebuilt with the new colors
    window.state.set_theme("dark")
    assert DARK_UI.page in app.styleSheet()
    window.close()


def test_settings_dialog_returns_theme_and_language(app) -> None:
    from searchingtih.gui.settings_dialog import SettingsDialog

    window = MainWindow()
    dialog = SettingsDialog("tr", window.t, window, theme="dark")
    dialog.theme.group.button(2).click()          # "system"
    dialog.language.group.button(1).click()       # "en"
    dialog.show_overlay.click()
    assert (dialog.result_theme, dialog.result_language) == ("system", "en")
    assert dialog.result_show_overlay is False
    window.close()


def test_nav_tabs_switch_pages(app) -> None:
    window = MainWindow()
    window.show()
    index = main_window_module.NAV_INDEX["reports"]
    window.nav.button(index).click()
    assert window.pages.currentIndex() == index and window.nav.button(index).isChecked()
    window.close()


def test_clicking_a_pending_dataset_in_the_sidebar_analyses_it(app, make_dataset, errors) -> None:
    window = MainWindow()
    window.state.add_dataset(_dataset(make_dataset))
    window.dataset_list.itemClicked.emit(window.dataset_list.item(0))
    assert window.runner.busy and window.overlay.mode == "running"
    _wait(app, window)
    assert window.state.current_entry().status == "done" and not errors
    window.dataset_list.itemClicked.emit(window.dataset_list.item(0))    # done: no second run
    assert not window.runner.busy
    window.close()


def test_overlay_spins_then_shows_done_and_fades_out(app) -> None:
    from searchingtih.gui.widgets.overlay import CHECK_MS, DONE_HOLD_MS, FADE_MS

    window = MainWindow()
    window.show()
    overlay = window.overlay
    overlay.show_running("x")
    overlay.set_progress(0.5, "stage")
    assert overlay.isVisible() and overlay.mode == "running" and overlay.geometry() == overlay.parentWidget().rect()
    overlay.show_done("done", "")
    assert overlay.mode == "done" and not overlay.cancel_button.isVisible()
    _settle(app, CHECK_MS + DONE_HOLD_MS + FADE_MS + 400)
    assert overlay.mode == "hidden" and not overlay.isVisible()
    window.close()


def test_report_donuts_wrap_and_page_donuts_shrink(app) -> None:
    import pandas as pd

    from searchingtih.report import charts
    from searchingtih.report.theme import DARK
    from searchingtih.gui.theme import DARK_UI
    from searchingtih.gui.widgets.gauges import DonutRow, class_slices

    boxes = pd.DataFrame({"train": [50, 30], "valid": [5, 3], "test": [6, 2]}, index=[0, 1])
    splits = ["train", "valid", "test"]
    figure = charts.class_donut(boxes, ["a", "b"], splits, lambda k, **p: k, DARK, columns=1)
    visible = [ax for ax in figure.axes if ax.get_visible()]
    assert len(visible) == 3 and len({round(ax.get_position().x0, 3) for ax in visible}) == 1   # one column
    view = DonutRow(DARK_UI)
    slices = class_slices(boxes, ["a", "b"], splits, ["#111111", "#222222"], "#999999", str)
    view.set_donuts([(split, "1", slices[split]) for split in splits])
    view.resize(view.minimumSizeHint())
    view.show()
    app.processEvents()
    edges = [(donut.geometry().left(), donut.geometry().right()) for donut in view.donuts]
    assert all(right < left for (_, right), (left, _) in zip(edges, edges[1:])) and view.minimumSizeHint().width() < 700
    view.hide()


def test_overlay_restarted_during_fade_out_becomes_fully_opaque_and_takes_keys(app) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from searchingtih.gui.widgets.overlay import CHECK_MS, DONE_HOLD_MS, FADE_MS

    window = MainWindow()
    window.show()
    overlay = window.overlay
    overlay.show_done("done", "")
    _settle(app, CHECK_MS + DONE_HOLD_MS + FADE_MS // 2)       # in the middle of the fade-out
    overlay.show_running("again")
    _settle(app, FADE_MS + 200)
    assert overlay.mode == "running" and overlay._fade.opacity() == 1.0
    cancelled: list = []
    overlay.cancel_requested.connect(lambda: cancelled.append(True))
    QTest.keyClick(overlay, Qt.Key.Key_Escape)                  # Esc cancels; keys never reach the window
    assert cancelled
    assert overlay._percent(42) == window.t("gui.status.percent", value=42) == "%42"   # Turkish style
    window.close()
