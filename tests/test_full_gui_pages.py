"""GUI pages and report actions with real analysis results: datasets, validation, basic, results,
compare and reports pages, report writing errors and report history."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import matplotlib  # noqa: E402
import shiboken6  # noqa: E402

matplotlib.use("QtAgg")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from searchingtih.core.config import AlgorithmSelection, AnalysisConfig  # noqa: E402
from searchingtih.core.pipeline import run_analysis  # noqa: E402
from searchingtih.gui import main_window as main_window_module  # noqa: E402
from searchingtih.gui.main_window import NAV_INDEX, MainWindow  # noqa: E402
from searchingtih.gui.pages import other_pages  # noqa: E402
from searchingtih.gui.pages.basic_page import BasicPage  # noqa: E402
from searchingtih.gui.pages.compare_page import ComparePage  # noqa: E402
from searchingtih.gui.pages.other_pages import DatasetsPage, ReportsPage, ValidationPage  # noqa: E402
from searchingtih.gui.pages.results_page import ResultsPage  # noqa: E402
from searchingtih.gui.state import AppState  # noqa: E402
from searchingtih.gui.theme import LIGHT_UI, stylesheet  # noqa: E402
from searchingtih.i18n import Translator  # noqa: E402
from searchingtih.report.theme import LIGHT  # noqa: E402
from tests.fixtures.synthetic import DatasetSpec, build_dataset  # noqa: E402

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
T = Translator("en").t


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    application.setStyleSheet(stylesheet())
    return application


@pytest.fixture
def widgets(app):
    """Top-level widgets of a test, destroyed afterwards (closed windows otherwise stay alive)."""
    created: list = []
    yield created
    for widget in created:
        if shiboken6.isValid(widget):
            widget.close()
            shiboken6.delete(widget)
    app.processEvents()


@pytest.fixture
def errors(monkeypatch) -> list:
    shown: list = []
    monkeypatch.setattr(main_window_module, "show_error", lambda parent, t, exc: shown.append(exc))
    return shown


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    """Two analysed datasets: 'one' has an out-of-range box and an unknown class id, 'two' is clean."""
    base = tmp_path_factory.mktemp("pages")
    one = build_dataset(base / "one", DatasetSpec(["cat", "dog"], {
        "train": {"a": ["0 0.5 0.5 0.2 0.2", "1 1.5 0.5 0.1 0.1"], "b": ["7 0.2 0.2 0.1 0.1", "1 0.3 0.3 0.1 0.1"]},
        "valid": {"c": ["1 0.4 0.4 0.2 0.2"]}}))
    two = build_dataset(base / "two", DatasetSpec(["cat", "dog"], {
        "train": {"x": ["0 0.5 0.5 0.2 0.2"], "y": ["1 0.3 0.3 0.1 0.1"]}, "valid": {"z": ["0 0.4 0.4 0.2 0.2"]}}))
    return [(root, run_analysis(root, FAST)) for root in (one, two)]


def _state(analysed, n: int = 2, theme: str = "dark", language: str = "en") -> AppState:
    state = AppState(language=language, theme=theme)
    for root, result in analysed[:n]:
        entry = state.add_dataset(root)
        entry.result, entry.status = result, "done"
    state.select(0)
    state.notify_entry_changed()
    return state


# ---------------------------------------------------------------------------------------------- pages
def test_datasets_page_shows_status_error_and_structure(app, widgets, analysed, tmp_path: Path) -> None:
    """Done: format, class source and one row per split; failed: the stored error message is shown."""
    state = _state(analysed)
    page = DatasetsPage(state, T)
    widgets.append(page)
    assert T("gui.status.done") in page.info.text() and "YOLO" in page.info.text()
    assert page.splits.rowCount() == 2
    failed = state.add_dataset(tmp_path)
    failed.status, failed.error = "failed", "Something & <broke>"
    state.notify_entry_changed()
    assert T("gui.status.failed") in page.info.text() and "Something &amp; &lt;broke&gt;" in page.info.text()
    assert page.splits.rowCount() == 0


def test_validation_page_filter_narrows_findings(app, widgets, analysed) -> None:
    """The code filter lists each finding code with its count; choosing one shows only those rows."""
    state = _state(analysed)
    page = ValidationPage(state, T)
    widgets.append(page)
    total = page.findings.rowCount()
    assert total == 2                                   # out-of-range center + unknown class id
    codes = [page.filter.itemData(i) for i in range(1, page.filter.count())]
    assert set(codes) == {"coord_out_of_range", "unknown_class_id"}
    page.filter.setCurrentIndex(codes.index("unknown_class_id") + 1)
    assert page.findings.rowCount() == 1
    page.filter.setCurrentIndex(0)
    assert page.findings.rowCount() == total


def test_pages_use_the_light_palette(app, widgets, analysed) -> None:
    """With the light theme the HTML views and charts use the light colors."""
    state = _state(analysed, theme="light")
    results, basic, compare = ResultsPage(state, T), BasicPage(state, T), ComparePage(state, T)
    widgets.extend([results, basic, compare])
    assert results.palette == LIGHT_UI and results.charts is LIGHT and compare.charts is LIGHT
    assert basic.palette == LIGHT_UI and LIGHT_UI.note_bg in basic.model.toHtml().lower()


def test_results_page_empty_then_filled(app, widgets, analysed) -> None:
    """No result: placeholders and '–' cards; after selecting an analysed set the tables fill."""
    state = AppState(language="en")
    page = ResultsPage(state, T)
    widgets.append(page)
    assert page.card_images.value.text() == "–" and page.results_table.rowCount() == 0
    root, result = analysed[0]
    entry = state.add_dataset(root)
    entry.result, entry.status = result, "done"
    state.notify_entry_changed()
    assert page.leakage.rowCount() >= 1 and page.results_table.columnCount() == 5
    assert page.card_images.label.text() == T("gui.card.images")
    texts = page.recommendations.toPlainText()
    assert all(T(rec.message_key, **rec.params) in texts for rec in result.recommendations)


def test_compare_page_needs_two_datasets(app, widgets, analysed) -> None:
    """Comparing a single analysed set reports compare_need_two and stores no comparison."""
    state = _state(analysed, n=1)
    page = ComparePage(state, T)
    widgets.append(page)
    raised: list = []
    page.error.connect(raised.append)
    page.run_comparison()
    assert [e.message_key for e in raised] == ["error.compare_need_two"] and state.comparison is None


def test_reports_page_language_and_history(app, widgets, analysed) -> None:
    """The report language starts on the UI language; the button emits the chosen one; history grows on top."""
    state = _state(analysed, language="tr")
    page = ReportsPage(state, T)
    widgets.append(page)
    emitted: list[str] = []
    page.report_requested.connect(emitted.append)
    assert page.language.currentData() == "tr"
    page.language.setCurrentIndex(page.language.findData("en"))
    next(b for b in page.findChildren(QPushButton) if b.objectName() == "primary").click()
    assert emitted == ["en"]
    seen: list[int] = []
    state.history_changed.connect(lambda: seen.append(1))
    page.add_history(Path("C:/r1.html"))
    page.add_history(Path("C:/r2.html"))
    assert page.history.item(0).text().endswith("r2.html") and state.report_history[0].name == "r2.html"
    assert len(seen) == 2


def test_open_report_only_opens_existing_absolute_html(monkeypatch, tmp_path: Path) -> None:
    """Entries from the saved history open only if they are existing, absolute .html files."""
    opened: list[str] = []
    monkeypatch.setattr(other_pages.webbrowser, "open", opened.append)
    good = tmp_path / "r.html"
    good.write_text("<html></html>", encoding="utf-8")
    other = tmp_path / "r.exe"
    other.write_text("x", encoding="utf-8")
    for path in (Path("r.html"), other, tmp_path / "missing.html", good):
        other_pages._open_report(path)
    assert opened == [good.as_uri()]


# ---------------------------------------------------------------------------------------------- report actions
def _key(error) -> str:
    """Message key of a recorded error (a SearchingtihError or a (key, params) tuple)."""
    return error[0] if isinstance(error, tuple) else error.message_key


def _window(widgets, state: AppState, **kwargs) -> MainWindow:
    window = MainWindow(state, **kwargs)
    widgets.append(window)
    return window


def test_report_into_dataset_is_refused(app, widgets, analysed, errors, monkeypatch) -> None:
    """Saving the dataset report inside a loaded dataset shows unsafe_output_path; nothing is written."""
    window = _window(widgets, _state(analysed))
    target = analysed[0][0] / "r.html"
    monkeypatch.setattr(main_window_module, "choose_report_path", lambda *a: target)
    window.create_report("en")
    assert [_key(e) for e in errors] == ["error.unsafe_output_path"]
    assert not target.exists()


@pytest.mark.parametrize("exception, key", [(PermissionError(13, "denied"), "gui.error.save_failed"),
                                            (ValueError("boom"), "gui.error.unexpected")])
def test_report_write_failures_become_messages(app, widgets, analysed, errors, monkeypatch, tmp_path: Path,
                                               exception, key: str) -> None:
    """OS errors and unexpected errors while writing are shown as messages (never a traceback)."""
    window = _window(widgets, _state(analysed))
    monkeypatch.setattr(main_window_module, "choose_report_path", lambda *a: tmp_path / "r.html")

    def broken(*args, **kwargs):
        raise exception

    monkeypatch.setattr(main_window_module, "write_report", broken)
    window.create_report(None)
    assert [_key(e) for e in errors] == [key]
    assert window.reports_page.history.count() == 0


def test_report_dialog_cancel_writes_nothing(app, widgets, analysed, errors, monkeypatch) -> None:
    """Cancelling the save dialog writes nothing and shows nothing."""
    window = _window(widgets, _state(analysed))
    monkeypatch.setattr(main_window_module, "choose_report_path", lambda *a: None)
    window.create_report("en")
    assert not errors and window.reports_page.history.count() == 0


def test_compare_report_is_written_and_saved_in_history(app, widgets, analysed, errors, monkeypatch,
                                                         tmp_path: Path) -> None:
    """The comparison report needs a comparison; once there it is written, opened, put on top of the
    report history and the history is saved."""
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window = _window(widgets, _state(analysed), settings=settings)
    target = tmp_path / "cmp.html"
    opened: list = []
    monkeypatch.setattr(main_window_module, "choose_report_path", lambda *a: target)
    monkeypatch.setattr(main_window_module.webbrowser, "open", opened.append)
    window.create_compare_report()
    assert [_key(e) for e in errors] == ["gui.error.no_comparison"] and not target.exists()
    window.compare_page.run_comparison()
    window.create_compare_report()
    assert target.is_file() and opened and len(errors) == 1
    assert window.reports_page.history.item(0).text() == str(target)
    history = settings.value("report_history")
    assert str(target) in ([history] if isinstance(history, str) else list(history))


def test_top_report_button_on_compare_page_writes_comparison(app, widgets, analysed, errors, monkeypatch,
                                                             tmp_path: Path) -> None:
    """On the Compare page the top-bar 'Create Report' button writes the comparison report."""
    window = _window(widgets, _state(analysed))
    target = tmp_path / "out.html"
    monkeypatch.setattr(main_window_module, "choose_report_path", lambda *a: target)
    monkeypatch.setattr(main_window_module.webbrowser, "open", lambda *a: None)
    window.nav.button(NAV_INDEX["compare"]).click()
    window.compare_page.run_comparison()
    window._top_report()
    assert target.is_file() and "compare" in target.read_text(encoding="utf-8").lower()
    assert window.state.comparison is not None
    html = target.read_text(encoding="utf-8")
    assert window.t("compare.title") in html


def test_top_report_button_elsewhere_needs_a_result(app, widgets, errors) -> None:
    """Outside the Compare page the top-bar button asks for the dataset report (error without result)."""
    window = _window(widgets, AppState())
    window._top_report()
    assert [_key(e) for e in errors] == ["gui.error.no_result"]
