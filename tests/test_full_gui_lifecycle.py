"""Main-window analysis lifecycle with a controllable runner: overlay, sidebar history, status bar,
language/theme changes while an analysis runs, failure and cancel paths, start-up window state.

A fake runner replaces the background thread so every transition (progress, finish, failure) happens
exactly when the test says so; one real end-to-end run checks an empty dataset.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import matplotlib  # noqa: E402
import shiboken6  # noqa: E402

matplotlib.use("QtAgg")

from PySide6.QtCore import QObject, QSettings, Qt, Signal  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QProgressBar  # noqa: E402

from searchingtih.core.config import AlgorithmSelection, AnalysisConfig  # noqa: E402
from searchingtih.core.pipeline import run_analysis  # noqa: E402
from searchingtih.gui import main_window as main_window_module  # noqa: E402
from searchingtih.gui import theme as theme_module  # noqa: E402
from searchingtih.gui.main_window import NAV_INDEX, MainWindow  # noqa: E402
from searchingtih.gui.theme import DARK_UI, LIGHT_UI, stylesheet  # noqa: E402
from searchingtih.i18n import Translator  # noqa: E402
from tests.fixtures.synthetic import DatasetSpec, build_dataset  # noqa: E402

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))


class FakeRunner(QObject):
    """Stands in for ``AnalysisRunner``: same signals, but the test drives them."""

    progress = Signal(str, float, str)
    finished = Signal(object)
    failed = Signal(str, dict)

    def __init__(self, prewarm: bool = False) -> None:
        super().__init__()
        self.prewarm = prewarm
        self.busy = False
        self.started: list[Path] = []
        self.cancelled = 0

    def start(self, path: Path, config: AnalysisConfig, cache_dir: Path | None = None) -> None:
        if not self.busy:
            self.busy = True
            self.started.append(path)

    def cancel(self) -> None:
        self.cancelled += 1

    def shutdown(self, timeout_ms: int = 0) -> None:
        self.busy = False

    def finish(self, result) -> None:
        self.busy = False
        self.finished.emit(result)

    def fail(self, key: str, params: dict) -> None:
        self.busy = False
        self.failed.emit(key, params)


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    application.setStyleSheet(stylesheet())
    return application


@pytest.fixture
def errors(monkeypatch) -> list:
    """Error dialogs are recorded instead of shown."""
    shown: list = []
    monkeypatch.setattr(main_window_module, "show_error", lambda parent, t, exc: shown.append(exc))
    return shown


@pytest.fixture
def make_window(app):
    """Build main windows and destroy them after the test.

    Closed windows are otherwise kept alive by Python-side signal connections, and every later
    ``app.setStyleSheet`` (theme switch) would re-polish all of them, slowing the suite down.
    """
    windows: list[MainWindow] = []

    def factory(*args, **kwargs) -> MainWindow:
        window = MainWindow(*args, **kwargs)
        windows.append(window)
        return window

    yield factory
    _destroy(app, windows)


def _destroy(app, windows) -> None:
    for window in windows:
        if shiboken6.isValid(window):
            window.close()
            shiboken6.delete(window)
    app.processEvents()


@pytest.fixture
def fake(monkeypatch):
    """Windows created in the test use a FakeRunner."""
    monkeypatch.setattr(main_window_module, "AnalysisRunner", FakeRunner)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> tuple[Path, object]:
    """A 3-file dataset and its real analysis result (2 classes, train 2 files, valid 1 file)."""
    root = build_dataset(tmp_path_factory.mktemp("tiny") / "tiny", DatasetSpec(
        ["cat", "dog"],
        {"train": {"a": ["0 0.5 0.5 0.2 0.2", "1 0.3 0.3 0.1 0.1"], "b": ["0 0.6 0.6 0.2 0.2"]},
         "valid": {"c": ["1 0.4 0.4 0.2 0.2"]}}))
    return root, run_analysis(root, FAST)


def _settle(app, ms: int) -> None:
    deadline = time.time() + ms / 1000
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)


def _row_texts(window: MainWindow, row: int) -> list[str]:
    widget = window.dataset_list.itemWidget(window.dataset_list.item(row))
    return [label.text() for label in widget.findChildren(QLabel)]


# ---------------------------------------------------------------------------------------------- overlay lifecycle
def test_failure_dismisses_overlay_and_marks_entry_failed(app, make_window, fake, errors, tiny) -> None:
    """A failed analysis hides the overlay at once, shows one error and re-enables the start button."""
    window = make_window()
    window.show()
    window.state.add_dataset(tiny[0])
    window.start_analysis()
    assert window.overlay.mode == "running" and window.overlay.isVisible()
    assert not window.dashboard.start_button.isEnabled()
    window.runner.fail("error.dataset_not_found", {"path": "x"})
    app.processEvents()
    entry = window.state.current_entry()
    assert window.overlay.mode == "hidden" and not window.overlay.isVisible()
    assert entry.status == "failed" and entry.error
    assert errors == [("error.dataset_not_found", {"path": "x"})]
    assert window.ready.text() == window.t("gui.status.idle")
    assert window.dashboard.start_button.isEnabled()
    window.close()


def test_cancel_button_cancels_and_entry_returns_to_pending(app, make_window, fake, errors, tiny) -> None:
    """The overlay's cancel button reaches the runner; a cancelled run is 'pending' again, no error dialog."""
    window = make_window()
    window.show()
    window.state.add_dataset(tiny[0])
    window.start_analysis()
    assert window.overlay.cancel_button.isVisible()
    window.overlay.cancel_button.click()
    assert window.runner.cancelled == 1
    window.runner.fail("error.cancelled", {})
    app.processEvents()
    assert window.state.current_entry().status == "pending"
    assert window.overlay.mode == "hidden" and not errors
    window.close()


def test_success_shows_done_then_overlay_goes_away(app, make_window, fake, errors, tiny) -> None:
    """Finishing shows the done circle (no cancel button) and it hides on its own after the hold time."""
    from searchingtih.gui.widgets.overlay import CHECK_MS, DONE_HOLD_MS, FADE_MS

    root, result = tiny
    window = make_window()
    window.show()
    window.state.add_dataset(root)
    window.start_analysis()
    window.runner.finish(result)
    app.processEvents()
    assert window.overlay.mode == "done" and not window.overlay.cancel_button.isVisible()
    assert window.state.current_entry().result is result
    _settle(app, CHECK_MS + DONE_HOLD_MS + FADE_MS + 500)
    assert window.overlay.mode == "hidden" and not window.overlay.isVisible() and not errors
    window.close()


def test_language_change_while_running_keeps_overlay_running(app, make_window, fake, errors, tiny) -> None:
    """Rebuilding the window mid-run recreates the overlay in 'running' mode with the progress so far,
    re-translated; the run then finishes normally on the new widgets."""
    root, result = tiny
    window = make_window()
    window.show()
    window.state.add_dataset(root)
    window.start_analysis()
    window.runner.progress.emit("validate", 0.4, "")
    _settle(app, 500)
    old_overlay = window.overlay
    window.state.set_language("en")
    app.processEvents()
    overlay = window.overlay
    assert overlay is not old_overlay
    assert overlay.mode == "running" and overlay.isVisible() and overlay.cancel_button.isVisible()
    assert overlay._title == window.t("gui.overlay.running", name=root.name)
    assert overlay._detail == window.t("gui.status.stage_running", stage=window.t("stage.validate"))
    _settle(app, 600)
    assert overlay._fraction == pytest.approx(0.4, abs=0.01)          # progress kept, not reset to 0
    assert window.ready.text() == window.t("gui.status.working")
    assert not window.dashboard.start_button.isEnabled()
    overlay.cancel_button.click()                                      # rebuilt button still wired
    assert window.runner.cancelled == 1
    window.runner.finish(result)
    app.processEvents()
    assert window.overlay.mode == "done" and window.state.current_entry().status == "done" and not errors
    window.close()


def test_status_bar_stage_is_retranslated_after_language_change(app, make_window, fake, errors, tiny) -> None:
    """After a mid-run language change the status bar shows the running stage in the new language."""
    window = make_window()
    window.state.add_dataset(tiny[0])
    window.start_analysis()
    window.runner.progress.emit("validate", 0.4, "")
    window.state.set_language("en")
    app.processEvents()
    assert window.status_text.accessibleName() == window.t("gui.status.stage_running", stage=window.t("stage.validate"))
    window.runner.fail("error.cancelled", {})
    window.close()


def test_theme_change_while_running_recolors_overlay(app, make_window, fake, errors, tiny) -> None:
    """A theme switch mid-run rebuilds the overlay with the new palette and keeps it spinning."""
    window = make_window()
    window.show()
    window.state.add_dataset(tiny[0])
    window.start_analysis()
    window.state.set_theme("light")
    app.processEvents()
    assert window.overlay.palette == LIGHT_UI and window.overlay.mode == "running"
    window.runner.fail("error.dataset_not_found", {"path": "x"})
    app.processEvents()
    assert window.overlay.mode == "hidden" and window.state.current_entry().status == "failed"
    window.close()


def test_failure_after_rebuild_dismisses_the_new_overlay(app, make_window, fake, errors, tiny) -> None:
    """The overlay that is visible after a rebuild is the one hidden when the run fails."""
    window = make_window()
    window.show()
    window.state.add_dataset(tiny[0])
    window.start_analysis()
    window.state.set_language("en")
    window.state.set_theme("light")
    window.runner.fail("error.dataset_not_found", {"path": "x"})
    app.processEvents()
    assert window.overlay.mode == "hidden" and not window.overlay.isVisible()
    assert len(errors) == 1
    window.close()


def test_overlay_percent_text_follows_language(app, make_window, fake, tiny) -> None:
    """The number inside the circle is formatted by the translation ('%40' in Turkish, '40%' in English)."""
    window = make_window()
    for language in ("tr", "en"):
        window.state.set_language(language)
        assert window.overlay._percent(40) == window.t("gui.status.percent", value=40)
    assert window.t("gui.status.percent", value=40) == "40%"
    window.close()


# ---------------------------------------------------------------------------------------------- status bar
def test_status_bar_has_no_percentage_or_progress_bar(app, make_window, fake, tiny) -> None:
    """The status bar shows the stage only: no '%' while running, and no progress bar while the overlay's
    circle shows the progress (the top-bar bar appears only for an analysis sent to the background)."""
    window = make_window()
    window.show()
    window.state.add_dataset(tiny[0])
    window.start_analysis()
    window.runner.progress.emit("algorithms", 0.63, "kmeans")
    app.processEvents()
    assert not [bar for bar in window.findChildren(QProgressBar) if bar.isVisible()]
    window._to_background()
    app.processEvents()
    assert window.top_progress.isVisible() and window.top_progress.value() == 63
    assert "%" not in window.status_text.text() and "63" not in window.status_text.text()
    assert "%" not in window.ready.text()
    window.runner.fail("error.cancelled", {})
    window.close()


# ---------------------------------------------------------------------------------------------- start / remove guards
def test_start_without_dataset_shows_error_and_no_overlay(app, make_window, fake, errors) -> None:
    """'Start' with nothing loaded explains why and never shows the overlay."""
    window = make_window()
    window.start_analysis()
    assert errors == [("gui.error.no_dataset", {})]
    assert window.overlay.mode == "hidden" and not window.runner.started
    window.close()


def test_second_start_while_running_is_refused(app, make_window, fake, errors, tiny) -> None:
    """Only one analysis runs at a time; a second start only updates the status bar."""
    window = make_window()
    window.state.add_dataset(tiny[0])
    window.start_analysis()
    window.start_analysis()
    assert len(window.runner.started) == 1
    assert window.status_text.accessibleName() == window.t("gui.status.already_running")
    window.runner.fail("error.cancelled", {})
    window.close()


def test_running_dataset_cannot_be_removed_but_others_can(app, make_window, fake, errors, tiny, tmp_path: Path) -> None:
    """Removing the dataset under analysis is refused; removing another one works."""
    other = tmp_path / "other"
    other.mkdir()
    window = make_window()
    window.state.add_dataset(tiny[0])
    window.start_analysis()
    window.remove_dataset()
    assert len(window.state.datasets) == 1
    assert window.status_text.accessibleName() == window.t("gui.status.cannot_remove_running")
    window.state.add_dataset(other)
    window.remove_dataset()                       # 'other' is selected and not running
    assert [e.path for e in window.state.datasets] == [tiny[0].resolve()]
    window.runner.fail("error.cancelled", {})
    window.close()


def test_start_switches_to_results_page(app, make_window, fake, tiny) -> None:
    """Starting an analysis shows the Results page and checks its tab."""
    window = make_window()
    window.show()
    window.state.add_dataset(tiny[0])
    window.start_analysis()
    index = NAV_INDEX["results"]
    assert window.pages.currentIndex() == index and window.nav.button(index).isChecked()
    window.runner.fail("error.cancelled", {})
    window.close()


# ---------------------------------------------------------------------------------------------- sidebar history
def test_history_empty_hint_and_rows(app, make_window, fake, tiny) -> None:
    """With no datasets the sidebar shows a hint; each row shows the name and its status / summary."""
    root, result = tiny
    window = make_window()
    assert not window.history_empty.isHidden() and window.dataset_list.count() == 0
    window.state.add_dataset(root)
    assert window.history_empty.isHidden() and window.dataset_list.count() == 1
    texts = _row_texts(window, 0)
    assert window.t("gui.status.pending") in texts
    widget = window.dataset_list.itemWidget(window.dataset_list.item(0))
    assert str(root.resolve()) in widget.toolTip()
    window.start_analysis()
    assert window.t("gui.sidebar.running", percent=0) in _row_texts(window, 0)   # live percentage
    window.runner.finish(result)
    app.processEvents()
    counts = [window.t(f"gui.sidebar.{key}", count=n) for key, n in (("images", 3), ("labels", 3), ("classes", 2))]
    assert " · ".join(counts) in _row_texts(window, 0)
    window.state.remove_current()
    assert not window.history_empty.isHidden() and window.dataset_list.count() == 0
    window.close()


def test_history_click_on_done_or_failed_entry_does_not_rerun(app, make_window, fake, errors, tiny, tmp_path: Path) -> None:
    """Only 'pending' sets are analysed by a click; done and failed ones just get selected."""
    root, result = tiny
    broken = tmp_path / "broken"
    broken.mkdir()
    window = make_window()
    window.state.add_dataset(root)
    window.start_analysis()
    window.runner.finish(result)
    window.state.add_dataset(broken)
    window.start_analysis()
    window.runner.fail("error.no_label_files", {})
    assert [e.status for e in window.state.datasets] == ["done", "failed"]
    for row in (0, 1):
        window.dataset_list.setCurrentRow(row)
        window.dataset_list.itemClicked.emit(window.dataset_list.item(row))
    assert len(window.runner.started) == 2 and not window.runner.busy
    window.close()


def test_history_click_on_pending_entry_while_busy_does_not_start_second_run(app, make_window, fake, errors, tiny,
                                                                            tmp_path: Path) -> None:
    """Clicking another pending set during a run selects it but does not start a parallel analysis."""
    second = tmp_path / "second"
    second.mkdir()
    window = make_window()
    window.state.add_dataset(tiny[0])
    window.state.add_dataset(second)
    window.dataset_list.setCurrentRow(0)
    window.dataset_list.itemClicked.emit(window.dataset_list.item(0))
    assert window.runner.started == [tiny[0].resolve()]
    window.dataset_list.setCurrentRow(1)
    window.dataset_list.itemClicked.emit(window.dataset_list.item(1))
    assert len(window.runner.started) == 1 and window.state.current == 1
    window.runner.finish(tiny[1])                  # result goes to the entry that was running
    assert window.state.datasets[0].status == "done" and window.state.datasets[1].status == "pending"
    window.close()


# ---------------------------------------------------------------------------------------------- system theme
def test_system_theme_follows_os_color_scheme(app, make_window, fake, monkeypatch) -> None:
    """With theme 'system' an OS scheme change re-styles the app; a fixed theme ignores it."""
    dark = {"value": True}
    monkeypatch.setattr(theme_module, "system_is_dark", lambda: dark["value"])
    window = make_window()
    window.state.set_theme("system")
    assert window.palette_ == DARK_UI
    dark["value"] = False
    app.styleHints().colorSchemeChanged.emit(Qt.ColorScheme.Light)
    app.processEvents()
    assert window.palette_ == LIGHT_UI and LIGHT_UI.page in app.styleSheet()
    assert window.results_page.palette == LIGHT_UI
    window.state.set_theme("dark")
    pages = window.pages
    dark["value"] = True
    app.styleHints().colorSchemeChanged.emit(Qt.ColorScheme.Dark)
    dark["value"] = False
    app.styleHints().colorSchemeChanged.emit(Qt.ColorScheme.Light)
    app.processEvents()
    assert window.palette_ == DARK_UI and window.pages is pages      # no rebuild for a fixed theme
    window.close()


def test_resolve_maps_every_theme_choice(monkeypatch) -> None:
    """dark → dark, light → light, system → whatever the OS reports; chart colors follow."""
    from searchingtih.report.theme import DARK, LIGHT

    for os_dark, expected in ((True, DARK_UI), (False, LIGHT_UI)):
        monkeypatch.setattr(theme_module, "system_is_dark", lambda value=os_dark: value)
        assert theme_module.resolve("system") == expected
        assert theme_module.resolve("dark") == DARK_UI and theme_module.resolve("light") == LIGHT_UI
    assert theme_module.chart_theme(LIGHT_UI) is LIGHT and theme_module.chart_theme(DARK_UI) is DARK


def test_system_is_dark_returns_a_bool(app) -> None:
    """The OS query works with a running application (offscreen reports 'unknown' → dark)."""
    assert isinstance(theme_module.system_is_dark(), bool)


# ---------------------------------------------------------------------------------------------- settings via window
def test_open_settings_applies_theme_language_and_prefs(app, make_window, fake, monkeypatch) -> None:
    """Each change in the settings dialog updates the state, restyles the app and rebuilds in the new language."""
    from searchingtih.gui.settings_dialog import SettingsDialog

    class Clicking(SettingsDialog):
        def exec(self) -> int:
            self.theme.group.button(1).click()        # light
            self.language.group.button(1).click()     # en
            self.reduce_motion.click()
            return 1

    monkeypatch.setattr(main_window_module, "SettingsDialog", Clicking)
    window = make_window()
    window.open_settings()
    assert (window.state.theme, window.state.language) == ("light", "en")
    assert window.state.reduce_motion and window.state.show_overlay
    assert window.palette_ == LIGHT_UI and LIGHT_UI.page in app.styleSheet()
    assert window.nav.button(0).text() == window.t("gui.nav.datasets")
    window.state.set_theme("dark")
    window.close()


def test_settings_apply_while_the_dialog_is_open(app, make_window, fake, monkeypatch) -> None:
    """There is no OK button: the window has the new theme before the dialog closes, and the open dialog
    is redrawn in the new language; closing without changes changes nothing."""
    from searchingtih.gui.settings_dialog import SettingsDialog

    seen: list = []

    class Live(SettingsDialog):
        def exec(self) -> int:
            self.theme.group.button(1).click()        # light
            seen.append((window.state.theme, window.palette_ == LIGHT_UI, LIGHT_UI.page in app.styleSheet()))
            self.language.group.button(1).click()     # en
            seen.append((window.state.language, self.windowTitle(), self.theme.value()))
            return 0                                  # closed with the window's close button

    monkeypatch.setattr(main_window_module, "SettingsDialog", Live)
    window = make_window()
    window.open_settings()
    assert seen[0] == ("light", True, True)
    assert seen[1] == ("en", Translator("en").t("gui.settings.title"), "light")   # rebuilt, choice kept
    assert (window.state.theme, window.state.language) == ("light", "en")

    class Untouched(SettingsDialog):
        def exec(self) -> int:
            return 0

    monkeypatch.setattr(main_window_module, "SettingsDialog", Untouched)
    before = (window.state.theme, window.state.language, window.state.config, window.palette_)
    window.open_settings()
    assert (window.state.theme, window.state.language, window.state.config, window.palette_) == before
    window.state.set_theme("dark")
    window.close()


def test_theme_change_is_saved_immediately(app, make_window, fake, tmp_path: Path) -> None:
    """With a settings store the theme is persisted on change (a crash loses nothing)."""
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window = make_window(settings=settings)
    window.state.set_theme("system")
    assert settings.value("theme") == "system"
    window.state.set_theme("dark")
    assert settings.value("theme") == "dark"
    window.close()


# ---------------------------------------------------------------------------------------------- start-up
def test_run_gui_opens_maximized(app, monkeypatch, tmp_path: Path) -> None:
    """The desktop app starts maximized (event loop and logging stubbed out)."""
    from searchingtih.gui import app as app_module

    created: list[MainWindow] = []

    class Recording(MainWindow):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            created.append(self)

    class Proxy:
        def __getattr__(self, name):
            return getattr(app, name)

        def exec(self) -> int:
            return 0

    class FakeQApplication:
        @staticmethod
        def instance():
            return Proxy()

    monkeypatch.setattr("searchingtih.gui.logs.setup_logging", lambda: None)
    monkeypatch.setattr("searchingtih.gui.persistence.app_settings",
                        lambda: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(app_module, "QApplication", FakeQApplication)
    monkeypatch.setattr(main_window_module, "MainWindow", Recording)
    monkeypatch.setattr(main_window_module, "AnalysisRunner", FakeRunner)
    assert app_module.run_gui([]) == 0
    window = created[0]
    assert window.windowState() & Qt.WindowState.WindowMaximized
    _destroy(app, created)


# ---------------------------------------------------------------------------------------------- real run
def _run_real(app, window: MainWindow) -> None:
    window.start_analysis()
    deadline = time.time() + 60
    while window.runner.busy and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
    for _ in range(5):
        app.processEvents()


def test_empty_folder_fails_cleanly(app, make_window, errors, tmp_path: Path) -> None:
    """An empty folder (no splits at all): the real worker fails, the overlay hides, one error is shown."""
    root = tmp_path / "empty"
    root.mkdir()
    window = make_window()
    window.show()
    window.state.add_dataset(root)
    _run_real(app, window)
    assert window.state.current_entry().status == "failed" and window.overlay.mode == "hidden"
    assert [key for key, _ in errors] == ["error.no_splits_found"]


@pytest.mark.parametrize("layout", ["images_only", "one_empty_label"])
def test_dataset_without_boxes_shows_zero_results(app, make_window, errors, tmp_path: Path, layout: str) -> None:
    """Images without labels, or a single empty label file: the analysis completes, every page renders
    with zeros (no division by zero in cards, tables or the donut) and no error dialog appears."""
    from searchingtih.gui.widgets.animation import COUNT_MS

    root = tmp_path / layout
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "images" / "x.jpg").touch()
    if layout == "one_empty_label":
        (root / "train" / "labels").mkdir()
        (root / "train" / "labels" / "x.txt").write_text("", encoding="utf-8")
    window = make_window()
    window.show()
    window.state.add_dataset(root)
    _run_real(app, window)
    entry = window.state.current_entry()
    assert entry.status == "done" and not errors
    _settle(app, COUNT_MS + 200)
    page = window.results_page
    assert page.card_objects.value.text() == "0" and page.card_classes.value.text() == "0"
    assert page.card_images.value.text() == "1"          # the image is counted even without a label file
    assert page.card_labels.value.text() == ("1" if layout == "one_empty_label" else "0")
    for name in NAV_INDEX:                       # every page shows this result without raising
        window.nav.button(NAV_INDEX[name]).click()
        app.processEvents()
    if layout == "images_only":
        assert any(r.code == "no_label_files" for r in entry.result.recommendations)
