"""New interface features: file actions, reduced motion, the analysis overlay's background button, interface
preferences and history summaries, table context menus, the result cache in the main window, readiness /
diff / links on the Results page, Validation filters, class details, split and prediction panels, the
background task, the Settings dialog and the analysis-settings panel (offscreen, no real file manager)."""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import matplotlib  # noqa: E402
import shiboken6  # noqa: E402

matplotlib.use("QtAgg")

import pandas as pd  # noqa: E402
from PySide6.QtCore import QObject, QPoint, QSettings, Qt, QUrl, Signal  # noqa: E402
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QMenu, QMessageBox, QWidget  # noqa: E402

from searchingtih.core.advisor.readiness import compute_readiness  # noqa: E402
from searchingtih.core.cache import ResultCache  # noqa: E402
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig, load_config, save_config  # noqa: E402
from searchingtih.core.errors import SearchingtihError  # noqa: E402
from searchingtih.core.pipeline import run_analysis  # noqa: E402
from searchingtih.gui import main_window as main_window_module  # noqa: E402
from searchingtih.gui import persistence  # noqa: E402
from searchingtih.gui.main_window import NAV, NAV_INDEX, SHORTCUTS, MainWindow  # noqa: E402
from searchingtih.gui.pages import class_detail, dashboard, other_pages, results_page, tools_panels  # noqa: E402
from searchingtih.gui.pages.basic_page import BasicPage  # noqa: E402
from searchingtih.gui.pages.class_detail import ClassDetailDialog, class_label  # noqa: E402
from searchingtih.gui.pages.dashboard import DashboardPage  # noqa: E402
from searchingtih.gui.pages.other_pages import DatasetsPage, ValidationPage  # noqa: E402
from searchingtih.gui.pages.results_page import ResultsPage  # noqa: E402
from searchingtih.gui.pages.tools_panels import PredictionPanel, SplitPanel  # noqa: E402
from searchingtih.gui.persistence import SUMMARY_FIELDS, restore_state, save_state  # noqa: E402
from searchingtih.gui.settings_dialog import SettingsDialog  # noqa: E402
from searchingtih.gui.state import AppState, DatasetEntry  # noqa: E402
from searchingtih.gui.theme import DARK_UI, LIGHT_UI, stylesheet  # noqa: E402
from searchingtih.gui.widgets import common, files  # noqa: E402
from searchingtih.gui.widgets.animation import count_up, fade_in, reduced_motion, set_reduced_motion  # noqa: E402
from searchingtih.gui.widgets.common import DataTable, EmptyState, StatCard, truncated_text  # noqa: E402
from searchingtih.gui.widgets.overlay import AnalysisOverlay  # noqa: E402
from searchingtih.gui.worker import BackgroundTask  # noqa: E402
from searchingtih.i18n import Translator  # noqa: E402
from searchingtih.report.commands import training_command  # noqa: E402
from tests.fixtures.synthetic import DatasetSpec, box_line, build_dataset, random_split, write_raw  # noqa: E402

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
T = Translator("en").t


# ---------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    application.setStyleSheet(stylesheet())
    return application


@pytest.fixture(autouse=True)
def normal_motion():
    """Reduced motion is a module-wide switch: every test starts and ends with animations on."""
    set_reduced_motion(False)
    yield
    set_reduced_motion(False)


@pytest.fixture
def widgets(app):
    """Top-level widgets of a test, destroyed afterwards."""
    created: list = []
    yield created
    for widget in created:
        if shiboken6.isValid(widget):
            for task in (getattr(widget, "task", None),):
                if task is not None:
                    task.shutdown()
            widget.close()
            shiboken6.delete(widget)
    app.processEvents()


@pytest.fixture
def errors(monkeypatch) -> list:
    """Error dialogs recorded instead of shown (every module that imported show_error)."""
    shown: list = []

    def record(parent, t, exc):
        shown.append(exc)

    for module in (main_window_module, other_pages, tools_panels):
        monkeypatch.setattr(module, "show_error", record)
    return shown


def _key(error) -> str:
    return error[0] if isinstance(error, tuple) else error.message_key


def _pump(app, ms: int = 50) -> None:
    deadline = time.time() + ms / 1000
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()


def _wait(app, busy: Callable[[], bool], timeout: float = 60.0) -> None:
    start = time.time()
    while busy() and time.time() - start < timeout:
        app.processEvents()
        time.sleep(0.01)
    for _ in range(10):
        app.processEvents()


def _main_spec(seed: int = 3) -> DatasetSpec:
    """32 files over train/valid, three classes ('bird' never used); bad1 has an out-of-range center
    (class 0) and an unknown class id 7, bad2 a negative width (class 1)."""
    rng = random.Random(seed)
    train = random_split(24, 2, rng, max_boxes=4)
    train["bad1"] = ["0 1.5 0.5 0.1 0.1", "7 0.2 0.2 0.1 0.1"]
    train["bad2"] = ["1 0.5 0.5 -0.1 0.1"]
    return DatasetSpec(["cat", "dog", "bird"], {"train": train, "valid": random_split(6, 2, rng, max_boxes=4)},
                       class_source="both")


def _small_spec(seed: int = 7) -> DatasetSpec:
    rng = random.Random(seed)
    return DatasetSpec(["a", "b"], {"train": random_split(16, 2, rng, max_boxes=3),
                                    "valid": random_split(4, 2, rng, max_boxes=3)})


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    """[(root, result)]: 'my ds' with three box findings and an unused class, 'clean' without findings.
    Shared by many tests: never modify these folders."""
    base = tmp_path_factory.mktemp("newgui")
    one = build_dataset(base / "my ds", _main_spec())
    two = build_dataset(base / "clean", _small_spec())
    return [(root, run_analysis(root, FAST)) for root in (one, two)]


def _pred(class_id: int, xc: float, yc: float, w: float, h: float, conf: float) -> str:
    return f"{box_line(class_id, xc, yc, w, h)} {conf:.4f}"


@pytest.fixture(scope="module")
def predicted(tmp_path_factory):
    """(root, result, predictions folder): 1 missed, 1 wrong-class and 1 spurious label (see the CLI tests)."""
    base = tmp_path_factory.mktemp("preds")
    root = build_dataset(base / "pds", DatasetSpec(["cat", "dog"], {
        "train": {"a": [box_line(0, 0.2, 0.2, 0.1, 0.1), box_line(0, 0.85, 0.15, 0.1, 0.1)],
                  "b": [box_line(1, 0.5, 0.5, 0.2, 0.2)]},
        "valid": {"c": [box_line(1, 0.4, 0.4, 0.2, 0.2)]}}))
    preds = base / "preds"
    write_raw(preds, "a.txt", _pred(0, 0.2, 0.2, 0.1, 0.1, 0.95) + "\n" + _pred(1, 0.6, 0.6, 0.2, 0.2, 0.9) + "\n")
    write_raw(preds, "b.txt", _pred(0, 0.5, 0.5, 0.2, 0.2, 0.8) + "\n")
    return root, run_analysis(root, FAST), preds


def _state(*pairs, language: str = "en") -> AppState:
    state = AppState(FAST, language=language)
    for root, result in pairs:
        entry = state.add_dataset(root)
        entry.result, entry.status = result, "done"
    state.select(0)
    state.notify_entry_changed()
    return state


# ---------------------------------------------------------------------------------------------- widgets/files.py
def test_inside_accepts_root_and_children_only(tmp_path: Path) -> None:
    """inside(): the root itself and paths below it resolve; '..' escapes and other folders give None."""
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    assert files.inside(root, root) == root.resolve()
    assert files.inside(root / "sub" / "x.txt", root) == (root / "sub" / "x.txt").resolve()
    assert files.inside(root / ".." / "other", root) is None
    assert files.inside(root / "sub" / ".." / ".." / "root2", root) is None
    assert files.inside(tmp_path, root) is None


def test_inside_rejects_symlink_escape(tmp_path: Path) -> None:
    """A link inside the root pointing outside is followed and therefore rejected."""
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    try:
        (root / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("creating symbolic links is not permitted here")
    assert files.inside(root / "link" / "x.txt", root) is None


def test_dataset_file_strips_line_suffix_and_falls_back_to_folder(tmp_path: Path) -> None:
    """'path:12' names the file; a missing file gives its nearest existing folder inside the root."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"x": ["0 0.5 0.5 0.1 0.1"]}}))
    label = (root / "train" / "labels" / "x.txt").resolve()
    assert files.dataset_file(root, "train/labels/x.txt") == label
    assert files.dataset_file(root, "train/labels/x.txt:12") == label
    assert files.dataset_file(root, "  train/labels/x.txt:3  ") == label
    assert files.dataset_file(root, "train/labels/gone.txt") == label.parent
    assert files.dataset_file(root, "nowhere/deep/file.txt:4") == root.resolve()
    assert files.dataset_file(root, "train/labels/x.txt:abc") == label.parent   # not a line number


@pytest.mark.parametrize("relative", ["../outside.txt", "train/../../outside.txt", "..", "", "   ", "../outside.txt:12"])
def test_dataset_file_refuses_escapes_and_empty(tmp_path: Path, relative: str) -> None:
    """Relative paths leaving the root and empty text give None."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"x": []}}))
    (tmp_path / "outside.txt").write_text("x", encoding="utf-8")
    assert files.dataset_file(root, relative) is None


def test_dataset_file_refuses_absolute_path_elsewhere(tmp_path: Path) -> None:
    """An absolute path outside the dataset (even an existing file, even with ':line') gives None."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"x": []}}))
    secret = tmp_path / "secret.txt"
    secret.write_text("x", encoding="utf-8")
    assert files.dataset_file(root, str(secret)) is None
    assert files.dataset_file(root, f"{secret}:3") is None
    assert files.dataset_file(root, str(secret.as_posix())) is None


def test_copy_text_puts_text_on_clipboard(app) -> None:
    """copy_text() sets the system clipboard (offscreen clipboard here)."""
    files.copy_text("hello\tworld")
    assert QGuiApplication.clipboard().text() == "hello\tworld"


@pytest.fixture
def fake_shell(monkeypatch):
    """Records Popen and openUrl calls instead of starting a file manager."""
    calls: dict[str, list] = {"popen": [], "url": []}
    monkeypatch.setattr(files.subprocess, "Popen",
                        lambda args: calls["popen"].append(args if isinstance(args, str) else list(args)))
    monkeypatch.setattr(files, "QDesktopServices",
                        SimpleNamespace(openUrl=lambda url: calls["url"].append(url.toLocalFile()) or True))
    return calls


def test_reveal_on_windows_selects_files_and_opens_folders(tmp_path: Path, monkeypatch, fake_shell) -> None:
    """Windows: a file is shown with 'explorer /select,"<path>"' (quoted: explorer splits at commas), a folder is
    opened as a URL."""
    monkeypatch.setattr(files.sys, "platform", "win32")
    target = tmp_path / "a.txt"
    target.write_text("x", encoding="utf-8")
    assert files.reveal(target) is True
    assert fake_shell["popen"] == [f'explorer /select,"{target}"']
    assert files.reveal(tmp_path) is True
    assert Path(fake_shell["url"][0]) == tmp_path


def test_reveal_on_macos_and_linux(tmp_path: Path, monkeypatch, fake_shell) -> None:
    """macOS: 'open -R <file>'; Linux: the file's folder is opened (no selection support)."""
    target = tmp_path / "a.txt"
    target.write_text("x", encoding="utf-8")
    monkeypatch.setattr(files.sys, "platform", "darwin")
    assert files.reveal(target) is True and fake_shell["popen"] == [["open", "-R", str(target)]]
    monkeypatch.setattr(files.sys, "platform", "linux")
    assert files.reveal(target) is True and Path(fake_shell["url"][-1]) == tmp_path


def test_reveal_failure_returns_false(tmp_path: Path, monkeypatch) -> None:
    """If the file manager cannot be started, reveal() returns False instead of raising."""
    monkeypatch.setattr(files.sys, "platform", "win32")

    def broken(args):
        raise OSError("no explorer")

    monkeypatch.setattr(files.subprocess, "Popen", broken)
    target = tmp_path / "a.txt"
    target.write_text("x", encoding="utf-8")
    assert files.reveal(target) is False


# ---------------------------------------------------------------------------------------------- animation.py
def test_count_up_reduced_shows_final_value_at_once(app) -> None:
    """With reduced motion count_up() calls show() once with the final value and creates no animation."""
    set_reduced_motion(True)
    assert reduced_motion() is True
    owner, shown = QWidget(), []
    count_up(owner, 42, shown.append)
    assert shown == [42] and getattr(owner, "_count_animation", None) is None


def test_count_up_normal_counts_and_reduced_stops_running(app) -> None:
    """Normally the count starts at 0 and animates; switching to reduced motion stops it and shows the end value."""
    owner, shown = QWidget(), []
    count_up(owner, 500, shown.append)
    assert shown[0] == 0 and owner._count_animation.state() == owner._count_animation.State.Running
    set_reduced_motion(True)
    count_up(owner, 7, shown.append)
    assert shown[-1] == 7 and owner._count_animation.state() == owner._count_animation.State.Stopped


def test_fade_in_reduced_starts_no_animation(app) -> None:
    """fade_in() adds an opacity effect normally, nothing at all with reduced motion."""
    widget = QWidget()
    set_reduced_motion(True)
    fade_in(widget, slide=True)
    assert widget.graphicsEffect() is None and getattr(widget, "_slide_animation", None) is None
    set_reduced_motion(False)
    fade_in(widget)
    assert widget.graphicsEffect() is not None


# ---------------------------------------------------------------------------------------------- overlay.py
def _overlay(widgets, background: str = "Continue in background") -> tuple[QWidget, AnalysisOverlay]:
    parent = QWidget()
    parent.resize(900, 700)
    widgets.append(parent)
    overlay = AnalysisOverlay(parent, DARK_UI, "Cancel", background_text=background)
    parent.show()
    return parent, overlay


def test_overlay_background_button_emits_signal(app, widgets) -> None:
    """While running the 'continue in background' button is shown; clicking it emits background_requested."""
    _, overlay = _overlay(widgets)
    seen: list[int] = []
    overlay.background_requested.connect(lambda: seen.append(1))
    overlay.show_running("Analysing")
    assert overlay.mode == "running" and overlay.background_button.isVisibleTo(overlay)
    assert overlay.background_button.text() == "Continue in background"
    overlay.background_button.click()
    assert seen == [1]
    overlay.show_done("Done", "")
    assert overlay.background_button.isHidden() and overlay.cancel_button.isHidden()


def test_overlay_without_background_text_has_no_button(app, widgets) -> None:
    """No background text → the button stays hidden while running."""
    _, overlay = _overlay(widgets, background="")
    overlay.show_running("Analysing")
    assert overlay.background_button.isHidden() and not overlay.cancel_button.isHidden()


def test_overlay_escape_cancels_while_running(app, widgets) -> None:
    """Esc during the analysis emits cancel_requested."""
    _, overlay = _overlay(widgets)
    seen: list[int] = []
    overlay.cancel_requested.connect(lambda: seen.append(1))
    overlay.show_running("Analysing")
    QTest.keyClick(overlay, Qt.Key.Key_Escape)
    assert seen == [1]


def test_overlay_reduced_motion_is_immediate(app, widgets) -> None:
    """Reduced motion: no spinner, progress jumps, the check mark is complete, and a click on 'done'
    closes the overlay at once (normally it fades out first)."""
    set_reduced_motion(True)
    _, overlay = _overlay(widgets)
    overlay.show_running("Analysing")
    assert overlay._spin.state() == overlay._spin.State.Stopped
    overlay.set_progress(0.5, "stage")
    assert overlay._fraction == pytest.approx(0.5)
    overlay.show_done("Done", "detail")
    assert overlay.mode == "done" and overlay._check == 1.0
    QTest.mouseClick(overlay, Qt.MouseButton.LeftButton)
    assert overlay.mode == "hidden" and overlay.isHidden()


def test_overlay_normal_motion_fades_before_closing(app, widgets) -> None:
    """Control case for the test above: with animations a click on 'done' starts a fade, the overlay is
    still shown right after the click."""
    _, overlay = _overlay(widgets)
    overlay.show_running("Analysing")
    assert overlay._spin.state() == overlay._spin.State.Running
    overlay.show_done("Done", "detail")
    QTest.mouseClick(overlay, Qt.MouseButton.LeftButton)
    assert overlay.mode == "done" and not overlay.isHidden()
    overlay.dismiss()


# ---------------------------------------------------------------------------------------------- state.py / persistence.py
def test_set_prefs_emits_only_on_change(app) -> None:
    """set_prefs() stores both preferences and emits prefs_changed only when something changed."""
    state = AppState()
    assert (state.reduce_motion, state.show_overlay) == (False, True)
    seen: list[int] = []
    state.prefs_changed.connect(lambda: seen.append(1))
    state.set_prefs(False, True)
    assert seen == []
    state.set_prefs(True, False)
    assert (state.reduce_motion, state.show_overlay) == (True, False) and seen == [1]
    state.set_prefs(True, False)
    assert seen == [1]


def test_remove_entry_removes_the_given_entry(app, tmp_path: Path) -> None:
    """remove_entry() drops exactly that entry (even if another one is selected); unknown entries are ignored."""
    state = AppState()
    folders = []
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
        folders.append(tmp_path / name)
    entries = [state.add_dataset(f) for f in folders]
    state.remove_entry(entries[1])
    assert [e.name for e in state.datasets] == ["a", "c"]
    state.remove_entry(DatasetEntry(tmp_path / "zzz"))
    assert len(state.datasets) == 2
    state.remove_entry(entries[0])
    state.remove_entry(entries[2])
    assert state.datasets == [] and state.current == -1


def _settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def test_prefs_and_summaries_survive_a_restart(app, tmp_path: Path) -> None:
    """reduce_motion, show_overlay and each dataset's summary are saved and restored; a set with a
    summary comes back as 'done', one without as 'pending'."""
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    state = AppState(language="en")
    first = state.add_dataset(tmp_path / "one")
    state.add_dataset(tmp_path / "two")
    summary = {"analyzed_at": "2026-12-01T10:30+03:00", "images": 120, "labels": 118, "classes": 3,
               "errors": 2, "score": 71.5}
    first.summary = dict(summary)
    state.set_prefs(True, False)
    settings = _settings(tmp_path)
    save_state(settings, state)
    restored = restore_state(_settings(tmp_path))
    assert (restored.reduce_motion, restored.show_overlay) == (True, False)
    assert [e.summary for e in restored.datasets] == [summary, {}]
    assert [e.status for e in restored.datasets] == ["done", "pending"]


def _restore_with(tmp_path: Path, summaries: object, raw: bool = False) -> AppState:
    folder = tmp_path / "set"
    folder.mkdir(exist_ok=True)
    settings = _settings(tmp_path)
    settings.setValue("datasets", [str(folder.resolve())])
    settings.setValue("summaries", summaries if raw else json.dumps({str(folder.resolve()): summaries}))
    settings.sync()
    return restore_state(_settings(tmp_path))


@pytest.mark.parametrize("bad", [
    {"analyzed_at": 5, "images": "12", "classes": 3.5, "errors": True, "score": "high"},   # every type wrong
    {"images": None, "score": False, "unknown": "x"},                                     # null / bool / extra
    "not a dict", ["images", 3], 42,
])
def test_summaries_with_wrong_types_are_dropped(app, tmp_path: Path, bad) -> None:
    """Values of the wrong type are dropped field by field; non-dict summaries become empty (status pending)."""
    state = _restore_with(tmp_path, bad)
    assert state.datasets[0].summary == {} and state.datasets[0].status == "pending"


def test_summaries_keep_valid_fields_when_some_are_missing(app, tmp_path: Path) -> None:
    """A partial summary keeps its valid fields (int score is widened to float)."""
    state = _restore_with(tmp_path, {"images": 7, "labels": 6, "score": 80, "classes": "x"})
    assert state.datasets[0].summary == {"images": 7, "labels": 6, "score": 80.0}
    assert set(state.datasets[0].summary) <= set(SUMMARY_FIELDS)


@pytest.mark.parametrize("raw", ["{", "[1, 2]", "null", ""])
def test_unreadable_summaries_store_is_ignored(app, tmp_path: Path, raw: str) -> None:
    """Broken JSON or a non-object 'summaries' value is ignored (no crash, empty summaries)."""
    state = _restore_with(tmp_path, raw, raw=True)
    assert state.datasets[0].summary == {}


def test_overlong_summary_text_is_rejected(app, tmp_path: Path) -> None:
    """A 100 000-character 'analyzed_at' from a tampered settings file is not kept (it is re-saved on
    every change and shown in tooltips)."""
    state = _restore_with(tmp_path, {"analyzed_at": "2026-01-01T10:00" + "x" * 100_000, "images": 3})
    assert len(state.datasets[0].summary.get("analyzed_at", "")) <= 64


def test_non_finite_summary_score_is_rejected(app, tmp_path: Path) -> None:
    """NaN / Infinity scores (valid in Python's JSON) are not restored as numbers."""
    folder = (tmp_path / "set").resolve()
    for value in ("NaN", "Infinity", "-Infinity"):
        raw = "{" + json.dumps(str(folder)) + ': {"score": ' + value + ', "images": 3}}'
        state = _restore_with(tmp_path, raw, raw=True)
        score = state.datasets[0].summary.get("score", 0.0)
        assert math.isfinite(score), value


def test_window_builds_with_non_finite_summary_score(app, widgets, tmp_path: Path) -> None:
    """A restored NaN score must not stop the main window from building (the sidebar rounds the score)."""
    folder = (tmp_path / "set").resolve()
    state = _restore_with(tmp_path, json.dumps({str(folder): {"score": float("nan"), "images": 3}}), raw=True)
    state.language = "en"
    window = MainWindow(state)        # raises ValueError in _history_info if NaN gets through
    widgets.append(window)
    assert window.dataset_list.count() == 1


# ---------------------------------------------------------------------------------------------- common.py
def _file_table(widgets, root: Path, cells: list[list[str]]) -> DataTable:
    table = DataTable()
    widgets.append(table)
    table.set_context(T, lambda: root, file_column=1)
    table.fill(["severity", "file", "message"], cells)
    table.resize(800, 300)
    table.show()
    return table


def test_data_table_row_text_and_file_of(app, widgets, tmp_path: Path) -> None:
    """row_text() joins cells with tabs; file_of() maps 'path:line' to the dataset file, refuses escapes and
    returns None without a file column or root."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"x": ["0 0.5 0.5 0.1 0.1"]}}))
    table = _file_table(widgets, root, [["error", "train/labels/x.txt:1", "bad"], ["info", "../escape.txt", "m"],
                                        ["info", "", "m"]])
    assert table.row_text(0) == "error\ttrain/labels/x.txt:1\tbad"
    assert table.file_of(0) == (root / "train" / "labels" / "x.txt").resolve()
    assert table.file_of(1) is None and table.file_of(2) is None
    plain = DataTable()
    widgets.append(plain)
    plain.fill(["file"], [["train/labels/x.txt"]])
    assert plain.file_of(0) is None
    plain.set_context(T, lambda: None, file_column=0)
    assert plain.file_of(0) is None
    plain.set_context(T, lambda: root, file_column=5)       # column out of range
    assert plain.file_of(0) is None


class _FakeMenu(QMenu):
    """QMenu whose exec() records the menu instead of blocking."""

    opened: list = []

    def exec(self, *args):  # noqa: A003 - Qt API name
        _FakeMenu.opened.append(self)


def test_data_table_context_menu_actions(app, widgets, tmp_path: Path, monkeypatch) -> None:
    """Right-click on a file row: copy row / copy path / reveal; the actions copy and reveal the right
    things. A row whose file lies outside the dataset only offers 'copy row'."""
    _FakeMenu.opened = []
    monkeypatch.setattr(common, "QMenu", _FakeMenu)
    revealed: list[Path] = []
    monkeypatch.setattr(common, "reveal", revealed.append)
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"x": ["0 0.5 0.5 0.1 0.1"]}}))
    table = _file_table(widgets, root, [["error", "train/labels/x.txt:1", "bad"], ["info", "../escape.txt", "m"]])
    label = (root / "train" / "labels" / "x.txt").resolve()

    table._menu(table.visualItemRect(table.item(0, 0)).center())
    actions = _FakeMenu.opened[-1].actions()
    assert [a.text() for a in actions] == [T("gui.table.copy_row"), T("gui.table.copy_path"), T("gui.table.reveal")]
    actions[0].trigger()
    assert QGuiApplication.clipboard().text() == "error\ttrain/labels/x.txt:1\tbad"
    actions[1].trigger()
    assert QGuiApplication.clipboard().text() == str(label)
    actions[2].trigger()
    assert revealed == [label]

    table._menu(table.visualItemRect(table.item(1, 0)).center())
    assert [a.text() for a in _FakeMenu.opened[-1].actions()] == [T("gui.table.copy_row")]


def test_data_table_copy_row_includes_every_selected_row(app, widgets, tmp_path: Path, monkeypatch) -> None:
    """With two rows selected, 'copy row' copies both, one per line."""
    _FakeMenu.opened = []
    monkeypatch.setattr(common, "QMenu", _FakeMenu)
    table = _file_table(widgets, tmp_path, [["a", "f1", "m1"], ["b", "f2", "m2"]])
    table.sortItems(0)
    table.selectAll()
    table._menu(table.visualItemRect(table.item(0, 0)).center())
    _FakeMenu.opened[-1].actions()[0].trigger()
    assert QGuiApplication.clipboard().text() == "a\tf1\tm1\nb\tf2\tm2"


def test_data_table_without_context_has_no_menu(app, widgets, monkeypatch) -> None:
    """Without set_context() a right-click opens nothing."""
    _FakeMenu.opened = []
    monkeypatch.setattr(common, "QMenu", _FakeMenu)
    table = DataTable()
    widgets.append(table)
    table.fill(["x"], [["1"]])
    table.show()
    table._menu(table.visualItemRect(table.item(0, 0)).center())
    assert _FakeMenu.opened == []


def test_truncated_text() -> None:
    """A note only when rows were cut."""
    assert truncated_text(T, 5000, 5001) == T("gui.table.truncated", shown=5000, total=5001)
    assert truncated_text(T, 10, 10) == "" and truncated_text(T, 0, 0) == ""


def test_empty_state_messages_and_actions(app, widgets, tmp_path: Path) -> None:
    """No dataset → 'add' (load_requested); not analysed / stale → 'start' (start_requested); running → no
    button; a result → hidden."""
    empty = EmptyState(T)
    widgets.append(empty)
    loads, starts = [], []
    empty.load_requested.connect(lambda: loads.append(1))
    empty.start_requested.connect(lambda: starts.append(1))
    empty.update_for(None)
    assert not empty.isHidden() and empty.text.text() == T("gui.empty.no_dataset")
    empty.button.click()
    assert loads == [1] and starts == []
    entry = DatasetEntry(tmp_path)
    for status, key, has_button in (("pending", "gui.empty.not_analyzed", True), ("failed", "gui.empty.not_analyzed", True),
                                    ("stale", "gui.empty.stale", True), ("running", "gui.empty.running", False)):
        entry.status = status
        empty.update_for(entry)
        assert empty.text.text() == T(key, name=entry.name)
        assert empty.button.isHidden() is (not has_button)
    entry.status = "stale"
    empty.update_for(entry)
    empty.button.click()
    assert starts == [1]
    entry.result = object()
    empty.update_for(entry)
    assert empty.isHidden()


# ---------------------------------------------------------------------------------------------- worker.py
def _task(app):
    task = BackgroundTask()
    done, failed = [], []
    task.finished.connect(done.append)
    task.failed.connect(lambda key, params: failed.append((key, params)))
    return task, done, failed


def test_background_task_success(app) -> None:
    """The function's return value arrives through finished; the task is idle afterwards."""
    task, done, failed = _task(app)
    assert task.start(lambda token: 6 * 7) is True
    _wait(app, lambda: task.busy)
    assert done == [42] and failed == [] and not task.busy


def test_background_task_known_and_unexpected_errors(app) -> None:
    """SearchingtihError → its message key and params; any other exception → gui.error.unexpected with the
    exception type (never a traceback in the UI)."""
    task, done, failed = _task(app)

    def known(token):
        raise SearchingtihError("bad_thing", path="x")

    def unexpected(token):
        raise ValueError("boom")

    task.start(known)
    _wait(app, lambda: task.busy)
    task.start(unexpected)
    _wait(app, lambda: task.busy)
    assert done == []
    assert failed[0] == ("error.bad_thing", {"path": "x"})
    assert failed[1][0] == "gui.error.unexpected" and failed[1][1]["reason"] == "ValueError"


def test_background_task_cancel_is_silent(app) -> None:
    """shutdown() cancels the token; a job ending with 'cancelled' reports neither result nor error."""
    task, done, failed = _task(app)
    started = threading.Event()

    def slow(token):
        started.set()
        while not token():
            time.sleep(0.005)
        raise SearchingtihError("cancelled")

    task.start(slow)
    assert started.wait(5)
    task.shutdown()
    _wait(app, lambda: task.busy)
    assert done == [] and failed == [] and not task.busy


def test_background_task_refuses_second_start_while_busy(app) -> None:
    """A second start() while a job runs returns False and does not run; after it ends, start() works again."""
    task, done, failed = _task(app)
    gate = threading.Event()
    ran: list[str] = []
    assert task.start(lambda token: (gate.wait(5), "first")[1]) is True
    assert task.start(lambda token: ran.append("second")) is False
    gate.set()
    _wait(app, lambda: task.busy)
    assert done == ["first"] and ran == []
    assert task.start(lambda token: "third") is True
    _wait(app, lambda: task.busy)
    assert done == ["first", "third"]


# ---------------------------------------------------------------------------------------------- settings_dialog.py
def test_settings_dialog_new_signature_and_results(app, widgets) -> None:
    """The dialog starts from the given preferences and every edit is stored (and reported) at once."""
    dialog = SettingsDialog("en", T, None, theme="light", palette=LIGHT_UI, reduce_motion=True, show_overlay=False)
    widgets.append(dialog)
    assert (dialog.result_language, dialog.result_theme) == ("en", "light")
    assert (dialog.result_reduce_motion, dialog.result_show_overlay) == (True, False)
    assert dialog.reduce_motion.isChecked() and not dialog.show_overlay.isChecked()
    assert dialog.theme.value() == "light" and dialog.language.value() == "en"
    changes: list = []
    dialog.changed.connect(lambda: changes.append(1))
    dialog.reduce_motion.setChecked(False)
    dialog.show_overlay.setChecked(True)
    dialog.language.group.button(dialog.language._values.index("tr")).click()
    dialog.theme.group.button(dialog.theme._values.index("dark")).click()
    assert len(changes) == 4
    assert (dialog.result_language, dialog.result_theme) == ("tr", "dark")
    assert (dialog.result_reduce_motion, dialog.result_show_overlay) == (False, True)


def test_settings_dialog_defaults(app, widgets) -> None:
    """Without the new keywords: animations on, overlay shown, dark palette."""
    dialog = SettingsDialog("tr", T)
    widgets.append(dialog)
    assert (dialog.result_reduce_motion, dialog.result_show_overlay) == (False, True)
    assert dialog.palette == DARK_UI


def test_open_settings_applies_preferences(app, widgets, monkeypatch) -> None:
    """The main window passes the current preferences to the dialog and applies its result (and reduced
    motion is switched globally through prefs_changed)."""
    passed: dict = {}

    class Fake(QObject):
        changed = Signal()

        def __init__(self, language, t, parent, **kwargs):
            super().__init__()
            passed.update(kwargs, language=language)
            self.result_language, self.result_theme = "en", kwargs["theme"]
            self.result_reduce_motion, self.result_show_overlay = True, False

        def refresh(self, palette=None) -> None:
            passed["refreshed"] = True

        def exec(self):  # noqa: A003
            self.changed.emit()
            return 0

    monkeypatch.setattr(main_window_module, "SettingsDialog", Fake)
    window = MainWindow(AppState(language="en"))
    widgets.append(window)
    window.open_settings()
    assert passed["reduce_motion"] is False and passed["show_overlay"] is True and "palette" in passed
    assert (window.state.reduce_motion, window.state.show_overlay) == (True, False)
    assert reduced_motion() is True
    assert "refreshed" not in passed          # same language and colors: the open dialog is not redrawn


# ---------------------------------------------------------------------------------------------- dashboard.py
def test_dashboard_analysis_settings_update_config(app, widgets) -> None:
    """Toggles and number fields of the analysis-settings panel write straight into the configuration."""
    state = AppState(FAST, language="en")
    page = DashboardPage(state, T)
    widgets.append(page)
    assert page.check_images.isChecked() == FAST.load.check_image_names
    assert page.iou.value() == pytest.approx(FAST.validation.near_duplicate_iou)
    page.check_images.setChecked(False)
    page.run_leakage.setChecked(False)
    page.iou.setValue(0.7)
    page.ratio.setValue(3.25)
    page.seed.setValue(123)
    config = state.config
    assert config.load.check_image_names is False and config.run_leakage is False
    assert config.validation.near_duplicate_iou == pytest.approx(0.7)
    assert config.distribution.consistency_ratio == pytest.approx(3.25)
    assert config.algorithms.seed == 123 and config.algorithms.enabled == ()


def test_dashboard_save_and_load_settings_file(app, widgets, tmp_path: Path, monkeypatch) -> None:
    """Saving writes the current configuration; loading another file replaces it and emits config_loaded."""
    state = AppState(FAST, language="en")
    page = DashboardPage(state, T)
    widgets.append(page)
    page.seed.setValue(77)
    target = tmp_path / "mine.json"
    other = tmp_path / "other.json"
    save_config(FAST.replace(algorithms=AlgorithmSelection(enabled=(), seed=9)), other)
    monkeypatch.setattr(dashboard, "QFileDialog", SimpleNamespace(
        getSaveFileName=lambda *a, **k: (str(target), ""), getOpenFileName=lambda *a, **k: (str(other), "")))
    errs, loaded = [], []
    page.error.connect(errs.append)
    page.config_loaded.connect(lambda: loaded.append(1))
    page._save_file()
    assert load_config(target).to_dict() == state.config.to_dict() and load_config(target).algorithms.seed == 77
    page._load_file()
    assert state.config.algorithms.seed == 9 and loaded == [1] and errs == []


def test_dashboard_settings_file_errors(app, widgets, tmp_path: Path, monkeypatch) -> None:
    """Saving inside a loaded dataset and loading a broken file are reported through 'error'; the
    configuration stays unchanged and nothing is written into the dataset; cancel does nothing."""
    root = build_dataset(tmp_path / "ds", _small_spec())
    state = AppState(FAST, language="en")
    state.add_dataset(root)
    page = DashboardPage(state, T)
    widgets.append(page)
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    inside = root / "settings.json"
    monkeypatch.setattr(dashboard, "QFileDialog", SimpleNamespace(
        getSaveFileName=lambda *a, **k: (str(inside), ""), getOpenFileName=lambda *a, **k: (str(broken), "")))
    errs, loaded = [], []
    page.error.connect(errs.append)
    page.config_loaded.connect(lambda: loaded.append(1))
    before = state.config
    page._save_file()
    page._load_file()
    assert [_key(e) for e in errs] == ["error.unsafe_output_path", "error.config_unreadable"]
    assert not inside.exists() and state.config is before and loaded == []
    monkeypatch.setattr(dashboard, "QFileDialog", SimpleNamespace(
        getSaveFileName=lambda *a, **k: ("", ""), getOpenFileName=lambda *a, **k: ("", "")))
    page._save_file()
    page._load_file()
    assert len(errs) == 2


# ---------------------------------------------------------------------------------------------- results_page.py
def test_results_page_cards_and_readiness(app, widgets, analysed) -> None:
    """Seven summary cards; the readiness card shows 'score/100' and its tooltip the level plus one line per factor."""
    set_reduced_motion(True)                 # counting cards show their final value at once
    root, result = analysed[0]
    page = ResultsPage(_state(analysed[0]), T)
    widgets.append(page)
    readiness = compute_readiness(result)
    assert len(page.findChildren(StatCard)) == 7
    assert page.card_ready.label.text() == T("gui.card.readiness")
    assert page.card_ready.value.text() == T("gui.card.readiness_value", score=int(round(readiness.score)))
    tooltip = page.card_ready.toolTip()            # HTML-escaped (class names come from the data)
    assert tooltip.startswith("<p") and "<br>" in tooltip
    lines = tooltip.removeprefix("<p style='white-space:pre-wrap'>").removesuffix("</p>").split("<br>")
    assert lines[0] == T(readiness.level_key) and len(lines) == 1 + len(readiness.factors)
    assert not any(line.startswith("−0:") for line in lines)     # small penalties show a decimal
    assert page.card_images.value.text() == "32" and page.card_bad.value.text() == "3"
    assert page.card_classes.value.text() == "3"


def test_results_page_diff_block_only_with_previous(app, widgets, analysed) -> None:
    """'Since the last analysis' appears only when the entry has a previous result."""
    state = _state(analysed[0])
    page = ResultsPage(state, T)
    widgets.append(page)
    assert T("gui.diff.title") not in page.recommendations.toPlainText()
    state.current_entry().previous = analysed[1][1]
    state.notify_entry_changed()
    text = page.recommendations.toPlainText()
    diff = page._diff
    assert T("gui.diff.title") in text
    assert diff.score.old == pytest.approx(compute_readiness(analysed[1][1]).score)
    assert diff.score.new == pytest.approx(compute_readiness(analysed[0][1]).score)
    assert T("gui.diff.score", old=int(round(diff.score.old)), new=int(round(diff.score.new)),
             delta=results_page._signed(round(diff.score.delta))) in text


def _rec_with_files(result) -> int:
    return next(i for i, rec in enumerate(result.recommendations) if rec.files)


def test_results_page_links_reveal_copy_export(app, widgets, analysed, tmp_path: Path, monkeypatch, errors) -> None:
    """reveal:<rec>:<file> shows that dataset file, copy:<rec> copies the file list (and reports it),
    export:<rec> writes the list to the chosen .txt file."""
    root, result = analysed[0]
    state = _state(analysed[0], analysed[1])
    page = ResultsPage(state, T)
    widgets.append(page)
    index = _rec_with_files(result)
    rec = result.recommendations[index]
    assert f"reveal:{index}:0" in page.recommendations.toHtml()
    revealed, copied = [], []
    monkeypatch.setattr(results_page, "reveal", revealed.append)
    page.copied.connect(copied.append)
    page._on_link(QUrl(f"reveal:{index}:0"))
    assert revealed == [(root / rec.files[0]).resolve()]
    page._on_link(QUrl(f"copy:{index}"))
    assert QGuiApplication.clipboard().text() == "\n".join(rec.files) and copied == ["gui.status.copied_files"]
    target = tmp_path / "files.txt"
    monkeypatch.setattr(other_pages, "QFileDialog", SimpleNamespace(getSaveFileName=lambda *a, **k: (str(target), "")))
    page._on_link(QUrl(f"export:{index}"))
    assert target.read_text(encoding="utf-8").splitlines() == list(rec.files) and errors == []


@pytest.mark.parametrize("link", ["reveal:0:99", "reveal:abc", "reveal:", "copy:999", "export:x", "http://example.com",
                                  "reveal:{i}:-1"])
def test_results_page_bad_links_do_nothing(app, widgets, analysed, monkeypatch, link: str) -> None:
    """Out-of-range or malformed links neither reveal, copy nor export anything."""
    root, result = analysed[0]
    page = ResultsPage(_state(analysed[0]), T)
    widgets.append(page)
    calls: list = []
    monkeypatch.setattr(results_page, "reveal", calls.append)
    monkeypatch.setattr(results_page, "save_rows", lambda *a, **k: calls.append("export"))
    QGuiApplication.clipboard().setText("untouched")
    page._on_link(QUrl(link.format(i=_rec_with_files(result))))
    assert calls == [] and QGuiApplication.clipboard().text() == "untouched"


def test_results_page_export_link_into_dataset_is_refused(app, widgets, analysed, tmp_path: Path, monkeypatch,
                                                          errors) -> None:
    """Exporting a file list into a loaded dataset shows unsafe_output_path and writes nothing."""
    root, result = analysed[0]
    page = ResultsPage(_state(analysed[0]), T)
    widgets.append(page)
    target = root / "list.txt"
    monkeypatch.setattr(other_pages, "QFileDialog", SimpleNamespace(getSaveFileName=lambda *a, **k: (str(target), "")))
    page._on_link(QUrl(f"export:{_rec_with_files(result)}"))
    assert [_key(e) for e in errors] == ["error.unsafe_output_path"] and not target.exists()


def test_model_tab_and_basic_page_copy_training_command(app, widgets, analysed) -> None:
    """The model tab and the Basic page show the training command and copy it to the clipboard."""
    root, result = analysed[0]
    state = _state(analysed[0])
    results, basic = ResultsPage(state, T), BasicPage(state, T)
    widgets.extend([results, basic])
    command = training_command(result)
    assert command and results.command_text.text() == command and basic.command_text.text() == command
    for page in (results, basic):
        copied: list[str] = []
        page.copied.connect(copied.append)
        QGuiApplication.clipboard().setText("")
        page.command_button.click()
        assert QGuiApplication.clipboard().text() == command and copied == ["gui.status.copied_command"]


def test_results_page_empty_disables_command(app, widgets) -> None:
    """Without a result the readiness card shows '–', has no tooltip and the copy button is disabled."""
    page = ResultsPage(AppState(language="en"), T)
    widgets.append(page)
    assert page.card_ready.value.text() == "–" and page.card_ready.toolTip() == ""
    assert not page.command_button.isEnabled() and page.command_text.text() == ""


# ---------------------------------------------------------------------------------------------- other_pages.py
def test_validation_page_search_and_filters(app, widgets, analysed) -> None:
    """Search is case-insensitive over file and message; severity, split and code filters narrow the rows;
    filtered_findings() matches the table and carries a translated message column."""
    page = ValidationPage(_state(analysed[0]), T)
    widgets.append(page)
    assert page.findings.rowCount() == 3
    page.search.setText("BAD2")
    assert page.findings.rowCount() == 1 and list(page.filtered_findings()["file"]) == ["train/labels/bad2.txt"]
    page.search.setText("bad1")
    assert page.findings.rowCount() == 2
    page.search.setText("")
    page.severity_filter.setCurrentIndex(page.severity_filter.findData("warning"))
    assert page.findings.rowCount() == 0 and not page.export_button.isEnabled()
    page.severity_filter.setCurrentIndex(page.severity_filter.findData("error"))
    assert page.findings.rowCount() == 3
    page.split_filter.setCurrentIndex(page.split_filter.findData("valid"))
    assert page.findings.rowCount() == 0
    page.split_filter.setCurrentIndex(page.split_filter.findData("train"))
    page.filter.setCurrentIndex(page.filter.findData("unknown_class_id"))
    frame = page.filtered_findings()
    assert page.findings.rowCount() == len(frame) == 1 and "message" in frame.columns
    assert frame["message"].iloc[0] == page.findings.item(0, 4).text()


def test_validation_page_search_matches_message_text(app, widgets, analysed) -> None:
    """A word that only occurs in a translated message finds its rows."""
    page = ValidationPage(_state(analysed[0]), T)
    widgets.append(page)
    frame = page.filtered_findings()
    message = frame.loc[frame["code"] == "non_positive_size", "message"].iloc[0]
    word = max(message.split(), key=len)
    page.search.setText(word.upper())
    assert "train/labels/bad2.txt" in set(page.filtered_findings()["file"])


def test_validation_page_export_writes_filtered_rows(app, widgets, analysed, tmp_path: Path, monkeypatch, errors) -> None:
    """Export writes exactly the filtered rows (CSV); into a dataset it is refused."""
    page = ValidationPage(_state(analysed[0]), T)
    widgets.append(page)
    page.search.setText("bad1")
    target = tmp_path / "f.csv"
    monkeypatch.setattr(other_pages, "QFileDialog", SimpleNamespace(getSaveFileName=lambda *a, **k: (str(target), "")))
    page.export_button.click()
    frame = pd.read_csv(target, encoding="utf-8-sig")
    assert len(frame) == 2 and set(frame["file"]) == {"train/labels/bad1.txt"} and errors == []
    inside = analysed[0][0] / "f.csv"
    monkeypatch.setattr(other_pages, "QFileDialog", SimpleNamespace(getSaveFileName=lambda *a, **k: (str(inside), "")))
    page.export_button.click()
    assert [_key(e) for e in errors] == ["error.unsafe_output_path"] and not inside.exists()


def test_validation_page_without_result(app, widgets) -> None:
    """No dataset: empty table, export disabled, empty-state panel visible."""
    page = ValidationPage(AppState(language="en"), T)
    widgets.append(page)
    assert page.findings.rowCount() == 0 and not page.export_button.isEnabled()
    assert not page.empty.isHidden() and page.filtered_findings().empty


def test_datasets_page_welcome_only_while_empty(app, widgets, tmp_path: Path) -> None:
    """The welcome screen shows while nothing is loaded (its button asks to add a folder) and gives way to
    the dataset panel once a folder is added — and comes back when it is removed."""
    state = AppState(language="en")
    page = DatasetsPage(state, T)
    widgets.append(page)
    asked: list[int] = []
    page.add_requested.connect(lambda: asked.append(1))
    assert not page.welcome.isHidden() and page.frame.isHidden()
    page.welcome.button.click()
    assert asked == [1]
    state.add_dataset(tmp_path)
    assert page.welcome.isHidden() and not page.frame.isHidden()
    state.remove_current()
    assert not page.welcome.isHidden() and page.frame.isHidden()


# ---------------------------------------------------------------------------------------------- class_detail.py
@pytest.mark.parametrize("class_id", [0, 1, 2, 7, 99])
def test_class_detail_opens_for_every_class(app, widgets, analysed, class_id: int) -> None:
    """The dialog builds for used classes, the unused class 'bird' (2), the unknown id 7 that only exists in an
    invalid line, and an id that appears nowhere."""
    root, result = analysed[0]
    dialog = ClassDetailDialog(result, class_id, T, DARK_UI, root)
    widgets.append(dialog)
    assert dialog.windowTitle() == T("gui.class_detail.title", name=class_label(result, class_id))


def test_class_detail_counts_and_findings(app, widgets, analysed) -> None:
    """Class 0: per-split counts plus total and its one finding; class 2 (unused): zero counts and the
    'no findings' note."""
    root, result = analysed[0]
    boxes = result.distribution.class_boxes
    for class_id, n_findings in ((0, 1), (1, 1), (2, 0)):
        dialog = ClassDetailDialog(result, class_id, T, DARK_UI, root)
        widgets.append(dialog)
        tables = dialog.findChildren(DataTable)
        counts = tables[0]
        assert counts.rowCount() == len(boxes.columns)
        assert sum(int(counts.item(r, 2).text()) for r in range(counts.rowCount() - 1)) == int(boxes.at[class_id, "all"])
        findings = tables[-1]
        assert findings.rowCount() == n_findings
        notes = {label.text() for label in dialog.findChildren(QLabel)}
        assert (T("gui.class_detail.no_findings") in notes) is (n_findings == 0)


def test_basic_page_open_class_from_table(app, widgets, analysed, monkeypatch) -> None:
    """Double-clicking a class row opens the detail dialog of that class (dialogs never block in tests)."""
    opened: list[str] = []
    monkeypatch.setattr(ClassDetailDialog, "exec", lambda self: opened.append(self.windowTitle()) or 0)
    root, result = analysed[0]
    page = BasicPage(_state(analysed[0]), T)
    widgets.append(page)
    assert page.class_table.rowCount() == 3
    for row in range(page.class_table.rowCount()):
        page.class_table.itemDoubleClicked.emit(page.class_table.item(row, 1))
    expected = {T("gui.class_detail.title", name=class_label(result, c)) for c in (0, 1, 2)}
    assert set(opened) == expected and len(opened) == 3
    dialog = page.open_class(2)
    assert isinstance(dialog, ClassDetailDialog)
    assert BasicPage(AppState(language="en"), T).open_class(0) is None


# ---------------------------------------------------------------------------------------------- tools_panels.py: split
class _AnswerBox(QMessageBox):
    """QMessageBox that answers the overwrite question without being shown."""

    answer = True
    asked: list = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._added: list = []

    def addButton(self, *args):  # noqa: N802 - Qt API
        button = super().addButton(*args)
        self._added.append(button)
        return button

    def exec(self):  # noqa: A003
        _AnswerBox.asked.append(self.text())
        return 0

    def clickedButton(self):  # noqa: N802 - Qt API
        return self._added[0] if _AnswerBox.answer else self._added[1]


def _split_panel(widgets, state, monkeypatch, folder: Path) -> tuple[SplitPanel, list[str]]:
    panel_ = SplitPanel(state, T)
    widgets.append(panel_)
    written: list[str] = []
    panel_.written.connect(written.append)
    monkeypatch.setattr(tools_panels, "QFileDialog", SimpleNamespace(getExistingDirectory=lambda *a, **k: str(folder)))
    _AnswerBox.asked = []
    monkeypatch.setattr(tools_panels, "QMessageBox", _AnswerBox)
    return panel_, written


def test_split_panel_suggest_and_share_check(app, widgets, analysed, tmp_path: Path, monkeypatch, errors) -> None:
    """suggest() fills the size table (3 splits, 32 images) and enables saving; shares not adding up to 100
    show sum_error and keep saving disabled."""
    panel_, _ = _split_panel(widgets, _state(analysed[0]), monkeypatch, tmp_path / "out")
    assert not panel_.save_button.isEnabled()
    suggestion = panel_.suggest()
    assert suggestion is not None and panel_.save_button.isEnabled()
    assert panel_.sizes.rowCount() == 3 and sum(int(panel_.sizes.item(r, 1).text()) for r in range(3)) == 32
    assert panel_.classes.rowCount() == len(suggestion.class_distribution)
    panel_._reset()
    for box, value in zip(panel_.shares, (50, 30, 30)):
        box.setValue(value)
    assert panel_.suggest() is None and errors == [("gui.split.sum_error", {"total": 110})]
    assert not panel_.save_button.isEnabled()


def test_split_panel_save_outside_dataset(app, widgets, analysed, tmp_path: Path, monkeypatch, errors) -> None:
    """Saving writes the lists and data.yaml into the chosen folder outside the dataset and reports it."""
    out = tmp_path / "lists"
    panel_, written = _split_panel(widgets, _state(analysed[0]), monkeypatch, out)
    panel_.suggest()
    panel_._save()
    assert errors == [] and written == [str(out.resolve() / "data.yaml")]
    assert {p.name for p in out.iterdir()} == {"train.txt", "val.txt", "test.txt", "data.yaml"}
    assert T("gui.split.written", path=written[0]) in panel_.summary.text()


def test_split_panel_refuses_dataset_folder(app, widgets, analysed, monkeypatch, errors) -> None:
    """Choosing a folder inside the analysed dataset shows split_output_inside_dataset; nothing is written."""
    root = analysed[0][0]
    target = root / "lists"
    panel_, written = _split_panel(widgets, _state(analysed[0]), monkeypatch, target)
    panel_.suggest()
    panel_._save()
    assert [_key(e) for e in errors] == ["error.split_output_inside_dataset"]
    assert not target.exists() and written == []


def test_split_panel_refuses_other_loaded_dataset(app, widgets, analysed, tmp_path: Path, monkeypatch, errors) -> None:
    """Like every other writer of the app (reports, exports, settings files), split lists must not be
    written into ANY loaded dataset, not only the one they were computed for."""
    other = build_dataset(tmp_path / "other", _small_spec())
    state = _state(analysed[0])
    state.add_dataset(other)
    state.select(0)
    panel_, written = _split_panel(widgets, state, monkeypatch, other)
    panel_.suggest()
    panel_._save()
    assert [_key(e) for e in errors] == ["error.unsafe_output_path"] or \
        [_key(e) for e in errors] == ["error.split_output_inside_dataset"]
    assert not (other / "data.yaml").exists() and written == []


def test_split_panel_overwrite_confirmation(app, widgets, analysed, tmp_path: Path, monkeypatch, errors) -> None:
    """Existing files: the user is asked; 'yes' overwrites, 'cancel' leaves the files as they were."""
    out = tmp_path / "lists"
    out.mkdir()
    (out / "data.yaml").write_text("sentinel\n", encoding="utf-8")
    panel_, written = _split_panel(widgets, _state(analysed[0]), monkeypatch, out)
    panel_.suggest()
    _AnswerBox.answer = False
    panel_._save()
    assert len(_AnswerBox.asked) == 1 and (out / "data.yaml").read_text(encoding="utf-8") == "sentinel\n"
    assert written == []
    errors.clear()
    _AnswerBox.answer = True
    panel_._save()
    assert len(_AnswerBox.asked) == 2 and errors == [] and len(written) == 1
    assert "names" in (out / "data.yaml").read_text(encoding="utf-8")


def test_split_panel_cancel_shows_no_error(app, widgets, analysed, tmp_path: Path, monkeypatch, errors) -> None:
    """Declining the overwrite question is the user's choice, not an error: no error dialog follows."""
    out = tmp_path / "lists"
    out.mkdir()
    (out / "data.yaml").write_text("sentinel\n", encoding="utf-8")
    panel_, _ = _split_panel(widgets, _state(analysed[0]), monkeypatch, out)
    panel_.suggest()
    _AnswerBox.answer = False
    panel_._save()
    assert errors == []


# ---------------------------------------------------------------------------------------------- tools_panels.py: predictions
def test_prediction_panel_run_and_kind_filter(app, widgets, predicted) -> None:
    """run() returns the check (3 findings) and fills the table; the kind filter narrows it to one row each."""
    root, result, preds = predicted
    panel_ = PredictionPanel(_state((root, result)), T)
    widgets.append(panel_)
    check = panel_.run(preds)
    assert check is not None and len(check.findings) == 3 and panel_.table.rowCount() == 3
    assert panel_.export_button.isEnabled()
    for kind, rows in (("missed_label", 1), ("wrong_class", 1), ("poor_location", 0), ("spurious_label", 1)):
        panel_.kind.setCurrentIndex(panel_.kind.findData(kind))
        assert panel_.table.rowCount() == rows, kind
    panel_.kind.setCurrentIndex(0)
    assert panel_.table.rowCount() == 3


def test_prediction_panel_run_error_is_shown(app, widgets, predicted, tmp_path: Path, errors) -> None:
    """A missing predictions folder is shown as an error and run() returns None."""
    root, result, _ = predicted
    panel_ = PredictionPanel(_state((root, result)), T)
    widgets.append(panel_)
    assert panel_.run(tmp_path / "missing") is None
    assert [_key(e) for e in errors] == ["error.dataset_not_found"] and panel_.check is None


def test_prediction_panel_start_in_background(app, widgets, predicted, errors) -> None:
    """start() runs the check in a worker thread: 'running' text and a disabled button first, then the
    result; a second start while busy is refused."""
    root, result, preds = predicted
    panel_ = PredictionPanel(_state((root, result)), T)
    widgets.append(panel_)
    assert panel_.start(preds) is True
    assert panel_.summary.text() == T("gui.predictions.running") and not panel_.choose.isEnabled()
    assert panel_.start(preds) is False
    _wait(app, lambda: panel_.task.busy)
    assert panel_.check is not None and len(panel_.check.findings) == 3 and panel_.table.rowCount() == 3
    assert panel_.choose.isEnabled() and errors == []


def test_prediction_panel_start_error_is_shown(app, widgets, predicted, tmp_path: Path, errors) -> None:
    """A background check of a missing folder ends in an error message and the button is enabled again."""
    root, result, _ = predicted
    panel_ = PredictionPanel(_state((root, result)), T)
    widgets.append(panel_)
    panel_.start(tmp_path / "missing")
    _wait(app, lambda: panel_.task.busy)
    assert [_key(e) for e in errors] == ["error.dataset_not_found"] and panel_.choose.isEnabled()


def test_prediction_panel_without_result(app, widgets) -> None:
    """No analysed dataset: run/start do nothing, the choose button is disabled."""
    panel_ = PredictionPanel(AppState(language="en"), T)
    widgets.append(panel_)
    assert panel_.run(Path(".")) is None and panel_.start(Path(".")) is False
    assert not panel_.choose.isEnabled() and panel_.summary.text() == T("gui.predictions.need_result")


def test_prediction_panel_drops_result_of_previous_dataset(app, widgets, predicted, analysed) -> None:
    """A background check that finished just before the user switched datasets must not show up for the
    newly selected dataset."""
    root, result, preds = predicted
    state = _state((root, result), analysed[1])
    panel_ = PredictionPanel(state, T)
    widgets.append(panel_)
    panel_.start(preds)
    deadline = time.time() + 5
    while panel_.task._thread is not None and not panel_.task._thread.isFinished() and time.time() < deadline:
        time.sleep(0.01)          # the worker is done; its result waits in the event queue
    state.select(1)               # another dataset: _reset() clears the panel
    _pump(app, 100)
    assert state.current_entry().path == analysed[1][0]
    assert panel_.check is None and panel_.table.rowCount() == 0


# ---------------------------------------------------------------------------------------------- main_window.py
def _window(widgets, state: AppState, **kwargs) -> MainWindow:
    window = MainWindow(state, **kwargs)
    widgets.append(window)
    window.show()
    return window


def _analyse(app, window: MainWindow) -> None:
    window.start_analysis()
    _wait(app, lambda: window.runner.busy)


def test_result_is_cached_and_opened_from_cache(app, widgets, errors, make_dataset, tmp_path: Path) -> None:
    """After an analysis the result is in the cache; a new window with analyze_on_start opens it from there
    (status done, 'from cache' message, no new analysis)."""
    root = make_dataset(_small_spec(), "ds")
    cache = ResultCache(tmp_path / "cache")
    state = AppState(FAST, language="en")
    state.add_dataset(root)
    window = _window(widgets, state, cache=cache)
    _analyse(app, window)
    entry = state.current_entry()
    assert errors == [] and entry.status == "done" and set(entry.summary) == set(SUMMARY_FIELDS)
    assert cache.load_unchanged(root) is not None
    state2 = AppState(FAST, language="en")
    again = state2.add_dataset(root)
    again.status, again.summary = "done", dict(entry.summary)
    window2 = _window(widgets, state2, cache=cache, analyze_on_start=True)
    _pump(app, 200)
    assert again.result is not None and again.status == "done" and not window2.runner.busy
    assert window2._status_message == ("gui.status.from_cache", {"name": root.name})
    assert window2.status_text.accessibleName() == T("gui.status.from_cache", name=root.name)
    assert window2.results_page.empty.isHidden()


def test_changed_files_make_cached_result_stale(app, widgets, errors, make_dataset, tmp_path: Path) -> None:
    """A label edited after caching: opening shows 'stale' with the old result kept as 'previous'; analysing
    again shows the 'since last analysis' block."""
    root = make_dataset(_small_spec(), "ds")
    cache = ResultCache(tmp_path / "cache")
    state = AppState(FAST, language="en")
    state.add_dataset(root)
    _analyse(app, _window(widgets, state, cache=cache))
    label = root / "train" / "labels" / "img_000000.txt"
    label.write_text(label.read_text(encoding="utf-8") + "1 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    state2 = AppState(FAST, language="en")
    entry = state2.add_dataset(root)
    entry.status = "done"
    window2 = _window(widgets, state2, cache=cache)
    window2._open_current()
    assert entry.status == "stale" and entry.result is None and entry.previous is not None
    assert window2.results_page.empty.text.text() == T("gui.empty.stale", name=root.name)
    assert window2._history_info(entry)[0] == T("gui.sidebar.stale")
    _analyse(app, window2)
    assert entry.status == "done" and T("gui.diff.title") in window2.results_page.recommendations.toPlainText()


def test_analyze_on_start_with_stale_cache_analyses_again(app, widgets, errors, make_dataset, tmp_path: Path) -> None:
    """analyze_on_start and changed files: the dataset is analysed again right away."""
    root = make_dataset(_small_spec(), "ds")
    cache = ResultCache(tmp_path / "cache")
    state = AppState(FAST, language="en")
    state.add_dataset(root)
    _analyse(app, _window(widgets, state, cache=cache))
    (root / "train" / "labels" / "extra.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    state2 = AppState(FAST, language="en")
    entry = state2.add_dataset(root)
    entry.status = "done"
    window2 = _window(widgets, state2, cache=cache, analyze_on_start=True)
    _pump(app, 50)
    _wait(app, lambda: window2.runner.busy)
    assert entry.status == "done" and entry.result is not None and entry.previous is not None
    assert entry.result.dataset.num_label_files == 21 and errors == []


def test_remove_dataset_deletes_cache_entry(app, widgets, errors, make_dataset, tmp_path: Path) -> None:
    """Removing a dataset also removes its cached result."""
    root = make_dataset(_small_spec(), "ds")
    cache = ResultCache(tmp_path / "cache")
    state = AppState(FAST, language="en")
    state.add_dataset(root)
    window = _window(widgets, state, cache=cache)
    _analyse(app, window)
    assert cache.load_latest(root) is not None
    window.remove_dataset(state.current_entry())
    assert state.datasets == [] and cache.load_latest(root) is None


def test_background_button_and_running_set_cannot_be_removed(app, widgets, errors, make_dataset) -> None:
    """'Continue in background' hides the overlay and reports it; the running set cannot be removed; at the
    end the banner (not the overlay) announces the result."""
    root = make_dataset(_small_spec(), "ds")
    state = AppState(FAST, language="en")
    state.add_dataset(root)
    window = _window(widgets, state)
    window.start_analysis()
    assert window.overlay.mode == "running" and window.overlay.background_button.isVisibleTo(window.overlay)
    window.overlay.background_button.click()
    assert window.overlay.mode == "hidden" and window._backgrounded
    assert window._status_message == ("gui.status.background", {"name": root.name})
    window.remove_dataset()
    assert len(state.datasets) == 1 and window._status_message[0] == "gui.status.cannot_remove_running"
    _wait(app, lambda: window.runner.busy)
    assert window.overlay.mode == "hidden" and window.banner.isVisibleTo(window)
    entry = state.current_entry()
    assert window.banner_text.text() == T("gui.banner.finished", name=root.name, count=len(entry.result.recommendations),
                                          errors=entry.result.n_errors, score=int(round(entry.summary["score"])))


def test_show_overlay_off_runs_in_background(app, widgets, errors, make_dataset) -> None:
    """With show_overlay off an analysis starts in the background directly (no overlay)."""
    root = make_dataset(_small_spec(), "ds")
    state = AppState(FAST, language="en")
    state.show_overlay = False
    state.add_dataset(root)
    window = _window(widgets, state)
    window.start_analysis()
    assert window.overlay.mode == "hidden" and window._status_message[0] == "gui.status.background"
    _wait(app, lambda: window.runner.busy)
    assert state.current_entry().status == "done" and window.overlay.mode == "hidden"


def test_banner_close_and_rebuild(app, widgets, errors, make_dataset) -> None:
    """The banner survives a language change (re-translated) and stays closed once closed."""
    root = make_dataset(_small_spec(), "ds")
    state = AppState(FAST, language="en")
    state.add_dataset(root)
    window = _window(widgets, state)
    _analyse(app, window)
    assert window.banner.isVisibleTo(window)
    english = window.banner_text.text()
    state.set_language("tr")
    _pump(app, 50)                  # the rebuilt central widget is shown on the next event-loop turn
    assert window.banner.isVisibleTo(window) and window.banner_text.text() != english
    window._close_banner()
    assert not window.banner.isVisibleTo(window)
    state.set_language("en")
    _pump(app, 50)
    assert not window.banner.isVisibleTo(window)


def test_add_folders_accepts_only_folders(app, widgets, errors, tmp_path: Path) -> None:
    """Files are refused (0 added); the first folder is added and the window moves on to the Algorithms page."""
    window = _window(widgets, AppState(FAST, language="en"))
    a_file = tmp_path / "x.txt"
    a_file.write_text("x", encoding="utf-8")
    assert window.add_folders([a_file, tmp_path / "missing"]) == 0 and window.state.datasets == []
    assert window._page_index == NAV_INDEX["datasets"]
    folder = tmp_path / "set"
    folder.mkdir()
    assert window.add_folders([folder]) == 1
    assert [e.path for e in window.state.datasets] == [folder.resolve()]
    assert window._page_index == NAV_INDEX["algorithms"]
    assert window._status_message == ("gui.status.loaded", {"name": "set"})


def test_add_folders_status_names_the_added_folder(app, widgets, errors, tmp_path: Path) -> None:
    """When a folder and a file are dropped together, the status message names the folder that was added,
    not the refused file."""
    window = _window(widgets, AppState(FAST, language="en"))
    folder = tmp_path / "set"
    folder.mkdir()
    a_file = tmp_path / "notes.txt"
    a_file.write_text("x", encoding="utf-8")
    assert window.add_folders([folder, a_file]) == 1
    assert window._status_message == ("gui.status.loaded", {"name": "set"})


def test_shortcuts(app, widgets, errors) -> None:
    """Every SHORTCUTS action has its key; Ctrl+1…7 exist; F5 without a dataset reports no_dataset; Esc while
    idle does nothing."""
    window = _window(widgets, AppState(FAST, language="en"))
    assert set(window.shortcuts) == set(SHORTCUTS)
    for name, key in SHORTCUTS.items():
        assert window.shortcuts[name].key().matches(QKeySequence(key)) == QKeySequence.SequenceMatch.ExactMatch
    keys = {s.key().toString() for s in window.findChildren(QShortcut)}
    assert {f"Ctrl+{i + 1}" for i in range(len(NAV))} <= keys
    window.shortcuts["start"].activated.emit()
    assert [_key(e) for e in errors] == ["gui.error.no_dataset"]
    before = window._status_message
    window.shortcuts["cancel"].activated.emit()
    assert window._status_message == before


def test_export_json_and_csv(app, widgets, errors, analysed, tmp_path: Path, monkeypatch) -> None:
    """JSON and CSV exports are written where chosen and reported in the status bar."""
    root, result = analysed[0]
    window = _window(widgets, _state(analysed[0]))
    js = tmp_path / "out.json"
    monkeypatch.setattr(main_window_module, "choose_report_path", lambda *a, **k: js)
    window.export_json()
    assert errors == [] and isinstance(json.loads(js.read_text(encoding="utf-8")), dict)
    assert window._status_message == ("gui.status.export_written", {"path": str(js)})
    folder = tmp_path / "exp"
    folder.mkdir()
    monkeypatch.setattr(main_window_module, "QFileDialog",
                        SimpleNamespace(getExistingDirectory=lambda *a, **k: str(folder)))
    window.export_csv()
    target = folder / f"{root.name}_csv"
    assert errors == [] and (target / "findings.csv").is_file()
    assert len(pd.read_csv(target / "findings.csv", encoding="utf-8-sig")) >= 3


def test_export_errors(app, widgets, errors, analysed, tmp_path: Path, monkeypatch) -> None:
    """No result → no_result; a target inside the dataset → unsafe_output_path; a cancelled dialog → nothing."""
    window = _window(widgets, AppState(FAST, language="en"))
    window.export_json()
    window.export_csv()
    assert [_key(e) for e in errors] == ["gui.error.no_result", "gui.error.no_result"]
    errors.clear()
    root = analysed[0][0]
    window2 = _window(widgets, _state(analysed[0]))
    monkeypatch.setattr(main_window_module, "choose_report_path", lambda *a, **k: root / "x.json")
    monkeypatch.setattr(main_window_module, "QFileDialog", SimpleNamespace(getExistingDirectory=lambda *a, **k: str(root)))
    window2.export_json()
    window2.export_csv()
    assert [_key(e) for e in errors] == ["error.unsafe_output_path", "error.unsafe_output_path"]
    assert not (root / "x.json").exists() and not (root / f"{root.name}_csv").exists()
    errors.clear()
    monkeypatch.setattr(main_window_module, "choose_report_path", lambda *a, **k: None)
    monkeypatch.setattr(main_window_module, "QFileDialog", SimpleNamespace(getExistingDirectory=lambda *a, **k: ""))
    window2.export_json()
    window2.export_csv()
    assert errors == []


def test_to_background_without_running_entry(app, widgets) -> None:
    """_to_background() is safe even without a running analysis (empty name)."""
    window = _window(widgets, AppState(language="en"))
    window._to_background()
    assert window.overlay.mode == "hidden" and window._status_message == ("gui.status.background", {"name": ""})
