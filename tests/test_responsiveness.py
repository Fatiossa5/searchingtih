"""Responsiveness fixes: analysis in its own process, lazy charts, per-widget wheel guard, cached rules,
cheap theme switches and the settings dialog applying changes at once."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path

import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import shiboken6  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QScrollArea, QSpinBox, QVBoxLayout, QWidget  # noqa: E402

from searchingtih.core.advisor.engine import load_rules  # noqa: E402
from searchingtih.core.algorithms import get_algorithm  # noqa: E402
from searchingtih.core.cache import ResultCache  # noqa: E402
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig  # noqa: E402
from searchingtih.core.pipeline import AnalysisResult  # noqa: E402
from searchingtih.gui import analysis_process  # noqa: E402
from searchingtih.gui import worker as worker_module  # noqa: E402
from searchingtih.gui.main_window import MainWindow  # noqa: E402
from searchingtih.gui.settings_dialog import SettingsDialog  # noqa: E402
from searchingtih.gui.state import AppState  # noqa: E402
from searchingtih.gui.theme import LIGHT_UI  # noqa: E402
from searchingtih.gui.widgets.algorithms import ParamForm  # noqa: E402
from searchingtih.gui.widgets.common import ChartView  # noqa: E402
from searchingtih.gui.worker import AnalysisRunner  # noqa: E402
from searchingtih.i18n import Translator  # noqa: E402
from searchingtih.report import charts  # noqa: E402
from searchingtih.report.theme import DARK  # noqa: E402
from tests.fixtures.synthetic import DatasetSpec, build_dataset, random_split  # noqa: E402

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
T = Translator("en").t


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    rng = random.Random(3)
    return build_dataset(tmp_path / "ds", DatasetSpec(["a", "b"], {"train": random_split(30, 2, rng),
                                                                   "valid": random_split(8, 2, rng)}))


def _until(app, condition, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while not condition() and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
    for _ in range(5):
        app.processEvents()


# ---------------------------------------------------------------------------------------------- child side
class _Pipe:
    """Stands in for the child's pipe end: records what is sent, ``cancel`` makes ``poll()`` true."""

    def __init__(self, cancel: bool = False) -> None:
        self.sent: list = []
        self.cancel = cancel

    def send(self, message) -> None:
        self.sent.append(message)

    def poll(self) -> bool:
        return self.cancel


def test_child_runs_the_analysis_reports_progress_and_stores_the_result(dataset: Path, tmp_path: Path) -> None:
    """The child sends progress in [0, 1], stores the result in the cache before reporting it, and the
    stored entry is the one a later start finds unchanged."""
    pipe = _Pipe()
    outcome = analysis_process._run(pipe, dataset, FAST, str(tmp_path / "cache"))
    assert outcome[0] == "done" and isinstance(outcome[1], AnalysisResult)
    fractions = [m[2] for m in pipe.sent if m[0] == "progress"]
    assert fractions and all(0.0 <= f <= 1.0 for f in fractions)
    cached = ResultCache(tmp_path / "cache").load_unchanged(dataset)
    assert cached is not None and cached.dataset.num_label_files == outcome[1].dataset.num_label_files


def test_child_does_not_store_a_run_cancelled_after_the_analysis(dataset: Path, tmp_path: Path,
                                                                  monkeypatch) -> None:
    """A cancel that arrives once the analysis is done (just before storing) keeps the cache untouched."""
    pipe = _Pipe()
    result = analysis_process.run_analysis(dataset, FAST)

    def finished_then_cancelled(*args, **kwargs):
        pipe.cancel = True
        return result

    monkeypatch.setattr(analysis_process, "run_analysis", finished_then_cancelled)
    assert analysis_process._run(pipe, dataset, FAST, str(tmp_path / "cache"))[0] == "done"
    assert ResultCache(tmp_path / "cache").load_latest(dataset) is None


def test_child_cancel_and_errors_become_messages(dataset: Path, tmp_path: Path) -> None:
    """A message from the window cancels; engine errors keep their key; anything else is an 'error'."""
    assert analysis_process._run(_Pipe(cancel=True), dataset, FAST, None)[:2] == ("failed", "error.cancelled")
    failed = analysis_process._run(_Pipe(), tmp_path / "missing", FAST, None)
    assert failed[0] == "failed" and failed[1].startswith("error.")
    broken = analysis_process._run(_Pipe(), dataset, "not a config", None)
    assert broken[0] == "error" and broken[1] and "Traceback" in broken[2]


def test_serve_ends_quietly_when_the_window_closes_the_pipe() -> None:
    import multiprocessing
    ours, theirs = multiprocessing.Pipe()
    ours.close()
    analysis_process.serve(theirs)               # EOF before a job: returns without raising


# ---------------------------------------------------------------------------------------------- runner
def test_runner_analyses_in_another_process_and_caches(app, dataset: Path, tmp_path: Path) -> None:
    """The result comes back from a child process (not this one) with progress, and is already cached."""
    runner = AnalysisRunner()
    results, progress, failures = [], [], []
    runner.finished.connect(results.append)
    runner.progress.connect(lambda *a: progress.append(a))
    runner.failed.connect(lambda *a: failures.append(a))
    runner.start(dataset, FAST, cache_dir=tmp_path / "cache")
    process = runner._job.process
    assert runner.busy and process.pid != os.getpid()
    _until(app, lambda: not runner.busy)
    assert not failures and len(results) == 1 and results[0].dataset.num_label_files == 38
    assert progress and not process.is_alive()
    assert ResultCache(tmp_path / "cache").load_unchanged(dataset) is not None


def test_runner_cancel_and_failure(app, dataset: Path, tmp_path: Path) -> None:
    runner = AnalysisRunner()
    failures: list = []
    runner.failed.connect(lambda key, params: failures.append(key))
    runner.start(tmp_path / "missing", FAST)
    _until(app, lambda: not runner.busy)
    assert failures and failures[0].startswith("error.")
    runner.start(dataset, FAST)
    runner.cancel()
    _until(app, lambda: not runner.busy)
    assert failures[-1] == "error.cancelled"


def _stubborn(conn) -> None:
    """Child that holds its pipe open but never reads it (stands in for a long algorithm step)."""
    time.sleep(60)


def test_runner_ends_a_process_that_ignores_cancel(app, monkeypatch) -> None:
    """A process that does not stop within the grace period is ended and reported as cancelled."""
    monkeypatch.setattr(worker_module, "CANCEL_GRACE_S", 0.2)
    runner = AnalysisRunner()
    failures: list = []
    runner.failed.connect(lambda key, params: failures.append(key))
    ours, theirs = worker_module._CONTEXT.Pipe(duplex=True)
    process = worker_module._CONTEXT.Process(target=_stubborn, args=(theirs,))   # never reads its job
    process.start()
    theirs.close()
    monkeypatch.setattr(runner, "_take_process", lambda: (process, ours))
    runner.start(Path("."), FAST)
    runner.cancel()
    _until(app, lambda: not runner.busy, timeout=60)
    assert failures == ["error.cancelled"] and not process.is_alive()


def test_prewarmed_runner_keeps_a_ready_process_and_shutdown_ends_it(app, dataset: Path, monkeypatch) -> None:
    monkeypatch.setattr(worker_module, "SPARE_DELAY_MS", 0)
    runner = AnalysisRunner(prewarm=True)
    assert runner._spare is None                                        # started after the window shows
    _until(app, lambda: runner._spare is not None, timeout=10)
    spare = runner._spare[0]
    assert spare.is_alive()
    results: list = []
    runner.finished.connect(results.append)
    runner.start(dataset, FAST)
    assert runner._job.process is spare and runner._spare is None      # the ready process did the work
    _until(app, lambda: not runner.busy)
    _until(app, lambda: runner._spare is not None, timeout=10)
    assert results and runner._spare is not None                       # a new one is ready
    next_spare = runner._spare[0]
    runner.shutdown()
    assert runner._spare is None and not next_spare.is_alive()


def test_exit_handler_ends_processes_of_windows_never_closed(app) -> None:
    """Idle processes are not daemons; at exit they are ended so the interpreter does not wait for them."""
    spare, conn = worker_module._spawn()
    assert spare in worker_module._LIVE
    worker_module._stop_all()
    assert not spare.is_alive() and spare not in worker_module._LIVE
    worker_module._stop(spare, conn)          # a second stop (reader thread after the exit handler) is a no-op


def _exits_at_once(conn) -> None:
    """Child that dies without an answer (stands in for a crash in the engine's native code)."""


def test_runner_reports_a_process_that_died_without_answering(app, monkeypatch) -> None:
    runner = AnalysisRunner()
    failures: list = []
    runner.failed.connect(lambda key, params: failures.append((key, params)))
    ours, theirs = worker_module._CONTEXT.Pipe(duplex=True)
    process = worker_module._CONTEXT.Process(target=_exits_at_once, args=(theirs,))
    process.start()
    theirs.close()
    monkeypatch.setattr(runner, "_take_process", lambda: (process, ours))
    runner.start(Path("."), FAST)
    _until(app, lambda: not runner.busy, timeout=60)
    assert failures and failures[0][0] == "gui.error.unexpected"
    assert failures[0][1]["reason"] in ("ChildProcessError", "BrokenPipeError", "OSError")


def test_shutdown_during_an_analysis_ends_it_at_once_and_reports_nothing(app, monkeypatch) -> None:
    """Closing the window mid-analysis: the process ends without the cancel grace period, the runner is
    idle at once and no late outcome reaches the (closing) window."""
    runner = AnalysisRunner()
    outcomes: list = []
    runner.failed.connect(lambda *a: outcomes.append(a))
    runner.finished.connect(outcomes.append)
    ours, theirs = worker_module._CONTEXT.Pipe(duplex=True)
    process = worker_module._CONTEXT.Process(target=_stubborn, args=(theirs,))
    process.start()
    theirs.close()
    monkeypatch.setattr(runner, "_take_process", lambda: (process, ours))
    runner.start(Path("."), FAST)
    started = time.monotonic()
    runner.shutdown()
    assert time.monotonic() - started < worker_module.CANCEL_GRACE_S + 2
    assert not runner.busy and not process.is_alive()
    for _ in range(20):
        app.processEvents()
    assert outcomes == []


def test_window_analysis_stores_through_the_child(app, dataset: Path, tmp_path: Path, monkeypatch) -> None:
    """The window no longer fingerprints or stores on the UI thread; the cache is filled by the child."""
    from searchingtih.gui import main_window as main_window_module
    monkeypatch.setattr(main_window_module, "show_error", lambda *a: None)
    window = MainWindow(AppState(FAST), cache=ResultCache(tmp_path / "cache"))
    try:
        window.state.add_dataset(dataset)
        window.start_analysis()
        _until(app, lambda: not window.runner.busy)
        entry = window.state.current_entry()
        assert entry.status == "done" and entry.result is not None
        assert ResultCache(tmp_path / "cache").load_unchanged(dataset) is not None
    finally:
        window.close()


def test_launcher_turns_child_starts_into_children_before_importing_the_gui() -> None:
    source = (Path(__file__).resolve().parents[1] / "packaging" / "launcher.py").read_text(encoding="utf-8")
    assert source.index("freeze_support()") < source.index("from searchingtih.gui.app import run_gui")
    assert 'if __name__ == "__main__":' in source


# ---------------------------------------------------------------------------------------------- charts
def test_chart_is_drawn_only_once_shown(app) -> None:
    """A chart on a hidden view is not built; showing the view builds it on a later turn; a placeholder
    set meanwhile wins over the pending chart."""
    built: list = []
    view = ChartView("empty")
    view.set_chart(lambda: built.append(1) or charts.boxes_per_image(
        pd.DataFrame({"train": [1, 2]}, index=[0, 1]), ["train"], T, DARK))
    app.processEvents()
    assert not built
    view.show()
    assert not built                              # never inside show itself
    _until(app, lambda: bool(built), timeout=10)
    assert built == [1]
    view.set_chart(lambda: built.append(2))
    view.set_placeholder("none")
    for _ in range(5):
        app.processEvents()
    assert built == [1]
    view.close()


# ---------------------------------------------------------------------------------------------- wheel guard
def test_parameter_editors_created_later_are_wheel_guarded(app) -> None:
    form = ParamForm(T)
    form.show_algorithm(get_algorithm("kmeans"), {})
    page = QWidget()
    QVBoxLayout(page).addWidget(form)
    page.setMinimumHeight(3000)
    area = QScrollArea()
    area.setWidget(page)
    area.resize(300, 200)
    area.show()
    app.processEvents()
    area.setFocus()
    spin = form.findChildren(QSpinBox)[0]
    before = spin.value()
    event = QWheelEvent(QPointF(5, 5), QPointF(spin.mapToGlobal(QPoint(5, 5))), QPoint(0, 0), QPoint(0, -120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(spin, event)
    assert spin.value() == before and spin.focusPolicy() == Qt.FocusPolicy.StrongFocus
    area.close()


# ---------------------------------------------------------------------------------------------- rules
def test_packaged_rules_are_parsed_once_but_returned_as_copies() -> None:
    first = load_rules()
    first["readiness"] = "changed by a caller"
    assert load_rules()["readiness"] != "changed by a caller"


# ---------------------------------------------------------------------------------------------- theme switch
def test_theme_switch_deletes_the_old_widgets_before_restyling(app) -> None:
    window = MainWindow(AppState())
    try:
        old_root, old_page = window.centralWidget(), window.results_page
        window.state.set_theme("light")
        assert not shiboken6.isValid(old_root) and not shiboken6.isValid(old_page)
        assert window.palette_ == LIGHT_UI and window.results_page.palette == LIGHT_UI
        assert LIGHT_UI.page in app.styleSheet()
        window.state.set_theme("dark")
    finally:
        window.close()


def test_settings_dialog_refresh_redraws_in_the_new_language(app) -> None:
    dialog = SettingsDialog("tr", Translator("tr").t, theme="dark")
    dialog.theme.group.button(0).click()
    dialog.t = Translator("en").t
    dialog.refresh(LIGHT_UI)
    assert dialog.windowTitle() == Translator("en").t("gui.settings.title")
    assert dialog.theme.value() == "light" and dialog.palette == LIGHT_UI
    assert dialog.reduce_motion.palette_ == LIGHT_UI
    dialog.close()
