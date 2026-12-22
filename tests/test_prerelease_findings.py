"""Regression tests for the defects found in the pre-release test run: oversized prediction class ids,
'nan' shown to users, undecodable folder names, oversized numbers in a settings file, deeply nested YAML,
and window states left behind by a cancelled, failed or never started background job."""

from __future__ import annotations

import os
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest

from searchingtih.cli import main
from searchingtih.core.class_names import parse_data_yaml
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig, load_config
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.fileio import write_atomic
from searchingtih.core.formats import read_json
from searchingtih.core.loader import load_dataset
from searchingtih.core.pipeline import run_analysis
from searchingtih.core.predictions import check_predictions
from searchingtih.i18n import Translator
from tests.fixtures.synthetic import DatasetSpec, build_dataset, write_raw

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
BOX = "0 0.5 0.5 0.2 0.2"
T = Translator("en").t


@pytest.fixture
def small(tmp_path: Path) -> Path:
    """Two train images and one validation image with one box each."""
    return build_dataset(tmp_path / "ds", DatasetSpec(["a"], {
        "train": {"t1": [BOX], "t2": ["0 0.3 0.3 0.1 0.1"]}, "val": {"v1": ["0 0.7 0.7 0.1 0.1"]}}))


@pytest.fixture
def background_only(tmp_path: Path) -> Path:
    """Label files without any object: class shares are undefined."""
    return build_dataset(tmp_path / "bg", DatasetSpec(["a"], {"train": {"t1": [], "t2": []}, "val": {"v1": []}}))


# ------------------------------------------------------------------------------------------ core / CLI
@pytest.mark.parametrize("class_id", ["1e30", "99999999999999999999"])
def test_prediction_class_id_beyond_int64_is_a_bad_line(small: Path, tmp_path: Path, class_id: str) -> None:
    """An absurd class id counts as one malformed line; the valid line of the same file is still used."""
    write_raw(tmp_path / "preds", "t1.txt", f"{class_id} 0.5 0.5 0.2 0.2 0.9\n{BOX} 0.9\n")
    check = check_predictions(load_dataset(small), tmp_path / "preds")
    assert (check.n_bad_lines, check.n_predictions) == (1, 1)


def test_split_summary_never_prints_nan(background_only: Path, capsys) -> None:
    """Without objects the class-share deviation is undefined: the output must not say 'nan points'."""
    assert main(["split", str(background_only), "--lang", "en"]) == 0
    assert "nan" not in capsys.readouterr().out


@pytest.mark.parametrize("command", ["analyze", "compare"])
def test_undecodable_dataset_folder_name_does_not_crash(small: Path, tmp_path: Path, command: str) -> None:
    """A folder name that is not valid UTF-8 (e.g. a cp1254 name unzipped on Linux) reaches Python as a
    surrogate escape; the reports must still be written."""
    try:
        odd = small.rename(tmp_path / "veri\udcfe")
    except (OSError, UnicodeError):
        pytest.skip("this file system refuses such names")
    out = tmp_path / "out.html"
    if command == "analyze":
        args = ["analyze", str(odd), "--algorithms", "none", "--json", str(tmp_path / "out.json")]
    else:
        other = build_dataset(tmp_path / "other", DatasetSpec(["a"], {"train": {"x": [BOX]}}))
        args = ["compare", str(odd), str(other)]
    assert main([*args, "--out", str(out), "--quiet"]) == 0
    assert out.read_text(encoding="utf-8")


def test_config_with_oversized_integer_is_unreadable_not_a_crash(tmp_path: Path) -> None:
    """json raises a plain ValueError for integers over 4300 digits; it must become a user error."""
    path = write_raw(tmp_path, "settings.json", '{"version": ' + "1" * 5000 + "}")
    with pytest.raises(SearchingtihError) as error:
        load_config(path)
    assert error.value.code == "config_unreadable"


def test_deeply_nested_yaml_is_rejected_quickly() -> None:
    """5 KB of '[' in data.yaml is rejected at once (the scan for aliases took over 10 s: its cost grows
    with the nesting depth, so a larger file within the size limit blocks the analysis for minutes)."""
    issues: list = []
    start = time.perf_counter()
    assert parse_data_yaml("names: " + "[" * 5000, "data.yaml", issues) is None
    assert [issue.code for issue in issues] == ["yaml_invalid"]
    assert time.perf_counter() - start < 4.0


def test_json_and_csv_cannot_share_a_path(small: Path, tmp_path: Path, monkeypatch) -> None:
    """The clash is refused before the analysis, not after it."""
    monkeypatch.setattr("searchingtih.core.pipeline.run_analysis", lambda *a, **k: pytest.fail("analysed"))
    assert main(["analyze", str(small), "--out", str(tmp_path / "r.html"), "--quiet",
                 "--json", str(tmp_path / "x"), "--csv", str(tmp_path / "x")]) == 1


@pytest.mark.parametrize("case", ["inside", "existing"])
def test_split_output_is_checked_before_the_analysis(small: Path, tmp_path: Path, monkeypatch, case: str) -> None:
    """An unusable --out folder is refused at once; --overwrite still accepts existing lists."""
    out = small / "lists" if case == "inside" else tmp_path / "lists"
    if case == "existing":
        write_raw(out, "data.yaml", "old")
    with monkeypatch.context() as patch:
        patch.setattr("searchingtih.core.pipeline.run_analysis", lambda *a, **k: pytest.fail("analysed"))
        assert main(["split", str(small), "--out", str(out)]) == 1
    if case == "existing":
        assert (out / "data.yaml").read_text(encoding="utf-8") == "old"


def test_report_of_a_dataset_without_label_files_has_no_chart_warning(tmp_path: Path) -> None:
    """No matplotlib warning about an empty legend reaches the user's terminal."""
    root = build_dataset(tmp_path / "empty", DatasetSpec(["a"], {"train": {}, "val": {}}))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert main(["analyze", str(root), "--out", str(tmp_path / "r.html"), "--quiet"]) == 0


def test_annotation_file_with_oversized_integer_is_an_issue_not_a_crash() -> None:
    """The json limit on integers also applies to COCO/CreateML files."""
    result = read_json('{"images": ' + "1" * 5000 + "}", "train", "a.json", "", 256, 10, (640, 640))
    assert len(result.issues) == 1


@pytest.mark.parametrize("content", [
    'names: [!!int ""]', "names: [a]\nnc: !!bool xyz", "names: [a]\nx: !!timestamp abc", "names: [a]\nx: " + "1:" * 60_000 + "1"])
def test_odd_yaml_values_are_an_issue_not_a_crash(content: str) -> None:
    """PyYAML raises KeyError, IndexError or AttributeError for these; very long numbers took minutes."""
    issues: list = []
    assert parse_data_yaml(content, "data.yaml", issues) is None
    assert [issue.code for issue in issues] == ["yaml_invalid"]


def test_yaml_name_with_thousands_of_digits_gets_a_placeholder() -> None:
    issues: list = []
    assert parse_data_yaml("names: [0x" + "f" * 5000 + ", b]", "data.yaml", issues) == ["class_0", "b"]


def test_annotation_size_beyond_the_float_range_is_not_a_crash() -> None:
    text = '{"images": [{"id": 1, "file_name": "a.jpg", "width": 1' + "0" * 400 + ', "height": 5}], "annotations": [], "categories": []}'
    assert read_json(text, "train", "a.json", "", 256, 10, (640, 640)) is not None


def test_terminal_control_characters_are_not_printed(capsys) -> None:
    """A crafted file name must not control the terminal or reverse the shown text."""
    from searchingtih import cli

    cli._print("a\x1b]0;x\x07b\u202ec\tç\n")
    assert capsys.readouterr().out == "a\ufffd]0;x\ufffdb\ufffdc\tç\n\n"


def test_prediction_class_limit_follows_the_options(small: Path, tmp_path: Path) -> None:
    from searchingtih.core.predictions import PredictionOptions

    write_raw(tmp_path / "preds", "t1.txt", "150000 0.5 0.5 0.2 0.2 0.9\n")
    dataset = load_dataset(small)
    assert check_predictions(dataset, tmp_path / "preds").n_bad_lines == 1
    assert check_predictions(dataset, tmp_path / "preds", PredictionOptions(max_class_id=200_000)).n_bad_lines == 0


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_written_files_have_normal_permissions(tmp_path: Path) -> None:
    """Reports and lists follow the umask (a web server or another user can read them)."""
    old = os.umask(0o022)
    try:
        write_atomic(tmp_path / "r.html", "x")
    finally:
        os.umask(old)
    assert (tmp_path / "r.html").stat().st_mode & 0o777 == 0o644


def test_failed_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    """Neither an encoding error nor a refused replacement leaves a partial file behind."""
    with pytest.raises(UnicodeEncodeError):
        write_atomic(tmp_path / "r.html", "\udcfe")
    (tmp_path / "folder").mkdir()
    with pytest.raises(OSError):
        write_atomic(tmp_path / "folder", "x")
    assert [p.name for p in tmp_path.iterdir()] == ["folder"]


# ------------------------------------------------------------------------------------------ window
@pytest.fixture
def make_window(monkeypatch):
    """Factory for an English window (no settings, no cache); error dialogs are recorded in ``errors``."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from searchingtih.gui import main_window
    from searchingtih.gui.pages import tools_panels
    from searchingtih.gui.state import AppState

    app = QApplication.instance() or QApplication([])
    windows, errors = [], []
    for module in (main_window, tools_panels):
        monkeypatch.setattr(module, "show_error", lambda _parent, _t, error: errors.append(error))

    def factory(root: Path, analysed: bool = False):
        window = main_window.MainWindow(AppState(FAST, "en"))
        window.errors = errors
        entry = window.state.add_dataset(root)
        if analysed:
            entry.result, entry.status = run_analysis(root, FAST), "done"
            window.state.notify_entry_changed()
        windows.append(window)
        return window

    yield factory
    for window in windows:
        window.close()
        window.deleteLater()
    app.processEvents()


def _wait(done: Callable[[], bool], timeout_s: float = 20.0) -> None:
    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + timeout_s
    while not done():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.005)


def test_cancelled_rerun_keeps_the_valid_result_as_done(make_window, small: Path, monkeypatch) -> None:
    """Cancelling a repeated analysis of an unchanged dataset must not claim that its files changed (and
    then start again on the next click): the earlier result is still shown and still valid."""
    window = make_window(small, analysed=True)
    entry = window.state.current_entry()
    result = entry.result
    monkeypatch.setattr(window.runner, "start", lambda *args, **kwargs: None)
    window.start_analysis()
    window._on_failed("error.cancelled", {})
    assert entry.result is result and entry.status == "done"
    assert window._history_info(entry)[0] != T("gui.sidebar.stale")


def test_cancel_restores_the_status_from_before(make_window, small: Path, monkeypatch) -> None:
    """A dataset with an unchanged cached result is not called "files changed" after a cancel."""
    window = make_window(small)
    entry = window.state.current_entry()
    monkeypatch.setattr(window.runner, "start", lambda *args, **kwargs: None)
    for status in ("pending", "stale", "done"):
        entry.status, entry.previous = status, run_analysis(small, FAST)
        window.start_analysis()
        window._on_failed("error.cancelled", {})
        assert (entry.status, entry.error) == (status, "")


def test_analysis_process_that_cannot_start_is_reported(make_window, small: Path, monkeypatch) -> None:
    """If the system refuses a new process, the overlay goes away and an error is shown (the window would
    otherwise stay covered by an analysis that never runs)."""
    from searchingtih.gui import worker

    def refuse():
        raise OSError("no more processes")

    monkeypatch.setattr(worker, "_spawn", refuse)
    window = make_window(small)
    window.start_analysis()
    _wait(lambda: bool(window.errors))
    assert not window.runner.busy and window.overlay.mode == "hidden"
    assert window.state.current_entry().status == "failed"


def test_failed_prediction_check_does_not_look_like_a_running_one(make_window, small: Path, tmp_path: Path) -> None:
    """After an error the panel no longer says 'Checking predictions…'."""
    panel = make_window(small, analysed=True).validation_page.predictions
    assert panel.start(tmp_path / "missing")
    _wait(lambda: not panel.task.busy)
    assert panel.choose.isEnabled()
    assert panel.summary.text() != T("gui.predictions.running")


def test_split_panel_never_shows_nan(make_window, background_only: Path) -> None:
    """The split panel's summary has no 'nan' for a dataset without objects."""
    panel = make_window(background_only, analysed=True).basic_page.split_panel
    assert panel.suggest() is not None
    assert "nan" not in panel.summary.text()


def test_running_circle_keeps_spinning_after_a_look_change(make_window, small: Path, monkeypatch) -> None:
    """A theme change during an analysis rebuilds the overlay with animations held back for the fade; its
    arc must turn again afterwards (a still circle looks like a frozen application)."""
    from PySide6.QtCore import QAbstractAnimation

    window = make_window(small)
    window.show()
    monkeypatch.setattr(window.runner, "start", lambda *args, **kwargs: None)
    window.start_analysis()
    monkeypatch.setattr(type(window.runner), "busy", property(lambda _: True))
    running = QAbstractAnimation.State.Running
    assert window.overlay._spin.state() == running
    window._change_look(lambda: window.state.set_theme("light"))
    _wait(lambda: window._transition is None)
    assert window.overlay.mode == "running" and window.overlay._spin.state() == running
    window._on_failed("error.cancelled", {})


def test_cancelled_retry_of_a_failed_dataset_keeps_its_error(make_window, small: Path, monkeypatch) -> None:
    """Cancelling restores the state before the run: 'failed' together with its explanation."""
    window = make_window(small)
    entry = window.state.current_entry()
    monkeypatch.setattr(window.runner, "start", lambda *args, **kwargs: None)
    window.start_analysis()
    window._on_failed("error.dataset_not_found", {"path": "x"})
    reason = entry.error
    window.start_analysis()
    window._on_failed("error.cancelled", {})
    assert reason and (entry.status, entry.error) == ("failed", reason)


def test_system_theme_change_also_recolors_the_open_settings_dialog(make_window, small: Path, monkeypatch) -> None:
    """The operating system switches its color scheme while the settings are open: the dialog follows."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from searchingtih.gui import theme

    window = make_window(small)
    window.state.theme = "system"
    monkeypatch.setattr(theme, "system_is_dark", lambda: False)
    names: list[str] = []

    def switch() -> None:
        dialog = QApplication.activeModalWidget()
        window._on_system_scheme()
        names.extend([window.palette_.name, dialog.palette.name])
        dialog.accept()

    QTimer.singleShot(0, switch)
    window.open_settings()
    assert names == ["light", "light"]
