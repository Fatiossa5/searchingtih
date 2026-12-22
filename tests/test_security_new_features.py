"""Regression tests for the security review of the cache, export, command, split and settings features."""

from __future__ import annotations

import dataclasses
import json
import os
import random
import time
from pathlib import Path

import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from searchingtih.core.cache import ResultCache  # noqa: E402
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig  # noqa: E402
from searchingtih.core.pipeline import run_analysis  # noqa: E402
from searchingtih.report.commands import PLACEHOLDER, _arg, training_command  # noqa: E402
from searchingtih.report.export import export_rows  # noqa: E402
from tests.fixtures.synthetic import DatasetSpec, build_dataset, random_split  # noqa: E402

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))


def _root(tmp_path: Path, name: str = "ds") -> Path:
    rng = random.Random(4)
    return build_dataset(tmp_path / name, DatasetSpec(["cat", "dog"], {"train": random_split(20, 2, rng),
                                                                       "valid": random_split(6, 2, rng)}))


# ------------------------------------------------------------------------------------------- training command
@pytest.mark.parametrize("value", ["ds$(calc)&calc/data.yaml", "a;b", "%PATH%", "a!b", "a`b", "a|b", "a<b>c",
                                   "it's", 'say"hi', "x\ny", ""])
def test_command_values_a_shell_would_expand_are_refused(value: str) -> None:
    """Nothing a shell expands or splits on may reach the copied command."""
    assert _arg(value) is None


@pytest.mark.parametrize(("value", "expected"), [("yolo11n.pt", "yolo11n.pt"), (True, "true"), (640, "640"),
                                                 ("C:/My Data/data.yaml", '"C:/My Data/data.yaml"'),
                                                 ("D:/Veri/Ağaç-1/data.yaml", "D:/Veri/Ağaç-1/data.yaml")])
def test_command_safe_values_are_kept(value: object, expected: str) -> None:
    assert _arg(value) == expected


def test_command_uses_placeholder_for_unsafe_dataset_folder(tmp_path: Path) -> None:
    """A dataset in a folder like ``ds$(calc)&calc`` gets a placeholder instead of its path."""
    root = _root(tmp_path, "ds$(calc)&calc")
    command = training_command(run_analysis(root, FAST))
    assert f"data={PLACEHOLDER}" in command
    assert "$(" not in command and "&" not in command
    assert command.startswith("yolo detect train ")


# ------------------------------------------------------------------------------------------- tooltips
def test_plain_tip_shows_html_literally() -> None:
    from searchingtih.gui.widgets.common import plain_tip

    tip = plain_tip("<img src='file://evil/s/a.png'>\nnext")
    assert "<img" not in tip and "&lt;img" in tip and "<br>" in tip


def test_class_detail_heading_is_plain_text(tmp_path: Path) -> None:
    """A crafted class name is shown as text, never rendered (no image is loaded from it)."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QLabel

    from searchingtih.gui.pages.class_detail import ClassDetailDialog
    from searchingtih.gui.theme import DARK_UI
    from searchingtih.i18n import Translator

    app = QApplication.instance() or QApplication([])
    rng = random.Random(1)
    root = build_dataset(tmp_path / "ds", DatasetSpec(["<img src='x.png'>", "dog"],
                                                      {"train": random_split(10, 2, rng)}))
    result = run_analysis(root, FAST)
    dialog = ClassDetailDialog(result, 0, Translator("en").t, DARK_UI, root)
    labels = [label for label in dialog.findChildren(QLabel) if "<img" in label.text()]
    assert labels and all(label.textFormat() == Qt.TextFormat.PlainText for label in labels)
    dialog.deleteLater()
    app.processEvents()


# ------------------------------------------------------------------------------------------- result cache
def test_cache_entry_pointing_at_another_root_is_discarded(tmp_path: Path) -> None:
    """An edited cache file whose result names another folder (e.g. a network share) is a miss."""
    root = _root(tmp_path)
    cache = ResultCache(tmp_path / "cache")
    cache.store(run_analysis(root, FAST))
    assert cache.load_latest(root) is not None
    header_path = next((tmp_path / "cache").glob("*.json"))
    header = json.loads(header_path.read_text(encoding="utf-8"))
    header["dataset_root"] = "\\\\evilhost\\share"
    header_path.write_text(json.dumps(header), encoding="utf-8")
    assert cache.load_latest(root) is None
    assert not list((tmp_path / "cache").glob("*.json"))      # the unusable entry is removed


# ------------------------------------------------------------------------------------------- saved summaries
@pytest.mark.parametrize("raw", [{"score": float("nan")}, {"score": float("inf")}, {"images": -5},
                                 {"images": 2**60}, {"analyzed_at": "x" * 500}, {"classes": True}])
def test_saved_summary_rejects_unusable_values(raw: dict) -> None:
    from searchingtih.gui.persistence import _summary

    assert _summary(raw) == {}


def test_saved_summary_with_nan_does_not_break_the_window(tmp_path: Path) -> None:
    """A NaN score in the settings store (json.loads accepts it) is dropped instead of crashing at start."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from searchingtih.gui.main_window import MainWindow
    from searchingtih.gui.persistence import restore_state

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "ds"
    folder.mkdir()
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("datasets", [str(folder)])
    settings.setValue("summaries", json.dumps({str(folder): {"images": 4, "labels": 3}}).replace("3}", '3, "score": NaN}'))
    state = restore_state(settings)
    assert state.datasets[0].summary == {"images": 4, "labels": 3}
    window = MainWindow(state)          # builds the history rows from the summary
    window.close()
    app.processEvents()


# ------------------------------------------------------------------------------------------- exports
def test_txt_file_list_leaves_out_names_with_line_breaks(tmp_path: Path) -> None:
    rows = pd.DataFrame({"file": ["a.txt", "evil\nrm -rf.txt", "b.txt", "a.txt"]})
    out = export_rows(rows, tmp_path / "files.txt")
    assert out.read_text(encoding="utf-8").splitlines() == ["a.txt", "b.txt"]


def test_tab_separated_export_neutralizes_formulas(tmp_path: Path) -> None:
    rows = pd.DataFrame({"name": ["=HYPERLINK(\"x\")", "ok"], "n": [1, 2]})
    text = export_rows(rows, tmp_path / "rows.txt").read_text(encoding="utf-8")
    assert "'=HYPERLINK" in text and "\n=" not in text


# ------------------------------------------------------------------------------------------- split lists
def test_split_lists_are_not_written_into_another_loaded_dataset(tmp_path: Path, monkeypatch) -> None:
    """Saving dataset A's split into dataset B's folder is refused (B's data.yaml would be replaced)."""
    from PySide6.QtWidgets import QApplication

    from searchingtih.gui.pages import tools_panels
    from searchingtih.gui.state import AppState
    from searchingtih.i18n import Translator

    app = QApplication.instance() or QApplication([])
    a, b = _root(tmp_path, "a"), _root(tmp_path, "b")
    before = (b / "data.yaml").read_bytes() if (b / "data.yaml").exists() else None
    state = AppState()
    entry = state.add_dataset(a)
    state.add_dataset(b)
    entry.result, entry.status = run_analysis(a, AnalysisConfig()), "done"
    errors: list = []
    monkeypatch.setattr(tools_panels, "show_error", lambda parent, t, error: errors.append(error))
    monkeypatch.setattr(tools_panels.QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(b))
    monkeypatch.setattr(tools_panels.SplitPanel, "_confirm_overwrite", lambda self, path: True)
    panel = tools_panels.SplitPanel(state, Translator("en").t)
    panel.state.current_entry = lambda: entry
    assert panel.suggest() is not None
    panel._save()
    assert errors and getattr(errors[0], "code", None) == "unsafe_output_path"
    after = (b / "data.yaml").read_bytes() if (b / "data.yaml").exists() else None
    assert after == before and not (b / "train.txt").exists()
    panel.deleteLater()
    app.processEvents()


# ------------------------------------------------------------------------------------------- background task
def test_background_task_drops_result_after_shutdown() -> None:
    """A result that arrives after shutdown (e.g. the dataset changed) is never delivered."""
    from PySide6.QtWidgets import QApplication

    from searchingtih.gui.worker import BackgroundTask

    app = QApplication.instance() or QApplication([])
    task = BackgroundTask()
    received: list = []
    task.finished.connect(received.append)
    assert task.start(lambda token: (time.sleep(0.2), "old")[1])
    task.shutdown()
    for _ in range(30):
        app.processEvents()
        time.sleep(0.01)
    assert received == [] and not task.busy
    assert task.start(lambda token: "new")
    deadline = time.time() + 5
    while not received and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert received == ["new"]


def test_cli_json_never_overwrites_the_settings_file(tmp_path: Path) -> None:
    from searchingtih.cli import main
    from searchingtih.core.config import save_config

    root = _root(tmp_path)
    config = tmp_path / "settings.json"
    save_config(dataclasses.replace(FAST), config)
    before = config.read_bytes()
    code = main(["analyze", str(root), "--out", str(tmp_path / "r.html"), "--config", str(config),
                 "--json", str(config), "--quiet"])
    assert code != 0 and config.read_bytes() == before
