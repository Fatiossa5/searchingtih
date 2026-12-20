"""Session persistence (QSettings) of the desktop app."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from searchingtih.core.config import AlgorithmSelection  # noqa: E402
from searchingtih.gui.persistence import restore_state, save_state  # noqa: E402
from searchingtih.gui.state import AppState  # noqa: E402


_APP = QApplication.instance() or QApplication([])   # kept alive for the whole module


@pytest.fixture
def settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)


def test_round_trip(settings: QSettings, tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    state = AppState(language="en", theme="light")
    state.add_dataset(a)
    state.add_dataset(b)
    state.select(0)
    state.report_history = [tmp_path / "r.html"]
    config = state.config
    state.set_config(config.replace(
        algorithms=AlgorithmSelection(enabled=("kmeans",), params={"kmeans": {"k": 7}}),
        geometry=dataclasses.replace(config.geometry, image_width=1920, image_height=1080)))
    save_state(settings, state)
    restored = restore_state(settings)
    assert restored.language == "en" and restored.theme == "light"
    assert [e.path for e in restored.datasets] == [a.resolve(), b.resolve()]
    assert restored.current == 0
    assert restored.report_history == [tmp_path / "r.html"]
    assert restored.config == state.config


def test_missing_folders_and_bad_values_fall_back(settings: QSettings, tmp_path: Path) -> None:
    settings.setValue("datasets", [str(tmp_path / "gone")])
    settings.setValue("config", "{not json")
    settings.setValue("language", "xx")
    settings.setValue("theme", "neon")
    restored = restore_state(settings)
    assert restored.datasets == [] and restored.language == "tr" and restored.theme == "dark"
    assert restored.config == AppState().config


def test_empty_store(settings: QSettings) -> None:
    save_state(settings, AppState())
    restored = restore_state(settings)
    assert restored.datasets == [] and restored.current == -1 and restored.report_history == []


def test_window_saves_on_close_and_reanalyses_on_start(settings: QSettings, make_dataset, monkeypatch) -> None:
    import random
    import time

    import matplotlib
    matplotlib.use("QtAgg")
    from searchingtih.gui import main_window
    from tests.fixtures.synthetic import DatasetSpec, random_split
    monkeypatch.setattr(main_window, "show_error", lambda *a: None)
    root = make_dataset(DatasetSpec(["a"], {"train": random_split(10, 1, random.Random(1))}))
    window = main_window.MainWindow(settings=settings)
    window.state.add_dataset(root)
    window.close()
    window = main_window.MainWindow(restore_state(settings), settings, analyze_on_start=True)
    app = QApplication.instance()
    start = time.time()
    while (window.state.current_entry().result is None) and time.time() - start < 60:
        app.processEvents()
        time.sleep(0.02)
    assert window.state.current_entry().result is not None
    window.close()


def test_window_saves_every_change_without_close(settings: QSettings, tmp_path: Path, monkeypatch) -> None:
    """A forced kill (no closeEvent) must not lose datasets, settings or report history."""
    import matplotlib
    matplotlib.use("QtAgg")
    from searchingtih.gui import main_window
    monkeypatch.setattr(main_window, "show_error", lambda *a: None)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    window = main_window.MainWindow(settings=settings)
    window.state.add_dataset(a)
    window.state.add_dataset(b)
    window.state.set_config(window.state.config.replace(
        algorithms=AlgorithmSelection(enabled=("kmeans",), params={"kmeans": {"k": 5}})))
    window.reports_page.add_history(tmp_path / "r.html")
    restored = restore_state(settings)          # no window.close(): simulates Task Manager / crash
    assert [e.path for e in restored.datasets] == [a.resolve(), b.resolve()]
    assert restored.config.algorithms.enabled == ("kmeans",)
    assert restored.report_history == [tmp_path / "r.html"]
    window.state.remove_current()               # removing a dataset is saved at once as well
    assert len(restore_state(settings).datasets) == 1
    window.runner.shutdown()
