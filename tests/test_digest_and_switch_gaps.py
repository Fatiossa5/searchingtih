"""Gaps found while testing the condensed recommendations, their CSV export and the theme switch."""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.pipeline import run_analysis
from searchingtih.i18n import Translator
from searchingtih.report.digest import MAX_CHIPS, digest
from searchingtih.report.export import write_csv
from tests.fixtures.synthetic import DatasetSpec, build_dataset

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
BOX = "0.5 0.5 0.2 0.2"
#: Longest text Excel accepts in one cell; the rest of a longer one is lost or spills into other rows.
EXCEL_CELL_CHARS = 32_767


@pytest.mark.parametrize("name", ["van: big", ": lead"])
def test_a_colon_in_a_class_name_is_not_the_chip_separator(tmp_path: Path, name: str) -> None:
    """The class is missing in valid; its chip has no amount, so the whole text is one part, as for 'car'."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["car", name, "bus"], {
        "train": {"t": [f"{c} {BOX}" for c in range(3)]}, "val": {"v": [f"2 {BOX}"]}}))
    entries = {entry.code: entry for entry in digest(run_analysis(root, FAST).recommendations, Translator("en").t)}
    chips = [(chip.label, chip.value) for chip in entries["class_missing_in_eval"].chips]
    assert chips == [("", "car · valid"), ("", f"{name} · valid")]


def test_many_unused_classes_do_not_fill_one_chip(tmp_path: Path) -> None:
    """COCO names with one used class: 79 unused names must be shortened like every other list of chips."""
    names = [f"name{i:02d}" for i in range(80)]
    root = build_dataset(tmp_path / "ds", DatasetSpec(names, {"train": {"t": [f"0 {BOX}"]}, "val": {"v": [f"0 {BOX}"]}}))
    entry = next(e for e in digest(run_analysis(root, FAST).recommendations, Translator("en").t) if e.code == "unused_classes")
    assert sum((chip.label + chip.value).count("name") for chip in entry.chips) <= MAX_CHIPS


def test_recommendation_files_fit_into_a_spreadsheet_cell(tmp_path: Path) -> None:
    """1 200 copies: up to 1 000 file names are kept per recommendation, too many for one CSV cell."""
    files = {f"camera_front_2024_05_17_frame_{i:06d}": [f"0 {BOX}"] for i in range(1200)}
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": files}, write_images=False))
    write_csv(run_analysis(root, FAST), tmp_path / "csv")
    csv.field_size_limit(10**7)
    with open(tmp_path / "csv" / "recommendations.csv", encoding="utf-8-sig", newline="") as handle:
        assert max(len(cell) for row in csv.reader(handle) for cell in row) <= EXCEL_CELL_CHARS


def test_top_bar_switch_follows_a_theme_chosen_in_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dark OS, dark → system in the settings: same colors, but the top bar must show 'system', and its
    moon must still be able to choose 'dark' again."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from searchingtih.gui import theme
    from searchingtih.gui.main_window import MainWindow
    from searchingtih.gui.state import AppState

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(theme, "system_is_dark", lambda: True)
    window = MainWindow(AppState(FAST, "en"))
    try:
        assert (window.state.theme, window.theme_switch.value()) == ("dark", "dark")

        def choose_system() -> None:
            window._settings_dialog.theme.group.button(2).click()
            window._settings_dialog.accept()

        QTimer.singleShot(0, choose_system)
        window.open_settings()
        assert window.state.theme == "system"
        assert window.theme_switch.value() == "system"
        window.theme_switch.group.button(1).click()
        app.processEvents()
        assert window.state.theme == "dark"
    finally:
        window.close()
