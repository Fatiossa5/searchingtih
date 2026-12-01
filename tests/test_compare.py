"""Multi-dataset comparison: engine, report, CLI and GUI page."""

from __future__ import annotations

import os
import random
from pathlib import Path

import pytest

from searchingtih.cli import main
from searchingtih.core import SearchingtihError
from searchingtih.core.compare import DatasetSummary, compare, normalize_name
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.options import CompareOptions
from searchingtih.core.pipeline import run_analysis
from searchingtih.report.compare_render import render_compare_html, write_compare_report
from tests.fixtures.synthetic import DatasetSpec, random_split

CONFIG = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))


@pytest.fixture
def summaries(make_dataset):
    def build(*class_lists: list[str], n: int = 50) -> list[DatasetSummary]:
        rng = random.Random(1)
        return [DatasetSummary.from_result(run_analysis(
            make_dataset(DatasetSpec(classes, {"train": random_split(n, len(classes), rng)}), f"d{i}"), CONFIG), key=f"d{i}")
            for i, classes in enumerate(class_lists)]
    return build


def test_normalize_name() -> None:
    assert normalize_name(" Traffic-Light ") == normalize_name("traffic_light") == normalize_name("TRAFFIC LIGHT")


def test_needs_two(summaries) -> None:
    with pytest.raises(SearchingtihError) as info:
        compare(summaries(["a"]))
    assert info.value.code == "compare_need_two"


def test_classes_matched_by_name_and_alias(summaries) -> None:
    result = compare(summaries(["person", "car"], ["Car", "pedestrian"]),
                     CompareOptions(aliases={"pedestrian": "person"}))
    assert len(result.class_map) == 2                      # person and car, no orphan rows
    codes = {i.code for i in result.issues}
    assert "compare_class_missing" not in codes
    assert "compare_id_mismatch" in codes                  # car is id 1 vs id 0


def test_missing_class_reported(summaries) -> None:
    result = compare(summaries(["a", "b"], ["a", "c"]))
    assert "compare_class_missing" in {i.code for i in result.issues}


def test_divergence_small_for_similar_sets(summaries) -> None:
    result = compare(summaries(["a", "b", "c"], ["a", "b", "c"], n=200))
    assert len(result.divergence) == 1
    assert float(result.divergence["js_distance"].iloc[0]) < 0.2


def test_report_renders_offline(summaries, tmp_path: Path) -> None:
    result = compare(summaries(["a", "b"], ["a", "b"], ["a", "b"]))
    for lang in ("tr", "en"):
        html = render_compare_html(result, lang)
        assert "<svg" in html and "http://" not in html.replace("http://www.w3.org", "")
        assert "compare." not in html                      # every key translated
    path = write_compare_report(result, tmp_path / "c.html", "en")
    assert path.exists() and not (tmp_path / "c.html.tmp").exists()


def test_report_escapes_class_names(summaries) -> None:
    html = render_compare_html(compare(summaries(["<b>x</b>", "y"], ["<b>x</b>", "y"])), "en")
    assert "<b>x</b>" not in html


def test_cli_compare(make_dataset, tmp_path: Path) -> None:
    rng = random.Random(2)
    roots = [make_dataset(DatasetSpec(["a", "b"], {"train": random_split(30, 2, rng)}), f"r{i}") for i in range(2)]
    out = tmp_path / "cmp.html"
    assert main(["compare", *map(str, roots), "--out", str(out), "--alias", "x=a", "--quiet", "--lang", "en"]) == 0
    assert out.exists()
    assert main(["compare", str(roots[0]), "--out", str(tmp_path / "one.html"), "--quiet"]) == 1
    assert main(["compare", *map(str, roots), "--out", str(roots[0] / "r.html"), "--quiet"]) == 1
    assert main(["compare", *map(str, roots), "--out", str(out), "--alias", "bad", "--quiet"]) == 1


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    import matplotlib
    matplotlib.use("QtAgg")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_parse_aliases() -> None:
    pytest.importorskip("PySide6")
    from searchingtih.gui.pages.compare_page import parse_aliases
    assert parse_aliases(" a = b , , c=d ") == {"a": "b", "c": "d"}
    with pytest.raises(SearchingtihError):
        parse_aliases("a=b=c")


def test_gui_compare_page(app, make_dataset) -> None:
    from searchingtih.gui.state import AppState
    from searchingtih.gui.pages.compare_page import ComparePage
    rng = random.Random(3)
    state = AppState()
    for i in range(3):
        entry = state.add_dataset(make_dataset(DatasetSpec(["a", "b"], {"train": random_split(30, 2, rng)}), f"g{i}"))
        entry.result, entry.status = run_analysis(entry.path, CONFIG), "done"
    state.add_dataset(make_dataset(DatasetSpec(["a"], {"train": random_split(5, 1, rng)}), "pending"))  # not analysed
    errors: list = []
    page = ComparePage(state, lambda key, **p: key)
    page.error.connect(errors.append)
    page.run_comparison()
    assert errors == [] and state.comparison is not None and len(state.comparison.datasets) == 3
    page.aliases.setText("broken")
    page.run_comparison()
    assert len(errors) == 1


def test_alias_cycle_rejected(summaries) -> None:
    with pytest.raises(SearchingtihError) as info:
        compare(summaries(["a"], ["b"]), CompareOptions(aliases={"a": "b", "b": "a"}))
    assert info.value.code == "invalid_alias"


def test_compare_page_keeps_unticked_and_marks_stale(app, make_dataset) -> None:
    from PySide6.QtCore import Qt
    from searchingtih.gui.pages.compare_page import ComparePage
    from searchingtih.gui.state import AppState
    rng = random.Random(5)
    state = AppState()
    for i in range(3):
        entry = state.add_dataset(make_dataset(DatasetSpec(["a", "b"], {"train": random_split(20, 2, rng)}), f"s{i}"))
        entry.result, entry.status = run_analysis(entry.path, CONFIG), "done"
    page = ComparePage(state, lambda key, **p: key)
    page.run_comparison()
    page.selection.item(2).setCheckState(Qt.CheckState.Unchecked)
    state.notify_entry_changed()                 # rebuilds the list, invalidates the comparison
    assert page.selection.item(2).checkState() == Qt.CheckState.Unchecked
    assert not page.stale.isHidden()


def test_cli_compare_checks_count_before_analysis(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"     # would fail in the analysis; the count check comes first
    assert main(["compare", str(missing), "--out", str(tmp_path / "c.html"), "--quiet", "--lang", "en"]) == 1


def test_cli_compare_image_size(make_dataset, tmp_path: Path) -> None:
    rng = random.Random(6)
    roots = [make_dataset(DatasetSpec(["a"], {"train": random_split(10, 1, rng)}), f"q{i}") for i in range(2)]
    out = tmp_path / "c.html"
    assert main(["compare", *map(str, roots), "--out", str(out), "--image-size", "1920x1080", "--quiet"]) == 0
    assert "1920×1080" in out.read_text(encoding="utf-8")
