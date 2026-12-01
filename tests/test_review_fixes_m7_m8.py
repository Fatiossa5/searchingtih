"""Regression tests for the module 7 correctness and module 8 security review findings."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from searchingtih.cli import main
from searchingtih.core import SearchingtihError
from searchingtih.core.advisor import load_rules
from searchingtih.core.class_names import parse_classes_txt
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig, load_config
from searchingtih.core.pipeline import run_analysis
from searchingtih.report.render import render_html
from tests.fixtures.synthetic import DatasetSpec, box_line

NO_ALGOS = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
A = [box_line(0, 0.3, 0.3, 0.1, 0.1), box_line(0, 0.6, 0.6, 0.1, 0.1)]
B = [box_line(0, 0.2, 0.7, 0.1, 0.1), box_line(0, 0.8, 0.2, 0.1, 0.1)]


def _codes(result, code: str):
    return [r for r in result.recommendations if r.code == code]


def test_mathtext_like_class_name_does_not_crash_report(make_dataset: Callable[..., Path]) -> None:
    """A class name such as '$x_{$' used to crash matplotlib's mathtext parser."""
    root = make_dataset(DatasetSpec(["$x_{$", "ok"], {"train": {f"f{i}": A for i in range(5)}}))
    html = render_html(run_analysis(root, NO_ALGOS), "en")
    assert "$x_{$" in html


def test_chained_leakage_reported_once(make_dataset: Callable[..., Path]) -> None:
    """The same image in train, valid and test is reported for valid and test once each, not twice."""
    root = make_dataset(DatasetSpec(["a"], {"train": {"t": A, "u": B}, "valid": {"v": A, "w": B},
                                           "test": {"s": A, "x": B}}))
    recs = _codes(run_analysis(root, NO_ALGOS), "remove_leakage_exact")
    listed = [f for r in recs for f in r.files]
    assert len(listed) == len(set(listed)) == 4
    assert all(r.params["count"] == len(r.files) for r in recs)


def test_class_missing_in_train_once_per_class(make_dataset: Callable[..., Path]) -> None:
    root = make_dataset(DatasetSpec(["a", "b"], {"train": {"t": A}, "valid": {"v": [box_line(1, .5, .5, .1, .1)]},
                                                "test": {"s": [box_line(1, .5, .5, .1, .1)]}}))
    [rec] = _codes(run_analysis(root, NO_ALGOS), "class_missing_in_train")
    assert rec.params["split"] == "valid, test" and rec.params["split_count"] == 2


def test_dropped_files_not_listed_again_in_box_findings(make_dataset: Callable[..., Path]) -> None:
    bad = [box_line(0, 0.5, 0.5, 0.2, 0.2)] * 2 + ["0 0.5 0.5"]   # duplicate box AND malformed line
    root = make_dataset(DatasetSpec(["a"], {"train": {"bad": bad, "ok": A}}))
    result = run_analysis(root, NO_ALGOS)
    assert _codes(result, "fix_corrupt_labels")
    assert not _codes(result, "remove_duplicate_boxes")


def test_classes_txt_splits_only_on_line_breaks() -> None:
    assert parse_classes_txt("a\fb\nc\r\nd\re", "classes.txt", []) == ["a\fb", "c", "d", "e"]


def test_deeply_nested_config_is_rejected_cleanly(tmp_path: Path) -> None:
    path = tmp_path / "cfg.json"
    path.write_text("[" * 200_000, encoding="utf-8")
    with pytest.raises(SearchingtihError) as exc:
        load_config(path)
    assert exc.value.code == "config_unreadable"


@pytest.mark.parametrize("text", ["a: &x [1]\nb: *x\n", "[" * 60_000])
def test_hostile_rules_file_rejected(tmp_path: Path, text: str) -> None:
    path = tmp_path / "rules.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SearchingtihError) as exc:
        load_rules(path)
    assert exc.value.code == "rules_invalid"


def test_cli_refuses_report_inside_dataset(make_dataset: Callable[..., Path], capsys) -> None:
    root = make_dataset(DatasetSpec(["a"], {"train": {"t": A}}))
    code = main(["analyze", str(root), "--out", str(root / "data.yaml"), "--quiet", "--lang", "en",
                 "--algorithms", "none"])
    assert code == 1 and "cannot be written there" in capsys.readouterr().err
