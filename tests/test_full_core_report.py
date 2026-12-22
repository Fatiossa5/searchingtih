"""End-to-end checks of the analysis on small hand-made datasets (expected numbers computed by hand),
and the HTML / comparison reports for edge-case results in both languages."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from searchingtih.core.compare import DatasetSummary, compare
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.options import CompareOptions
from searchingtih.core.pipeline import run_analysis
from searchingtih.i18n import Translator
from searchingtih.report.compare_render import render_compare_html
from searchingtih.report.render import render_html
from tests.fixtures.synthetic import DatasetSpec, build_dataset, write_raw

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
OK = "0 0.5 0.5 0.2 0.2"

#: (line, kind) — kind: ok / format (unparseable, counted by the loader) / invalid (parsed, fails a check).
MIXED_LINES = [
    (OK, "ok"),
    ("1 0.5 0.5 0.2", "format"),                 # 4 values
    ("1 0.5 0.5 0.2 0.2 0.3", "format"),         # 6 values
    ("x 0.5 0.5 0.2 0.2", "format"),             # class id not a number
    ("0 nan 0.5 0.2 0.2", "format"),             # NaN
    ("0 inf 0.5 0.2 0.2", "format"),             # inf
    ("0 0.5 0.5 -0.2 0.2", "invalid"),           # negative width
    ("0 1.5 0.5 0.2 0.2", "invalid"),            # center outside the image
    ("5 0.5 0.5 0.2 0.2", "invalid"),            # class id not defined (2 classes)
    ("-1 0.5 0.5 0.2 0.2", "invalid"),           # negative class id
    ("1 0.3 0.3 0.1 0.1", "ok"),
]


def _codes(issues) -> list[str]:
    return [issue.code for issue in issues]


@pytest.fixture
def mixed(tmp_path: Path):
    """train/a: the lines above; train/b: empty (background); val/c: one valid box."""
    root = build_dataset(tmp_path / "mixed", DatasetSpec(
        ["cat", "dog"], {"train": {"a": [line for line, _ in MIXED_LINES], "b": []}, "val": {"c": ["1 0.2 0.2 0.1 0.1"]}}))
    return run_analysis(root, FAST)


# ---------------------------------------------------------------------------------------------- malformed lines
def test_malformed_lines_are_counted_by_kind(mixed) -> None:
    """5 unparseable lines, 4 parsed-but-invalid boxes; 'bad lines' card = 9; parsed boxes = 6 + 1."""
    n_format = sum(kind == "format" for _, kind in MIXED_LINES)
    n_invalid = sum(kind == "invalid" for _, kind in MIXED_LINES)
    v = mixed.validation
    assert (v.n_format_errors, v.n_invalid_boxes, v.n_bad_lines) == (n_format, n_invalid, n_format + n_invalid)
    assert len(mixed.dataset.boxes) == len(MIXED_LINES) - n_format + 1


def test_each_malformed_line_gets_the_right_code(mixed) -> None:
    """Loader issues and validation findings name the exact problem and line number."""
    loader = {(i.code, i.line) for i in mixed.dataset.issues if i.line}
    assert loader == {("wrong_value_count", 2), ("wrong_value_count", 3), ("invalid_class_id", 4),
                      ("non_finite_value", 5), ("non_finite_value", 6)}
    findings = {(str(r.code), int(r.line)) for r in mixed.validation.findings.itertuples()}
    assert findings == {("non_positive_size", 7), ("coord_out_of_range", 8), ("unknown_class_id", 9),
                        ("unknown_class_id", 10)}


def test_only_valid_boxes_reach_the_distribution(mixed) -> None:
    """Class counts use valid boxes only: train cat 1 / dog 1, valid dog 1."""
    boxes = mixed.distribution.class_boxes
    assert boxes.loc[0].tolist() == [1, 0, 1] and boxes.loc[1].tolist() == [1, 1, 2]
    summary = mixed.distribution.split_summary
    assert summary.loc["train", "files"] == 2 and summary.loc["train", "background_files"] == 1


def test_file_with_bad_lines_would_be_dropped_in_training(mixed) -> None:
    """train/a has malformed lines → one image Ultralytics would drop; train/b is one background image."""
    by_code = {i.code: i.params for i in mixed.validation.issues}
    assert by_code["images_dropped_in_training"]["count"] == 1
    assert by_code["background_images"]["count"] == 1
    assert len(mixed.validation.dropped_file_ids) == 1


def test_val_folder_is_the_valid_split_and_test_is_missing(mixed) -> None:
    """'val' is read as the valid split; the absent test split is reported."""
    assert list(mixed.dataset.splits) == ["train", "valid"]
    assert ("missing_split", "test") in {(i.code, i.params.get("split")) for i in mixed.dataset.issues}


# ---------------------------------------------------------------------------------------------- layouts / names
@pytest.mark.parametrize("alias", ["val", "valid", "validation", "Validation"])
@pytest.mark.parametrize("layout", ["split_first", "type_first"])
def test_split_aliases_and_layouts(tmp_path: Path, alias: str, layout: str) -> None:
    """Every validation-split spelling in both layouts (train/labels and Ultralytics labels/train)."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"t": [OK]}, alias: {"v": [OK, OK]}},
                                                      layout=layout))
    result = run_analysis(root, FAST)
    assert list(result.dataset.splits) == ["train", "valid"]
    assert result.distribution.split_summary.loc["valid", "boxes"] == 2


@pytest.mark.parametrize("source, as_dict, expected_names, expected_source", [
    ("classes_txt", False, ["kedi", "köpek"], "classes.txt"),
    ("data_yaml", False, ["kedi", "köpek"], "data.yaml"),
    ("data_yaml", True, ["kedi", "köpek"], "data.yaml"),
    ("none", False, ["class_0", "class_1"], "inferred"),
])
def test_class_name_sources(tmp_path: Path, source: str, as_dict: bool, expected_names, expected_source) -> None:
    """classes.txt, data.yaml (list or mapping), or neither → names inferred from the ids used."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["kedi", "köpek"], {"train": {"a": [OK, "1 0.2 0.2 0.1 0.1"]}},
                                                      class_source=source, yaml_names_as_dict=as_dict))
    result = run_analysis(root, FAST)
    assert result.dataset.class_names == expected_names and result.dataset.classes.source == expected_source


def test_bom_crlf_and_cp1254_files(tmp_path: Path) -> None:
    """UTF-8 BOM + CRLF labels, Turkish class names in cp1254: all read, no format errors."""
    root = tmp_path / "enc"
    write_raw(root, "classes.txt", "kedi\nköpek\nçiçek\n", encoding="cp1254")
    write_raw(root, "train/labels/a.txt", "\ufeff0 0.5 0.5 0.2 0.2\r\n2 0.1 0.1 0.1 0.1\r\n")
    write_raw(root, "valid/labels/b.txt", "1 0.5 0.5 0.2 0.2\n", encoding="cp1254")
    result = run_analysis(root, FAST)
    assert result.dataset.class_names == ["kedi", "köpek", "çiçek"]
    assert result.validation.n_format_errors == 0 and len(result.dataset.boxes) == 3
    assert result.distribution.class_boxes["all"].tolist() == [1, 1, 1]


def test_empty_label_files_only(tmp_path: Path) -> None:
    """Only empty label files: the analysis completes with zero boxes and everything is background."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"x": [], "y": []}}))
    result = run_analysis(root, FAST)
    assert len(result.dataset.boxes) == 0
    assert result.distribution.split_summary.loc["train", "background_files"] == 2


def test_folder_without_splits_is_an_error(tmp_path: Path) -> None:
    """An empty folder raises no_splits_found (the GUI shows it as an error dialog)."""
    (tmp_path / "nothing").mkdir()
    with pytest.raises(SearchingtihError) as exc:
        run_analysis(tmp_path / "nothing", FAST)
    assert exc.value.message_key == "error.no_splits_found"


# ---------------------------------------------------------------------------------------------- leakage / duplicates
@pytest.fixture
def leaky(tmp_path: Path):
    """train/a == train/b (duplicate in split) == valid/c (leak), plus one distinct file per split."""
    same = [OK, "1 0.3 0.3 0.1 0.1"]
    root = build_dataset(tmp_path / "leak", DatasetSpec(["cat", "dog"], {
        "train": {"a": same, "b": same, "x": ["0 0.1 0.1 0.05 0.05"]},
        "valid": {"c": same, "d": ["1 0.7 0.7 0.1 0.1"]}}))
    return run_analysis(root, FAST)


def test_exact_leak_between_splits(leaky) -> None:
    """One valid file is an exact copy of train files: 1 of 2 valid files = 50 % leaked."""
    leak = next(i for i in leaky.leakage.issues if i.code == "leakage_exact")
    assert (leak.params["a"], leak.params["b"], leak.params["count"]) == ("train", "valid", 1)
    assert leak.params["percent"] == pytest.approx(50.0)
    assert "remove_leakage_exact" in [r.code for r in leaky.recommendations]
    assert next(r for r in leaky.recommendations if r.code == "remove_leakage_exact").severity.value == "error"


def test_duplicate_files_inside_a_split(leaky) -> None:
    """train/a and train/b are identical: one surplus copy out of 3 train files."""
    dup = next(i for i in leaky.leakage.issues if i.code == "duplicate_label_files")
    assert dup.params["count"] == 1 and dup.params["percent"] == pytest.approx(100 / 3)


def test_leakage_can_be_switched_off(tmp_path: Path) -> None:
    """run_leakage=False skips the stage (result.leakage is None); the report says so instead of staying silent."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"a": [OK]}, "valid": {"b": [OK]}}))
    result = run_analysis(root, FAST.replace(run_leakage=False))
    assert result.leakage is None
    html = render_html(result, "en")
    _assert_clean_report(html, "en")
    assert Translator("en").t("report.leakage_off") in html


def test_imbalanced_classes(tmp_path: Path) -> None:
    """200 'a' boxes vs 1 'b' box in train: ratio 200 and an 'add samples' recommendation."""
    files = {f"f{i}": [OK] * 5 for i in range(40)}
    files["g"] = ["1 0.5 0.5 0.2 0.2"]
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a", "b"], {"train": files,
                                                                   "valid": {"v": [OK, "1 0.2 0.2 0.1 0.1"]}}))
    result = run_analysis(root, FAST)
    stat = result.distribution.imbalance["train"]
    assert (stat.max_class_id, stat.max_count, stat.min_class_id, stat.min_count) == (0, 200, 1, 1)
    assert stat.ratio == pytest.approx(200.0)
    assert "add_class_samples" in [r.code for r in result.recommendations]


# ---------------------------------------------------------------------------------------------- reports
def _assert_clean_report(html: str, lang: str) -> None:
    assert html.startswith("<!doctype html>") and f'lang="{lang}"' in html
    assert not re.search(r'(src|href)\s*=\s*["\']?(https?:)?//', html), "external resource"
    assert not re.search(r"<script[^>]+src=", html) and not re.search(r"<link[^>]+href=", html)
    text = re.sub(r"<[^>]+>", " ", re.sub(r"<(style|script)\b.*?</\1>", " ", html, flags=re.S))
    leaked = re.findall(r"\b(?:report|issue|error|rec|reason|gui|compare|finding|algo|split|severity)\.[a-z_]+", text)
    assert leaked == [], f"untranslated keys: {sorted(set(leaked))[:10]}"


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_report_for_malformed_dataset(mixed, lang: str) -> None:
    """A dataset full of broken lines renders a complete offline report in both languages."""
    _assert_clean_report(render_html(mixed, lang), lang)


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_report_for_dataset_without_boxes(tmp_path: Path, lang: str) -> None:
    """Zero boxes (images only, no labels): the report still renders (no division by zero)."""
    root = tmp_path / "ds"
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "images" / "x.jpg").touch()
    _assert_clean_report(render_html(run_analysis(root, FAST), lang), lang)


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_report_with_algorithms_and_leakage(leaky, tmp_path: Path, lang: str) -> None:
    """A report with leakage groups renders cleanly in both languages."""
    _assert_clean_report(render_html(leaky, lang), lang)


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_compare_report_both_languages(mixed, leaky, lang: str) -> None:
    """The comparison report of two (edge-case) datasets is offline and fully translated."""
    result = compare([DatasetSummary.from_result(mixed), DatasetSummary.from_result(leaky)], CompareOptions())
    _assert_clean_report(render_compare_html(result, lang), lang)
