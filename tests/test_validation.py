"""Tests for searchingtih.core.validation.validate_dataset on small hand-built datasets."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from searchingtih.core.issues import Issue, Severity
from searchingtih.core.loader import LoadOptions, load_dataset
from searchingtih.core.options import ValidationOptions
from searchingtih.core.validation import FINDING_SCHEMA, ValidationResult, validate_dataset
from searchingtih.i18n import Translator, load_catalog
from tests.fixtures.synthetic import DatasetSpec

BOX = "0 0.5 0.5 0.2 0.2"
ALL_CODES = {
    "unknown_class_id", "coord_out_of_range", "non_positive_size", "size_too_large", "box_exceeds_image",
    "duplicate_box", "near_duplicate_box", "conflicting_class_box",
    "pairwise_check_skipped", "unused_class", "background_images", "images_dropped_in_training",
}


def _run(make_dataset: Callable[..., Path], splits: dict[str, dict[str, list[str]]],
         classes: list[str] | None = None, options: ValidationOptions | None = None,
         load_options: LoadOptions | None = None):
    spec = DatasetSpec(classes if classes is not None else ["a", "b"], splits)
    dataset = load_dataset(make_dataset(spec), load_options)
    return dataset, validate_dataset(dataset, options)


def _codes_at(result: ValidationResult, line: int, file_suffix: str | None = None) -> set[str]:
    f = result.findings
    mask = f["line"] == line
    if file_suffix is not None:
        mask &= f["file"].str.endswith(file_suffix)
    return set(f.loc[mask, "code"].astype(str))


def _of(result: ValidationResult, code: str) -> pd.DataFrame:
    return result.findings[result.findings["code"] == code].reset_index(drop=True)


def _issues(result: ValidationResult, code: str) -> list[Issue]:
    return [i for i in result.issues if i.code == code]


# =========================================================================== box level


def test_unknown_class_id_negative_and_too_large(make_dataset: Callable[..., Path]) -> None:
    """2 classes: ids -1 and 2 are unknown, 0 and 1 are fine."""
    _, res = _run(make_dataset, {"train": {"f": [
        "-1 0.5 0.5 0.1 0.1", "0 0.3 0.3 0.1 0.1", "1 0.7 0.7 0.1 0.1", "2 0.5 0.2 0.1 0.1"]}})
    unknown = _of(res, "unknown_class_id")
    assert unknown["line"].tolist() == [1, 4]
    assert unknown["class_id"].tolist() == [-1, 2]
    assert set(unknown["severity"].astype(str)) == {Severity.ERROR.value}
    assert res.valid_mask.tolist() == [False, True, True, False]


@pytest.mark.parametrize(("line", "bad"), [
    ("0 -0.01 0.5 0.1 0.1", True),
    ("0 1.01 0.5 0.1 0.1", True),
    ("0 0.5 -0.01 0.1 0.1", True),
    ("0 0.5 1.01 0.1 0.1", True),
    ("0 0 0.5 0.1 0.1", False),
    ("0 1 0.5 0.1 0.1", False),
    ("0 0.5 0 0.1 0.1", False),
    ("0 0.5 1 0.1 0.1", False),
])
def test_coord_out_of_range_x_and_y(make_dataset: Callable[..., Path], line: str, bad: bool) -> None:
    """Center outside [0, 1] in x or y is reported; exactly 0 and 1 are valid centers."""
    _, res = _run(make_dataset, {"train": {"f": [line]}})
    assert ("coord_out_of_range" in _codes_at(res, 1)) is bad
    assert res.valid_mask.tolist() == [not bad]


@pytest.mark.parametrize("line", [
    "0 0.5 0.5 0 0.1", "0 0.5 0.5 0.1 0", "0 0.5 0.5 -0.1 0.1", "0 0.5 0.5 0.1 -0.1", "0 0.5 0.5 0 0",
])
def test_non_positive_size(make_dataset: Callable[..., Path], line: str) -> None:
    """Zero or negative width/height is non_positive_size and makes the box invalid."""
    _, res = _run(make_dataset, {"train": {"f": [line]}})
    assert _codes_at(res, 1) == {"non_positive_size"}
    assert res.valid_mask.tolist() == [False]


@pytest.mark.parametrize(("line", "bad"), [
    ("0 0.5 0.5 1.2 0.1", True),
    ("0 0.5 0.5 0.1 1.2", True),
    ("0 0.5 0.5 1 1", False),       # exactly 1 is allowed
])
def test_size_too_large(make_dataset: Callable[..., Path], line: str, bad: bool) -> None:
    """Width or height > 1 is size_too_large; exactly 1 is valid."""
    _, res = _run(make_dataset, {"train": {"f": [line]}})
    assert ("size_too_large" in _codes_at(res, 1)) is bad
    assert res.valid_mask.tolist() == [not bad]


@pytest.mark.parametrize(("line", "reported"), [
    ("0 0.1 0.5 0.2 0.2", False),        # touches left edge exactly
    ("0 0.1 0.5 0.201 0.2", False),      # overshoot 0.0005 < tolerance 0.001
    ("0 0.1 0.5 0.204 0.2", True),       # overshoot 0.002 on the left
    ("0 0.9 0.5 0.204 0.2", True),       # right
    ("0 0.5 0.1 0.2 0.204", True),       # top
    ("0 0.5 0.9 0.2 0.204", True),       # bottom
    ("0 0.9 0.5 0.201 0.2", False),      # right, within tolerance
    ("0 0 0.5 0.1 0.1", True),           # center on border -> half the box outside
])
def test_box_exceeds_image_with_tolerance(make_dataset: Callable[..., Path], line: str, reported: bool) -> None:
    """Overshoot beyond edge_tolerance is a warning; within tolerance it is not reported."""
    _, res = _run(make_dataset, {"train": {"f": [line]}})
    found = _of(res, "box_exceeds_image")
    assert (len(found) == 1) is reported
    if reported:
        assert str(found.loc[0, "severity"]) == Severity.WARNING.value
    assert res.valid_mask.tolist() == [True]   # exceeding is only a warning


def test_box_exceeds_image_tolerance_option(make_dataset: Callable[..., Path]) -> None:
    """A larger edge_tolerance absorbs a 0.002 overshoot."""
    _, res = _run(make_dataset, {"train": {"f": ["0 0.1 0.5 0.204 0.2"]}},
                  options=ValidationOptions(edge_tolerance=0.01))
    assert _of(res, "box_exceeds_image").empty


@pytest.mark.parametrize("line", [
    "5 0.05 0.5 0.2 0.2",      # unknown class
    "0 1.2 0.5 0.6 0.2",       # center out of range
    "0 0.0 0.5 -0.2 0.2",      # negative size
    "0 0.5 0.5 1.5 0.2",       # too large (would also exceed the image)
])
def test_invalid_boxes_do_not_get_exceeds_image(make_dataset: Callable[..., Path], line: str) -> None:
    """Boxes failing a hard check are not additionally reported as box_exceeds_image."""
    _, res = _run(make_dataset, {"train": {"f": [line]}})
    assert "box_exceeds_image" not in _codes_at(res, 1)
    assert res.valid_mask.tolist() == [False]


def test_multiple_hard_errors_on_one_box(make_dataset: Callable[..., Path]) -> None:
    """One box can carry several hard-error findings at once."""
    _, res = _run(make_dataset, {"train": {"f": ["9 1.5 0.5 0 2"]}})
    assert _codes_at(res, 1) == {"unknown_class_id", "coord_out_of_range", "non_positive_size", "size_too_large"}
    assert res.n_invalid_boxes == 1


def test_valid_mask_aligned_with_boxes(make_dataset: Callable[..., Path]) -> None:
    """valid_mask has one bool per dataset.boxes row and matches hand-computed validity."""
    ds, res = _run(make_dataset, {
        "train": {"a": [BOX, "3 0.5 0.5 0.1 0.1", "0 0.05 0.5 0.2 0.2"], "b": []},
        "valid": {"c": ["1 0.5 0.5 0 0.1", "1 0.2 0.2 0.1 0.1", "0 0.5 0.5"]},
    })
    assert isinstance(res.valid_mask, np.ndarray) and res.valid_mask.dtype == bool
    assert len(res.valid_mask) == len(ds.boxes) == 5
    assert res.valid_mask.tolist() == [True, False, True, False, True]
    assert res.n_invalid_boxes == 2


def test_clean_dataset_has_no_findings(make_dataset: Callable[..., Path]) -> None:
    """A dataset of valid, non-overlapping, in-image boxes produces no box/pair findings."""
    _, res = _run(make_dataset, {"train": {"a": ["0 0.2 0.2 0.1 0.1", "1 0.8 0.8 0.1 0.1"]},
                                 "valid": {"b": ["0 0.5 0.5 0.3 0.3", "1 0.2 0.8 0.1 0.1"]}})
    assert res.findings.empty
    assert res.valid_mask.all()
    assert res.issues == []


def test_dataset_is_not_modified(make_dataset: Callable[..., Path]) -> None:
    """validate_dataset leaves dataset.boxes and dataset.files untouched."""
    ds, _ = _run(make_dataset, {"train": {"a": [BOX, BOX, "7 1.5 0.5 0 0.1"], "b": []}})
    boxes, files = ds.boxes.copy(), ds.files.copy()
    validate_dataset(ds)
    pd.testing.assert_frame_equal(ds.boxes, boxes)
    pd.testing.assert_frame_equal(ds.files, files)


# =========================================================================== pair level


def test_duplicate_box_three_copies(make_dataset: Callable[..., Path]) -> None:
    """3 identical same-class boxes -> 2 duplicate findings (lines 2, 3), both pointing at line 1."""
    _, res = _run(make_dataset, {"train": {"f": [BOX, BOX, BOX]}})
    dup = _of(res, "duplicate_box")
    assert dup["line"].tolist() == [2, 3]
    assert dup["related_line"].tolist() == [1, 1]
    assert dup["value"].tolist() == pytest.approx([1.0, 1.0])
    assert set(dup["severity"].astype(str)) == {Severity.WARNING.value}
    assert set(res.findings["code"].astype(str)) == {"duplicate_box"}


def test_duplicate_box_within_exact_tolerance(make_dataset: Callable[..., Path]) -> None:
    """Coordinates differing by less than exact_tolerance still count as an exact duplicate."""
    _, res = _run(make_dataset, {"train": {"f": ["0 0.5 0.5 0.2 0.2", "0 0.5000001 0.5 0.2 0.2"]}})
    assert _of(res, "duplicate_box")["line"].tolist() == [2]
    assert _of(res, "near_duplicate_box").empty


def test_duplicate_non_adjacent_lines(make_dataset: Callable[..., Path]) -> None:
    """Duplicate of line 1 at line 3 (other box between) points back at line 1."""
    _, res = _run(make_dataset, {"train": {"f": [BOX, "1 0.1 0.1 0.05 0.05", BOX]}})
    dup = _of(res, "duplicate_box")
    assert dup["line"].tolist() == [3]
    assert dup["related_line"].tolist() == [1]


# Boxes 0.2x0.2 shifted by 0.01 in x: inter 0.19*0.2 = 0.038, union 0.042, IoU = 19/21 ≈ 0.9048.
NEAR_IOU = 19 / 21


@pytest.mark.parametrize(("threshold", "expected"), [(0.9, True), (0.90476, True), (0.905, False), (0.95, False)])
def test_near_duplicate_threshold(make_dataset: Callable[..., Path], threshold: float, expected: bool) -> None:
    """Same-class boxes with IoU 19/21 are near duplicates iff IoU >= near_duplicate_iou."""
    _, res = _run(make_dataset, {"train": {"f": ["0 0.5 0.5 0.2 0.2", "0 0.51 0.5 0.2 0.2"]}},
                  options=ValidationOptions(near_duplicate_iou=threshold))
    near = _of(res, "near_duplicate_box")
    assert (len(near) == 1) is expected
    assert _of(res, "duplicate_box").empty
    if expected:
        assert near.loc[0, "line"] == 2
        assert near.loc[0, "related_line"] == 1
        assert near.loc[0, "value"] == pytest.approx(NEAR_IOU)


def test_near_duplicate_low_threshold(make_dataset: Callable[..., Path]) -> None:
    """Half-overlapping boxes (IoU 1/3) only become near duplicates with a low threshold."""
    lines = ["0 0.5 0.5 0.2 0.2", "0 0.6 0.5 0.2 0.2"]
    _, default = _run(make_dataset, {"train": {"f": lines}})
    assert default.findings.empty
    _, low = _run(make_dataset, {"train": {"f": lines}}, options=ValidationOptions(near_duplicate_iou=0.3))
    near = _of(low, "near_duplicate_box")
    assert near["value"].tolist() == pytest.approx([1 / 3])


def test_conflicting_class_box(make_dataset: Callable[..., Path]) -> None:
    """Different classes at the same place -> conflicting_class_box, not duplicate."""
    _, res = _run(make_dataset, {"train": {"f": ["0 0.5 0.5 0.2 0.2", "1 0.5 0.5 0.2 0.2", "1 0.51 0.5 0.2 0.2"]}})
    conflict = _of(res, "conflicting_class_box")
    # line 2 conflicts with line 1 (IoU 1); line 3 conflicts with line 1 (IoU 19/21)
    assert conflict["line"].tolist() == [2, 3]
    assert conflict["related_line"].tolist() == [1, 1]
    assert conflict["value"].tolist() == pytest.approx([1.0, NEAR_IOU])
    assert conflict["class_id"].tolist() == [1, 1]
    # lines 2 and 3 are the same class with IoU 19/21 -> near duplicate
    near = _of(res, "near_duplicate_box")
    assert near["line"].tolist() == [3] and near["related_line"].tolist() == [2]
    assert _of(res, "duplicate_box").empty


def test_conflicting_below_threshold_not_reported(make_dataset: Callable[..., Path]) -> None:
    """Different-class boxes with IoU 1/3 are not a conflict at the default threshold."""
    _, res = _run(make_dataset, {"train": {"f": ["0 0.5 0.5 0.2 0.2", "1 0.6 0.5 0.2 0.2"]}})
    assert res.findings.empty


def test_same_box_in_different_files_is_not_duplicate(make_dataset: Callable[..., Path]) -> None:
    """Identical boxes in different files (same or different split) produce no pair findings."""
    _, res = _run(make_dataset, {"train": {"a": [BOX], "b": [BOX], "c": ["1 0.5 0.5 0.2 0.2"]},
                                 "valid": {"d": [BOX]}})
    assert res.findings.empty


def test_invalid_boxes_excluded_from_pairs(make_dataset: Callable[..., Path]) -> None:
    """Invalid boxes never take part in duplicate / conflict checks."""
    _, res = _run(make_dataset, {"train": {"f": [
        "0 1.5 0.5 0.2 0.2", "0 1.5 0.5 0.2 0.2",       # identical, both out of range
        "9 0.5 0.5 0.2 0.2", BOX,                         # unknown class vs valid at same place
    ]}})
    codes = set(res.findings["code"].astype(str))
    assert codes == {"coord_out_of_range", "unknown_class_id"}


def test_pairwise_skipped_above_limit(make_dataset: Callable[..., Path]) -> None:
    """Files with more valid boxes than max_boxes_for_pairwise are skipped (info issue, no pair findings)."""
    _, res = _run(make_dataset, {"train": {"big": [BOX, BOX, BOX], "small": [BOX, BOX]}},
                  options=ValidationOptions(max_boxes_for_pairwise=2))
    skipped = _issues(res, "pairwise_check_skipped")
    assert len(skipped) == 1
    issue = skipped[0]
    assert issue.severity is Severity.INFO
    assert issue.split == "train" and issue.file.endswith("big.txt")
    assert issue.params == {"count": 3, "limit": 2}
    dup = _of(res, "duplicate_box")
    assert dup["file"].str.endswith("small.txt").all()
    assert dup["line"].tolist() == [2]


def test_pairwise_limit_counts_only_valid_boxes(make_dataset: Callable[..., Path]) -> None:
    """Invalid boxes do not count towards max_boxes_for_pairwise (2 valid + 1 invalid, limit 2 -> checked)."""
    _, res = _run(make_dataset, {"train": {"f": [BOX, BOX, "0 1.5 0.5 0.2 0.2"]}},
                  options=ValidationOptions(max_boxes_for_pairwise=2))
    assert _issues(res, "pairwise_check_skipped") == []
    assert _of(res, "duplicate_box")["line"].tolist() == [2]


# =========================================================================== dataset level


def test_unused_class_including_invalid_only(make_dataset: Callable[..., Path]) -> None:
    """Class 1 used only by an invalid box and class 2 never used are both unused."""
    _, res = _run(make_dataset, {"train": {"f": [BOX, "1 1.5 0.5 0.1 0.1"]}}, classes=["a", "b", "c"])
    unused = _issues(res, "unused_class")
    assert [(i.params["class_id"], i.params["name"]) for i in unused] == [(1, "b"), (2, "c")]
    assert all(i.severity is Severity.WARNING and i.split is None for i in unused)


def test_background_images_per_split(make_dataset: Callable[..., Path]) -> None:
    """train 2/4 empty -> 50.0 %, valid 1/3 -> 33.3 %, test none -> no issue."""
    _, res = _run(make_dataset, {
        "train": {"a": [BOX], "b": [], "c": [], "d": [BOX]},
        "valid": {"e": [], "f": [BOX], "g": [BOX]},
        "test": {"h": [BOX]},
    })
    bg = {i.split: i.params for i in _issues(res, "background_images")}
    assert bg == {"train": {"count": 2, "percent": 50.0}, "valid": {"count": 1, "percent": 33.3}}
    assert all(i.severity is Severity.INFO for i in _issues(res, "background_images"))


def test_background_whitespace_only_file(make_dataset: Callable[..., Path]) -> None:
    """A label file with only blank lines counts as background."""
    _, res = _run(make_dataset, {"train": {"a": ["", "   "], "b": [BOX]}})
    assert [i.params for i in _issues(res, "background_images")] == [{"count": 1, "percent": 50.0}]


def test_all_empty_dataset(make_dataset: Callable[..., Path]) -> None:
    """No boxes at all: empty findings with schema, empty mask, every class unused, 100 % background."""
    _, res = _run(make_dataset, {"train": {"a": [], "b": []}})
    assert res.findings.empty and len(res.valid_mask) == 0
    assert len(_issues(res, "unused_class")) == 2
    assert [i.params for i in _issues(res, "background_images")] == [{"count": 2, "percent": 100.0}]
    assert res.n_bad_lines == 0


# =========================================================================== ValidationResult


def test_format_errors_and_bad_lines(make_dataset: Callable[..., Path]) -> None:
    """n_format_errors = loader bad lines (3); n_bad_lines adds 2 invalid boxes -> 5."""
    ds, res = _run(make_dataset, {
        "train": {"a": [BOX, "0 0.5 0.5", "x 0.5 0.5 0.1 0.1", "5 0.5 0.5 0.1 0.1"]},
        "valid": {"b": ["0 nan 0.5 0.1 0.1", "0 0.5 0.5 -1 0.1"]},
    })
    assert res.n_format_errors == int(ds.files["n_bad_lines"].sum()) == 3
    assert res.n_invalid_boxes == 2
    assert res.n_bad_lines == 5


def test_format_errors_not_capped_by_issue_limit(make_dataset: Callable[..., Path]) -> None:
    """n_format_errors counts every bad line even when per-file issues are truncated."""
    _, res = _run(make_dataset, {"train": {"a": ["bad"] * 6 + [BOX]}},
                  load_options=LoadOptions(max_issues_per_file=2))
    assert res.n_format_errors == 6
    assert res.n_bad_lines == 6


def test_counts_by_code(make_dataset: Callable[..., Path]) -> None:
    """counts_by_code merges findings and dataset-level issues."""
    _, res = _run(make_dataset, {"train": {"a": [BOX, BOX, BOX, "9 0.5 0.5 0.1 0.1"], "b": []}},
                  classes=["a", "b"])
    assert res.counts_by_code() == {"duplicate_box": 2, "unknown_class_id": 1, "unused_class": 1,
                                    "background_images": 1, "images_dropped_in_training": 1}


def _assert_schema(findings: pd.DataFrame) -> None:
    assert list(findings.columns) == list(FINDING_SCHEMA)
    for column, dtype in FINDING_SCHEMA.items():
        actual = findings[column].dtype
        if dtype == "category":   # any categories; plain "category" does not compare equal in pandas 3
            assert isinstance(actual, pd.CategoricalDtype), (column, actual)
        else:
            expected = pd.api.types.pandas_dtype(dtype)
            assert actual == expected, (column, actual, expected)


def test_findings_schema_with_findings(make_dataset: Callable[..., Path]) -> None:
    """Findings columns and dtypes match FINDING_SCHEMA; related_line null for box findings."""
    _, res = _run(make_dataset, {"train": {"a": [BOX, BOX, "9 0.5 0.5 0.1 0.1"]}})
    _assert_schema(res.findings)
    box = _of(res, "unknown_class_id")
    assert box["related_line"].isna().all() and box["value"].isna().all()
    pair = _of(res, "duplicate_box")
    assert pair["related_line"].notna().all() and pair["value"].notna().all()
    assert res.findings["split"].dtype == FINDING_SCHEMA["split"]


def test_findings_schema_without_findings(make_dataset: Callable[..., Path]) -> None:
    """Empty findings still have every FINDING_SCHEMA column with the right dtype."""
    _, res = _run(make_dataset, {"train": {"a": ["0 0.2 0.2 0.1 0.1", "1 0.8 0.8 0.1 0.1"]}})
    assert res.findings.empty
    _assert_schema(res.findings)
    assert res.counts_by_code() == {}


def test_findings_sorted_by_file_and_line(make_dataset: Callable[..., Path]) -> None:
    """Findings are ordered by file_id, then line."""
    _, res = _run(make_dataset, {"train": {"a": [BOX, BOX, "9 0.5 0.5 0.1 0.1"], "b": ["9 0.5 0.5 0.1 0.1", BOX, BOX]}})
    keys = list(zip(res.findings["file_id"], res.findings["line"]))
    assert keys == sorted(keys)


# =========================================================================== i18n


def _kitchen_sink(make_dataset: Callable[..., Path]) -> tuple[object, ValidationResult]:
    """A dataset triggering every validation code (max_boxes_for_pairwise=3)."""
    return _run(make_dataset, {"train": {
        "f1": ["5 0.5 0.5 0.1 0.1", "0 1.5 0.5 0.1 0.1", "0 0.5 0.5 0 0.1", "0 0.5 0.5 1.5 0.1",
               "0 0.05 0.5 0.2 0.2"],
        "f2": ["0 0.5 0.5 0.2 0.2", "0 0.5 0.5 0.2 0.2", "0 0.51 0.5 0.2 0.2"],
        "f3": ["0 0.3 0.3 0.2 0.2", "1 0.3 0.3 0.2 0.2"],
        "f4": [BOX] * 4,
        "f5": [],
    }}, classes=["a", "b", "c"], options=ValidationOptions(max_boxes_for_pairwise=3))


def test_kitchen_sink_produces_all_codes(make_dataset: Callable[..., Path]) -> None:
    """The i18n fixture really covers every code validation can emit."""
    _, res = _kitchen_sink(make_dataset)
    assert set(res.counts_by_code()) == ALL_CODES


@pytest.mark.parametrize("language", ["tr", "en"])
def test_every_code_translates(make_dataset: Callable[..., Path], language: str) -> None:
    """issue.<code> exists for every emitted code and formats with finding columns / issue params."""
    _, res = _kitchen_sink(make_dataset)
    catalog = load_catalog(language)
    translator = Translator(language)
    seen: set[str] = set()
    for row in res.findings.itertuples(index=False):
        code = str(row.code)
        key = f"issue.{code}"
        assert key in catalog, key
        params = {"related_line": row.related_line, "value": row.value, "class_id": row.class_id}
        strict = catalog[key].format(**params)     # raises on missing/ill-typed placeholders
        assert translator.t(key, **params) == strict
        assert "{" not in strict
        seen.add(code)
    for issue in res.issues:
        key = issue.message_key
        assert key in catalog, key
        strict = catalog[key].format(**issue.params)
        assert translator.t(key, **issue.params) == strict
        assert "{" not in strict
        seen.add(issue.code)
    assert seen == ALL_CODES
