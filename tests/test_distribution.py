"""Tests for searchingtih.core.distribution.analyze_distribution on small hand-built datasets.

Every expected value below is derived by hand from the tiny label sets defined in this module.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from searchingtih.core.distribution import (
    TOTAL,
    DistributionResult,
    ImbalanceStat,
    SplitTest,
    analyze_distribution,
)
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.loader import load_dataset
from searchingtih.core.options import DistributionOptions
from searchingtih.core.validation import validate_dataset
from tests.fixtures.synthetic import DatasetSpec, box_line

CLASSES = ["a", "b", "c", "d"]


def B(class_id: int, slot: int = 0) -> str:
    """Valid, non-overlapping box of ``class_id`` (``slot`` moves it horizontally)."""
    return box_line(class_id, 0.1 + 0.15 * slot, 0.5, 0.05, 0.05)


def _analyze(make_dataset: Callable[..., Path], splits: dict[str, dict[str, list[str]]],
             classes: list[str] | None = None, options: DistributionOptions | None = None,
             class_source: str = "classes_txt", name: str = "ds") -> tuple[object, DistributionResult]:
    spec = DatasetSpec(CLASSES if classes is None else classes, splits, class_source=class_source)
    dataset = load_dataset(make_dataset(spec, name))
    validation = validate_dataset(dataset)
    return dataset, analyze_distribution(dataset, validation, options)


# Main hand-computed dataset (4 classes, class 3 "d" never used):
#   train/t1: 0,0,0          (three class-0 boxes in one image)
#   train/t2: 0,1
#   train/t3: (empty)
#   train/t4: 1 + three invalid boxes (unknown id 7, center out of range, zero width)
#   val/v1:   1,2
#   val/v2:   (empty)
#   test/s1:  2
MAIN = {
    "train": {
        "t1": [B(0, 0), B(0, 2), B(0, 4)],
        "t2": [B(0, 0), B(1, 3)],
        "t3": [],
        "t4": [B(1, 0), "7 0.5 0.5 0.1 0.1", "2 1.5 0.5 0.1 0.1", "2 0.5 0.5 0 0.1"],
    },
    "val": {"v1": [B(1, 0), B(2, 3)], "v2": []},
    "test": {"s1": [B(2, 0)]},
}


@pytest.fixture
def main(make_dataset: Callable[..., Path]) -> tuple[object, DistributionResult]:
    return _analyze(make_dataset, MAIN)


# ---------------------------------------------------------------------------- class tables

def test_class_boxes_counts_valid_boxes_per_split_and_total(main) -> None:
    """class_boxes: split columns + 'all', all classes incl. unused (0 row), invalid boxes excluded."""
    dataset, result = main
    assert len(dataset.boxes) == 12  # 9 valid + 3 invalid parsed boxes
    expected = pd.DataFrame(
        {"train": [4, 2, 0, 0], "valid": [0, 1, 1, 0], "test": [0, 0, 1, 0], TOTAL: [4, 3, 2, 0]},
        index=pd.RangeIndex(4, name="class_id"),
    )
    pd.testing.assert_frame_equal(result.class_boxes, expected, check_dtype=False)
    assert list(result.class_boxes.columns) == ["train", "valid", "test", TOTAL]


def test_class_images_counts_each_image_once_per_class(main) -> None:
    """class_images: three class-0 boxes in t1 count as one image; unused class row is 0."""
    _, result = main
    expected = pd.DataFrame(
        {"train": [2, 2, 0, 0], "valid": [0, 1, 1, 0], "test": [0, 0, 1, 0], TOTAL: [2, 3, 2, 0]},
        index=pd.RangeIndex(4, name="class_id"),
    )
    pd.testing.assert_frame_equal(result.class_images, expected, check_dtype=False)


def test_invalid_boxes_do_not_create_class_counts(make_dataset) -> None:
    """A file whose only boxes are invalid contributes no class counts and no boxes."""
    _, result = _analyze(make_dataset, {
        "train": {"x": ["1 0.5 0.5 -0.2 0.1", "0 0.5 1.2 0.1 0.1", "9 0.5 0.5 0.1 0.1"], "y": [B(0)]},
        "valid": {"v": [B(0)]},
    }, classes=["a", "b"])
    assert result.class_boxes[TOTAL].tolist() == [2, 0]
    assert result.split_summary.loc["train", "boxes"] == 1
    assert result.split_summary.loc["train", "background_files"] == 0  # x has lines, not background
    # x has 0 valid boxes and is counted in the 0-bin of the histogram
    assert result.boxes_per_image_hist.loc[0, "train"] == 1


# ---------------------------------------------------------------------------- imbalance

def test_imbalance_per_split_and_total(main) -> None:
    """imbalance: max/min over classes with objects, ratio, zero classes counted separately."""
    _, result = main
    assert set(result.imbalance) == {"train", "valid", "test", TOTAL}
    assert result.imbalance["train"] == ImbalanceStat(0, 4, 1, 2, 2.0, 2)
    assert result.imbalance["test"] == ImbalanceStat(2, 1, 2, 1, 1.0, 3)
    assert result.imbalance[TOTAL] == ImbalanceStat(0, 4, 2, 2, 2.0, 1)


def test_imbalance_tie_picks_first_class_id(main) -> None:
    """imbalance: with equal counts (valid: class 1 = class 2 = 1) the lowest id wins both ends."""
    _, result = main
    assert result.imbalance["valid"] == ImbalanceStat(1, 1, 1, 1, 1.0, 2)


def test_imbalance_none_without_boxes(make_dataset) -> None:
    """imbalance: a split (and the total) with no valid boxes yields None."""
    _, result = _analyze(make_dataset, {
        "train": {"a": [], "b": ["0 0.5 0.5 0 0"]},  # only an invalid box
        "valid": {"v": []},
    }, classes=["a", "b"])
    assert result.imbalance == {"train": None, "valid": None, TOTAL: None}


# ---------------------------------------------------------------------------- split summary

def test_split_summary(main) -> None:
    """split_summary: files incl. empty, background files, valid boxes, percentages sum to 100."""
    _, result = main
    s = result.split_summary
    assert list(s.index) == ["train", "valid", "test"]
    assert s["files"].tolist() == [4, 2, 1]
    assert s["background_files"].tolist() == [1, 1, 0]
    assert s["boxes"].tolist() == [6, 2, 1]
    assert s["file_pct"].tolist() == pytest.approx([400 / 7, 200 / 7, 100 / 7])
    assert s["box_pct"].tolist() == pytest.approx([600 / 9, 200 / 9, 100 / 9])
    assert s["file_pct"].sum() == pytest.approx(100.0)
    assert s["box_pct"].sum() == pytest.approx(100.0)


def test_split_summary_without_boxes_has_zero_box_pct(make_dataset) -> None:
    """split_summary: no boxes anywhere → box_pct is 0 (no division by zero), files still counted."""
    _, result = _analyze(make_dataset, {"train": {"a": [], "b": []}, "valid": {"v": []}}, classes=["a"])
    s = result.split_summary
    assert s["files"].tolist() == [2, 1]
    assert s["background_files"].tolist() == [2, 1]
    assert s["boxes"].tolist() == [0, 0]
    assert s["box_pct"].tolist() == [0.0, 0.0]
    assert s["file_pct"].sum() == pytest.approx(100.0)


# ---------------------------------------------------------------------------- consistency

def _row(consistency: pd.DataFrame, split: str, class_id: int) -> pd.Series:
    rows = consistency[(consistency["split"] == split) & (consistency["class_id"] == class_id)]
    assert len(rows) == 1, f"expected one row for {split}/{class_id}, got {len(rows)}"
    return rows.iloc[0]


def test_consistency_rows_missing_and_flagged(main) -> None:
    """consistency: train shares 66.7/33.3/0; rows only for classes present in train or split."""
    _, result = main
    c = result.consistency
    # class 3 is absent everywhere → no rows; valid: classes 0,1,2; test: classes 0,1,2
    assert sorted(zip(c["split"], c["class_id"])) == sorted(
        [("valid", 0), ("valid", 1), ("valid", 2), ("test", 0), ("test", 1), ("test", 2)])

    v0 = _row(c, "valid", 0)  # train 4 (66.7 %), valid 0 → missing (not also flagged)
    assert (v0["train_count"], v0["split_count"]) == (4, 0)
    assert v0["train_share"] == pytest.approx(200 / 3)
    assert v0["ratio"] == pytest.approx(0.0)
    assert bool(v0["missing"]) and not bool(v0["flagged"]) and not bool(v0["absent_in_train"])

    v1 = _row(c, "valid", 1)  # 33.3 % → 50 %: ratio 1.5 < 2 → not flagged
    assert v1["ratio"] == pytest.approx(1.5)
    assert v1["diff_pp"] == pytest.approx(50 - 100 / 3)
    assert not bool(v1["missing"]) and not bool(v1["flagged"])

    v2 = _row(c, "valid", 2)  # absent in train, 50 % in valid → ratio inf, absent_in_train
    assert math.isinf(v2["ratio"])
    assert not bool(v2["missing"]) and bool(v2["absent_in_train"]) and not bool(v2["flagged"])

    t1 = _row(c, "test", 1)  # train 2, test 0 → missing
    assert bool(t1["missing"]) and not bool(t1["flagged"])
    t2 = _row(c, "test", 2)  # not in train → absent_in_train
    assert t2["split_share"] == pytest.approx(100.0)
    assert not bool(t2["missing"]) and bool(t2["absent_in_train"]) and not bool(t2["flagged"])


def test_consistency_ratio_threshold_option(make_dataset) -> None:
    """consistency_ratio=1.4 flags valid/class 1 (ratio 1.5, diff 16.7 pp ≥ 1 pp)."""
    _, result = _analyze(make_dataset, MAIN, options=DistributionOptions(consistency_ratio=1.4, min_split_count=0))
    assert bool(_row(result.consistency, "valid", 1)["flagged"])


def test_consistency_requires_both_ratio_and_pp(make_dataset) -> None:
    """Ratio outside 1.4× but diff 16.7 pp < min_share_diff_pp=20 → not flagged (both must hold)."""
    options = DistributionOptions(consistency_ratio=1.4, min_share_diff_pp=20.0, min_split_count=0)
    _, result = _analyze(make_dataset, MAIN, options=options)
    assert not bool(_row(result.consistency, "valid", 1)["flagged"])
    # class 0 (train only) is reported as missing, never double-reported as flagged
    assert bool(_row(result.consistency, "valid", 0)["missing"])


def test_consistency_pp_threshold_blocks_large_ratio_small_diff(make_dataset) -> None:
    """A rare class with 3× share but only ~0.7 pp difference is not flagged with the 1 pp default.

    train: class 0 × 299, class 1 × 1 → class 1 share 1/300 = 0.333 %;
    valid: class 0 × 99, class 1 × 1 → 1 %. Ratio 3 > 2 but diff 0.667 pp < 1 pp.
    """
    train = {f"t{i}": [B(0, j) for j in range(5)] for i in range(59)}  # 295 boxes
    train["t_last"] = [B(0, 0), B(0, 1), B(0, 2), B(0, 3), B(1, 5)]  # 4 + 1
    valid = {f"v{i}": [B(0, j) for j in range(5)] for i in range(19)}  # 95
    valid["v_last"] = [B(0, 0), B(0, 1), B(0, 2), B(0, 3), B(1, 5)]
    _, result = _analyze(make_dataset, {"train": train, "valid": valid}, classes=["a", "b"])
    row = _row(result.consistency, "valid", 1)
    assert row["ratio"] == pytest.approx(3.0)
    assert row["diff_pp"] == pytest.approx(1.0 - 1 / 3)
    assert not bool(row["flagged"])
    flagged = _analyze(make_dataset, {"train": train, "valid": valid}, classes=["a", "b"],
                       options=DistributionOptions(min_share_diff_pp=0.5, min_split_count=0), name="ds2")[1]
    assert bool(_row(flagged.consistency, "valid", 1)["flagged"])


def test_consistency_empty_without_train(make_dataset) -> None:
    """consistency and split_tests are empty when there is no train split."""
    _, result = _analyze(make_dataset, {"valid": {"v": [B(0), B(1, 2)]}, "test": {"s": [B(1)]}},
                         classes=["a", "b"])
    assert result.consistency.empty
    assert "class_id" in result.consistency.columns and "flagged" in result.consistency.columns
    assert result.split_tests == {}


def test_consistency_empty_with_only_train(make_dataset) -> None:
    """consistency and split_tests are empty when train is the only split."""
    _, result = _analyze(make_dataset, {"train": {"t": [B(0), B(1, 2)]}}, classes=["a", "b"])
    assert result.consistency.empty
    assert result.split_tests == {}
    assert list(result.class_boxes.columns) == ["train", TOTAL]


def test_consistency_empty_eval_split_marks_all_missing(make_dataset) -> None:
    """A valid split with only background files: every train class is missing (not flagged)."""
    _, result = _analyze(make_dataset, {"train": {"t": [B(0), B(1, 2)]}, "valid": {"v": []}},
                         classes=["a", "b"])
    c = result.consistency
    assert len(c) == 2
    assert c["missing"].all() and not c["flagged"].any()


def test_distribution_options_validation() -> None:
    """DistributionOptions rejects ratio ≤ 1, out-of-range pp and non-positive class limits."""
    for kwargs in ({"consistency_ratio": 1.0}, {"consistency_ratio": float("nan")},
                   {"min_share_diff_pp": -1.0}, {"min_share_diff_pp": 101.0},
                   {"max_cooccurrence_classes": 0}, {"max_cooccurrence_classes": True}):
        with pytest.raises(SearchingtihError):
            DistributionOptions(**kwargs)


# ---------------------------------------------------------------------------- split tests

def test_split_test_identical_distribution(make_dataset) -> None:
    """Same proportions (train 2:2, valid 1:1) → chi2 0, p 1, Cramér's V 0, JS 0, dof 1."""
    _, result = _analyze(make_dataset, {
        "train": {"t1": [B(0), B(1, 2)], "t2": [B(0), B(1, 2)]},
        "valid": {"v1": [B(0), B(1, 2)]},
    }, classes=["a", "b"])
    test = result.split_tests["valid"]
    assert isinstance(test, SplitTest) and test.split == "valid"
    assert test.chi2 == pytest.approx(0.0, abs=1e-12)
    assert test.p_value == pytest.approx(1.0)
    assert test.dof == 1
    assert test.cramers_v == pytest.approx(0.0, abs=1e-9)
    assert test.js_distance == pytest.approx(0.0, abs=1e-6)


def test_split_test_disjoint_distribution(make_dataset) -> None:
    """Disjoint classes (train only 0, valid only 1, 2 boxes each) → chi2 = N = 4, V = 1, JS = 1."""
    _, result = _analyze(make_dataset, {
        "train": {"t": [B(0), B(0, 2)]},
        "valid": {"v": [B(1), B(1, 2)]},
    }, classes=["a", "b"])
    test = result.split_tests["valid"]
    assert test.chi2 == pytest.approx(4.0)
    assert test.cramers_v == pytest.approx(1.0)
    assert test.js_distance == pytest.approx(1.0)
    assert test.dof == 1


def test_split_test_hand_computed_values(make_dataset) -> None:
    """train [3,1] vs valid [1,3]: expected 2 per cell → chi2 2, V 0.5, p erfc(1), JS sqrt(JSD)."""
    _, result = _analyze(make_dataset, {
        "train": {"t": [B(0, 0), B(0, 1), B(0, 2), B(1, 3)]},
        "valid": {"v": [B(1, 0), B(1, 1), B(1, 2), B(0, 3)]},
    }, classes=["a", "b"])
    test = result.split_tests["valid"]
    assert test.chi2 == pytest.approx(2.0)
    assert test.cramers_v == pytest.approx(0.5)
    assert test.p_value == pytest.approx(math.erfc(1.0))
    jsd = 0.75 * math.log2(1.5) + 0.25 * math.log2(0.5)
    assert test.js_distance == pytest.approx(math.sqrt(jsd))


def test_split_test_absent_for_single_class(make_dataset) -> None:
    """Only one class present in train ∪ valid → test undefined → no 'valid' key."""
    _, result = _analyze(make_dataset, {
        "train": {"t": [B(0), B(0, 2)]},
        "valid": {"v": [B(0)]},
    }, classes=["a", "b"])
    assert "valid" not in result.split_tests


def test_split_test_absent_for_empty_split(main, make_dataset) -> None:
    """An evaluation split without valid boxes has no test entry; other splits still do."""
    _, result = _analyze(make_dataset, {
        "train": {"t": [B(0), B(1, 2)]},
        "valid": {"v": []},
        "test": {"s": [B(0), B(1, 2)]},
    }, classes=["a", "b"])
    assert "valid" not in result.split_tests
    assert "test" in result.split_tests
    # main dataset: valid [0,1,1] and test [0,0,1] vs train [4,2,0] are both computable
    _, main_result = main
    assert set(main_result.split_tests) == {"valid", "test"}
    assert main_result.split_tests["valid"].dof == 2  # 3 classes with any objects → 2 dof


# ---------------------------------------------------------------------------- boxes per image

def test_boxes_per_image_stats(main) -> None:
    """boxes_per_image: train counts [3,2,0,1] (invalid boxes ignored, empty file = 0)."""
    _, result = main
    s = result.boxes_per_image
    assert list(s.index) == ["train", "valid", "test"]
    train = s.loc["train"]
    assert train["mean"] == pytest.approx(1.5)
    assert train["median"] == pytest.approx(1.5)
    assert train["std"] == pytest.approx(math.sqrt(1.25))
    assert train["min"] == 0 and train["max"] == 3
    assert train["p95"] == pytest.approx(np.percentile([3, 2, 0, 1], 95))
    assert s.loc["valid", "mean"] == pytest.approx(1.0)
    assert s.loc["valid", "min"] == 0 and s.loc["valid", "max"] == 2
    assert s.loc["test", "mean"] == pytest.approx(1.0) and s.loc["test", "std"] == pytest.approx(0.0)


def test_boxes_per_image_hist(main) -> None:
    """hist: rows = box count, columns = splits; empty images in row 0; sums = file counts."""
    _, result = main
    h = result.boxes_per_image_hist
    assert list(h.columns) == ["train", "valid", "test"]
    assert list(h.index) == [0, 1, 2, 3]
    assert h["train"].tolist() == [1, 1, 1, 1]
    assert h["valid"].tolist() == [1, 0, 1, 0]
    assert h["test"].tolist() == [0, 1, 0, 0]
    assert h.sum().tolist() == result.split_summary["files"].tolist()


def test_boxes_per_image_all_empty(make_dataset) -> None:
    """All files empty → hist has only row 0 with every file; stats are all zeros."""
    _, result = _analyze(make_dataset, {"train": {"a": [], "b": []}, "valid": {"v": []}}, classes=["a"])
    h = result.boxes_per_image_hist
    assert list(h.index) == [0]
    assert h.loc[0].tolist() == [2, 1]
    assert result.boxes_per_image.loc["train", "max"] == 0


# ---------------------------------------------------------------------------- co-occurrence

def test_cooccurrence_matrix(main) -> None:
    """cooccurrence: classes 0,1,2 (unused 3 omitted), symmetric, diagonal = class_images['all']."""
    _, result = main
    expected = np.array([[2, 1, 0], [1, 3, 1], [0, 1, 2]])
    m = result.cooccurrence
    assert list(m.index) == [0, 1, 2] and list(m.columns) == [0, 1, 2]
    np.testing.assert_array_equal(m.to_numpy(), expected)
    np.testing.assert_array_equal(m.to_numpy(), m.to_numpy().T)
    np.testing.assert_array_equal(np.diag(m.to_numpy()), result.class_images.loc[[0, 1, 2], TOTAL].to_numpy())


def test_cooccurrence_limit_selects_most_frequent(make_dataset) -> None:
    """max_cooccurrence_classes=1 keeps only class 1 (in 3 images); =2 keeps classes 0 and 1."""
    _, one = _analyze(make_dataset, MAIN, options=DistributionOptions(max_cooccurrence_classes=1))
    assert list(one.cooccurrence.index) == [1]
    assert one.cooccurrence.loc[1, 1] == 3

    data = {"train": {"a": [B(2), B(0, 2)], "b": [B(2)], "c": [B(2), B(1, 2)], "d": [B(0)]},
            "valid": {"v": [B(3)]}}
    # class_images all: class 2 → 3, class 0 → 2, class 1 → 1, class 3 → 1
    _, two = _analyze(make_dataset, data, options=DistributionOptions(max_cooccurrence_classes=2), name="ds2")
    assert list(two.cooccurrence.index) == [0, 2]
    np.testing.assert_array_equal(two.cooccurrence.to_numpy(), [[2, 1], [1, 3]])


def test_cooccurrence_empty_without_boxes(make_dataset) -> None:
    """No valid boxes → empty co-occurrence frame."""
    _, result = _analyze(make_dataset, {"train": {"a": ["0 2 2 0.1 0.1"]}, "valid": {"v": []}},
                         classes=["a"])
    assert result.cooccurrence.empty


# ---------------------------------------------------------------------------- edge cases

def test_no_test_split(make_dataset) -> None:
    """Missing test split: no 'test' column/row/key anywhere."""
    _, result = _analyze(make_dataset, {"train": {"t": [B(0), B(1, 2)]}, "valid": {"v": [B(1)]}},
                         classes=["a", "b"])
    assert list(result.class_boxes.columns) == ["train", "valid", TOTAL]
    assert list(result.split_summary.index) == ["train", "valid"]
    assert set(result.imbalance) == {"train", "valid", TOTAL}
    assert set(result.consistency["split"]) == {"valid"}
    assert list(result.boxes_per_image_hist.columns) == ["train", "valid"]


def test_no_valid_split(make_dataset) -> None:
    """Missing valid split: test is still compared against train."""
    _, result = _analyze(make_dataset, {"train": {"t": [B(0), B(1, 2)]}, "test": {"s": [B(0), B(0, 2)]}},
                         classes=["a", "b"])
    assert list(result.class_boxes.columns) == ["train", "test", TOTAL]
    assert set(result.consistency["split"]) == {"test"}
    assert set(result.split_tests) == {"test"}
    assert bool(_row(result.consistency, "test", 1)["missing"])


@pytest.mark.parametrize("alias", ["val", "valid", "validation"])
def test_valid_aliases_map_to_valid_column(make_dataset, alias: str) -> None:
    """val / valid / validation folders all appear as the canonical 'valid' column."""
    _, result = _analyze(make_dataset, {"train": {"t": [B(0)]}, alias: {"v": [B(0)]}}, classes=["a"])
    assert list(result.class_boxes.columns) == ["train", "valid", TOTAL]
    assert result.class_boxes.loc[0, "valid"] == 1


def test_no_classes(make_dataset) -> None:
    """num_classes 0 (no class files, only empty labels): empty class tables, no crash."""
    dataset, result = _analyze(make_dataset, {"train": {"a": [], "b": []}, "valid": {"v": []}},
                               classes=[], class_source="none")
    assert dataset.num_classes == 0
    assert len(result.class_boxes) == 0 and len(result.class_images) == 0
    assert list(result.class_boxes.columns) == ["train", "valid", TOTAL]
    assert all(v is None for v in result.imbalance.values())
    assert result.consistency.empty
    assert result.split_tests == {}
    assert result.cooccurrence.empty
    assert result.split_summary["files"].tolist() == [2, 1]
    assert result.boxes_per_image_hist.loc[0].tolist() == [2, 1]


def test_ultralytics_layout(make_dataset) -> None:
    """type_first layout (labels/train, labels/val) yields the same tables as split_first."""
    spec = DatasetSpec(CLASSES, MAIN, layout="type_first")
    dataset = load_dataset(make_dataset(spec, "ul"))
    result = analyze_distribution(dataset, validate_dataset(dataset))
    assert result.class_boxes[TOTAL].tolist() == [4, 3, 2, 0]
    assert result.split_summary["files"].tolist() == [4, 2, 1]


def test_input_not_modified(main) -> None:
    """analyze_distribution does not mutate dataset.boxes / dataset.files."""
    dataset, _ = main
    boxes_before, files_before = dataset.boxes.copy(), dataset.files.copy()
    analyze_distribution(dataset, validate_dataset(dataset))
    pd.testing.assert_frame_equal(dataset.boxes, boxes_before)
    pd.testing.assert_frame_equal(dataset.files, files_before)


def test_split_folder_without_label_files(make_dataset) -> None:
    """A valid folder with no label files: 0 files/boxes, NaN stats, 0 hist column, no split test."""
    _, result = _analyze(make_dataset, {"train": {"t": [B(0), B(1, 2)]}, "valid": {}}, classes=["a", "b"])
    if "valid" not in result.split_summary.index:
        pytest.skip("loader drops split folders without label files")
    assert result.split_summary.loc["valid", "files"] == 0
    assert result.split_summary.loc["valid", "boxes"] == 0
    assert result.boxes_per_image.loc["valid"].isna().all()
    assert result.boxes_per_image_hist["valid"].sum() == 0
    assert "valid" not in result.split_tests
    assert result.imbalance["valid"] is None


def test_min_split_count_suppresses_single_object_noise(make_dataset) -> None:
    """One object in a tiny valid split does not flag a class (observed and expected < 5)."""
    train = {f"t{i}": [B(0, j % 5) for j in range(9)] + [B(1)] for i in range(10)}  # 90 / 10
    valid = {"v": [B(0, j % 5) for j in range(4)] + [B(1)]}                          # 4 / 1
    _, result = _analyze(make_dataset, {"train": train, "valid": valid}, classes=["a", "b"])
    assert not bool(_row(result.consistency, "valid", 1)["flagged"])


def test_rare_class_absent_in_train_always_reported(make_dataset) -> None:
    """A class only in valid is absent_in_train even when its share is far below 1 pp."""
    train = {f"t{i}": [B(0, j % 5) for j in range(10)] for i in range(10)}
    valid = {f"v{i}": [B(0, j % 5) for j in range(10)] for i in range(20)}
    valid["rare"] = [B(1)]
    _, result = _analyze(make_dataset, {"train": train, "valid": valid}, classes=["a", "b"])
    row = _row(result.consistency, "valid", 1)
    assert bool(row["absent_in_train"]) and row["split_share"] < 1.0


def test_split_test_significance_needs_p_and_js(make_dataset) -> None:
    """Identical proportions are never significant; a strong shift is, with a JS level band."""
    same = {"train": {"t": [B(0), B(1, 1)] * 20}, "valid": {"v": [B(0), B(1, 1)] * 20}}
    _, r1 = _analyze(make_dataset, same, classes=["a", "b"])
    assert not r1.split_tests["valid"].significant and r1.split_tests["valid"].level == "none"
    shifted = {"train": {"t": [B(0)] * 90 + [B(1, 1)] * 10}, "valid": {"v": [B(0)] * 10 + [B(1, 1)] * 90}}
    _, r2 = _analyze(make_dataset, shifted, classes=["a", "b"], name="ds2")
    test = r2.split_tests["valid"]
    assert test.significant and test.level == "large" and 0.0 <= test.low_expected_frac <= 1.0
