"""Regression tests for findings of the module-2 correctness / error-handling reviews."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from searchingtih.core import LoadOptions, SearchingtihError, load_dataset
from searchingtih.core.boxmath import count_group_pairs, group_pairs, paired_iou
from searchingtih.core.options import DistributionOptions, ValidationOptions
from searchingtih.core.validation import validate_dataset
from searchingtih.i18n import Translator
from tests.fixtures.synthetic import DatasetSpec

BOX = "0 0.5 0.5 0.2 0.2"


def _validate(make_dataset: Callable[..., Path], files: dict[str, list[str]], **kwargs):
    ds = load_dataset(make_dataset(DatasetSpec(["a", "b"], {"train": files})), LoadOptions(check_image_names=False))
    return ds, validate_dataset(ds, **kwargs)


# --- options validation -------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"near_duplicate_iou": 0}, {"near_duplicate_iou": -0.5}, {"near_duplicate_iou": 1.5},
    {"near_duplicate_iou": math.nan}, {"near_duplicate_iou": "0.9"}, {"exact_tolerance": -1},
    {"edge_tolerance": math.nan}, {"edge_tolerance": -0.5}, {"max_boxes_for_pairwise": 1},
    {"max_boxes_for_pairwise": 2.5}, {"max_boxes_for_pairwise": None}, {"max_boxes_for_pairwise": 50_000},
    {"max_boxes_for_pairwise": True},
])
def test_invalid_validation_options_rejected(kwargs: dict) -> None:
    """Wrong types and out-of-range values raise invalid_option instead of misbehaving."""
    with pytest.raises(SearchingtihError) as exc:
        ValidationOptions(**kwargs)
    assert exc.value.code == "invalid_option"
    assert exc.value.params["name"] == next(iter(kwargs))


@pytest.mark.parametrize("factory", [
    lambda: LoadOptions(max_class_id=0), lambda: LoadOptions(check_image_names="yes"),
    lambda: DistributionOptions(consistency_ratio=1.0), lambda: DistributionOptions(min_share_diff_pp=-1),
])
def test_invalid_other_options_rejected(factory: Callable[[], object]) -> None:
    """LoadOptions and DistributionOptions validate themselves too."""
    with pytest.raises(SearchingtihError):
        factory()


def test_valid_option_edges_accepted() -> None:
    """Boundary values that make sense are accepted."""
    ValidationOptions(near_duplicate_iou=1.0, exact_tolerance=0.0, edge_tolerance=0.0, max_boxes_for_pairwise=2)


def test_invalid_option_message_translates() -> None:
    """The invalid_option error has a translation in both languages."""
    for lang in ("tr", "en"):
        assert "near_duplicate_iou" in Translator(lang).t("error.invalid_option", name="near_duplicate_iou", value="0")


# --- boxmath --------------------------------------------------------------------------------

def test_iou_is_clipped_to_unit_interval() -> None:
    """Identical boxes give IoU in [1 - 1e-12, 1]; floating-point error never exceeds 1."""
    rng = np.random.default_rng(0)
    boxes = rng.uniform(0.01, 0.99, size=(5000, 4))
    iou = paired_iou(boxes, boxes.copy())
    assert iou.max() <= 1.0 and iou.min() >= 1.0 - 1e-12


def test_iou_extreme_values_no_warnings() -> None:
    """Huge finite or non-finite inputs give 0 without RuntimeWarnings."""
    a = np.array([[1e308, 1e308, 1.7e308, 1.7e308], [np.nan, 0.5, 0.1, 0.1], [0.5, 0.5, np.inf, 0.1]])
    with np.errstate(all="raise"):
        assert paired_iou(a, a.copy()).tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("chunk", [1, 5, 100, 10_000])
def test_large_group_is_chunked_and_complete(chunk: int) -> None:
    """A single big group is split into bounded row blocks and still yields every pair once."""
    gids = np.zeros(60, dtype=np.int64)
    pairs: list[tuple[int, int]] = []
    for left, right in group_pairs(gids, max_group_size=100, max_pairs_per_chunk=chunk):
        assert left.size <= max(chunk, 59)  # at most one full row when chunk < row length
        assert np.all(left < right)
        pairs += list(zip(left.tolist(), right.tolist()))
    assert sorted(pairs) == list(itertools.combinations(range(60), 2))
    assert count_group_pairs(gids, 100) == len(pairs)


# --- validation -----------------------------------------------------------------------------

def test_exact_duplicate_not_also_near_duplicate(make_dataset: Callable[..., Path]) -> None:
    """Tolerance chain A, A+0.9e-6, A+1.8e-6: line 3 is reported once, as duplicate_box."""
    lines = [BOX, "0 0.5000009 0.5 0.2 0.2", "0 0.5000018 0.5 0.2 0.2"]
    _, res = _validate(make_dataset, {"f": lines})
    per_line = res.findings.groupby("line")["code"].apply(lambda s: sorted(map(str, s))).to_dict()
    assert per_line == {2: ["duplicate_box"], 3: ["duplicate_box"]}


def test_dropped_images_mirror_trainer(make_dataset: Callable[..., Path]) -> None:
    """Images with malformed lines or trainer-rejected boxes are counted; zero-size boxes are not."""
    files = {
        "ok": [BOX],
        "zero": ["0 0.5 0.5 0 0.1"],          # zero size: invalid here but accepted by Ultralytics
        "neg": ["0 0.5 0.5 -0.1 0.1", BOX],    # negative size → whole image dropped
        "big": ["0 0.5 0.5 1.2 0.1"],          # > 1 → dropped
        "cls": ["7 0.5 0.5 0.1 0.1"],          # unknown class → dropped
        "fmt": [BOX, "0 0.5 0.5"],             # malformed line → dropped
    }
    ds, res = _validate(make_dataset, files)
    dropped = set(ds.files.loc[ds.files["file_id"].isin(res.dropped_file_ids), "key"])
    assert dropped == {"neg", "big", "cls", "fmt"}
    issue = next(i for i in res.issues if i.code == "images_dropped_in_training")
    assert issue.params["count"] == 4 and issue.params["percent"] == pytest.approx(100 * 4 / 6)


def test_skipped_pairwise_count_uses_valid_boxes(make_dataset: Callable[..., Path]) -> None:
    """The message count equals the number of valid boxes the limit was compared with."""
    lines = [f"0 0.{i + 10} 0.5 0.01 0.01" for i in range(5)] + ["0 1.5 0.5 0.1 0.1"]
    _, res = _validate(make_dataset, {"f": lines}, options=ValidationOptions(max_boxes_for_pairwise=4))
    issue = next(i for i in res.issues if i.code == "pairwise_check_skipped")
    assert issue.params == {"count": 5, "limit": 4}


def test_progress_and_cancel(make_dataset: Callable[..., Path]) -> None:
    """Progress ends at (total, total) pairs; should_cancel aborts with 'cancelled'."""
    files = {f"f{i}": [BOX] * 4 for i in range(3)}  # 3 files × 6 pairs
    calls: list[tuple[int, int]] = []
    _validate(make_dataset, files, progress=lambda d, t: calls.append((d, t)))
    assert calls and calls[-1] == (18, 18)
    with pytest.raises(SearchingtihError) as exc:
        _validate(make_dataset, files, should_cancel=lambda: True)
    assert exc.value.code == "cancelled"


def test_translator_survives_none_value() -> None:
    """A None IoU in a pair template returns the raw template instead of raising TypeError."""
    assert "{value:.2f}" in Translator("tr").t("issue.near_duplicate_box", related_line=1, value=None)
