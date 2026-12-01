"""Tests for searchingtih.core.algorithms.features (label-only feature matrices)."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from searchingtih.core.algorithms import AlgorithmContext
from searchingtih.core.algorithms.features import (
    box_outlier_features,
    box_shape_features,
    image_features,
    standardize,
)
from searchingtih.core.loader import load_dataset
from searchingtih.core.validation import validate_dataset
from tests.fixtures.synthetic import DatasetSpec, box_line


def _ctx(make_dataset: Callable[..., Path], splits: dict, classes: list[str] | None = None) -> AlgorithmContext:
    dataset = load_dataset(make_dataset(DatasetSpec(classes or ["a", "b", "c"], splits)))
    return AlgorithmContext(dataset, validate_dataset(dataset))


def test_standardize_constant_column_is_zero_not_nan() -> None:
    """A constant column becomes 0; other columns get mean 0 / std 1."""
    m = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    z = standardize(m)
    assert not np.isnan(z).any()
    assert (z[:, 1] == 0).all()
    assert z[:, 0].mean() == pytest.approx(0) and z[:, 0].std() == pytest.approx(1)
    assert z[:, 0].tolist() == pytest.approx([-math.sqrt(1.5), 0.0, math.sqrt(1.5)])


def test_standardize_single_row() -> None:
    """One row -> all zeros, no NaN."""
    assert standardize(np.array([[2.0, 3.0]])).tolist() == [[0.0, 0.0]]


def test_box_shape_features_hand_values() -> None:
    """[log w_px, log h_px, log aspect] for a 64x32 box."""
    f = box_shape_features(pd.DataFrame({"w_px": [64.0], "h_px": [32.0]}))
    assert f[0].tolist() == pytest.approx([math.log(64), math.log(32), math.log(2)], abs=1e-6)


def test_box_outlier_features_class_relative_columns() -> None:
    """Last two columns are log size minus class median; position columns are the centers."""
    boxes = pd.DataFrame({"w_px": [10.0, 10.0, 100.0, 50.0], "h_px": [10.0, 10.0, 100.0, 50.0],
                          "class_id": [0, 0, 0, 1], "x_center": [0.1, 0.2, 0.3, 0.4],
                          "y_center": [0.5, 0.6, 0.7, 0.8]})
    f = box_outlier_features(boxes)
    assert f.shape == (4, 7)
    assert f[:, 3].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert f[2, 5] == pytest.approx(math.log(10), abs=1e-5)   # 100 vs class-0 median 10
    assert f[0, 5] == pytest.approx(0, abs=1e-9)
    assert f[3, 5] == pytest.approx(0, abs=1e-9)             # alone in its class


def test_image_features_background_and_values(make_dataset: Callable[..., Path]) -> None:
    """Background images are rows with dominant_class -1 and background flag 1; shares/counts/centers by hand."""
    ctx = _ctx(make_dataset, {
        "train": {"a": [box_line(0, 0.2, 0.4, 0.1, 0.1), box_line(1, 0.4, 0.6, 0.1, 0.1),
                        box_line(1, 0.6, 0.8, 0.1, 0.1)],
                  "bg": []},
        "valid": {"c": [box_line(0, 0.5, 0.5, 0.2, 0.2)]},
    })
    matrix, index = image_features(ctx.dataset.files, ctx.valid_boxes(), ctx.dataset.num_classes)
    assert len(index) == 3 == matrix.shape[0]
    assert list(index.columns) == ["file_id", "split", "file", "dominant_class"]
    # columns: share(0), share(1), log1p(n), mean log area, std log area, mean x, mean y, background
    assert matrix.shape[1] == 8
    row = dict(zip(index["file"].map(lambda f: Path(f).stem), range(3)))
    a, bg, c = matrix[row["a"]], matrix[row["bg"]], matrix[row["c"]]
    assert a[:2].tolist() == pytest.approx([1 / 3, 2 / 3])
    assert a[2] == pytest.approx(math.log(4))
    assert a[5:7].tolist() == pytest.approx([0.4, 0.6])
    assert a[4] == pytest.approx(0, abs=1e-6)  # equal areas -> no spread
    assert a[7] == 0.0
    assert bg.tolist() == [0.0] * 7 + [1.0]
    assert c[3] == pytest.approx(math.log(0.04), abs=1e-4)
    dominant = dict(zip(index["file"].map(lambda f: Path(f).stem), index["dominant_class"]))
    assert dominant == {"a": 1, "bg": -1, "c": 0}
    assert not np.isnan(standardize(matrix)).any()


def test_image_features_invalid_boxes_excluded(make_dataset: Callable[..., Path]) -> None:
    """A file whose only box is invalid (unknown class) counts as background in image features."""
    ctx = _ctx(make_dataset, {"train": {"bad": ["7 0.5 0.5 0.1 0.1"], "ok": [box_line(0, 0.5, 0.5, 0.1, 0.1)]}})
    _, index = image_features(ctx.dataset.files, ctx.valid_boxes(), ctx.dataset.num_classes)
    dominant = dict(zip(index["file"].map(lambda f: Path(f).stem), index["dominant_class"]))
    assert dominant == {"bad": -1, "ok": 0}


def test_image_features_all_background(make_dataset: Callable[..., Path]) -> None:
    """No boxes at all -> one row per image, background flag set, dominant_class -1, no NaN."""
    ctx = _ctx(make_dataset, {"train": {"a": [], "b": []}})
    matrix, index = image_features(ctx.dataset.files, ctx.valid_boxes(), ctx.dataset.num_classes)
    assert matrix.shape[0] == 2
    assert (matrix[:, -1] == 1).all()
    assert (index["dominant_class"] == -1).all()
    assert not np.isnan(standardize(matrix)).any()
