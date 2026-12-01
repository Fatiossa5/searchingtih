"""Tests for searchingtih.core.loader.load_dataset (end-to-end on synthetic datasets)."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from searchingtih.core.errors import SearchingtihError
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.loader import LoadOptions, load_dataset
from searchingtih.core.models import BOX_COLUMNS, FILE_COLUMNS
from tests.fixtures.synthetic import DatasetSpec, random_split, write_raw

BOX = "0 0.5 0.5 0.1 0.1"


def _of(issues: list[Issue], code: str) -> list[Issue]:
    return [i for i in issues if i.code == code]


def _small_spec(**kwargs) -> DatasetSpec:
    """train: a (2 boxes), b (empty); valid: c (1 box + 1 bad line)."""
    return DatasetSpec(
        ["cat", "dog"],
        {
            "train": {"a": ["0 0.5 0.5 0.2 0.2", "1 0.25 0.75 0.1 0.3"], "b": []},
            "valid": {"c": ["1 0.1 0.1 0.1 0.1", "0 0.5 0.5"]},
        },
        **kwargs,
    )


def test_counts_and_boxes(make_dataset: Callable[..., Path]) -> None:
    """Hand-computed counts: 3 label files, 3 valid boxes, 1 bad line."""
    ds = load_dataset(make_dataset(_small_spec()))
    assert ds.name == "ds"
    assert ds.num_label_files == 3
    assert ds.num_boxes == 3
    assert ds.num_classes == 2
    assert ds.class_names == ["cat", "dog"]
    assert list(ds.splits) == ["train", "valid"]
    files = ds.files.set_index("key")
    assert files.loc["a", "n_boxes"] == 2
    assert files.loc["b", "n_boxes"] == 0 and bool(files.loc["b", "is_empty"])
    assert files.loc["c", "n_bad_lines"] == 1 and files.loc["c", "n_boxes"] == 1
    row = ds.boxes.iloc[1]
    assert (row["file"], row["line"], row["class_id"]) == ("train/labels/a.txt", 2, 1)
    assert (row["x_center"], row["y_center"], row["width"], row["height"]) == (0.25, 0.75, 0.1, 0.3)
    bad = _of(ds.issues, "wrong_value_count")
    assert len(bad) == 1
    assert (bad[0].split, bad[0].file, bad[0].line) == ("valid", "valid/labels/c.txt", 2)


def test_dataframe_columns_and_dtypes(make_dataset: Callable[..., Path]) -> None:
    """boxes/files frames have the documented columns and dtypes."""
    ds = load_dataset(make_dataset(_small_spec()))
    assert tuple(ds.boxes.columns) == BOX_COLUMNS
    assert tuple(ds.files.columns) == FILE_COLUMNS
    b, f = ds.boxes.dtypes, ds.files.dtypes
    assert isinstance(b["split"], pd.CategoricalDtype)
    assert list(b["split"].categories) == ["train", "valid", "test"]  # fixed SPLIT_ORDER
    assert b["split"].ordered
    assert b["file_id"] == np.int32 and f["file_id"] == np.int32
    assert ds.files["file_id"].tolist() == list(range(len(ds.files)))
    assert b["line"] == np.int32 and b["class_id"] == np.int64
    for col in ("x_center", "y_center", "width", "height"):
        assert b[col] == np.float64
    assert isinstance(f["split"], pd.CategoricalDtype)
    assert f["n_boxes"] == np.int32 and f["n_bad_lines"] == np.int32 and f["is_empty"] == bool
    assert set(ds.files["encoding"]) == {"utf-8"}


def test_empty_frames_have_dtypes(make_dataset: Callable[..., Path]) -> None:
    """Even with zero boxes the frames keep their columns and numeric dtypes."""
    ds = load_dataset(make_dataset(DatasetSpec(["cat"], {"train": {"a": []}})))
    assert len(ds.boxes) == 0
    assert tuple(ds.boxes.columns) == BOX_COLUMNS
    assert ds.boxes.dtypes["class_id"] == np.int64
    assert ds.boxes.dtypes["x_center"] == np.float64
    assert bool(ds.files["is_empty"].iloc[0])


@pytest.mark.parametrize("layout", ["split_first", "type_first"])
def test_random_dataset_totals(make_dataset: Callable[..., Path], layout: str) -> None:
    """Imbalanced random set: per-class box counts equal the generated lines."""
    rng = random.Random(1234)
    splits = {
        "train": random_split(40, 3, rng, class_weights=[0.8, 0.15, 0.05], empty_ratio=0.1),
        "valid": random_split(10, 3, rng, class_weights=[0.8, 0.15, 0.05]),
        "test": random_split(5, 3, rng),
    }
    ds = load_dataset(make_dataset(DatasetSpec(["a", "b", "c"], splits, layout=layout)))
    expected = Counter(int(line.split()[0]) for files in splits.values() for lines in files.values() for line in lines)
    assert dict(Counter(ds.boxes["class_id"].tolist())) == dict(expected)
    assert ds.num_label_files == 55
    assert int(ds.files["is_empty"].sum()) == sum(1 for f in splits["train"].values() if not f)
    assert [i for i in ds.issues if i.severity is not Severity.INFO] == []


def test_semantic_problems_are_kept_as_boxes(make_dataset: Callable[..., Path]) -> None:
    """Out-of-range coords, negative sizes and undefined class ids are loaded (validation is later)."""
    spec = DatasetSpec(["cat"], {"train": {"a": ["0 1.2 -0.1 0.5 0.5", "0 0.5 0.5 -0.2 0.1", "7 0.5 0.5 0.1 0.1"]}})
    ds = load_dataset(make_dataset(spec))
    assert ds.num_boxes == 3
    assert ds.boxes["class_id"].tolist() == [0, 0, 7]
    assert [i for i in ds.issues if i.severity is Severity.ERROR] == []


def test_bad_lines_all_kinds(make_dataset: Callable[..., Path]) -> None:
    """Each malformed line kind produces exactly one issue of the right code; good line kept."""
    lines = ["0 0.5 0.5 0.1", "0 0.5 0.5 0.1 0.1 0.1", "0 abc 0.5 0.1 0.1", "0 nan 0.5 0.1 0.1",
             "0 inf 0.5 0.1 0.1", "1.5 0.5 0.5 0.1 0.1", "3.0 0.5 0.5 0.1 0.1"]
    ds = load_dataset(make_dataset(DatasetSpec(["a", "b", "c", "d"], {"train": {"x": lines}})))
    codes = Counter(i.code for i in ds.issues if i.severity is Severity.ERROR)
    assert codes == Counter({"wrong_value_count": 2, "non_numeric_value": 1, "non_finite_value": 2,
                             "invalid_class_id": 1})
    assert ds.boxes["class_id"].tolist() == [3]
    assert int(ds.files["n_bad_lines"].iloc[0]) == 6


def test_label_encodings_recorded(make_dataset: Callable[..., Path]) -> None:
    """BOM / UTF-16 label files are parsed and their encoding is recorded per file."""
    root = make_dataset(DatasetSpec(["cat"], {"train": {"a": [BOX]}}))
    write_raw(root, "train/labels/b.txt", b"\xef\xbb\xbf" + BOX.encode())
    write_raw(root, "train/labels/c.txt", ("﻿" + BOX + "\r\n").encode("utf-16-le"))
    write_raw(root, "train/images/b.jpg", b"")
    write_raw(root, "train/images/c.jpg", b"")
    ds = load_dataset(root)
    enc = dict(zip(ds.files["key"], ds.files["encoding"]))
    assert enc == {"a": "utf-8", "b": "utf-8-sig", "c": "utf-16"}
    assert ds.num_boxes == 3
    assert [i for i in ds.issues if i.severity is Severity.ERROR] == []


def test_zero_byte_label_is_empty(make_dataset: Callable[..., Path]) -> None:
    """A zero-byte label file is a background image (is_empty), not an error."""
    root = make_dataset(DatasetSpec(["cat"], {"train": {"a": [BOX]}}))
    write_raw(root, "train/labels/z.txt", b"")
    write_raw(root, "train/images/z.jpg", b"")
    ds = load_dataset(root)
    row = ds.files.set_index("key").loc["z"]
    assert bool(row["is_empty"]) and row["n_boxes"] == 0


def test_binary_label_file(make_dataset: Callable[..., Path]) -> None:
    """A NUL-containing label file -> binary_file ERROR and excluded from files."""
    root = make_dataset(DatasetSpec(["cat"], {"train": {"a": [BOX]}}))
    write_raw(root, "train/labels/bin.txt", b"0 0.5\x00 0.5 0.1 0.1")
    ds = load_dataset(root, LoadOptions(check_image_names=False))
    issues = _of(ds.issues, "binary_file")
    assert len(issues) == 1 and issues[0].file == "train/labels/bin.txt"
    assert issues[0].severity is Severity.ERROR
    assert ds.files["key"].tolist() == ["a"]


def test_file_too_large(make_dataset: Callable[..., Path]) -> None:
    """Label file over max_label_file_bytes -> file_too_large with limit; small files still load."""
    root = make_dataset(DatasetSpec(["cat"], {"train": {"big": [BOX] * 10, "small": []}}))
    ds = load_dataset(root, LoadOptions(max_label_file_bytes=50))
    issues = _of(ds.issues, "file_too_large")
    assert len(issues) == 1
    assert issues[0].file == "train/labels/big.txt"
    assert issues[0].params == {"limit": 50}
    assert ds.files["key"].tolist() == ["small"]


# --- orphan checks -------------------------------------------------------------------------

def test_image_without_label(make_dataset: Callable[..., Path]) -> None:
    """Extra images -> image_without_label INFO, one per image, with the key as param."""
    spec = DatasetSpec(["cat"], {"train": {"a": [BOX]}}, extra_images={"train": ["bg1", "bg2"]})
    ds = load_dataset(make_dataset(spec))
    issues = _of(ds.issues, "image_without_label")
    assert [i.params["image"] for i in issues] == ["bg1", "bg2"]
    assert all(i.severity is Severity.INFO and i.split == "train" for i in issues)
    assert _of(ds.issues, "label_without_image") == []


def test_label_without_image(make_dataset: Callable[..., Path]) -> None:
    """A label whose image is missing -> label_without_image WARNING with the file path."""
    root = make_dataset(DatasetSpec(["cat"], {"train": {"a": [BOX], "b": [BOX]}}))
    (root / "train" / "images" / "b.jpg").unlink()
    ds = load_dataset(root)
    issues = _of(ds.issues, "label_without_image")
    assert len(issues) == 1
    assert issues[0].file == "train/labels/b.txt"
    assert issues[0].severity is Severity.WARNING


@pytest.mark.parametrize("layout", ["split_first", "type_first"])
def test_no_images_dir_skips_orphan_check(make_dataset: Callable[..., Path], layout: str) -> None:
    """write_images=False -> no images folder -> no orphan issues at all."""
    spec = DatasetSpec(["cat"], {"train": {"a": [BOX]}, "valid": {"b": [BOX]}}, layout=layout, write_images=False)
    ds = load_dataset(make_dataset(spec))
    codes = {i.code for i in ds.issues}
    assert not codes & {"image_without_label", "label_without_image", "images_dir_empty"}


def test_check_image_names_disabled(make_dataset: Callable[..., Path]) -> None:
    """check_image_names=False -> no orphan issues even with real orphans."""
    spec = DatasetSpec(["cat"], {"train": {"a": [BOX], "b": [BOX]}}, extra_images={"train": ["bg"]})
    root = make_dataset(spec)
    (root / "train" / "images" / "b.jpg").unlink()
    ds = load_dataset(root, LoadOptions(check_image_names=False))
    codes = {i.code for i in ds.issues}
    assert not codes & {"image_without_label", "label_without_image", "images_dir_empty"}


def test_images_dir_empty(make_dataset: Callable[..., Path]) -> None:
    """Images folder exists but has no images -> single images_dir_empty, no per-file orphans."""
    root = make_dataset(DatasetSpec(["cat"], {"train": {"a": [BOX], "b": [BOX]}}, write_images=False))
    (root / "train" / "images").mkdir()
    ds = load_dataset(root)
    assert len(_of(ds.issues, "images_dir_empty")) == 1
    assert _of(ds.issues, "label_without_image") == []


def test_image_extension_does_not_matter(make_dataset: Callable[..., Path]) -> None:
    """Labels match images by stem regardless of image extension."""
    spec = DatasetSpec(["cat"], {"train": {"a": [BOX]}}, image_ext=".PNG")
    ds = load_dataset(make_dataset(spec))
    assert _of(ds.issues, "label_without_image") == []


def test_cross_split_same_key_is_preserved(make_dataset: Callable[..., Path]) -> None:
    """Same file stem in train and valid (potential leak) yields two rows with equal keys."""
    spec = DatasetSpec(["cat"], {"train": {"same": [BOX], "t": [BOX]}, "valid": {"same": [BOX]}})
    ds = load_dataset(make_dataset(spec))
    rows = ds.files.loc[ds.files["key"] == "same"]
    assert sorted(rows["split"].astype(str)) == ["train", "valid"]


# --- progress / cancel ---------------------------------------------------------------------

def test_progress_last_call_is_total(make_dataset: Callable[..., Path]) -> None:
    """With 3 files the only progress call is (3, 3)."""
    calls: list[tuple[int, int]] = []
    load_dataset(make_dataset(_small_spec()), progress=lambda d, t: calls.append((d, t)))
    assert calls == [(3, 3)]


def test_progress_batches(make_dataset: Callable[..., Path]) -> None:
    """With 201 files: (200, 201) then (201, 201); monotonic and final == total."""
    files = {f"f{i:03d}": [] for i in range(201)}
    calls: list[tuple[int, int]] = []
    load_dataset(make_dataset(DatasetSpec(["cat"], {"train": files}, write_images=False)),
                 progress=lambda d, t: calls.append((d, t)))
    assert calls == [(200, 201), (201, 201)]


def test_cancel(make_dataset: Callable[..., Path]) -> None:
    """should_cancel returning True aborts with error.cancelled."""
    with pytest.raises(SearchingtihError) as exc:
        load_dataset(make_dataset(_small_spec()), should_cancel=lambda: True)
    assert exc.value.message_key == "error.cancelled"


def test_cancel_after_some_files(make_dataset: Callable[..., Path]) -> None:
    """Cancellation mid-way stops before all files are processed."""
    state = {"n": 0}

    def cancel() -> bool:
        state["n"] += 1
        return state["n"] > 2

    with pytest.raises(SearchingtihError):
        load_dataset(make_dataset(_small_spec()), should_cancel=cancel)
    assert state["n"] == 3


def test_issue_severity_and_types(make_dataset: Callable[..., Path]) -> None:
    """All issues are Issue instances with a Severity enum."""
    ds = load_dataset(make_dataset(_small_spec()))
    assert all(isinstance(i, Issue) and isinstance(i.severity, Severity) for i in ds.issues)
