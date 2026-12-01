"""Tests for split discovery (searchingtih.core.discovery) via discover_splits and load_dataset."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from searchingtih.core.discovery import discover_splits
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.loader import load_dataset
from tests.fixtures.synthetic import DatasetSpec, write_raw

BOX = "0 0.5 0.5 0.1 0.1"
CLASSES = ["cat"]


def _of(issues: list[Issue], code: str) -> list[Issue]:
    return [i for i in issues if i.code == code]


def _discover(root: Path, check_images: bool = True) -> tuple[dict, list[Issue]]:
    issues: list[Issue] = []
    return discover_splits(root.resolve(), check_images, issues), issues


@pytest.mark.parametrize("layout", ["split_first", "type_first"])
def test_three_splits(make_dataset: Callable[..., Path], layout: str) -> None:
    """Both layouts find train/valid/test in canonical order with correct folders."""
    spec = DatasetSpec(CLASSES, {"train": {"a": [BOX], "b": [BOX]}, "valid": {"c": [BOX]},
                                 "test": {"d": [BOX]}}, layout=layout)
    root = make_dataset(spec)
    layouts, issues = _discover(root)
    assert list(layouts) == ["train", "valid", "test"]
    assert [len(l.label_files) for l in layouts.values()] == [2, 1, 1]
    assert issues == []
    train = layouts["train"]
    assert train.dir_name == "train"
    if layout == "split_first":
        assert train.labels_dir == root.resolve() / "train" / "labels"
        assert train.images_dir == root.resolve() / "train" / "images"
    else:
        assert train.labels_dir == root.resolve() / "labels" / "train"
        assert train.images_dir == root.resolve() / "images" / "train"
    assert train.image_keys == frozenset({"a", "b"})


@pytest.mark.parametrize("layout", ["split_first", "type_first"])
@pytest.mark.parametrize("alias", ["val", "valid", "validation", "Validation", "VAL"])
def test_valid_aliases(make_dataset: Callable[..., Path], layout: str, alias: str) -> None:
    """val/valid/validation (any case) map to the canonical 'valid' split; dir_name is preserved."""
    spec = DatasetSpec(CLASSES, {"train": {"a": [BOX]}, alias: {"b": [BOX]}}, layout=layout)
    layouts, issues = _discover(make_dataset(spec))
    assert "valid" in layouts
    assert layouts["valid"].dir_name == alias
    assert len(layouts["valid"].label_files) == 1
    assert _of(issues, "duplicate_split_alias") == []


@pytest.mark.parametrize("layout", ["split_first", "type_first"])
def test_training_testing_aliases(make_dataset: Callable[..., Path], layout: str) -> None:
    """'training' and 'testing' are aliases for train/test."""
    spec = DatasetSpec(CLASSES, {"Training": {"a": [BOX]}, "valid": {"b": [BOX]},
                                 "testing": {"c": [BOX]}}, layout=layout)
    layouts, _ = _discover(make_dataset(spec))
    assert list(layouts) == ["train", "valid", "test"]


@pytest.mark.parametrize("layout", ["split_first", "type_first"])
def test_duplicate_split_alias(make_dataset: Callable[..., Path], layout: str) -> None:
    """Two folders for one split -> duplicate_split_alias; the first alias ('valid') is used."""
    spec = DatasetSpec(CLASSES, {"train": {"a": [BOX]}, "valid": {"b": [BOX]}, "val": {"c": [BOX], "d": [BOX]}},
                       layout=layout)
    layouts, issues = _discover(make_dataset(spec))
    dup = _of(issues, "duplicate_split_alias")
    assert len(dup) == 1
    assert dup[0].split == "valid"
    assert dup[0].params == {"used": "valid", "ignored": "val"}
    assert dup[0].severity is Severity.WARNING
    assert layouts["valid"].dir_name == "valid"
    assert len(layouts["valid"].label_files) == 1


def test_missing_test_is_info_missing_valid_is_warning(make_dataset: Callable[..., Path]) -> None:
    """Missing test -> INFO; missing valid -> WARNING."""
    layouts, issues = _discover(make_dataset(DatasetSpec(CLASSES, {"train": {"a": [BOX]}})))
    missing = {i.split: i.severity for i in _of(issues, "missing_split")}
    assert missing == {"valid": Severity.WARNING, "test": Severity.INFO}
    assert list(layouts) == ["train"]


def test_empty_split(make_dataset: Callable[..., Path]) -> None:
    """A split folder without label files -> empty_split with folder name param."""
    spec = DatasetSpec(CLASSES, {"train": {"a": [BOX]}, "val": {}})
    layouts, issues = _discover(make_dataset(spec))
    empty = _of(issues, "empty_split")
    assert len(empty) == 1
    assert empty[0].split == "valid"
    assert empty[0].params == {"folder": "val"}
    assert layouts["valid"].label_files == []


def test_no_splits_raises(tmp_path: Path) -> None:
    """A folder without any split -> SearchingtihError('error.no_splits_found')."""
    (tmp_path / "random").mkdir()
    write_raw(tmp_path, "classes.txt", "cat\n")
    with pytest.raises(SearchingtihError) as exc:
        load_dataset(tmp_path)
    assert exc.value.message_key == "error.no_splits_found"
    assert "path" in exc.value.params


def test_flat_labels_folder_without_splits_raises(tmp_path: Path) -> None:
    """labels/*.txt without split subfolders is not a recognised layout."""
    write_raw(tmp_path, "labels/a.txt", BOX)
    with pytest.raises(SearchingtihError) as exc:
        load_dataset(tmp_path)
    assert exc.value.message_key == "error.no_splits_found"


def test_missing_path_raises(tmp_path: Path) -> None:
    """A non-existent path -> error.dataset_not_found."""
    with pytest.raises(SearchingtihError) as exc:
        load_dataset(tmp_path / "does_not_exist")
    assert exc.value.message_key == "error.dataset_not_found"
    assert exc.value.params["path"].endswith("does_not_exist")


def test_file_path_raises(tmp_path: Path) -> None:
    """A file instead of a folder -> error.not_a_directory."""
    path = write_raw(tmp_path, "file.txt", "x")
    with pytest.raises(SearchingtihError) as exc:
        load_dataset(path)
    assert exc.value.message_key == "error.not_a_directory"


def test_labels_directly_in_split_folder(tmp_path: Path) -> None:
    """<root>/train/*.txt (no labels/ subfolder) is accepted; images are looked up in the same folder."""
    write_raw(tmp_path, "train/a.txt", BOX)
    write_raw(tmp_path, "train/a.jpg", b"")
    layouts, _ = _discover(tmp_path)
    assert [p.name for p in layouts["train"].label_files] == ["a.txt"]
    assert layouts["train"].image_keys == frozenset({"a"})
    assert layouts["train"].dir_name == "train"


def test_classes_txt_inside_labels_is_not_a_label(make_dataset: Callable[..., Path]) -> None:
    """classes.txt placed in a labels folder is skipped as a non-label file."""
    root = make_dataset(DatasetSpec(CLASSES, {"train": {"a": [BOX]}}))
    write_raw(root, "train/labels/classes.txt", "cat\n")
    layouts, _ = _discover(root)
    assert [p.name for p in layouts["train"].label_files] == ["a.txt"]


def test_nested_label_subfolders(make_dataset: Callable[..., Path]) -> None:
    """Label files in nested subfolders are found and matched to images by relative key."""
    root = make_dataset(DatasetSpec(CLASSES, {"train": {"sub/a": [BOX]}}))
    layouts, _ = _discover(root)
    assert [p.relative_to(layouts["train"].labels_dir).as_posix() for p in layouts["train"].label_files] == ["sub/a.txt"]
    assert layouts["train"].image_keys == frozenset({"sub/a"})


def test_non_image_files_ignored_in_images_dir(make_dataset: Callable[..., Path]) -> None:
    """Only known image extensions count; case-insensitive (.JPG/.PNG)."""
    root = make_dataset(DatasetSpec(CLASSES, {"train": {"a": [BOX]}}))
    write_raw(root, "train/images/notes.json", "{}")
    write_raw(root, "train/images/b.PNG", b"")
    layouts, _ = _discover(root)
    assert layouts["train"].image_keys == frozenset({"a", "b"})


def test_check_image_names_false_no_image_keys(make_dataset: Callable[..., Path]) -> None:
    """With the image check disabled image_keys is None."""
    layouts, _ = _discover(make_dataset(DatasetSpec(CLASSES, {"train": {"a": [BOX]}})), check_images=False)
    assert layouts["train"].image_keys is None


@pytest.mark.parametrize("layout", ["split_first", "type_first"])
def test_no_images_dir(make_dataset: Callable[..., Path], layout: str) -> None:
    """write_images=False -> images_dir None and image_keys None."""
    spec = DatasetSpec(CLASSES, {"train": {"a": [BOX]}}, layout=layout, write_images=False)
    layouts, _ = _discover(make_dataset(spec))
    assert layouts["train"].images_dir is None
    assert layouts["train"].image_keys is None
