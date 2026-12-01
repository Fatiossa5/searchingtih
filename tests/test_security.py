"""Regression tests for security findings (path escape, YAML bombs, resource exhaustion)."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from searchingtih.core import LoadOptions, load_dataset
from searchingtih.core.class_names import parse_data_yaml
from tests.fixtures.synthetic import DatasetSpec


def _make_dir_link(link: Path, target: Path) -> None:
    """Create a junction (Windows) or a directory symlink (POSIX); skip if not permitted."""
    try:
        if sys.platform == "win32":
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        else:
            os.symlink(target, link, target_is_directory=True)
    except OSError as exc:  # pragma: no cover - depends on platform privileges
        pytest.skip(f"cannot create directory link: {exc}")


def _outside_labels(tmp_path: Path) -> Path:
    outside = tmp_path / "outside" / "secret"
    outside.mkdir(parents=True)
    (outside / "leak.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    return outside.parent


def test_linked_split_folder_is_not_followed(tmp_path: Path, make_dataset: Callable[..., Path]) -> None:
    """A split folder that is a junction/symlink to outside the root is ignored."""
    root = make_dataset(DatasetSpec(["a"], {"train": {"x": ["0 0.5 0.5 0.1 0.1"]}}))
    _make_dir_link(root / "valid", _outside_labels(tmp_path))
    ds = load_dataset(root)
    assert "valid" not in ds.splits
    assert not ds.files["file"].str.contains("leak").any()


def test_linked_folder_inside_labels_is_reported(tmp_path: Path, make_dataset: Callable[..., Path]) -> None:
    """A junction/symlink inside labels/ is skipped and reported as link_outside_root."""
    root = make_dataset(DatasetSpec(["a"], {"train": {"x": ["0 0.5 0.5 0.1 0.1"]}}))
    _make_dir_link(root / "train" / "labels" / "junc", _outside_labels(tmp_path))
    ds = load_dataset(root)
    assert list(ds.files["file"]) == ["train/labels/x.txt"]
    assert any(i.code == "link_outside_root" for i in ds.issues)


def test_self_referencing_link_does_not_loop(make_dataset: Callable[..., Path]) -> None:
    """A link pointing to an ancestor folder must not multiply files."""
    root = make_dataset(DatasetSpec(["a"], {"train": {"x": ["0 0.5 0.5 0.1 0.1"]}}))
    _make_dir_link(root / "train" / "labels" / "loop", root / "train")
    ds = load_dataset(root)
    assert len(ds.files) == 1


def test_deep_nesting_is_bounded(make_dataset: Callable[..., Path]) -> None:
    """Folders deeper than max_dir_depth are not scanned and are reported."""
    root = make_dataset(DatasetSpec(["a"], {"train": {"x": ["0 0.5 0.5 0.1 0.1"]}}))
    deep = root / "train" / "labels" / "d1" / "d2" / "d3"
    deep.mkdir(parents=True)
    (deep / "y.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    ds = load_dataset(root, LoadOptions(max_dir_depth=2, check_image_names=False))
    assert len(ds.files) == 1
    assert any(i.code == "dir_too_deep" for i in ds.issues)


def test_yaml_alias_bomb_rejected() -> None:
    """Anchors/aliases are refused before str() could expand them exponentially."""
    lines = ["a0: &a0 [x, x]"] + [f"a{i}: &a{i} [*a{i - 1}, *a{i - 1}]" for i in range(1, 25)]
    text = "\n".join(lines) + "\nnames: *a24\n"
    issues: list = []
    assert parse_data_yaml(text, "data.yaml", issues) is None
    assert [i.code for i in issues] == ["yaml_alias_rejected"]


@pytest.mark.parametrize("text", [
    "names: " + "[" * 20000,                 # RecursionError in the parser
    "names: {2001-02-30: a}\n",              # invalid timestamp -> ValueError
    "nc: !!float x\nnames: [a]\n",           # bad tagged scalar -> ValueError
])
def test_hostile_yaml_does_not_crash(text: str) -> None:
    """Non-YAMLError exceptions from hostile input become yaml_invalid issues."""
    issues: list = []
    assert parse_data_yaml(text, "data.yaml", issues) is None
    assert issues and issues[0].code in {"yaml_invalid", "yaml_names_invalid"}


def test_nested_names_rejected() -> None:
    """Non-scalar class names are rejected instead of being stringified."""
    issues: list = []
    assert parse_data_yaml("names: [[a, b], c]\n", "data.yaml", issues) is None
    assert issues[0].code == "yaml_names_invalid"


def test_huge_yaml_class_id_rejected() -> None:
    """A mapping key beyond max_class_id is rejected (no giant placeholder list)."""
    issues: list = []
    assert parse_data_yaml("names: {2000000000: a}\n", "data.yaml", issues) is None
    assert issues[0].code == "yaml_names_invalid"


def test_huge_label_class_id_without_class_file(make_dataset: Callable[..., Path]) -> None:
    """A huge class id in a label (no classes.txt) is a format error, not a 2e9-name list."""
    spec = DatasetSpec(["a"], {"train": {"x": ["2000000000 0.5 0.5 0.1 0.1", "1 0.5 0.5 0.1 0.1"]}},
                       class_source="none")
    ds = load_dataset(make_dataset(spec))
    assert ds.class_names == ["class_0", "class_1"]
    assert any(i.code == "invalid_class_id" for i in ds.issues)
