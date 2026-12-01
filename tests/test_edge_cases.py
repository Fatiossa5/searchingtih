"""Regression tests for edge cases reported by the error-handling review."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from searchingtih.core import SearchingtihError, load_dataset
from searchingtih.core.class_names import parse_data_yaml
from searchingtih.core.textio import decode_bytes
from tests.fixtures.synthetic import DatasetSpec

LINE = "0 0.5 0.5 0.1 0.1"


def _codes(ds) -> list[str]:
    return [i.code for i in ds.issues]


def test_mixed_layout_merges_splits(make_dataset: Callable[..., Path]) -> None:
    """train/labels (split-first) + labels/val (type-first) are both loaded."""
    root = make_dataset(DatasetSpec(["a"], {"train": {"x": [LINE]}}))
    (root / "labels" / "val").mkdir(parents=True)
    (root / "labels" / "val" / "y.txt").write_text(LINE + "\n", encoding="utf-8")
    ds = load_dataset(root, )
    assert set(ds.splits) == {"train", "valid"}
    assert len(ds.files) == 2


def test_utf32_bom_decoded() -> None:
    """UTF-32 BOM is detected before the UTF-16 BOM (which is its prefix)."""
    decoded = decode_bytes("kedi\n".encode("utf-32"))
    assert decoded.text == "kedi\n" and decoded.encoding == "utf-32"


def test_bom_less_utf16_decoded() -> None:
    """BOM-less UTF-16-LE ASCII text is recognised instead of being called binary."""
    decoded = decode_bytes(f"{LINE}\n".encode("utf-16-le"))
    assert decoded.text == f"{LINE}\n" and decoded.encoding == "utf-16-le"


@pytest.mark.parametrize("raw", ['""', "  ", ""])
def test_empty_path_is_not_found(raw: str) -> None:
    """An empty (or quoted-empty) path does not silently fall back to the working directory."""
    with pytest.raises(SearchingtihError) as exc:
        load_dataset(raw)
    assert exc.value.code == "dataset_not_found"


def test_quoted_path_is_accepted(make_dataset: Callable[..., Path]) -> None:
    """A path pasted with surrounding quotes and spaces still loads."""
    root = make_dataset(DatasetSpec(["a"], {"train": {"x": [LINE]}}))
    assert len(load_dataset(f'  "{root}" ').files) == 1


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive matching only on Windows")
def test_case_insensitive_name_matching_on_windows(make_dataset: Callable[..., Path]) -> None:
    """A.txt and a.jpg match on Windows (no false orphan warnings)."""
    root = make_dataset(DatasetSpec(["a"], {"train": {"A": [LINE]}}, write_images=False))
    (root / "train" / "images").mkdir()
    (root / "train" / "images" / "a.jpg").touch()
    codes = _codes(load_dataset(root))
    assert "label_without_image" not in codes and "image_without_label" not in codes


def test_subfolder_labels_match_flat_images(make_dataset: Callable[..., Path]) -> None:
    """labels/sub/x.txt matches images/x.jpg via the file-name fallback."""
    root = make_dataset(DatasetSpec(["a"], {"train": {"sub/x": [LINE]}}, write_images=False))
    (root / "train" / "images").mkdir()
    (root / "train" / "images" / "x.jpg").touch()
    codes = _codes(load_dataset(root))
    assert "label_without_image" not in codes and "image_without_label" not in codes


def test_hidden_label_files_ignored(make_dataset: Callable[..., Path]) -> None:
    """Dot-files such as .hidden.txt are not label files."""
    root = make_dataset(DatasetSpec(["a"], {"train": {"x": [LINE]}}))
    (root / "train" / "labels" / ".hidden.txt").write_text(LINE, encoding="utf-8")
    assert list(load_dataset(root).files["file"]) == ["train/labels/x.txt"]


def test_unusable_class_file_has_specific_message(make_dataset: Callable[..., Path]) -> None:
    """A broken data.yaml yields yaml_invalid + class_file_unusable, not 'no class file'."""
    root = make_dataset(DatasetSpec(["a"], {"train": {"x": [LINE]}}, class_source="none"))
    (root / "data.yaml").write_text("names: [a, b\n", encoding="utf-8")
    codes = _codes(load_dataset(root))
    assert "yaml_invalid" in codes and "class_file_unusable" in codes and "no_class_file" not in codes


def test_yaml_error_has_line_number() -> None:
    """yaml_invalid carries the 1-based line of the problem."""
    issues: list = []
    parse_data_yaml("nc: 2\nnames: [a, b\nfoo: 1\n", "data.yaml", issues)
    assert issues[0].code == "yaml_invalid" and issues[0].line is not None


def test_many_missing_yaml_names_are_summarized() -> None:
    """Large gaps in a names mapping produce one summary issue, not one issue per id."""
    issues: list = []
    names = parse_data_yaml("names: {0: a, 5000: b}\n", "data.yaml", issues)
    assert names is not None and len(names) == 5001
    assert [i.code for i in issues] == ["missing_class_names"]
    assert issues[0].params["count"] == 4999
