"""Tests for searchingtih.core.class_names (classes.txt / data.yaml reading)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from searchingtih.core.class_names import parse_classes_txt, parse_data_yaml, read_class_names
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.loader import load_dataset
from tests.fixtures.synthetic import DatasetSpec, write_raw

LIMIT = 1_000_000
ONE_BOX = {"a": ["0 0.5 0.5 0.1 0.1"]}


def _codes(issues: list[Issue]) -> list[str]:
    return [i.code for i in issues]


def _read(root: Path) -> tuple[object, list[Issue]]:
    issues: list[Issue] = []
    return read_class_names(root, LIMIT, issues), issues


# --- classes.txt ---------------------------------------------------------------------------

def test_classes_txt(make_dataset: Callable[..., Path]) -> None:
    """classes.txt is read line by line; line index = class id."""
    root = make_dataset(DatasetSpec(["cat", "dog", "bird"], {"train": ONE_BOX}))
    info, issues = _read(root)
    assert info.names == ["cat", "dog", "bird"]
    assert info.source == "classes.txt"
    assert issues == []


def test_trailing_blank_lines_ignored() -> None:
    """Trailing blank lines do not create classes and produce no issue."""
    issues: list[Issue] = []
    assert parse_classes_txt("a\nb\n\n\n  \n", "classes.txt", issues) == ["a", "b"]
    assert issues == []


def test_middle_blank_line_is_empty_class_name() -> None:
    """A blank line in the middle gets a placeholder and an empty_class_name warning."""
    issues: list[Issue] = []
    names = parse_classes_txt("a\n\nc\n", "classes.txt", issues)
    assert names == ["a", "class_1", "c"]
    assert _codes(issues) == ["empty_class_name"]
    assert issues[0].params == {"class_id": 1}
    assert issues[0].line == 2
    assert issues[0].severity is Severity.WARNING


def test_crlf_and_whitespace_stripped() -> None:
    """CRLF endings and surrounding spaces are stripped from names."""
    issues: list[Issue] = []
    assert parse_classes_txt("  cat \r\ndog\r\n", "classes.txt", issues) == ["cat", "dog"]


def test_duplicate_class_name(make_dataset: Callable[..., Path]) -> None:
    """A repeated name yields duplicate_class_name with both ids."""
    root = make_dataset(DatasetSpec(["cat", "dog", "cat"], {"train": ONE_BOX}))
    info, issues = _read(root)
    dup = [i for i in issues if i.code == "duplicate_class_name"]
    assert len(dup) == 1
    assert dup[0].params == {"name": "cat", "first_id": 0, "second_id": 2}
    assert info.names == ["cat", "dog", "cat"]


def test_empty_classes_txt(tmp_path: Path) -> None:
    """A classes.txt with only blank lines is class_file_empty and yields no class info."""
    write_raw(tmp_path, "classes.txt", "\n\n")
    info, issues = _read(tmp_path)
    assert info is None
    assert _codes(issues) == ["class_file_empty", "class_file_unusable"]


def test_zero_byte_classes_txt(tmp_path: Path) -> None:
    """A zero-byte classes.txt is also class_file_empty."""
    write_raw(tmp_path, "classes.txt", b"")
    info, issues = _read(tmp_path)
    assert info is None
    assert _codes(issues) == ["class_file_empty", "class_file_unusable"]


def test_classes_txt_bom(tmp_path: Path) -> None:
    """A UTF-8 BOM does not leak into the first class name."""
    write_raw(tmp_path, "classes.txt", b"\xef\xbb\xbfkedi\nk\xc3\xb6pek\n")
    info, _ = _read(tmp_path)
    assert info.names == ["kedi", "köpek"]


def test_classes_txt_cp1254(make_dataset: Callable[..., Path]) -> None:
    """cp1254-encoded Turkish class names are decoded correctly."""
    names = ["kedi", "köpek", "şemsiye", "ığdır", "İnek"]
    root = make_dataset(DatasetSpec(names, {"train": ONE_BOX}, encoding="cp1254"))
    info, issues = _read(root)
    assert info.names == names
    assert issues == []


def test_classes_txt_binary(tmp_path: Path) -> None:
    """A binary classes.txt is reported as binary_file."""
    write_raw(tmp_path, "classes.txt", b"a\x00b")
    info, issues = _read(tmp_path)
    assert info is None
    assert _codes(issues) == ["binary_file", "class_file_unusable"]


def test_classes_txt_too_large(tmp_path: Path) -> None:
    """A classes.txt over the metadata limit is file_too_large with the limit as param."""
    write_raw(tmp_path, "classes.txt", "a\n" * 100)
    issues: list[Issue] = []
    assert read_class_names(tmp_path, 10, issues) is None
    assert _codes(issues) == ["file_too_large", "class_file_unusable"]
    assert issues[0].params == {"limit": 10}


# --- data.yaml -----------------------------------------------------------------------------

def test_data_yaml_list(make_dataset: Callable[..., Path]) -> None:
    """data.yaml with names as a list."""
    root = make_dataset(DatasetSpec(["cat", "dog"], {"train": ONE_BOX}, class_source="data_yaml"))
    info, issues = _read(root)
    assert info.names == ["cat", "dog"]
    assert info.source == "data.yaml"
    assert issues == []


def test_data_yaml_dict(make_dataset: Callable[..., Path]) -> None:
    """data.yaml with names as an {id: name} mapping."""
    spec = DatasetSpec(["cat", "dog", "kuş"], {"train": ONE_BOX}, class_source="data_yaml",
                       yaml_names_as_dict=True)
    info, issues = _read(make_dataset(spec))
    assert info.names == ["cat", "dog", "kuş"]
    assert issues == []


def test_data_yaml_dict_with_gap() -> None:
    """A gap in the id mapping is filled with a placeholder and reported."""
    issues: list[Issue] = []
    names = parse_data_yaml("names:\n  0: a\n  2: c\n", "data.yaml", issues)
    assert names == ["a", "class_1", "c"]
    assert _codes(issues) == ["empty_class_name"]


def test_data_yaml_list_empty_name_reported() -> None:
    """An empty name in a YAML list should be reported like a blank classes.txt line.

    Expected: placeholder ``class_1`` AND an ``empty_class_name`` issue (consistent with
    classes.txt and the dict form).
    """
    issues: list[Issue] = []
    names = parse_data_yaml("names: ['a', '', 'c']\n", "data.yaml", issues)
    assert names == ["a", "class_1", "c"]
    assert _codes(issues) == ["empty_class_name"]


def test_data_yaml_invalid(tmp_path: Path) -> None:
    """Malformed YAML -> yaml_invalid, no class info."""
    write_raw(tmp_path, "data.yaml", "names: [a, b\nnc: : 2\n")
    info, issues = _read(tmp_path)
    assert info is None
    assert _codes(issues) == ["yaml_invalid", "class_file_unusable"]


def test_data_yaml_names_missing(tmp_path: Path) -> None:
    """YAML without 'names' -> yaml_names_missing."""
    write_raw(tmp_path, "data.yaml", "nc: 2\ntrain: train/images\n")
    info, issues = _read(tmp_path)
    assert info is None
    assert _codes(issues) == ["yaml_names_missing", "class_file_unusable"]


def test_data_yaml_names_scalar_invalid() -> None:
    """'names' that is neither list nor dict -> yaml_names_invalid."""
    issues: list[Issue] = []
    assert parse_data_yaml("names: cat\n", "data.yaml", issues) is None
    assert _codes(issues) == ["yaml_names_invalid"]


def test_data_yaml_non_mapping_top_level() -> None:
    """A YAML document that is a plain list has no 'names' -> yaml_names_missing."""
    issues: list[Issue] = []
    assert parse_data_yaml("- a\n- b\n", "data.yaml", issues) is None
    assert _codes(issues) == ["yaml_names_missing"]


def test_nc_mismatch() -> None:
    """nc different from len(names) -> nc_mismatch warning with both values."""
    issues: list[Issue] = []
    names = parse_data_yaml("nc: 3\nnames: [a, b]\n", "data.yaml", issues)
    assert names == ["a", "b"]
    assert _codes(issues) == ["nc_mismatch"]
    assert issues[0].params == {"nc": 3, "count": 2}


def test_yaml_safe_load_rejects_python_tags() -> None:
    """Python object tags are not executed (safe_load) and are reported as yaml_invalid."""
    issues: list[Issue] = []
    text = "names: !!python/object/apply:os.system ['echo hi']\n"
    assert parse_data_yaml(text, "data.yaml", issues) is None
    assert _codes(issues) == ["yaml_invalid"]


def test_data_yml_alternative_name(tmp_path: Path) -> None:
    """data.yml / dataset.yaml are also accepted."""
    write_raw(tmp_path, "dataset.yaml", "names: [x, y]\n")
    info, _ = _read(tmp_path)
    assert info.names == ["x", "y"]
    assert info.source == "dataset.yaml"


# --- both / none ---------------------------------------------------------------------------

def test_both_equal_no_mismatch(make_dataset: Callable[..., Path]) -> None:
    """Identical classes.txt and data.yaml -> classes.txt used, no issue."""
    root = make_dataset(DatasetSpec(["cat", "dog"], {"train": ONE_BOX}, class_source="both"))
    info, issues = _read(root)
    assert info.source == "classes.txt"
    assert issues == []


def test_both_different_classes_txt_wins(make_dataset: Callable[..., Path]) -> None:
    """Different lists -> class_source_mismatch, classes.txt wins."""
    root = make_dataset(DatasetSpec(["cat", "dog"], {"train": ONE_BOX}, class_source="both"))
    write_raw(root, "data.yaml", "nc: 2\nnames: [kedi, kopek]\n")
    info, issues = _read(root)
    assert info.names == ["cat", "dog"]
    assert info.source == "classes.txt"
    assert _codes(issues) == ["class_source_mismatch"]
    assert issues[0].params == {"used": "classes.txt", "other": "data.yaml"}


def test_classes_txt_broken_falls_back_to_yaml(tmp_path: Path) -> None:
    """If classes.txt is empty, data.yaml is used."""
    write_raw(tmp_path, "classes.txt", "\n")
    write_raw(tmp_path, "data.yaml", "names: [a, b]\n")
    info, issues = _read(tmp_path)
    assert info.names == ["a", "b"]
    assert info.source == "data.yaml"
    assert _codes(issues) == ["class_file_empty"]


def test_none_returns_none(tmp_path: Path) -> None:
    """Neither file -> None (loader infers names)."""
    info, issues = _read(tmp_path)
    assert info is None
    assert issues == []


def test_loader_infers_class_names(make_dataset: Callable[..., Path]) -> None:
    """No class file -> no_class_file warning and class_0..class_<max id>."""
    spec = DatasetSpec([], {"train": {"a": ["0 0.5 0.5 0.1 0.1", "2 0.5 0.5 0.1 0.1"]},
                            "valid": {"b": ["1 0.5 0.5 0.1 0.1"]}}, class_source="none")
    ds = load_dataset(make_dataset(spec))
    assert ds.class_names == ["class_0", "class_1", "class_2"]
    assert ds.classes.source == "inferred"
    no_file = [i for i in ds.issues if i.code == "no_class_file"]
    assert len(no_file) == 1 and no_file[0].severity is Severity.WARNING


def test_loader_infers_zero_classes_when_no_boxes(make_dataset: Callable[..., Path]) -> None:
    """No class file and no boxes -> zero classes, still no_class_file."""
    spec = DatasetSpec([], {"train": {"a": []}, "valid": {"b": []}}, class_source="none")
    ds = load_dataset(make_dataset(spec))
    assert ds.class_names == []
    assert "no_class_file" in _codes(ds.issues)


def test_data_yaml_dict_empty_value_reported() -> None:
    """An empty value in the {id: name} form (``1: ''``) should also give empty_class_name."""
    issues: list[Issue] = []
    names = parse_data_yaml("names:\n  0: a\n  1: ''\n  2: c\n", "data.yaml", issues)
    assert names == ["a", "class_1", "c"]
    assert _codes(issues) == ["empty_class_name"]
