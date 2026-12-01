"""Tests for searchingtih.core.parser (syntactic YOLO line parsing)."""

from __future__ import annotations

import pytest

from searchingtih.core.issues import Issue, Severity
from searchingtih.core.parser import MAX_EXCERPT_CHARS, ParsedLabelFile, parse_label_text, parse_line


def _rows(result: ParsedLabelFile) -> list[tuple[int, int, float, float, float, float]]:
    """Flatten a column-wise parse result into (line, class_id, x, y, w, h) tuples."""
    return [(ln, cid, *xywh) for ln, cid, xywh in zip(result.lines, result.class_ids, result.coords)]


def _issue(text: str) -> Issue:
    result = parse_line(text, 3, "train", "train/labels/a.txt")
    assert isinstance(result, Issue), f"expected an issue for {text!r}, got {result!r}"
    return result


def test_valid_line() -> None:
    """A well-formed 5-value line becomes (class_id, coords) with exact values."""
    box = parse_line("2 0.5 0.25 0.1 0.2", 7, "train", "f.txt")
    assert box == (2, (0.5, 0.25, 0.1, 0.2))


@pytest.mark.parametrize("text,count", [("0 0.5 0.5 0.1", 4), ("0 0.5 0.5 0.1 0.1 0.9", 6), ("0", 1)])
def test_wrong_value_count(text: str, count: int) -> None:
    """Lines with != 5 values produce wrong_value_count with count/expected params."""
    issue = _issue(text)
    assert issue.code == "wrong_value_count"
    assert issue.severity is Severity.ERROR
    assert issue.params["count"] == count
    assert issue.params["expected"] == 5
    assert (issue.split, issue.file, issue.line) == ("train", "train/labels/a.txt", 3)


def test_segmentation_polygon_line_is_wrong_count() -> None:
    """A segmentation polygon (class + 6 coords) is rejected as wrong_value_count."""
    assert _issue("0 0.1 0.1 0.2 0.1 0.2 0.2").code == "wrong_value_count"


def test_non_numeric_coordinate() -> None:
    """A non-numeric coordinate ("abc") gives non_numeric_value."""
    issue = _issue("0 abc 0.5 0.1 0.1")
    assert issue.code == "non_numeric_value"
    assert issue.params["text"] == "0 abc 0.5 0.1 0.1"


def test_non_numeric_class_id() -> None:
    """A non-numeric class id is reported as invalid_class_id."""
    assert _issue("abc 0.5 0.5 0.1 0.1").code == "invalid_class_id"


@pytest.mark.parametrize("token", ["nan", "inf", "-inf", "NaN", "1e400"])
def test_non_finite_coordinate(token: str) -> None:
    """NaN / infinite coordinates (incl. overflow 1e400) give non_finite_value."""
    assert _issue(f"0 0.5 {token} 0.1 0.1").code == "non_finite_value"


@pytest.mark.parametrize("token", ["1.5", "nan", "inf", "0.999"])
def test_invalid_class_id(token: str) -> None:
    """Non-integral or non-finite class ids are invalid_class_id."""
    assert _issue(f"{token} 0.5 0.5 0.1 0.1").code == "invalid_class_id"


def test_integral_float_class_id_accepted() -> None:
    """"3.0" is accepted as class id 3 (Ultralytics behaviour)."""
    box = parse_line("3.0 0.5 0.5 0.1 0.1", 1, "train", "f.txt")
    assert not isinstance(box, Issue)
    assert box[0] == 3
    assert isinstance(box[0], int)


def test_out_of_range_and_negative_values_are_not_parser_errors() -> None:
    """Range checks are semantic: out-of-range, negative size and unknown ids stay as boxes."""
    text = "0 1.5 -0.2 -0.1 2.0\n99 0.5 0.5 0.1 0.1\n-1 0.5 0.5 0.1 0.1\n"
    result = parse_label_text(text, "train", "f.txt")
    assert result.issues == []
    assert result.n_bad_lines == 0
    assert result.class_ids == [0, 99, -1]
    assert _rows(result)[0] == (1, 0, 1.5, -0.2, -0.1, 2.0)


def test_blank_lines_skipped_and_line_numbers_kept() -> None:
    """Blank/whitespace lines are skipped but line numbering follows the file."""
    text = "\n0 0.5 0.5 0.1 0.1\n   \n1 0.2 0.2 0.1 0.1\n\n"
    result = parse_label_text(text, "train", "f.txt")
    assert result.lines == [2, 4]
    assert result.is_empty is False
    assert result.n_bad_lines == 0


def test_crlf_and_tab_separators() -> None:
    """CRLF line endings and tab separators are handled."""
    text = "0\t0.5\t0.5\t0.1\t0.1\r\n1 0.2  0.3\t0.1 0.1\r\n"
    result = parse_label_text(text, "train", "f.txt")
    assert [(r[1], r[3]) for r in _rows(result)] == [(0, 0.5), (1, 0.3)]
    assert result.issues == []


@pytest.mark.parametrize("text", ["", "\n\n", "  \r\n\t\r\n"])
def test_blank_only_file_is_empty(text: str) -> None:
    """A file with no non-blank lines is a background sample (is_empty True)."""
    result = parse_label_text(text, "train", "f.txt")
    assert result.is_empty is True
    assert result.n_boxes == 0 and result.issues == [] and result.n_bad_lines == 0


def test_mixed_good_and_bad_lines() -> None:
    """Bad lines are counted and reported one issue each; good lines are still kept."""
    text = "\n".join([
        "0 0.5 0.5 0.1 0.1",      # ok
        "0 0.5 0.5 0.1",          # wrong count
        "1 abc 0.5 0.1 0.1",      # non numeric
        "1 nan 0.5 0.1 0.1",      # non finite
        "1.5 0.5 0.5 0.1 0.1",    # invalid class id
        "2 0.1 0.1 0.1 0.1",      # ok
    ])
    result = parse_label_text(text, "valid", "f.txt")
    assert result.n_boxes == 2
    assert result.n_bad_lines == 4
    assert [i.code for i in result.issues] == [
        "wrong_value_count", "non_numeric_value", "non_finite_value", "invalid_class_id"]
    assert [i.line for i in result.issues] == [2, 3, 4, 5]
    assert all(i.split == "valid" for i in result.issues)


def test_excerpt_truncated() -> None:
    """Long raw lines are truncated in issue params."""
    text = "0 " + "x" * 500
    issue = _issue(text)
    assert len(issue.params["text"]) == MAX_EXCERPT_CHARS + 1
    assert issue.params["text"].endswith("…")


@pytest.mark.parametrize("token", ["99999999999999999999", "1e30", "100001", "-100001"])
def test_huge_class_id_rejected(token: str) -> None:
    """Class ids beyond ±max_class_id are format errors (guards int64 overflow / memory DoS)."""
    issue = _issue(f"{token} 0.5 0.5 0.1 0.1")
    assert issue.code == "invalid_class_id"
    assert issue.params["limit"] == 100_000


def test_bad_line_issues_are_capped() -> None:
    """Only max_issues per-line issues are kept, plus one too_many_bad_lines summary."""
    result = parse_label_text("a\n" * 30, "train", "f.txt", max_issues=5)
    assert result.n_bad_lines == 30
    assert [i.code for i in result.issues] == ["wrong_value_count"] * 5 + ["too_many_bad_lines"]
    assert result.issues[-1].params["count"] == 25
