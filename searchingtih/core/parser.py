"""Syntactic parsing of YOLO label files.

The parser only checks *format* (5 numeric, finite values per line, integer class id within
``[-max_class_id, max_class_id]``). Semantic checks (coordinate ranges, unknown class ids,
duplicate boxes, …) belong to the validation module so that every syntactically valid box is
still available for analysis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from searchingtih.core.issues import Issue, Severity

VALUES_PER_LINE = 5
#: Raw line excerpts stored in issues are truncated to this many characters.
MAX_EXCERPT_CHARS = 120


@dataclass
class ParsedLabelFile:
    """Result of parsing a single label file, stored column-wise.

    Attributes:
        lines: 1-based line numbers of valid boxes.
        class_ids: Class id per valid box.
        coords: ``(x_center, y_center, width, height)`` per valid box.
        issues: Format problems (at most ``max_issues`` plus one summary issue).
        n_bad_lines: Number of non-blank lines that could not be parsed (never truncated).
        is_empty: ``True`` if the file has no non-blank lines (a background image).
    """

    lines: list[int] = field(default_factory=list)
    class_ids: list[int] = field(default_factory=list)
    coords: list[tuple[float, float, float, float]] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    n_bad_lines: int = 0
    is_empty: bool = True

    @property
    def n_boxes(self) -> int:
        """Number of valid boxes."""
        return len(self.lines)


def _excerpt(text: str) -> str:
    """Shorten a raw line for safe display in reports."""
    return text if len(text) <= MAX_EXCERPT_CHARS else text[:MAX_EXCERPT_CHARS] + "…"


def _parse_class_id(token: str, max_class_id: int) -> int | None:
    """Parse a class id within ``±max_class_id``.

    Integral floats such as ``"3.0"`` are accepted (Ultralytics accepts them too).
    Negative ids are returned so the validation module can report them as unknown classes.
    """
    try:
        value = int(token)
    except ValueError:
        try:
            number = float(token)
        except ValueError:
            return None
        if not (math.isfinite(number) and number.is_integer()):
            return None
        value = int(number)
    return value if abs(value) <= max_class_id else None


def parse_line(text: str, line_no: int, split: str, file: str,
               max_class_id: int = 100_000) -> tuple[int, tuple[float, float, float, float]] | Issue:
    """Parse one non-blank label line.

    Args:
        text: The stripped line content.
        line_no: 1-based line number.
        split: Canonical split name (for issue context).
        file: Label path relative to the dataset root (for issue context).
        max_class_id: Largest accepted absolute class id.

    Returns:
        ``(class_id, (x_center, y_center, width, height))`` on success, otherwise an :class:`Issue`.
    """
    tokens = text.split()
    context = {"split": split, "file": file, "line": line_no}
    if len(tokens) != VALUES_PER_LINE:
        return Issue("wrong_value_count", Severity.ERROR, **context,
                     params={"count": len(tokens), "expected": VALUES_PER_LINE, "text": _excerpt(text)})
    class_id = _parse_class_id(tokens[0], max_class_id)
    if class_id is None:
        return Issue("invalid_class_id", Severity.ERROR, **context,
                     params={"text": _excerpt(text), "limit": max_class_id})
    try:
        x, y, w, h = map(float, tokens[1:])
    except ValueError:
        return Issue("non_numeric_value", Severity.ERROR, **context, params={"text": _excerpt(text)})
    isfinite = math.isfinite
    if not (isfinite(x) and isfinite(y) and isfinite(w) and isfinite(h)):
        return Issue("non_finite_value", Severity.ERROR, **context, params={"text": _excerpt(text)})
    return class_id, (x, y, w, h)


def parse_label_text(text: str, split: str, file: str, max_class_id: int = 100_000,
                     max_issues: int = 50) -> ParsedLabelFile:
    """Parse the full content of one label file.

    Blank lines are ignored. A file with only blank lines is reported as empty (a background /
    negative sample). After ``max_issues`` bad lines, a single ``too_many_bad_lines`` summary is
    recorded instead of further per-line issues.

    Args:
        text: Decoded file content.
        split: Canonical split name.
        file: Label path relative to the dataset root.
        max_class_id: Largest accepted absolute class id.
        max_issues: Maximum per-line issues kept for this file.

    Returns:
        The parsed boxes and format issues.
    """
    result = ParsedLabelFile()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        result.is_empty = False
        parsed = parse_line(stripped, line_no, split, file, max_class_id)
        if isinstance(parsed, Issue):
            result.n_bad_lines += 1
            if result.n_bad_lines <= max_issues:
                result.issues.append(parsed)
            continue
        result.lines.append(line_no)
        result.class_ids.append(parsed[0])
        result.coords.append(parsed[1])
    if result.n_bad_lines > max_issues:
        result.issues.append(Issue("too_many_bad_lines", Severity.ERROR, split=split, file=file,
                                   params={"count": result.n_bad_lines - max_issues}))
    return result
