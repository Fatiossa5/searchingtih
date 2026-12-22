"""Read class names from ``classes.txt`` or a YOLO ``data.yaml``.

Priority: ``classes.txt`` → ``data.yaml``/``data.yml``/``dataset.yaml`` → inferred from labels.
YAML is parsed exclusively with :func:`yaml.safe_load`; documents using aliases are rejected
(alias "bombs" can expand exponentially when names are converted to strings).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from searchingtih.core.issues import Issue, Severity
from searchingtih.core.models import ClassInfo
from searchingtih.core.textio import read_text_or_issue

CLASSES_FILE_NAMES: tuple[str, ...] = ("classes.txt",)
YAML_FILE_NAMES: tuple[str, ...] = ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml")
INFERRED_SOURCE = "inferred"

#: Deepest accepted nesting of a YAML document and longest single value: real files stay far below, and
#: the time PyYAML needs grows with the depth and quadratically with the length of some numbers.
MAX_YAML_DEPTH = 20
MAX_YAML_SCALAR_CHARS = 10_000
#: Exceptions PyYAML (or the resulting Python objects) may raise on hostile input.
YAML_ERRORS = (yaml.YAMLError, ValueError, TypeError, RecursionError, OverflowError, KeyError, IndexError,
               AttributeError)
_SCALAR_TYPES = (str, int, float, bool)


def placeholder_name(class_id: int) -> str:
    """Generic name used when a class id has no known name."""
    return f"class_{class_id}"


def _find_file(root: Path, candidates: tuple[str, ...]) -> Path | None:
    """Find the first candidate file directly in ``root``.

    Args:
        root: Dataset root.
        candidates: Lower-case file names in priority order.

    Returns:
        The matching regular file (symlinks excluded), or ``None``.
    """
    try:
        by_lower: dict[str, Path] = {}
        # Linux may hold "classes.txt" and "Classes.txt": the all-lower-case name wins on every OS.
        for p in sorted(root.iterdir(), key=lambda p: (p.name != p.name.lower(), p.name)):
            if p.is_file() and not p.is_symlink():
                by_lower.setdefault(p.name.lower(), p)
    except OSError:
        return None
    return next((by_lower[name] for name in candidates if name in by_lower), None)


def _clean_name(value: Any, max_chars: int) -> str | None:
    """Normalize one class name; ``None`` if it is empty or not a scalar."""
    if value is None or not isinstance(value, _SCALAR_TYPES):
        return None
    try:
        text = str(value).strip()
    except ValueError:              # an integer with thousands of digits
        return None
    return text[:max_chars] or None


def _names_from_mapping(mapping: Mapping[Any, Any], source: str, issues: list[Issue],
                        max_class_id: int, max_chars: int) -> list[str] | None:
    """Convert ``{id: name}`` into a list; empty names and gaps get placeholders and a warning.

    Returns:
        Class names, or ``None`` if ids are invalid (an issue is recorded).
    """
    parsed: dict[int, Any] = {}
    for key, value in mapping.items():
        if isinstance(key, bool) or not isinstance(key, (int, str)) or isinstance(value, (list, dict)):
            issues.append(Issue("yaml_names_invalid", Severity.ERROR, file=source))
            return None
        try:
            parsed[int(key)] = value
        except ValueError:
            issues.append(Issue("yaml_names_invalid", Severity.ERROR, file=source))
            return None
    if not parsed or min(parsed) < 0 or max(parsed) > max_class_id:
        issues.append(Issue("yaml_names_invalid", Severity.ERROR, file=source))
        return None
    names: list[str] = []
    missing: list[int] = []
    for class_id in range(max(parsed) + 1):
        name = _clean_name(parsed.get(class_id), max_chars)
        if name is None:
            missing.append(class_id)
            name = placeholder_name(class_id)
        names.append(name)
    _report_missing_names(missing, source, issues)
    return names


def _report_missing_names(missing: list[int], source: str, issues: list[Issue], shown: int = 10) -> None:
    """Record empty/missing class names as one issue (a few ids are named, the rest counted)."""
    if not missing:
        return
    if len(missing) == 1:
        issues.append(Issue("empty_class_name", Severity.WARNING, file=source, params={"class_id": missing[0]}))
        return
    listed = ", ".join(str(i) for i in missing[:shown]) + (", …" if len(missing) > shown else "")
    issues.append(Issue("missing_class_names", Severity.WARNING, file=source,
                        params={"count": len(missing), "ids": listed}))


def _dedupe_check(names: list[str], source: str, issues: list[Issue]) -> None:
    """Warn about duplicate class names (same name, different ids)."""
    seen: dict[str, int] = {}
    for class_id, name in enumerate(names):
        if name in seen:
            issues.append(Issue("duplicate_class_name", Severity.WARNING, file=source,
                                params={"name": name, "first_id": seen[name], "second_id": class_id}))
        else:
            seen[name] = class_id


def parse_classes_txt(text: str, source: str, issues: list[Issue], max_chars: int = 256) -> list[str]:
    """Parse ``classes.txt`` content: one name per line, line index = class id.

    Args:
        text: File content.
        source: File name for issue context.
        issues: Receives ``empty_class_name`` warnings.
        max_chars: Names are truncated to this length.

    Returns:
        Class names. Trailing blank lines are ignored; blank lines in the middle get a placeholder.
    """
    # Split on real line breaks only: str.splitlines() also splits on \f, \v, \x1c… and would shift ids.
    lines = [line.strip() for line in re.split(r"\r\n|\r|\n", text)]
    while lines and not lines[-1]:
        lines.pop()
    names: list[str] = []
    for class_id, line in enumerate(lines):
        if line:
            names.append(line[:max_chars])
            continue
        issues.append(Issue("empty_class_name", Severity.WARNING, file=source, line=class_id + 1,
                            params={"class_id": class_id}))
        names.append(placeholder_name(class_id))
    return names


def yaml_has_alias(text: str) -> bool:
    """Return ``True`` if the YAML document uses aliases.

    Raises:
        yaml.YAMLError: Invalid YAML, or beyond :data:`MAX_YAML_DEPTH` / :data:`MAX_YAML_SCALAR_CHARS`.
    """
    depth = 0
    for event in yaml.parse(text, Loader=yaml.SafeLoader):
        if isinstance(event, yaml.AliasEvent):
            return True
        if isinstance(event, yaml.ScalarEvent) and len(event.value) > MAX_YAML_SCALAR_CHARS:
            raise yaml.YAMLError("value too long")
        if isinstance(event, yaml.CollectionStartEvent):
            depth += 1
            if depth > MAX_YAML_DEPTH:
                raise yaml.YAMLError("nested too deeply")
        elif isinstance(event, yaml.CollectionEndEvent):
            depth -= 1
    return False


def parse_data_yaml(text: str, source: str, issues: list[Issue], max_class_id: int = 100_000,
                    max_chars: int = 256) -> list[str] | None:
    """Extract class names from YOLO ``data.yaml`` content.

    Accepts ``names`` as a list or an ``{id: name}`` mapping and cross-checks ``nc``.

    Args:
        text: File content.
        source: File name for issue context.
        issues: Receives findings.
        max_class_id: Largest accepted class id.
        max_chars: Names are truncated to this length.

    Returns:
        Class names, or ``None`` if the file is unusable (an issue is recorded).
    """
    try:
        if yaml_has_alias(text):
            issues.append(Issue("yaml_alias_rejected", Severity.ERROR, file=source))
            return None
        data = yaml.safe_load(text)
    except YAML_ERRORS as exc:
        mark = getattr(exc, "problem_mark", None)
        issues.append(Issue("yaml_invalid", Severity.ERROR, file=source,
                            line=mark.line + 1 if mark is not None else None))
        return None
    if not isinstance(data, dict) or "names" not in data:
        issues.append(Issue("yaml_names_missing", Severity.ERROR, file=source))
        return None
    raw = data["names"]
    if isinstance(raw, list):
        if len(raw) > max_class_id + 1:
            issues.append(Issue("yaml_names_invalid", Severity.ERROR, file=source))
            return None
        raw = dict(enumerate(raw))
    if not isinstance(raw, dict):
        issues.append(Issue("yaml_names_invalid", Severity.ERROR, file=source))
        return None
    names = _names_from_mapping(raw, source, issues, max_class_id, max_chars)
    nc = data.get("nc")
    if names is not None and isinstance(nc, int) and not isinstance(nc, bool) and nc != len(names):
        issues.append(Issue("nc_mismatch", Severity.WARNING, file=source, params={"nc": nc, "count": len(names)}))
    return names


def read_class_names(root: Path, max_bytes: int, issues: list[Issue], max_class_id: int = 100_000,
                     max_chars: int = 256) -> ClassInfo | None:
    """Read class names from the dataset root.

    Args:
        root: Resolved dataset root.
        max_bytes: Size limit for metadata files.
        issues: Receives findings (mismatch between sources, malformed files, …).
        max_class_id: Largest accepted class id.
        max_chars: Names are truncated to this length.

    Returns:
        Class info, or ``None`` if neither source is usable (names must then be inferred).
    """
    sources: list[ClassInfo] = []
    txt_path = _find_file(root, CLASSES_FILE_NAMES)
    if txt_path is not None:
        decoded = read_text_or_issue(txt_path, max_bytes, None, txt_path.name)
        if isinstance(decoded, Issue):
            issues.append(decoded)
        else:
            names = parse_classes_txt(decoded.text, txt_path.name, issues, max_chars)
            if names:
                sources.append(ClassInfo(names, txt_path.name))
            else:
                issues.append(Issue("class_file_empty", Severity.ERROR, file=txt_path.name))

    yaml_path = _find_file(root, YAML_FILE_NAMES)
    if yaml_path is not None:
        decoded = read_text_or_issue(yaml_path, max_bytes, None, yaml_path.name)
        if isinstance(decoded, Issue):
            issues.append(decoded)
        else:
            yaml_names = parse_data_yaml(decoded.text, yaml_path.name, issues, max_class_id, max_chars)
            if yaml_names:
                sources.append(ClassInfo(yaml_names, yaml_path.name))

    if not sources:
        if txt_path is not None or yaml_path is not None:
            issues.append(Issue("class_file_unusable", Severity.WARNING))
        return None
    chosen = sources[0]
    if len(sources) > 1 and sources[1].names != chosen.names:
        issues.append(Issue("class_source_mismatch", Severity.WARNING,
                            params={"used": chosen.source, "other": sources[1].source}))
    _dedupe_check(chosen.names, chosen.source, issues)
    return chosen
