"""Locate splits and their label/image folders inside a dataset root.

Two layouts are supported:

* **Split-first** (Roboflow style): ``<root>/train/labels``, ``<root>/train/images``.
* **Type-first** (Ultralytics style): ``<root>/labels/train``, ``<root>/images/train``.

Folder names are matched case-insensitively against :data:`SPLIT_ALIASES`. Inside a split the
label folder may be called ``labels`` or ``annotations`` (Pascal VOC); without one, annotation
files are looked for in the split folder itself (Roboflow COCO / VOC / CSV / TFRecord exports).
Only directory *listings* are used — image contents are never opened.

Security: symbolic links and Windows junctions are never followed into directories, every
visited folder must resolve inside the dataset root, and recursion depth is bounded.
"""

from __future__ import annotations

import os
from pathlib import Path

from searchingtih.core.class_names import CLASSES_FILE_NAMES
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.models import SPLIT_ORDER, SplitLayout

SPLIT_ALIASES: dict[str, tuple[str, ...]] = {
    "train": ("train", "training"),
    "valid": ("valid", "val", "validation"),
    "test": ("test", "testing"),
}
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".dng", ".mpo", ".pfm", ".heic"}
)
LABEL_EXTENSIONS: frozenset[str] = frozenset({".txt"})
#: Accepted names of the label folder inside a split folder, in priority order.
LABEL_DIR_NAMES: tuple[str, ...] = ("labels", "annotations")
#: Metadata files that may sit next to labels but are not label files.
NON_LABEL_FILES: frozenset[str] = frozenset({*CLASSES_FILE_NAMES, "readme.txt", "notes.txt", "license.txt"})


def is_within(path: Path, root: Path) -> bool:
    """Return ``True`` if ``path`` resolves to a location inside ``root``."""
    try:
        Path(os.path.realpath(path)).relative_to(root)
    except (ValueError, OSError):
        return False
    return True


def is_link_like(path: str | os.PathLike[str]) -> bool:
    """Return ``True`` for symbolic links and Windows junctions (mount points)."""
    if os.path.islink(path):
        return True
    isjunction = getattr(os.path, "isjunction", None)  # Python 3.12+
    if isjunction is not None:
        return bool(isjunction(path))
    return os.path.ismount(path) if os.name == "nt" else False


def display_text(text: str) -> str:
    """Make a file name safe to show and to write as UTF-8.

    Linux file names that are not valid UTF-8 arrive with surrogate escapes (and Windows names may
    hold lone surrogates); writing them into a report would fail, so those parts become U+FFFD.
    """
    try:
        return text.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
    except UnicodeEncodeError:
        return text.encode("utf-8", "replace").decode("utf-8")


def rel_posix(path: Path, base: Path) -> str:
    """``path`` relative to ``base`` in POSIX form, made safe by :func:`display_text`."""
    return display_text(path.relative_to(base).as_posix())


def _relative(path: Path, root: Path) -> str:
    """Path relative to ``root`` in POSIX form (falls back to the file name)."""
    try:
        return rel_posix(path, root)
    except ValueError:
        return display_text(path.name)


def _canonical_first(name: str) -> tuple[bool, str]:
    """Sort key: an all-lower-case name before its case variants, then code-point order."""
    return name != name.lower(), name


def _subdirs(directory: Path, root: Path, issues: list[Issue] | None = None) -> dict[str, Path]:
    """Map lower-cased child directory names to their paths.

    Links, junctions and anything resolving outside ``root`` are excluded. On case-sensitive file
    systems (Linux) names may differ only in case (``train`` and ``Train``): the lower-case one is
    used and the others are reported as ``case_duplicate_dir``.
    """
    result: dict[str, Path] = {}
    try:
        with os.scandir(directory) as listing:
            entries = sorted(listing, key=lambda e: _canonical_first(e.name))
    except OSError:
        return {}
    for entry in entries:
        if not entry.is_dir(follow_symlinks=False) or is_link_like(entry.path):
            continue
        path = Path(entry.path)
        if not is_within(path, root):
            continue
        used = result.setdefault(entry.name.lower(), path)
        if used is not path and issues is not None:
            issues.append(Issue("case_duplicate_dir", Severity.WARNING, file=_relative(directory, root),
                                params={"used": used.name, "ignored": entry.name}))
    return result


def walk_files(directory: Path, root: Path, extensions: frozenset[str], issues: list[Issue],
               max_depth: int, skip_dirs: frozenset[Path] = frozenset()) -> list[Path]:
    """Recursively list regular files under ``directory`` without leaving ``root``.

    Hidden files (name starting with ``.``) are ignored.

    Args:
        directory: Folder to scan.
        root: Resolved dataset root.
        extensions: Lower-case suffixes to keep.
        issues: Receives ``link_outside_root`` / ``dir_too_deep`` / ``dir_read_error`` issues.
        max_depth: Maximum nesting below ``directory``.
        skip_dirs: Sub-folders not to descend into (e.g. ``images/`` when labels sit in the split folder).

    Returns:
        Sorted list of matching files.
    """
    def on_error(exc: OSError) -> None:
        target = Path(exc.filename) if exc.filename else directory
        issues.append(Issue("dir_read_error", Severity.WARNING, file=_relative(target, root),
                            params={"reason": exc.strerror or type(exc).__name__}))

    files: list[Path] = []
    base_depth = len(directory.parts)
    for current, dirnames, filenames in os.walk(directory, onerror=on_error, followlinks=False):
        current_path = Path(current)
        kept: list[str] = []
        for name in sorted(dirnames):
            sub = current_path / name
            if sub in skip_dirs:
                continue
            if is_link_like(sub) or not is_within(sub, root):
                issues.append(Issue("link_outside_root", Severity.WARNING, file=_relative(sub, root)))
            elif len(sub.parts) - base_depth > max_depth:
                issues.append(Issue("dir_too_deep", Severity.WARNING, file=_relative(sub, root),
                                    params={"limit": max_depth}))
            else:
                kept.append(name)
        dirnames[:] = kept
        for filename in filenames:
            path = current_path / filename
            if filename.startswith(".") or path.suffix.lower() not in extensions:
                continue
            if is_link_like(path) and not is_within(path, root):
                issues.append(Issue("link_outside_root", Severity.WARNING, file=_relative(path, root)))
                continue
            files.append(path)
    files.sort(key=lambda p: p.parts)   # case-sensitive on every OS (Path sorting is not on Windows)
    return files


def _match_split_dirs(children: dict[str, Path], issues: list[Issue]) -> dict[str, Path]:
    """Pick one directory per canonical split from ``children``; report alias clashes."""
    found: dict[str, Path] = {}
    for split in SPLIT_ORDER:
        matches = [children[alias] for alias in SPLIT_ALIASES[split] if alias in children]
        if not matches:
            continue
        found[split] = matches[0]
        if len(matches) > 1:
            issues.append(Issue("duplicate_split_alias", Severity.WARNING, split=split,
                                params={"used": matches[0].name,
                                        "ignored": ", ".join(m.name for m in matches[1:])}))
    return found


def _split_first_layouts(root: Path, issues: list[Issue]) -> dict[str, tuple[Path, Path | None]]:
    """Resolve ``<root>/<split>/{labels,images}``. Labels may also sit directly in ``<split>``."""
    result: dict[str, tuple[Path, Path | None]] = {}
    for split, split_dir in _match_split_dirs(_subdirs(root, root, issues), issues).items():
        children = _subdirs(split_dir, root, issues)
        label_folder = next((name for name in LABEL_DIR_NAMES if name in children), None)
        labels_dir = children[label_folder] if label_folder else split_dir
        images_dir = children.get("images", split_dir if label_folder is None else None)
        result[split] = (labels_dir, images_dir)
    return result


def _type_first_layouts(root: Path, issues: list[Issue]) -> dict[str, tuple[Path, Path | None]]:
    """Resolve ``<root>/labels/<split>`` and ``<root>/images/<split>``."""
    top = _subdirs(root, root)   # already reported by _split_first_layouts
    if "labels" not in top:
        return {}
    label_splits = _match_split_dirs(_subdirs(top["labels"], root, issues), issues)
    image_splits = _match_split_dirs(_subdirs(top["images"], root), []) if "images" in top else {}
    return {split: (path, image_splits.get(split)) for split, path in label_splits.items()}


def discover_splits(root: Path, check_image_names: bool, issues: list[Issue],
                    max_depth: int = 16, label_extensions: frozenset[str] = LABEL_EXTENSIONS
                    ) -> dict[str, SplitLayout]:
    """Find all splits under ``root`` and list their label (and optionally image) files.

    Args:
        root: Resolved dataset root.
        check_image_names: If ``True``, image file *names* are listed for orphan checks.
        issues: Receives discovery findings.
        max_depth: Maximum folder nesting below a split's labels/images folder.
        label_extensions: Suffixes of annotation files (YOLO ``.txt`` by default).

    Returns:
        Split layouts keyed by canonical split name, in :data:`SPLIT_ORDER`. Empty if none found.
    """
    # Split-first wins per split; type-first fills splits it does not provide (mixed layouts).
    raw = _type_first_layouts(root, issues)
    raw.update(_split_first_layouts(root, issues))
    if not raw:
        return {}
    layouts: dict[str, SplitLayout] = {}
    for split in SPLIT_ORDER:
        if split not in raw:
            severity = Severity.INFO if split == "test" else Severity.WARNING
            issues.append(Issue("missing_split", severity, split=split, params={"split": split}))
            continue
        labels_dir, images_dir = raw[split]
        skip = frozenset({images_dir}) if images_dir is not None and images_dir != labels_dir else frozenset()
        label_files = [
            path for path in walk_files(labels_dir, root, label_extensions, issues, max_depth, skip)
            if path.name.lower() not in NON_LABEL_FILES
        ]
        image_keys: frozenset[str] | None = None
        n_images: int | None = None
        if check_image_names and images_dir is not None:
            image_files = walk_files(images_dir, root, IMAGE_EXTENSIONS, issues, max_depth)
            image_keys = frozenset(rel_posix(p.with_suffix(""), images_dir) for p in image_files)
            # Labels directly in the split folder and no image beside them: the images are elsewhere, not zero.
            n_images = None if images_dir == labels_dir and not image_files and label_files else len(image_files)
        dir_name = labels_dir.parent.name if labels_dir.name.lower() in LABEL_DIR_NAMES else labels_dir.name
        layouts[split] = SplitLayout(split, dir_name, labels_dir, images_dir, label_files, image_keys, n_images)
        if not label_files:
            issues.append(Issue("empty_split", Severity.WARNING, split=split, params={"folder": dir_name}))
    return layouts
