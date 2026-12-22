"""Load a detection dataset from disk into a :class:`~searchingtih.core.models.Dataset`.

Steps: validate the root → discover splits and the annotation format → read class names → parse
every annotation file → match label/image *names* (optional) → infer class names if none are known.

YOLO ``.txt`` labels are the native format. When a dataset has none, Pascal VOC, COCO/CreateML,
CSV and TFRecord annotations are looked for (see :mod:`searchingtih.core.formats`) and converted
to the same normalized box table, so every analysis works on them unchanged.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from searchingtih.core.class_names import INFERRED_SOURCE, placeholder_name, read_class_names
from searchingtih.core import formats
from searchingtih.core.discovery import discover_splits, display_text, rel_posix, walk_files
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.models import (BOX_SCHEMA, FILE_SCHEMA, ClassInfo, Dataset, SplitLayout,
                                      frame_from_columns)
from searchingtih.core.options import LoadOptions
from searchingtih.core.parser import ParsedLabelFile, parse_label_text
from searchingtih.core.textio import DecodedText, read_text_or_issue

__all__ = ["CancelCheck", "LoadOptions", "ProgressCallback", "load_dataset"]

#: ``progress(done, total)`` — called while label files are parsed.
ProgressCallback = Callable[[int, int], None]
#: Returns ``True`` when the caller wants to abort.
CancelCheck = Callable[[], bool]

#: Files read ahead by the thread pool at most (bounds memory).
_READ_WINDOW = 512


class _Collector:
    """Accumulates parsed rows column-wise (cheaper than building DataFrames per file)."""

    def __init__(self) -> None:
        self.boxes: dict[str, list[object]] = {name: [] for name in BOX_SCHEMA}
        self.files: dict[str, list[object]] = {name: [] for name in FILE_SCHEMA}

    def add_file(self, split: str, rel: str, key: str, parsed: ParsedLabelFile, encoding: str) -> None:
        """Append one parsed label file and its boxes."""
        file_id = len(self.files["file_id"])
        n = parsed.n_boxes
        self.files["file_id"].append(file_id)
        self.files["split"].append(split)
        self.files["file"].append(rel)
        self.files["key"].append(key)
        self.files["n_boxes"].append(n)
        self.files["n_bad_lines"].append(parsed.n_bad_lines)
        self.files["is_empty"].append(parsed.is_empty)
        self.files["encoding"].append(encoding)
        if n == 0:
            return
        self.boxes["split"].extend([split] * n)
        self.boxes["file_id"].extend([file_id] * n)
        self.boxes["file"].extend([rel] * n)
        self.boxes["line"].extend(parsed.lines)
        self.boxes["class_id"].extend(parsed.class_ids)
        xs, ys, ws, hs = zip(*parsed.coords)
        self.boxes["x_center"].extend(xs)
        self.boxes["y_center"].extend(ys)
        self.boxes["width"].extend(ws)
        self.boxes["height"].extend(hs)

    def add_record(self, split: str, record: formats.ImageRecord, class_ids: list[int]) -> None:
        """Append one image read from a non-YOLO annotation file."""
        parsed = ParsedLabelFile(lines=record.lines, class_ids=class_ids, coords=record.coords,
                                 n_bad_lines=record.n_bad, is_empty=record.is_empty)
        self.add_file(split, record.file, record.key, parsed, record.encoding)

    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return ``(boxes, files)`` DataFrames with schema dtypes."""
        return frame_from_columns(self.boxes, BOX_SCHEMA), frame_from_columns(self.files, FILE_SCHEMA)


def _resolve_root(path: str | Path) -> Path:
    """Resolve and validate the dataset root directory.

    Surrounding whitespace and quotes (common when pasting from Explorer) are stripped;
    an empty path is treated as not found instead of silently meaning the working directory.
    """
    text = str(path).strip().strip("\"'").strip()
    if not text:
        raise SearchingtihError("dataset_not_found", path=str(path))
    root = Path(text).expanduser()
    if not root.exists():
        raise SearchingtihError("dataset_not_found", path=str(root))
    if not root.is_dir():
        raise SearchingtihError("not_a_directory", path=str(root))
    try:
        return root.resolve(strict=True)
    except OSError as exc:
        raise SearchingtihError("permission_denied", path=str(root)) from exc


def _read_in_order(paths: list[Path], rels: list[str], split: str, options: LoadOptions
                   ) -> Iterator[DecodedText | Issue]:
    """Read files with a bounded thread pool, yielding results in input order.

    Reading is I/O bound (and slow on first access because of antivirus scanning), so threads
    help; at most ``_READ_WINDOW`` files are in flight to keep memory bounded.
    """
    def read(index: int) -> DecodedText | Issue:
        return read_text_or_issue(paths[index], options.max_label_file_bytes, split, rels[index])

    if options.read_workers <= 1:
        yield from (read(i) for i in range(len(paths)))
        return
    executor = ThreadPoolExecutor(max_workers=options.read_workers, thread_name_prefix="searchingtih-read")
    try:
        for begin in range(0, len(paths), _READ_WINDOW):
            yield from executor.map(read, range(begin, min(begin + _READ_WINDOW, len(paths))))
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _parse_split(layout: SplitLayout, root: Path, options: LoadOptions, collector: _Collector,
                 issues: list[Issue], tick: Callable[[], None]) -> None:
    """Parse all label files of one split into ``collector`` (reading is parallel, parsing is not)."""
    rels = [rel_posix(path, root) for path in layout.label_files]
    for path, rel, decoded in zip(layout.label_files, rels,
                                  _read_in_order(layout.label_files, rels, layout.name, options)):
        tick()
        if isinstance(decoded, Issue):
            issues.append(decoded)
            continue
        parsed = parse_label_text(decoded.text, layout.name, rel, options.max_class_id,
                                  options.max_issues_per_file)
        issues.extend(parsed.issues)
        key = rel_posix(path.with_suffix(""), layout.labels_dir)
        collector.add_file(layout.name, rel, key, parsed, decoded.encoding)


def _discover(root: Path, options: LoadOptions, issues: list[Issue]) -> tuple[str, dict[str, SplitLayout]]:
    """Find the splits and the annotation format.

    YOLO ``.txt`` labels win whenever any exist (unchanged behaviour); otherwise the other formats
    are tried in :data:`formats.FORMAT_EXTENSIONS` order (without listing images) and the first one
    with files is discovered once more with the caller's image-name setting.
    """
    yolo_issues: list[Issue] = []
    layouts = discover_splits(root, options.check_image_names, yolo_issues, options.max_dir_depth)
    if not layouts or any(layout.label_files for layout in layouts.values()):
        issues.extend(yolo_issues)
        return formats.YOLO, layouts
    for fmt, extensions in formats.FORMAT_EXTENSIONS.items():
        found = discover_splits(root, False, [], options.max_dir_depth, extensions)
        if any(layout.label_files for layout in found.values()):
            check_images = options.check_image_names and fmt != formats.TFRECORD  # images live in the records
            return fmt, discover_splits(root, check_images, issues, options.max_dir_depth, extensions)
    issues.extend(yolo_issues)
    return formats.YOLO, layouts


def _label_map(layout: SplitLayout, root: Path, options: LoadOptions, issues: list[Issue]) -> dict[int, str]:
    """TFRecord class names from ``*.pbtxt`` next to the records, or in the dataset root."""
    suffix = frozenset({formats.LABEL_MAP_SUFFIX})
    candidates = walk_files(layout.labels_dir, root, suffix, issues, 1) + walk_files(root, root, suffix, [], 0)
    for path in candidates:
        decoded = read_text_or_issue(path, options.max_metadata_bytes, layout.name, rel_posix(path, root))
        if isinstance(decoded, Issue):
            issues.append(decoded)
            continue
        names = formats.parse_label_map(decoded.text, options.max_class_name_chars)
        if names:
            return names
    return {}


def _read_file(fmt: str, path: Path, layout: SplitLayout, root: Path, options: LoadOptions,
               label_map: dict[int, str]) -> formats.ReadResult | Issue:
    """Read one annotation file; any malformed content becomes an issue, never a crash."""
    rel = rel_posix(path, root)
    limit = options.max_label_file_bytes if fmt == formats.VOC else options.max_annotation_file_bytes
    raw = read_text_or_issue(path, limit, layout.name, rel, binary=fmt == formats.TFRECORD)
    if isinstance(raw, Issue):
        return raw
    prefix = rel_posix(path.parent, root)
    prefix = "" if prefix == "." else prefix
    chars, max_issues = options.max_class_name_chars, options.max_issues_per_file
    try:
        if fmt == formats.VOC:
            key = rel_posix(path.with_suffix(""), layout.labels_dir)
            result = formats.read_voc(raw.text, layout.name, rel, key, chars, max_issues)
        elif fmt == formats.COCO:
            size = (options.createml_image_size, options.createml_image_size)
            result = formats.read_json(raw.text, layout.name, rel, prefix, chars, max_issues, size)
        elif fmt == formats.CSV:
            result = formats.read_csv(raw.text, layout.name, rel, prefix, chars, max_issues)
        else:
            result = formats.read_tfrecord(raw, layout.name, rel, prefix, label_map, chars, max_issues)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, RecursionError,
            OverflowError) as exc:
        # Safety net: the readers validate what they use, but one odd file must not stop the analysis.
        return Issue("annotation_file_invalid", Severity.ERROR, split=layout.name, file=rel,
                     params={"format": fmt, "reason": f"{type(exc).__name__}: {exc}"[:120]})
    encoding = "binary" if isinstance(raw, bytes) else raw.encoding
    for record in result.records:
        record.encoding = encoding
    return result


def _cap_classes(names: list[str], records: list[formats.ImageRecord], limit: int, issues: list[Issue]) -> list[str]:
    """Keep at most ``limit`` classes; boxes of further names count as unreadable objects."""
    if len(names) <= limit:
        return names
    issues.append(Issue("too_many_classes", Severity.ERROR, params={"count": len(names), "limit": limit}))
    kept = set(names[:limit])
    for record in records:
        keep = [i for i, name in enumerate(record.names) if name in kept]
        if len(keep) < len(record.names):
            record.n_bad += len(record.names) - len(keep)
            record.lines = [record.lines[i] for i in keep]
            record.coords = [record.coords[i] for i in keep]
            record.names = [record.names[i] for i in keep]
    return names[:limit]


def _load_annotations(fmt: str, layouts: dict[str, SplitLayout], root: Path, options: LoadOptions,
                      class_info: ClassInfo | None, collector: _Collector, issues: list[Issue],
                      tick: Callable[[], None]) -> tuple[ClassInfo, str]:
    """Read every split of a non-YOLO dataset and map class names to ids.

    Class order: names from ``classes.txt``/``data.yaml`` if present, else the names the files
    declare (COCO categories, TFRecord label map), then any further names alphabetically.

    Returns:
        The class info and the detected format (COCO vs. CreateML is decided by the first readable file).
    """
    per_split: list[tuple[str, formats.ImageRecord]] = []
    declared: dict[str, None] = {}          # ordered set
    detected, first = fmt, ""
    for layout in layouts.values():
        label_map = _label_map(layout, root, options, issues) if fmt == formats.TFRECORD else {}
        for path in layout.label_files:
            tick()
            result = _read_file(fmt, path, layout, root, options, label_map)
            if isinstance(result, Issue):
                issues.append(result)
                continue
            issues.extend(result.issues)
            if result.format and not first:
                detected, first = result.format, display_text(path.name)
            per_split.extend((layout.name, record) for record in result.records)
            declared.update(dict.fromkeys(result.categories))
    base = list(class_info.names) if class_info is not None else list(declared)
    seen = set(base)
    names = base + sorted({n for _, r in per_split for n in r.names} - seen)
    names = _cap_classes(names, [r for _, r in per_split], options.max_class_id + 1, issues)
    index = {name: i for i, name in enumerate(names)}
    for split, record in per_split:
        collector.add_record(split, record, [index[n] for n in record.names])
    if class_info is not None:
        source = class_info.source
    else:
        source = "*" + Path(first).suffix if detected == formats.VOC else first or detected
    return ClassInfo(names, source), detected


def _normalize_key(key: str) -> str:
    """Case-fold keys on case-insensitive file systems (Windows)."""
    return key.casefold() if os.name == "nt" else key


def _unmatched(label_keys: set[str], image_keys: set[str]) -> tuple[set[str], set[str]]:
    """Match label and image keys by relative path, then by bare file name for the leftovers.

    Returns:
        ``(labels_without_image, images_without_label)`` as normalized keys.
    """
    labels_left = label_keys - image_keys
    images_left = image_keys - label_keys
    if not labels_left or not images_left:
        return labels_left, images_left
    images_by_name: dict[str, list[str]] = {}
    for key in sorted(images_left, reverse=True):   # sorted: the same pairing on every run and OS
        images_by_name.setdefault(key.rsplit("/", 1)[-1], []).append(key)
    still_missing: set[str] = set()
    for key in sorted(labels_left):
        candidates = images_by_name.get(key.rsplit("/", 1)[-1])
        if candidates:
            images_left.discard(candidates.pop())   # the alphabetically first remaining image
        else:
            still_missing.add(key)
    return still_missing, images_left


def _check_orphans(layouts: dict[str, SplitLayout], files: pd.DataFrame, issues: list[Issue]) -> None:
    """Report images without labels and labels without images (by name only)."""
    for split, layout in layouts.items():
        if layout.image_keys is None:
            continue
        split_files = files.loc[files["split"] == split]
        file_by_key = {_normalize_key(k): f for k, f in zip(split_files["key"], split_files["file"])}
        image_by_key = {_normalize_key(k): k for k in sorted(layout.image_keys, reverse=True)}  # first name wins
        if not image_by_key and file_by_key:
            issues.append(Issue("images_dir_empty", Severity.WARNING, split=split))
            continue
        labels_left, images_left = _unmatched(set(file_by_key), set(image_by_key))
        for key in sorted(images_left, key=lambda k: image_by_key[k]):   # by the shown name on every OS
            issues.append(Issue("image_without_label", Severity.INFO, split=split,
                                params={"image": image_by_key[key]}))
        for key in sorted(labels_left, key=lambda k: file_by_key[k]):
            issues.append(Issue("label_without_image", Severity.WARNING, split=split, file=file_by_key[key]))


def _infer_classes(boxes: pd.DataFrame, issues: list[Issue]) -> ClassInfo:
    """Build placeholder class names up to the largest class id seen (ids are already bounded).

    ``no_class_file`` is only reported when no class file exists at all; if one existed but was
    unusable, :func:`read_class_names` has already recorded ``class_file_unusable``.
    """
    if not any(issue.code == "class_file_unusable" for issue in issues):
        issues.append(Issue("no_class_file", Severity.WARNING))
    valid_ids = boxes.loc[boxes["class_id"] >= 0, "class_id"]
    count = int(valid_ids.max()) + 1 if not valid_ids.empty else 0
    return ClassInfo([placeholder_name(i) for i in range(count)], INFERRED_SOURCE)


def load_dataset(path: str | Path, options: LoadOptions | None = None,
                 progress: ProgressCallback | None = None, should_cancel: CancelCheck | None = None) -> Dataset:
    """Load a detection dataset by reading only metadata and annotation files.

    Args:
        path: Dataset root folder.
        options: Loader settings; defaults are used if omitted.
        progress: Optional ``progress(done, total)`` callback.
        should_cancel: Optional callable; when it returns ``True`` loading stops.

    Returns:
        The loaded dataset with all non-fatal findings in :attr:`Dataset.issues`.

    Raises:
        SearchingtihError: If the folder is missing, not a directory, unreadable,
            contains no recognizable split, or loading was cancelled.
    """
    options = options or LoadOptions()
    root = _resolve_root(path)
    issues: list[Issue] = []

    fmt, layouts = _discover(root, options, issues)
    if not layouts:
        raise SearchingtihError("no_splits_found", path=str(root))
    class_info = read_class_names(root, options.max_metadata_bytes, issues, options.max_class_id,
                                  options.max_class_name_chars)

    total = sum(len(layout.label_files) for layout in layouts.values())
    done = 0

    def tick() -> None:
        nonlocal done
        if should_cancel is not None and should_cancel():
            raise SearchingtihError("cancelled")
        done += 1
        if progress is not None and (done % options.progress_every == 0 or done == total):
            progress(done, total)

    collector = _Collector()
    if fmt == formats.YOLO:
        for layout in layouts.values():
            _parse_split(layout, root, options, collector, issues, tick)
    else:
        class_info, fmt = _load_annotations(fmt, layouts, root, options, class_info, collector, issues, tick)

    boxes, files = collector.frames()
    if options.check_image_names:
        _check_orphans(layouts, files, issues)
    if class_info is None:
        class_info = _infer_classes(boxes, issues)

    return Dataset(root=root, name=display_text(root.name), classes=class_info, splits=layouts,
                   boxes=boxes, files=files, issues=issues, format=fmt)
