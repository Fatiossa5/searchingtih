"""Load a YOLO dataset from disk into a :class:`~searchingtih.core.models.Dataset`.

Steps: validate the root → discover splits → read class names → parse every label file
→ match label/image *names* (optional) → infer class names if no class file exists.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from searchingtih.core.class_names import INFERRED_SOURCE, placeholder_name, read_class_names
from searchingtih.core.discovery import discover_splits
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
    rels = [path.relative_to(root).as_posix() for path in layout.label_files]
    for path, rel, decoded in zip(layout.label_files, rels,
                                  _read_in_order(layout.label_files, rels, layout.name, options)):
        tick()
        if isinstance(decoded, Issue):
            issues.append(decoded)
            continue
        parsed = parse_label_text(decoded.text, layout.name, rel, options.max_class_id,
                                  options.max_issues_per_file)
        issues.extend(parsed.issues)
        key = path.relative_to(layout.labels_dir).with_suffix("").as_posix()
        collector.add_file(layout.name, rel, key, parsed, decoded.encoding)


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
    for key in images_left:
        images_by_name.setdefault(key.rsplit("/", 1)[-1], []).append(key)
    still_missing: set[str] = set()
    for key in labels_left:
        candidates = images_by_name.get(key.rsplit("/", 1)[-1])
        if candidates:
            images_left.discard(candidates.pop())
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
        image_by_key = {_normalize_key(k): k for k in layout.image_keys}
        if not image_by_key and file_by_key:
            issues.append(Issue("images_dir_empty", Severity.WARNING, split=split))
            continue
        labels_left, images_left = _unmatched(set(file_by_key), set(image_by_key))
        for key in sorted(images_left):
            issues.append(Issue("image_without_label", Severity.INFO, split=split,
                                params={"image": image_by_key[key]}))
        for key in sorted(labels_left):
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
    """Load a YOLO dataset by reading only metadata and label files.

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

    layouts = discover_splits(root, options.check_image_names, issues, options.max_dir_depth)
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
    for layout in layouts.values():
        _parse_split(layout, root, options, collector, issues, tick)

    boxes, files = collector.frames()
    if options.check_image_names:
        _check_orphans(layouts, files, issues)
    if class_info is None:
        class_info = _infer_classes(boxes, issues)

    return Dataset(root=root, name=root.name, classes=class_info, splits=layouts,
                   boxes=boxes, files=files, issues=issues)
