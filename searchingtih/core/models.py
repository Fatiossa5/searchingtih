"""Core data structures produced by the loader and consumed by every analysis module.

Analysis modules must treat :class:`Dataset` and its DataFrames as **read-only**: derived
columns are computed on local copies, never written back into ``dataset.boxes``/``files``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from searchingtih.core.issues import Issue

#: Canonical split names in display order.
SPLIT_ORDER: tuple[str, ...] = ("train", "valid", "test")
#: The training split (reference for consistency, leakage and out-of-distribution checks).
TRAIN: str = SPLIT_ORDER[0]
#: Column label for "all splits combined" in split × class tables.
TOTAL: str = "all"
#: Normalized box coordinate columns of :attr:`Dataset.boxes`.
COORD_COLUMNS: tuple[str, ...] = ("x_center", "y_center", "width", "height")
#: Shared dtype for every ``split`` column, so frames from different datasets align.
SPLIT_DTYPE = pd.CategoricalDtype(categories=list(SPLIT_ORDER), ordered=True)

#: Schema of :attr:`Dataset.boxes` — one row per syntactically valid label line.
#: ``file_id`` joins to :attr:`Dataset.files`; ``file`` is kept (categorical) for reporting.
BOX_SCHEMA: dict[str, object] = {
    "split": SPLIT_DTYPE,
    "file_id": "int32",
    "file": "category",
    "line": "int32",
    "class_id": "int64",
    "x_center": "float64",
    "y_center": "float64",
    "width": "float64",
    "height": "float64",
}

#: Schema of :attr:`Dataset.files` — one row per label file; ``file_id`` equals the row position.
FILE_SCHEMA: dict[str, object] = {
    "file_id": "int32",
    "split": SPLIT_DTYPE,
    "file": "string",
    "key": "string",
    "n_boxes": "int32",
    "n_bad_lines": "int32",
    "is_empty": "bool",
    "encoding": "category",
}

BOX_COLUMNS: tuple[str, ...] = tuple(BOX_SCHEMA)
FILE_COLUMNS: tuple[str, ...] = tuple(FILE_SCHEMA)


def frame_from_columns(columns: dict[str, list], schema: dict[str, object]) -> pd.DataFrame:
    """Build a DataFrame from column lists and enforce ``schema`` dtypes.

    Args:
        columns: ``{column_name: values}``; must contain every schema column.
        schema: Column name → dtype mapping.

    Returns:
        A DataFrame with exactly the schema columns, in schema order.
    """
    frame = pd.DataFrame({name: columns[name] for name in schema})
    return frame.astype(schema)


def empty_frame(schema: dict[str, object]) -> pd.DataFrame:
    """Zero-row DataFrame with exactly the schema columns and dtypes (empty results keep types)."""
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in schema.items()})


def percent(part: float | int, whole: float | int) -> float:
    """``100 * part / whole``, or ``0.0`` when ``whole`` is zero."""
    return 100.0 * part / whole if whole else 0.0


@dataclass
class SplitLayout:
    """Where a split's files live on disk.

    Attributes:
        name: Canonical split name (``train``/``valid``/``test``).
        dir_name: The folder name actually found (e.g. ``val``).
        labels_dir: Directory holding the label ``.txt`` files.
        images_dir: Directory holding images, if one exists.
        label_files: Label files found (sorted, inside the dataset root).
        image_keys: Image paths relative to ``images_dir`` without extension, used only to
            match labels by *name*. ``None`` when the check is disabled or no images dir exists.
        n_images: Image files found by the same listing (``None`` like ``image_keys``).
    """

    name: str
    dir_name: str
    labels_dir: Path
    images_dir: Path | None
    label_files: list[Path] = field(default_factory=list)
    image_keys: frozenset[str] | None = None
    n_images: int | None = None


@dataclass(frozen=True)
class ClassInfo:
    """Class names and where they came from.

    Attributes:
        names: Class names indexed by class id.
        source: ``"classes.txt"``, the YAML file name, or ``"inferred"``.
    """

    names: list[str]
    source: str


@dataclass(frozen=True)
class Dataset:
    """A loaded YOLO dataset: metadata, parsed boxes and all loader findings.

    Attributes:
        root: Resolved dataset root directory.
        name: Display name (root folder name).
        classes: Class names and their source.
        splits: Split layouts keyed by canonical name, in :data:`SPLIT_ORDER`.
        boxes: Parsed boxes, schema :data:`BOX_SCHEMA`.
        files: Per-label-file summary, schema :data:`FILE_SCHEMA`.
        issues: Findings from loading and parsing.
        format: Annotation format the boxes were read from (``formats.YOLO``, ``VOC``, ``COCO``, …).
    """

    root: Path
    name: str
    classes: ClassInfo
    splits: dict[str, SplitLayout]
    boxes: pd.DataFrame
    files: pd.DataFrame
    issues: list[Issue] = field(default_factory=list)
    format: str = "yolo"

    @property
    def class_names(self) -> list[str]:
        """Class names indexed by class id."""
        return self.classes.names

    @property
    def num_classes(self) -> int:
        """Number of known classes."""
        return len(self.classes.names)

    @property
    def num_label_files(self) -> int:
        """Total number of label files (≈ annotated images) across splits."""
        return len(self.files)

    @property
    def num_images(self) -> int | None:
        """Image files across splits, counted by name; ``None`` unless every split was listed."""
        counts = [layout.n_images for layout in self.splits.values()]
        return None if None in counts else sum(counts)

    @property
    def num_boxes(self) -> int:
        """Total number of syntactically valid boxes across splits."""
        return len(self.boxes)
