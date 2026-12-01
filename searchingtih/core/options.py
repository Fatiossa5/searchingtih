"""User-tunable settings and safety limits (single source of truth for thresholds).

Every options class validates itself on construction and raises
``SearchingtihError("invalid_option", name=..., value=...)`` for wrong types or out-of-range
values, so settings coming from the GUI or a config file can never silently produce nonsense.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from searchingtih.core.errors import SearchingtihError

#: Hard upper bound for ``max_boxes_for_pairwise`` (n² pairs per file beyond this get too costly).
PAIRWISE_LIMIT_CAP = 5000


def _check_int(owner: Any, name: str, minimum: int, maximum: int | None = None) -> None:
    """Require ``owner.name`` to be an ``int`` (not bool) within ``[minimum, maximum]``."""
    value = getattr(owner, name)
    ok = isinstance(value, int) and not isinstance(value, bool) and value >= minimum
    if ok and maximum is not None:
        ok = value <= maximum
    if not ok:
        raise SearchingtihError("invalid_option", name=name, value=repr(value))


def _check_float(owner: Any, name: str, minimum: float, maximum: float | None = None,
                 min_inclusive: bool = True) -> None:
    """Require ``owner.name`` to be a finite real number within the given range."""
    value = getattr(owner, name)
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if ok:
        ok = value >= minimum if min_inclusive else value > minimum
    if ok and maximum is not None:
        ok = value <= maximum
    if not ok:
        raise SearchingtihError("invalid_option", name=name, value=repr(value))


@dataclass(frozen=True)
class LoadOptions:
    """Loader settings.

    Attributes:
        check_image_names: Compare label and image file *names* to find orphans.
        max_label_file_bytes: Label files larger than this are skipped and reported.
        max_metadata_bytes: Size limit for ``classes.txt`` / ``data.yaml``.
        max_class_id: Largest accepted class id; larger ids are format errors. Guards against
            absurd ids exhausting memory when class names must be inferred.
        max_class_name_chars: Class names are truncated to this length.
        max_issues_per_file: Per-line issues recorded per label file; the rest are summarized.
        max_dir_depth: Maximum folder nesting below a split folder.
        progress_every: Report progress every N parsed files.
    """

    check_image_names: bool = True
    max_label_file_bytes: int = 5_000_000
    max_metadata_bytes: int = 1_000_000
    max_class_id: int = 100_000
    max_class_name_chars: int = 256
    max_issues_per_file: int = 50
    max_dir_depth: int = 16
    progress_every: int = 200

    def __post_init__(self) -> None:
        if not isinstance(self.check_image_names, bool):
            raise SearchingtihError("invalid_option", name="check_image_names", value=repr(self.check_image_names))
        for name in ("max_label_file_bytes", "max_metadata_bytes", "max_class_id", "max_class_name_chars",
                     "progress_every"):
            _check_int(self, name, 1)
        _check_int(self, "max_issues_per_file", 0)
        _check_int(self, "max_dir_depth", 0)


@dataclass(frozen=True)
class ValidationOptions:
    """Label validation thresholds.

    Attributes:
        near_duplicate_iou: Same-class boxes in one file with IoU ≥ this are near-duplicates;
            different-class boxes at or above it are reported as conflicting labels. Range ``(0, 1]``.
        exact_tolerance: Boxes whose coordinates all differ by at most this (``<=``) are exact
            duplicates.
        edge_tolerance: Allowed overshoot beyond the image border before a box is reported as
            extending outside the image (absorbs rounding in exported labels).
        max_boxes_for_pairwise: Files with more *valid* boxes skip the pairwise duplicate check
            (reported as info) to keep run time bounded. Range ``[2, PAIRWISE_LIMIT_CAP]``.

    Note:
        Range checks use float64. Ultralytics converts labels to float32, so overshoots
        smaller than ~1e-7 (e.g. ``1.00000005``) are rejected here but accepted there.
    """

    near_duplicate_iou: float = 0.9
    exact_tolerance: float = 1e-6
    edge_tolerance: float = 1e-3
    max_boxes_for_pairwise: int = 1000

    def __post_init__(self) -> None:
        _check_float(self, "near_duplicate_iou", 0.0, 1.0, min_inclusive=False)
        _check_float(self, "exact_tolerance", 0.0, 1.0)
        _check_float(self, "edge_tolerance", 0.0, 1.0)
        _check_int(self, "max_boxes_for_pairwise", 2, PAIRWISE_LIMIT_CAP)


@dataclass(frozen=True)
class DistributionOptions:
    """Thresholds for split-consistency analysis.

    Attributes:
        consistency_ratio: A class is flagged when its share in an evaluation split differs from
            its train share by more than this factor (e.g. 2.0 → half or double). Must be > 1.
        min_share_diff_pp: …and the absolute difference is at least this many percentage points
            (suppresses noise for very rare classes).
    """

    consistency_ratio: float = 2.0
    min_share_diff_pp: float = 1.0

    def __post_init__(self) -> None:
        _check_float(self, "consistency_ratio", 1.0, min_inclusive=False)
        _check_float(self, "min_share_diff_pp", 0.0, 100.0)
