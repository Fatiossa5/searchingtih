"""User-tunable loader settings and safety limits (single source of truth)."""

from __future__ import annotations

from dataclasses import dataclass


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
