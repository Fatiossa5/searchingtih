"""Semantic validation of parsed labels.

Checks (all vectorized over :attr:`Dataset.boxes`):

* box level — unknown class id, center outside ``[0, 1]``, non-positive or > 1 size,
  box extending beyond the image border;
* pair level (within one file) — exact duplicates, near duplicates (high IoU, same class),
  conflicting labels (high IoU, different class);
* dataset level — classes never used, empty label files (background images), and images that
  Ultralytics would drop from training as corrupt.

Box/pair findings are returned as a DataFrame (one row per finding) instead of Python
objects, so millions of boxes stay cheap to filter and report.

Note on training behaviour: Ultralytics rejects a *whole image* when any of its label lines is
malformed, has an unknown/negative class id, or a coordinate outside ``[0, 1]`` (negative sizes
included). Zero-size boxes are not rejected there. :attr:`ValidationResult.dropped_file_ids`
mirrors this so reports can show how many images training would silently lose.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from searchingtih.core.boxmath import count_group_pairs, group_pairs, oversized_groups, paired_iou
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.models import SPLIT_DTYPE, Dataset
from searchingtih.core.options import ValidationOptions

#: ``progress(done, total)`` in units of box pairs compared.
ProgressCallback = Callable[[int, int], None]
CancelCheck = Callable[[], bool]

#: Schema of :attr:`ValidationResult.findings`.
FINDING_SCHEMA: dict[str, object] = {
    "code": "category",
    "severity": "category",
    "split": SPLIT_DTYPE,
    "file_id": "int32",
    "file": "string",
    "line": "int32",
    "related_line": "Int32",   # nullable: only set for pair findings
    "class_id": "int64",
    "value": "float64",        # IoU for pair findings, NaN otherwise
}
_COORDS = ["x_center", "y_center", "width", "height"]
_BOX_KEYS = ["split", "file_id", "file", "line", "class_id"]
#: When one box gets several pair findings, only the most specific one is kept.
_PAIR_PRIORITY = {"duplicate_box": 0, "near_duplicate_box": 1}


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of :func:`validate_dataset`.

    Attributes:
        findings: Box- and pair-level problems, schema :data:`FINDING_SCHEMA`.
        valid_mask: Boolean array aligned with ``dataset.boxes`` rows; ``True`` for boxes that
            pass all hard checks (known class, center in range, 0 < size ≤ 1). Downstream
            analyses should use only these boxes.
        dropped_file_ids: Files Ultralytics would skip as corrupt (see module docstring).
        issues: Dataset-level findings (unused classes, background images, dropped images, …).
        n_format_errors: Unparseable lines reported by the loader.
    """

    findings: pd.DataFrame
    valid_mask: np.ndarray
    dropped_file_ids: np.ndarray
    issues: list[Issue] = field(default_factory=list)
    n_format_errors: int = 0

    @property
    def n_invalid_boxes(self) -> int:
        """Boxes that parsed but failed a hard check."""
        return int((~self.valid_mask).sum())

    @property
    def n_bad_lines(self) -> int:
        """All unusable label lines: format errors plus invalid boxes ("Hatalı satır" card)."""
        return self.n_format_errors + self.n_invalid_boxes

    def counts_by_code(self) -> dict[str, int]:
        """Number of findings and dataset-level issues per code."""
        counts = {str(code): int(n) for code, n in self.findings["code"].value_counts().items() if n}
        for issue in self.issues:
            counts[issue.code] = counts.get(issue.code, 0) + 1
        return counts


@dataclass
class _BoxChecks:
    """Boolean masks of the box-level checks (aligned with ``dataset.boxes``)."""

    unknown: np.ndarray
    center_bad: np.ndarray
    size_negative: np.ndarray
    size_zero: np.ndarray
    size_too_large: np.ndarray
    exceeds: np.ndarray

    @property
    def valid(self) -> np.ndarray:
        return ~(self.unknown | self.center_bad | self.size_negative | self.size_zero | self.size_too_large)

    @property
    def rejected_by_trainer(self) -> np.ndarray:
        """Boxes that make Ultralytics drop the whole image (zero size does not)."""
        return self.unknown | self.center_bad | self.size_negative | self.size_too_large


def _finding_rows(boxes: pd.DataFrame, rows: np.ndarray, code: str, severity: Severity,
                  related_line: np.ndarray | None = None, value: np.ndarray | None = None) -> pd.DataFrame:
    """Build finding rows for the given box row positions."""
    frame = boxes.iloc[rows][_BOX_KEYS].reset_index(drop=True)
    frame["file"] = frame["file"].astype(str)
    frame.insert(0, "code", code)
    frame.insert(1, "severity", severity.value)
    frame["related_line"] = pd.array(related_line if related_line is not None else [pd.NA] * len(rows),
                                      dtype="Int32")
    frame["value"] = value if value is not None else np.nan
    return frame[list(FINDING_SCHEMA)]


def _empty_findings() -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in FINDING_SCHEMA.items()})


def _box_checks(boxes: pd.DataFrame, num_classes: int, options: ValidationOptions) -> _BoxChecks:
    """Evaluate all per-box range checks."""
    cls = boxes["class_id"].to_numpy()
    x, y, w, h = (boxes[c].to_numpy() for c in _COORDS)
    unknown = (cls < 0) | (cls >= num_classes)
    center_bad = (x < 0) | (x > 1) | (y < 0) | (y > 1)
    size_negative = (w < 0) | (h < 0)
    size_zero = ~size_negative & ((w == 0) | (h == 0))
    size_too_large = (w > 1) | (h > 1)
    valid = ~(unknown | center_bad | size_negative | size_zero | size_too_large)
    tol = options.edge_tolerance
    exceeds = valid & ((x - w / 2 < -tol) | (x + w / 2 > 1 + tol) | (y - h / 2 < -tol) | (y + h / 2 > 1 + tol))
    return _BoxChecks(unknown, center_bad, size_negative, size_zero, size_too_large, exceeds)


def _box_findings(boxes: pd.DataFrame, checks: _BoxChecks) -> list[pd.DataFrame]:
    """Finding rows for every failed box-level check."""
    table = [
        (checks.unknown, "unknown_class_id", Severity.ERROR),
        (checks.center_bad, "coord_out_of_range", Severity.ERROR),
        (checks.size_negative | checks.size_zero, "non_positive_size", Severity.ERROR),
        (checks.size_too_large, "size_too_large", Severity.ERROR),
        (checks.exceeds, "box_exceeds_image", Severity.WARNING),
    ]
    return [_finding_rows(boxes, np.flatnonzero(mask), code, sev) for mask, code, sev in table if mask.any()]


def _pair_findings(boxes: pd.DataFrame, valid: np.ndarray, options: ValidationOptions,
                   progress: ProgressCallback | None, should_cancel: CancelCheck | None) -> list[pd.DataFrame]:
    """Exact/near duplicates and conflicting labels among valid boxes of the same file."""
    rows = np.flatnonzero(valid)
    coords = boxes[_COORDS].to_numpy()[rows]
    file_ids = boxes["file_id"].to_numpy()[rows]
    classes = boxes["class_id"].to_numpy()[rows]
    lines = boxes["line"].to_numpy()[rows]
    x1 = coords[:, 0] - coords[:, 2] / 2
    x2 = coords[:, 0] + coords[:, 2] / 2
    widths = coords[:, 2]
    # IoU >= t implies horizontal overlap >= t * max(w_a, w_b); slack keeps exact-tolerance copies.
    slack = 2 * options.exact_tolerance
    total = count_group_pairs(file_ids, options.max_boxes_for_pairwise)
    done = 0
    frames: list[pd.DataFrame] = []
    for left, right in group_pairs(file_ids, options.max_boxes_for_pairwise):
        if should_cancel is not None and should_cancel():
            raise SearchingtihError("cancelled")
        done += left.size
        overlap = np.minimum(x2[left], x2[right]) - np.maximum(x1[left], x1[right])
        candidate = overlap >= options.near_duplicate_iou * np.maximum(widths[left], widths[right]) - slack
        left, right = left[candidate], right[candidate]
        if left.size == 0:
            if progress is not None:
                progress(done, total)
            continue
        iou = paired_iou(coords[left], coords[right])
        same_class = classes[left] == classes[right]
        identical = np.abs(coords[left] - coords[right]).max(axis=1) <= options.exact_tolerance
        high = iou >= options.near_duplicate_iou
        table = [
            (same_class & identical, "duplicate_box"),
            (same_class & ~identical & high, "near_duplicate_box"),
            (~same_class & high, "conflicting_class_box"),
        ]
        for mask, code in table:
            if mask.any():
                # Report the later box of each pair, pointing at the earlier line.
                frames.append(_finding_rows(boxes, rows[right[mask]], code, Severity.WARNING,
                                            related_line=lines[left[mask]], value=iou[mask]))
        if progress is not None:
            progress(done, total)
    return frames


def _dedupe(findings: pd.DataFrame) -> pd.DataFrame:
    """One finding per (box, code); a box that is an exact duplicate is not also a near duplicate."""
    findings = findings.drop_duplicates(subset=["code", "file_id", "line"], keep="first")
    priority = findings["code"].astype(str).map(_PAIR_PRIORITY)
    ranked = findings.assign(_priority=priority)
    pair = ranked[ranked["_priority"].notna()].sort_values("_priority", kind="stable")
    keep_pair = pair.drop_duplicates(subset=["file_id", "line"], keep="first").index
    keep = ranked.index[ranked["_priority"].isna()].union(keep_pair)
    return findings.loc[keep]


def _skipped_pairwise(dataset: Dataset, valid: np.ndarray, options: ValidationOptions) -> list[Issue]:
    """Info issues for files too crowded for the pairwise duplicate check."""
    file_ids = dataset.boxes["file_id"].to_numpy()[valid]
    issues = []
    for file_id, n_valid in zip(*oversized_groups(file_ids, options.max_boxes_for_pairwise)):
        row = dataset.files.iloc[int(file_id)]
        issues.append(Issue("pairwise_check_skipped", Severity.INFO, split=str(row["split"]), file=str(row["file"]),
                            params={"count": int(n_valid), "limit": options.max_boxes_for_pairwise}))
    return issues


def _dropped_files(dataset: Dataset, checks: _BoxChecks) -> np.ndarray:
    """File ids Ultralytics would skip: a malformed line or a box rejected by its label check."""
    bad_boxes = dataset.boxes["file_id"].to_numpy()[checks.rejected_by_trainer]
    bad_format = dataset.files.loc[dataset.files["n_bad_lines"] > 0, "file_id"].to_numpy()
    return np.union1d(bad_boxes, bad_format).astype(np.int32)


def _dataset_level(dataset: Dataset, valid: np.ndarray, dropped: np.ndarray) -> list[Issue]:
    """Unused classes, background (empty) label files and dropped images per split."""
    issues: list[Issue] = []
    used = set(np.unique(dataset.boxes["class_id"].to_numpy()[valid]).tolist())
    for class_id, name in enumerate(dataset.class_names):
        if class_id not in used:
            issues.append(Issue("unused_class", Severity.WARNING, params={"class_id": class_id, "name": name}))
    files = dataset.files
    is_dropped = files["file_id"].isin(dropped)
    for split in dataset.splits:
        in_split = files["split"] == split
        total = int(in_split.sum())
        if not total:
            continue
        empty = int((in_split & files["is_empty"]).sum())
        if empty:
            issues.append(Issue("background_images", Severity.INFO, split=split,
                                params={"count": empty, "percent": round(100.0 * empty / total, 1)}))
        lost = int((in_split & is_dropped).sum())
        if lost:
            issues.append(Issue("images_dropped_in_training", Severity.ERROR, split=split,
                                params={"count": lost, "percent": round(100.0 * lost / total, 1)}))
    return issues


def validate_dataset(dataset: Dataset, options: ValidationOptions | None = None,
                     progress: ProgressCallback | None = None,
                     should_cancel: CancelCheck | None = None) -> ValidationResult:
    """Run all semantic label checks on a loaded dataset.

    Args:
        dataset: Dataset produced by :func:`~searchingtih.core.loader.load_dataset` (not modified).
        options: Thresholds; defaults are used if omitted.
        progress: Optional ``progress(done, total)`` callback, in box pairs compared.
        should_cancel: Optional callable; when it returns ``True`` validation stops.

    Returns:
        Findings, the per-box validity mask, dropped images and dataset-level issues.

    Raises:
        SearchingtihError: ``cancelled`` if ``should_cancel`` returned ``True``.
    """
    options = options or ValidationOptions()
    boxes = dataset.boxes
    checks = _box_checks(boxes, dataset.num_classes, options)
    valid = checks.valid
    frames = _box_findings(boxes, checks) + _pair_findings(boxes, valid, options, progress, should_cancel)
    findings = _dedupe(pd.concat(frames, ignore_index=True)) if frames else _empty_findings()
    findings = findings.astype(FINDING_SCHEMA).sort_values(["file_id", "line", "code"], kind="stable")
    dropped = _dropped_files(dataset, checks)
    issues = _skipped_pairwise(dataset, valid, options) + _dataset_level(dataset, valid, dropped)
    n_format_errors = int(dataset.files["n_bad_lines"].sum())
    return ValidationResult(findings.reset_index(drop=True), valid, dropped, issues, n_format_errors)
