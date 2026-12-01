"""Class / split distribution statistics.

All statistics use only boxes that passed validation (``ValidationResult.valid_mask``), so
broken labels do not distort counts. Every label file counts as one image, including empty
(background) files.

Definitions:

* **imbalance ratio** — ``max / min`` object count over classes with at least one object
  (classes with zero objects are reported separately as ``n_zero_classes``).
* **share** — a class's percentage of all objects in a split.
* **consistency** — for each evaluation split (valid/test) and class:

  - *missing*: objects in train but none in the split (metrics for it cannot be measured);
  - *absent_in_train*: objects in the split but none in train (the model cannot learn it) —
    always reported, independent of thresholds;
  - *flagged*: neither of the above, the share differs from the train share by more than
    ``consistency_ratio`` × (either way) **and** by at least ``min_share_diff_pp`` points, **and**
    the observed or expected count in the split is at least ``min_split_count``.

* **split tests** — chi-square test of homogeneity (train vs. split class counts), Jensen-Shannon
  distance (base 2, 0 = identical, 1 = disjoint) and Cramér's V (informational only). A shift is
  *significant* when ``p < shift_alpha`` **and** ``JS >= js_small`` (p alone flags trivial
  differences in big datasets; JS alone is noisy for small splits). ``low_expected_frac`` is the
  share of table cells with expected frequency < 5; above 0.2 the p-value is unreliable.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency

from searchingtih.core.models import TOTAL, TRAIN, Dataset, empty_frame
from searchingtih.core.options import DistributionOptions
from searchingtih.core.validation import ValidationResult

__all__ = ["CONSISTENCY_SCHEMA", "TOTAL", "DistributionResult", "ImbalanceStat", "SplitTest", "analyze_distribution"]

#: Schema of :attr:`DistributionResult.consistency`. ``*_pct`` are percentages of the split's
#: objects (0–100); ``ratio`` = split_pct / train_pct (``inf`` when the class is absent in train);
#: ``diff_pp`` = split_pct − train_pct in percentage points; ``expected_count`` = train_pct × split
#: objects / 100.
CONSISTENCY_SCHEMA: dict[str, object] = {
    "class_id": "int64", "split": "string", "train_count": "int64", "split_count": "int64",
    "expected_count": "float64", "train_pct": "float64", "split_pct": "float64", "ratio": "float64",
    "diff_pp": "float64", "missing": "bool", "absent_in_train": "bool", "flagged": "bool",
}


@dataclass(frozen=True)
class ImbalanceStat:
    """Most and least frequent class (among classes with ≥ 1 object) and their ratio."""

    max_class_id: int
    max_count: int
    min_class_id: int
    min_count: int
    ratio: float
    n_zero_classes: int


@dataclass(frozen=True)
class SplitTest:
    """Statistical comparison of one evaluation split's class distribution with train's."""

    split: str
    chi2: float
    p_value: float
    dof: int
    cramers_v: float
    js_distance: float
    low_expected_frac: float
    significant: bool
    level: str  # "none" | "small" | "medium" | "large"


@dataclass(frozen=True)
class DistributionResult:
    """Outcome of :func:`analyze_distribution`.

    Attributes:
        split_summary: Per split: ``files``, ``background_files``, ``boxes``, ``file_pct``, ``box_pct``.
        class_boxes: Objects per class (rows = class id) and split (+ :data:`TOTAL` column).
        class_images: Images containing each class, same layout as ``class_boxes``.
        imbalance: Imbalance per split and for :data:`TOTAL`; ``None`` if no objects.
        consistency: One row per (class, evaluation split), schema :data:`CONSISTENCY_SCHEMA`.
        split_tests: Statistical tests per evaluation split (absent if not computable).
        boxes_per_image: Per split: ``mean``, ``median``, ``std``, ``min``, ``p95``, ``max``.
        boxes_per_image_hist: Number of images (columns = splits) with N objects (index).
        cooccurrence: Images containing both classes (symmetric; diagonal = images with the class).
    """

    split_summary: pd.DataFrame
    class_boxes: pd.DataFrame
    class_images: pd.DataFrame
    imbalance: dict[str, ImbalanceStat | None]
    consistency: pd.DataFrame
    split_tests: dict[str, SplitTest]
    boxes_per_image: pd.DataFrame
    boxes_per_image_hist: pd.DataFrame
    cooccurrence: pd.DataFrame


def _class_table(frame: pd.DataFrame, splits: list[str], num_classes: int) -> pd.DataFrame:
    """Count rows per (class_id, split) into a ``class × split`` table with a total column."""
    table = pd.DataFrame(0, index=pd.RangeIndex(num_classes, name="class_id"), columns=splits, dtype="int64")
    if not frame.empty:
        counts = frame.groupby(["class_id", "split"], observed=True).size()
        for (class_id, split), n in counts.items():
            if 0 <= class_id < num_classes and split in table.columns:
                table.at[class_id, split] = int(n)
    table[TOTAL] = table.sum(axis=1)
    return table


def _imbalance(counts: pd.Series) -> ImbalanceStat | None:
    """Imbalance of one class-count column."""
    present = counts[counts > 0]
    if present.empty:
        return None
    max_id, min_id = int(present.idxmax()), int(present.idxmin())
    return ImbalanceStat(max_id, int(present[max_id]), min_id, int(present[min_id]),
                         float(present[max_id] / present[min_id]), int((counts == 0).sum()))


def _percentages(counts: pd.Series) -> pd.Series:
    """Each value as a percentage of the column total (all zeros if the total is zero)."""
    total = counts.sum()
    return counts * 100.0 / total if total > 0 else counts.astype(float) * 0.0


def _consistency(class_boxes: pd.DataFrame, eval_splits: list[str], options: DistributionOptions) -> pd.DataFrame:
    """Per-class share comparison of each evaluation split against train."""
    if TRAIN not in class_boxes.columns or not eval_splits:
        return empty_frame(CONSISTENCY_SCHEMA)
    train = class_boxes[TRAIN]
    train_pct = _percentages(train)
    frames = []
    for split in eval_splits:
        other = class_boxes[split]
        split_pct = _percentages(other)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(train_pct > 0, split_pct / train_pct, np.inf)
        diff = split_pct - train_pct
        expected = train_pct * other.sum() / 100.0
        missing = (other == 0) & (train > 0)
        absent = (train == 0) & (other > 0)
        outside = (ratio > options.consistency_ratio) | (ratio < 1.0 / options.consistency_ratio)
        enough = np.maximum(other.to_numpy(), expected.to_numpy()) >= options.min_split_count
        flagged = outside & (diff.abs() >= options.min_share_diff_pp).to_numpy() & enough & ~(missing | absent).to_numpy()
        frame = pd.DataFrame({
            "class_id": class_boxes.index, "split": split, "train_count": train.to_numpy(),
            "split_count": other.to_numpy(), "expected_count": expected.to_numpy(),
            "train_pct": train_pct.to_numpy(), "split_pct": split_pct.to_numpy(),
            "ratio": ratio, "diff_pp": diff.to_numpy(), "missing": missing.to_numpy(),
            "absent_in_train": absent.to_numpy(), "flagged": flagged,
        })
        frames.append(frame[(frame["train_count"] > 0) | (frame["split_count"] > 0)])
    return pd.concat(frames, ignore_index=True)[list(CONSISTENCY_SCHEMA)].astype(CONSISTENCY_SCHEMA)


def _shift_level(js: float, options: DistributionOptions) -> str:
    """Band of a Jensen-Shannon distance."""
    if js >= options.js_large:
        return "large"
    if js >= options.js_medium:
        return "medium"
    return "small" if js >= options.js_small else "none"


def _split_test(train: pd.Series, other: pd.Series, split: str, options: DistributionOptions) -> SplitTest | None:
    """Chi-square homogeneity test, JS distance and Cramér's V; ``None`` if undefined."""
    keep = (train + other) > 0
    table = np.vstack([train[keep].to_numpy(), other[keep].to_numpy()])
    if table.shape[1] < 2 or table[0].sum() == 0 or table[1].sum() == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chi2, p_value, dof, expected = chi2_contingency(table, correction=False)
    cramers_v = float(np.sqrt(chi2 / table.sum()))  # min(rows, cols) - 1 == 1 for a 2-row table
    js = float(jensenshannon(table[0] / table[0].sum(), table[1] / table[1].sum(), base=2))
    significant = bool(p_value < options.shift_alpha and js >= options.js_small)
    return SplitTest(split, float(chi2), float(p_value), int(dof), cramers_v, js,
                     low_expected_frac=float((expected < 5).mean()), significant=significant,
                     level=_shift_level(js, options) if significant else "none")


def _boxes_per_image(dataset: Dataset, valid_boxes: pd.DataFrame, splits: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-image object counts (every label file is an image): summary stats and histogram."""
    per_file = valid_boxes.groupby("file_id").size()
    counts = dataset.files["file_id"].map(per_file).fillna(0).astype("int64")
    frame = pd.DataFrame({"split": dataset.files["split"].astype(str), "n": counts.to_numpy()})
    stats = pd.DataFrame(index=pd.Index(splits, name="split"),
                         columns=["mean", "median", "std", "min", "p95", "max"], dtype=float)
    for split in splits:
        values = frame.loc[frame["split"] == split, "n"].to_numpy()
        if values.size:
            stats.loc[split] = [values.mean(), np.median(values), values.std(ddof=0), values.min(),
                                np.percentile(values, 95), values.max()]
    hist = pd.crosstab(frame["n"], frame["split"]).reindex(columns=splits, fill_value=0)
    hist.index.name, hist.columns.name = "boxes", None
    return stats, hist


def _cooccurrence(valid_boxes: pd.DataFrame, class_images: pd.DataFrame, num_files: int,
                  max_classes: int) -> pd.DataFrame:
    """``images containing both classes`` for the most frequent classes (sparse product)."""
    present = class_images[TOTAL]
    top = present[present > 0].sort_values(ascending=False, kind="stable").head(max_classes)
    classes = np.sort(top.index.to_numpy())
    if classes.size == 0:
        return pd.DataFrame(dtype="int64")
    pairs = valid_boxes[["file_id", "class_id"]].drop_duplicates()
    pairs = pairs[pairs["class_id"].isin(classes)]
    column = np.searchsorted(classes, pairs["class_id"].to_numpy())
    presence = sparse.csr_matrix((np.ones(len(pairs), dtype=np.int64), (pairs["file_id"].to_numpy(), column)),
                                 shape=(num_files, classes.size))
    matrix = (presence.T @ presence).toarray()
    index = pd.Index(classes, name="class_id")
    return pd.DataFrame(matrix, index=index, columns=index.copy())


def _split_summary(dataset: Dataset, valid_boxes: pd.DataFrame, splits: list[str]) -> pd.DataFrame:
    """Files, background files and objects per split with percentage shares."""
    files = dataset.files
    summary = pd.DataFrame(index=pd.Index(splits, name="split"))
    split_col = files["split"].astype(str)
    summary["files"] = [int((split_col == s).sum()) for s in splits]
    summary["background_files"] = [int(((split_col == s) & files["is_empty"]).sum()) for s in splits]
    box_split = valid_boxes["split"].astype(str)
    summary["boxes"] = [int((box_split == s).sum()) for s in splits]
    for column, share in (("files", "file_pct"), ("boxes", "box_pct")):
        total = summary[column].sum()
        summary[share] = summary[column] * 100.0 / total if total else 0.0
    return summary


def analyze_distribution(dataset: Dataset, validation: ValidationResult,
                         options: DistributionOptions | None = None) -> DistributionResult:
    """Compute class, split and per-image distribution statistics.

    Args:
        dataset: Loaded dataset (not modified).
        validation: Validation result; only boxes in ``validation.valid_mask`` are counted.
        options: Consistency thresholds; defaults are used if omitted.

    Returns:
        All distribution tables and statistics.
    """
    options = options or DistributionOptions()
    splits = list(dataset.splits)
    valid_boxes = dataset.boxes.loc[validation.valid_mask, ["split", "file_id", "class_id"]].copy()
    valid_boxes["split"] = valid_boxes["split"].astype(str)
    nc = dataset.num_classes

    class_boxes = _class_table(valid_boxes, splits, nc)
    class_images = _class_table(valid_boxes.drop_duplicates(["file_id", "class_id"]), splits, nc)
    imbalance = {column: _imbalance(class_boxes[column]) for column in [*splits, TOTAL]}
    eval_splits = [s for s in splits if s != TRAIN]
    tests = {}
    if TRAIN in splits:
        for split in eval_splits:
            result = _split_test(class_boxes[TRAIN], class_boxes[split], split, options)
            if result is not None:
                tests[split] = result
    per_image, per_image_hist = _boxes_per_image(dataset, valid_boxes, splits)
    return DistributionResult(
        split_summary=_split_summary(dataset, valid_boxes, splits),
        class_boxes=class_boxes,
        class_images=class_images,
        imbalance=imbalance,
        consistency=_consistency(class_boxes, eval_splits, options),
        split_tests=tests,
        boxes_per_image=per_image,
        boxes_per_image_hist=per_image_hist,
        cooccurrence=_cooccurrence(valid_boxes, class_images, len(dataset.files), options.max_cooccurrence_classes),
    )
