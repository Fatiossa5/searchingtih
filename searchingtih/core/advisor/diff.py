"""What changed since the last analysis of a dataset.

Classes are matched by **normalized name** (:func:`searchingtih.core.compare.normalize_name`), never
by id: re-exporting a dataset may renumber its classes. Recommendations are matched by their code
plus the parameters naming *what* they are about (class, split, split pair, rule, algorithm), so a
recommendation whose counts merely changed is neither "added" nor "resolved".
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from searchingtih.core.advisor.engine import load_rules
from searchingtih.core.advisor.readiness import Readiness, compute_readiness
from searchingtih.core.advisor.recommendation import Recommendation
from searchingtih.core.compare import normalize_name
from searchingtih.core.models import TOTAL

#: Schema of :attr:`AnalysisDiff.class_counts` and :attr:`AnalysisDiff.removed_classes` (index ``class_id``).
#: ``delta_pct`` is ``100 × delta / n_old`` (NaN when ``n_old`` is 0).
CLASS_DIFF_SCHEMA: dict[str, object] = {"class_name": "string", "n_old": "int64", "n_new": "int64",
                                        "delta": "int64", "delta_pct": "float64"}
#: Recommendation params that identify the subject of a recommendation (not its size).
IDENTITY_PARAMS: tuple[str, ...] = ("class_name", "split", "a", "b", "rule", "algorithm_key")


@dataclass(frozen=True)
class Change:
    """An old and a new value."""

    old: float
    new: float

    @property
    def delta(self) -> float:
        """``new − old``."""
        return self.new - self.old


@dataclass(frozen=True)
class AnalysisDiff:
    """Outcome of :func:`diff_results`.

    Attributes:
        label_files: Label files (≈ images).
        boxes: Valid objects.
        classes: Number of classes.
        bad_lines: Unusable label lines (format errors + invalid boxes).
        class_counts: Objects per class of the **new** dataset (index = new ``class_id``), compared with
            the same-named class of the old one; schema :data:`CLASS_DIFF_SCHEMA`.
        removed_classes: Classes only in the old dataset (index = old ``class_id``), same schema.
        added: Recommendations of the new result that the old one did not have.
        resolved: Recommendations of the old result that the new one no longer has.
        readiness_old: Readiness of the old result.
        readiness_new: Readiness of the new result.
    """

    label_files: Change
    boxes: Change
    classes: Change
    bad_lines: Change
    class_counts: pd.DataFrame
    removed_classes: pd.DataFrame
    added: tuple[Recommendation, ...]
    resolved: tuple[Recommendation, ...]
    readiness_old: Readiness
    readiness_new: Readiness

    @property
    def score(self) -> Change:
        """Readiness score change."""
        return Change(self.readiness_old.score, self.readiness_new.score)


def recommendation_key(rec: Recommendation) -> tuple[Hashable, ...]:
    """Identity of a recommendation: its code and the params naming its subject."""
    return (rec.code, *((name, str(rec.params[name])) for name in IDENTITY_PARAMS if name in rec.params))


def _class_frame(ids: list[int], names: list[str], old: list[int], new: list[int]) -> pd.DataFrame:
    n_old, n_new = np.asarray(old, dtype="int64"), np.asarray(new, dtype="int64")
    delta = n_new - n_old
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_pct = np.where(n_old > 0, 100.0 * delta / np.where(n_old > 0, n_old, 1), np.nan)
    frame = pd.DataFrame({"class_name": names, "n_old": n_old, "n_new": n_new, "delta": delta,
                          "delta_pct": delta_pct}, index=pd.Index(ids, dtype="int64", name="class_id"))
    return frame.astype(CLASS_DIFF_SCHEMA)


def _class_diff(old: Any, new: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-class object counts matched by normalized name."""
    old_counts = old.distribution.class_boxes[TOTAL]
    new_counts = new.distribution.class_boxes[TOTAL]
    by_name: dict[str, int] = {}
    for class_id, name in enumerate(old.dataset.class_names):   # duplicate names in one dataset are summed
        key = normalize_name(name)
        by_name[key] = by_name.get(key, 0) + int(old_counts.get(class_id, 0))
    ids, names, n_old, n_new, matched = [], [], [], [], set()
    for class_id, name in enumerate(new.dataset.class_names):
        key = normalize_name(name)
        ids.append(class_id)
        names.append(name)
        n_old.append(by_name.get(key, 0) if key not in matched else 0)   # first same-named class gets the count
        n_new.append(int(new_counts.get(class_id, 0)))
        matched.add(key)
    current = _class_frame(ids, names, n_old, n_new)
    gone = [(i, n) for i, n in enumerate(old.dataset.class_names) if normalize_name(n) not in matched]
    removed = _class_frame([i for i, _ in gone], [n for _, n in gone],
                           [int(old_counts.get(i, 0)) for i, _ in gone], [0] * len(gone))
    return current, removed


def _only_in(first: tuple[Recommendation, ...], second: tuple[Recommendation, ...]) -> tuple[Recommendation, ...]:
    keys = {recommendation_key(r) for r in second}
    return tuple(r for r in first if recommendation_key(r) not in keys)


def diff_results(old: Any, new: Any, rules: Mapping[str, Any] | None = None) -> AnalysisDiff:
    """Compare two analyses of (usually) the same dataset.

    Args:
        old: Earlier ``AnalysisResult``.
        new: Later ``AnalysisResult``.
        rules: Rules used for both readiness scores; the packaged ``rules.yaml`` if omitted.

    Returns:
        Count changes, per-class changes, added/resolved recommendations and both readiness scores.
    """
    rules = rules if rules is not None else load_rules()
    current, removed = _class_diff(old, new)
    return AnalysisDiff(
        label_files=Change(old.dataset.num_label_files, new.dataset.num_label_files),
        boxes=Change(int(old.validation.valid_mask.sum()), int(new.validation.valid_mask.sum())),
        classes=Change(old.dataset.num_classes, new.dataset.num_classes),
        bad_lines=Change(old.validation.n_bad_lines, new.validation.n_bad_lines),
        class_counts=current,
        removed_classes=removed,
        added=_only_in(new.recommendations, old.recommendations),
        resolved=_only_in(old.recommendations, new.recommendations),
        readiness_old=compute_readiness(old, rules),
        readiness_new=compute_readiness(new, rules),
    )
