"""Readiness score: "Is this dataset ready to train?" as one explainable number.

The score starts at 100 and every factor subtracts a capped penalty computed from results that
already exist (recommendations, validation, distribution, leakage). Every weight, cap and level
threshold comes from the ``readiness`` section of ``rules.yaml``. Each factor carries the raw
values it was computed from, so a template (i18n key = the factor's ``key``) can explain it.

Factors (keys ``readiness.<name>``):

* ``no_labels`` — no label file or no valid object at all (replaces every other factor);
* ``errors`` / ``warnings`` / ``infos`` — recommendations per severity, except the codes listed in
  ``scored_separately`` (they have a dedicated factor below and must not count twice);
* ``invalid_boxes`` — share of parsed boxes failing a hard check;
* ``dropped_files`` — share of label files training would skip as corrupt;
* ``imbalance`` — train imbalance ratio above ``start_ratio`` (logarithmic: per doubling);
* ``few_objects`` — train classes with at least one but fewer than ``min_objects`` objects;
* ``leakage`` — share of evaluation files (with boxes) whose exact content occurs in another split;
* ``split_shift`` — evaluation splits whose class distribution differs from train (by level);
* ``missing_valid`` — a train split without a validation split;
* ``few_images`` — fewer train images than ``min_images`` (linear).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from searchingtih.core.advisor.engine import load_rules
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.issues import Severity
from searchingtih.core.models import TRAIN, percent

#: Readiness levels from best to worst (i18n: ``readiness.level.<name>``).
LEVELS: tuple[str, ...] = ("ready", "almost", "needs_work", "not_ready")
MAX_SCORE = 100.0
_SEVERITY_FACTORS: tuple[tuple[Severity, str], ...] = (
    (Severity.ERROR, "errors"), (Severity.WARNING, "warnings"), (Severity.INFO, "infos"))


@dataclass(frozen=True)
class ReadinessFactor:
    """One reason the score is below 100.

    Attributes:
        key: i18n key of the explanation, e.g. ``readiness.errors``.
        penalty: Points subtracted (already capped, > 0).
        params: Raw values for the explanation template.
    """

    key: str
    penalty: float
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Readiness:
    """Outcome of :func:`compute_readiness`.

    Attributes:
        score: 0–100 (higher = closer to ready).
        level: One of :data:`LEVELS`.
        factors: Penalties, largest first (ties by key).
    """

    score: float
    level: str
    factors: tuple[ReadinessFactor, ...] = ()

    @property
    def level_key(self) -> str:
        """i18n key of the level name."""
        return f"readiness.level.{self.level}"


def _capped(value: float, cap: float) -> float:
    return min(float(cap), max(0.0, float(value)))


def _recommendation_factors(result: Any, rules: Mapping[str, Any]) -> list[ReadinessFactor]:
    skipped = set(rules["scored_separately"])
    factors = []
    for severity, name in _SEVERITY_FACTORS:
        count = sum(1 for r in result.recommendations if r.severity is severity and r.code not in skipped)
        weights = rules[name]
        factors.append(ReadinessFactor(f"readiness.{name}", _capped(weights["per_item"] * count, weights["cap"]),
                                       {"count": count}))
    return factors


def _share_factor(name: str, count: int, total: int, weights: Mapping[str, Any]) -> ReadinessFactor:
    pct = percent(count, total)
    return ReadinessFactor(f"readiness.{name}", _capped(weights["per_pct"] * pct, weights["cap"]),
                           {"count": count, "total": total, "percent": pct})


def _imbalance_factor(result: Any, rules: Mapping[str, Any]) -> ReadinessFactor | None:
    stat = result.distribution.imbalance.get(TRAIN)
    weights = rules["imbalance"]
    if stat is None or stat.ratio <= weights["start_ratio"]:
        return None
    names = result.dataset.class_names
    penalty = weights["per_doubling"] * math.log2(stat.ratio / weights["start_ratio"])
    return ReadinessFactor("readiness.imbalance", _capped(penalty, weights["cap"]), {
        "ratio": stat.ratio, "start": weights["start_ratio"],
        "max_class": names[stat.max_class_id], "max_count": stat.max_count,
        "min_class": names[stat.min_class_id], "min_count": stat.min_count})


def _few_objects_factor(result: Any, rules: Mapping[str, Any]) -> ReadinessFactor | None:
    boxes = result.distribution.class_boxes
    if TRAIN not in boxes.columns:
        return None
    weights = rules["few_objects"]
    counts = boxes[TRAIN]
    weak = counts[(counts > 0) & (counts < weights["min_objects"])].sort_values(kind="stable")
    names = result.dataset.class_names
    return ReadinessFactor("readiness.few_objects", _capped(weights["per_class"] * len(weak), weights["cap"]), {
        "count": len(weak), "min": weights["min_objects"], "classes": [names[int(i)] for i in weak.index]})


def _leakage_factor(result: Any, rules: Mapping[str, Any]) -> ReadinessFactor | None:
    if result.leakage is None:
        return None
    groups = result.leakage.groups
    leaked = groups[(groups["level"] == "exact") & groups["cross_split"] & (groups["split"] != TRAIN)]
    files = result.dataset.files
    evaluation = files[(files["n_boxes"] > 0) & (files["split"].astype(str) != TRAIN)]
    return _share_factor("leakage", int(leaked["file_id"].nunique()), len(evaluation), rules["leakage"])


def _split_shift_factor(result: Any, rules: Mapping[str, Any]) -> ReadinessFactor | None:
    weights = rules["split_shift"]
    shifted = [t for t in result.distribution.split_tests.values() if t.significant and weights.get(t.level, 0) > 0]
    if not shifted:
        return None
    worst = max(shifted, key=lambda t: weights[t.level])
    return ReadinessFactor("readiness.split_shift", _capped(sum(weights[t.level] for t in shifted), weights["cap"]), {
        "count": len(shifted), "splits": [t.split for t in shifted], "level_key": f"shift.{worst.level}",
        "js": worst.js_distance})


def _few_images_factor(result: Any, rules: Mapping[str, Any]) -> ReadinessFactor:
    summary = result.distribution.split_summary
    images = int(summary.at[TRAIN, "files"]) if TRAIN in summary.index else result.dataset.num_label_files
    weights = rules["few_images"]
    minimum = weights["min_images"]
    shortfall = max(0.0, 1.0 - images / minimum) if minimum > 0 else 0.0
    return ReadinessFactor("readiness.few_images", _capped(weights["cap"] * shortfall, weights["cap"]),
                           {"count": images, "min": minimum})


def whole_points(score: float) -> int:
    """Whole points reached: never rounded up, so a shown score cannot look like a level or 100 it has not reached."""
    return math.floor(round(score, 6))


def _level(score: float, has_errors: bool, rules: Mapping[str, Any]) -> str:
    thresholds = rules["levels"]
    level = next((name for name in LEVELS[:-1] if score >= thresholds[name]), LEVELS[-1])
    cap = rules["max_level_with_errors"]
    if has_errors and LEVELS.index(level) < LEVELS.index(cap):
        return cap
    return level


def compute_readiness(result: Any, rules: Mapping[str, Any] | None = None) -> Readiness:
    """Score how ready a dataset is for training.

    Args:
        result: ``AnalysisResult`` (with recommendations).
        rules: Full rules mapping (as from :func:`load_rules`); the packaged ``rules.yaml`` if omitted.

    Returns:
        Score clamped to [0, 100], its level and the explaining factors (penalty > 0 only).

    Raises:
        SearchingtihError: ``rules_invalid`` if the rules have no ``readiness`` section.
    """
    rules = rules if rules is not None else load_rules()
    section = rules.get("readiness")
    if not isinstance(section, Mapping):
        raise SearchingtihError("rules_invalid", detail="readiness")
    has_errors = any(r.severity is Severity.ERROR for r in result.recommendations)
    dataset, validation = result.dataset, result.validation
    n_valid = int(validation.valid_mask.sum())
    if not dataset.num_label_files or not n_valid:
        factors = [ReadinessFactor("readiness.no_labels", float(section["no_labels_penalty"]),
                                   {"files": dataset.num_label_files, "objects": n_valid})]
    else:
        factors = [
            *_recommendation_factors(result, section),
            _share_factor("invalid_boxes", validation.n_invalid_boxes, len(validation.valid_mask),
                          section["invalid_boxes"]),
            _share_factor("dropped_files", len(validation.dropped_file_ids), dataset.num_label_files,
                          section["dropped_files"]),
            _imbalance_factor(result, section),
            _few_objects_factor(result, section),
            _leakage_factor(result, section),
            _split_shift_factor(result, section),
            _few_images_factor(result, section),
        ]
        summary = result.distribution.split_summary
        if TRAIN in summary.index and "valid" not in summary.index:
            factors.append(ReadinessFactor("readiness.missing_valid", float(section["missing_valid"])))
    kept = sorted((f for f in factors if f is not None and f.penalty > 0), key=lambda f: (-f.penalty, f.key))
    score = min(MAX_SCORE, max(0.0, MAX_SCORE - sum(f.penalty for f in kept)))
    return Readiness(score, _level(score, has_errors, section), tuple(kept))
