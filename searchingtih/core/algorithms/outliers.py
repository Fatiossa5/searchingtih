"""Box-level anomaly detection: Isolation Forest (dataset-wide) and LOF (within each class).

Both return an ``outliers`` table (most anomalous first, at most ``limits.max_listed`` rows) with
columns :data:`OUTLIER_COLUMNS`; a higher ``score`` means more anomalous in both algorithms.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from searchingtih.core.algorithms.base import (Algorithm, AlgorithmContext, AlgorithmResult, ParamSpec,
                                               iter_class_samples, largest_class_size, sample_rows, sampled_from)
from searchingtih.core.algorithms.features import box_outlier_features, box_shape_features, standardize
from searchingtih.core.algorithms.registry import register
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.models import COORD_COLUMNS

#: Minimum valid boxes for Isolation Forest to be meaningful.
MIN_BOXES = 50
N_ESTIMATORS = 200
OUTLIER_COLUMNS: tuple[str, ...] = ("split", "file", "line", "class_id", *COORD_COLUMNS, "score")


def _outlier_table(boxes: pd.DataFrame, rows: np.ndarray, scores: np.ndarray, max_listed: int) -> pd.DataFrame:
    """Rows of the most anomalous boxes; higher ``score`` = more anomalous."""
    order = np.argsort(-scores, kind="stable")[:max_listed]
    table = boxes.iloc[rows[order]][list(OUTLIER_COLUMNS[:-1])].reset_index(drop=True)
    table["split"] = table["split"].astype(str)
    table["file"] = table["file"].astype(str)
    table["score"] = scores[order]
    return table


@register
class IsolationForestOutliers(Algorithm):
    """Boxes whose size, shape or position is unlike the rest of the dataset.

    Features: log size and aspect, center position and deviation from the class median size.
    Tables: ``outliers``. ``n_findings`` = boxes flagged (≈ ``contamination_pct`` of the sample).
    """

    id = "isolation_forest"
    order = 30
    params = (ParamSpec("contamination_pct", "float", 1.0, 0.1, 20.0),)

    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        from sklearn.ensemble import IsolationForest  # noqa: PLC0415 - loaded on first use, see core/preload.py

        boxes = context.valid_boxes()
        if len(boxes) < MIN_BOXES:
            raise SearchingtihError("not_enough_data", needed=MIN_BOXES, available=len(boxes))
        rows = sample_rows(len(boxes), context.limits.isolation_forest_samples, context.rng())
        features = standardize(box_outlier_features(boxes.iloc[rows]))
        model = IsolationForest(contamination=params["contamination_pct"] / 100.0, random_state=context.seed,
                                n_estimators=N_ESTIMATORS, n_jobs=-1).fit(features)
        raw = model.score_samples(features)          # one pass instead of fit_predict + score_samples
        flags = raw < model.offset_
        scores = -raw
        table = _outlier_table(boxes, rows[flags], scores[flags], context.limits.max_listed)
        return AlgorithmResult(self.id, params, n_findings=int(flags.sum()), tables={"outliers": table},
                               sampled_from=sampled_from(len(boxes), len(rows)), n_used=len(rows))


@register
class ClassLocalOutliers(Algorithm):
    """Boxes whose size/shape is unusual compared with other boxes of the same class.

    Runs LOF separately per class on log width, log height and log aspect. Identical boxes are
    collapsed first (LOF scores explode on exact duplicates) and their score is copied back; classes
    with at most ``n_neighbors`` distinct boxes are skipped. Tables: ``outliers``, ``per_class`` (``class_id``, ``n``,
    ``outliers``). Summary: ``classes_skipped``.
    """

    id = "lof"
    order = 40
    params = (
        ParamSpec("n_neighbors", "int", 20, 5, 200),
        ParamSpec("contamination_pct", "float", 1.0, 0.1, 20.0),
    )

    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        from sklearn.neighbors import LocalOutlierFactor  # noqa: PLC0415 - loaded on first use, see core/preload.py

        boxes = context.valid_boxes()
        k = params["n_neighbors"]
        found_rows: list[np.ndarray] = []
        found_scores: list[np.ndarray] = []
        per_class = []
        sampled = False
        for class_id, rows, was_sampled in iter_class_samples(context, boxes, k + 1, context.limits.per_class_samples):
            features = standardize(box_shape_features(boxes.iloc[rows]))
            unique, inverse = np.unique(features, axis=0, return_inverse=True)
            if len(unique) <= k:
                continue
            model = LocalOutlierFactor(n_neighbors=k, contamination=params["contamination_pct"] / 100.0, n_jobs=-1)
            unique_flags = model.fit_predict(unique) == -1
            inverse = inverse.reshape(-1)
            flags = unique_flags[inverse]
            found_rows.append(rows[flags])
            found_scores.append(-model.negative_outlier_factor_[inverse][flags])
            per_class.append({"class_id": class_id, "n": len(rows), "outliers": int(flags.sum())})
            sampled |= was_sampled
        if not per_class:
            raise SearchingtihError("not_enough_data", needed=k + 1, available=largest_class_size(boxes))
        rows_all, scores_all = np.concatenate(found_rows), np.concatenate(found_scores)
        n_classes = boxes["class_id"].nunique()
        return AlgorithmResult(
            self.id, params, n_findings=len(rows_all),
            tables={"outliers": _outlier_table(boxes, rows_all, scores_all, context.limits.max_listed),
                    "per_class": pd.DataFrame(per_class)},
            summary={"classes_skipped": int(n_classes - len(per_class))},
            n_used=int(sum(p["n"] for p in per_class)), sampled_from=len(boxes) if sampled else None,
        )
