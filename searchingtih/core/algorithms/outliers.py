"""Box-level anomaly detection: Isolation Forest (dataset-wide) and LOF (within each class)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from searchingtih.core.algorithms.base import Algorithm, AlgorithmContext, AlgorithmResult, ParamSpec, sample_rows
from searchingtih.core.algorithms.features import box_outlier_features, box_shape_features, standardize
from searchingtih.core.algorithms.registry import register
from searchingtih.core.errors import SearchingtihError

MAX_SAMPLES = 200_000
MAX_PER_CLASS = 20_000
#: Outlier tables list at most this many boxes (most anomalous first).
MAX_LISTED = 500
_LISTED_COLUMNS = ["split", "file", "line", "class_id", "x_center", "y_center", "width", "height", "score"]


def _outlier_table(boxes: pd.DataFrame, rows: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Rows of the most anomalous boxes; higher ``score`` = more anomalous."""
    order = np.argsort(-scores, kind="stable")[:MAX_LISTED]
    table = boxes.iloc[rows[order]][_LISTED_COLUMNS[:-1]].reset_index(drop=True)
    table["split"] = table["split"].astype(str)
    table["file"] = table["file"].astype(str)
    table["score"] = scores[order]
    return table


@register
class IsolationForestOutliers(Algorithm):
    """Boxes whose size, shape or position is unlike the rest of the dataset."""

    id = "isolation_forest"
    order = 30
    params = (ParamSpec("contamination_pct", "float", 1.0, 0.1, 20.0),)

    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        boxes = context.valid_boxes()
        if len(boxes) < 50:
            raise SearchingtihError("not_enough_data", needed=50, available=len(boxes))
        rows = sample_rows(len(boxes), MAX_SAMPLES, context.rng())
        features = standardize(box_outlier_features(boxes.iloc[rows]))
        model = IsolationForest(contamination=params["contamination_pct"] / 100.0, random_state=context.seed,
                                n_estimators=200)
        flags = model.fit_predict(features) == -1
        scores = -model.score_samples(features)
        outliers = rows[flags]
        return AlgorithmResult(
            self.id, params, n_findings=int(flags.sum()),
            tables={"outliers": _outlier_table(boxes, outliers, scores[flags])},
            sampled_from=len(boxes) if len(rows) < len(boxes) else None, n_used=len(rows),
        )


@register
class ClassLocalOutliers(Algorithm):
    """Boxes whose size/shape is unusual compared with other boxes of the same class."""

    id = "lof"
    order = 40
    params = (
        ParamSpec("n_neighbors", "int", 20, 5, 200),
        ParamSpec("contamination_pct", "float", 1.0, 0.1, 20.0),
    )

    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        boxes = context.valid_boxes()
        rng = context.rng()
        k = params["n_neighbors"]
        found_rows: list[np.ndarray] = []
        found_scores: list[np.ndarray] = []
        per_class = []
        used = skipped = 0
        sampled = False
        for class_id, positions in boxes.groupby("class_id").indices.items():
            context.check_cancel()
            if len(positions) <= k:
                skipped += 1
                continue
            rows = positions[sample_rows(len(positions), MAX_PER_CLASS, rng)]
            sampled |= len(rows) < len(positions)
            features = standardize(box_shape_features(boxes.iloc[rows]))
            model = LocalOutlierFactor(n_neighbors=k, contamination=params["contamination_pct"] / 100.0)
            flags = model.fit_predict(features) == -1
            found_rows.append(rows[flags])
            found_scores.append(-model.negative_outlier_factor_[flags])
            per_class.append({"class_id": int(class_id), "n": len(rows), "outliers": int(flags.sum())})
            used += len(rows)
        if not per_class:
            raise SearchingtihError("not_enough_data", needed=k + 1, available=int(boxes["class_id"].value_counts().max())
                                    if len(boxes) else 0)
        rows_all = np.concatenate(found_rows)
        scores_all = np.concatenate(found_scores)
        return AlgorithmResult(
            self.id, params, n_findings=len(rows_all),
            tables={"outliers": _outlier_table(boxes, rows_all, scores_all),
                    "per_class": pd.DataFrame(per_class)},
            summary={"classes_skipped": float(skipped)}, n_used=used,
            sampled_from=len(boxes) if sampled else None,
        )
