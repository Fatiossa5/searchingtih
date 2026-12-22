"""Density clustering of box centers (HDBSCAN by default, DBSCAN optional)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from searchingtih.core.algorithms.base import (Algorithm, AlgorithmContext, AlgorithmResult, ParamSpec, sample_rows,
                                               sampled_from)
from searchingtih.core.algorithms.registry import register
from searchingtih.core.errors import SearchingtihError

MIN_POINTS = 20
#: Smallest cluster size regardless of the percentage parameter.
MIN_CLUSTER_FLOOR = 5


@register
class CenterDensity(Algorithm):
    """Finds regions of the image where object centers concentrate.

    Tables: ``clusters`` (``cluster``, ``n``, ``share_pct``, ``x_center``, ``y_center``, ``x_spread``,
    ``y_spread``, ``top_class``, ``top_class_pct``), largest first.
    Summary: ``noise_pct`` (centers in no cluster), ``min_cluster_size``.
    """

    id = "density"
    order = 20
    params = (
        ParamSpec("method", "choice", "hdbscan", choices=("hdbscan", "dbscan")),
        ParamSpec("min_cluster_pct", "float", 2.0, 0.1, 50.0),
        ParamSpec("eps", "float", 0.03, 0.001, 0.5),
    )

    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        from sklearn.cluster import DBSCAN, HDBSCAN  # noqa: PLC0415 - loaded on first use, see core/preload.py

        boxes = context.valid_boxes()
        if len(boxes) < MIN_POINTS:
            raise SearchingtihError("not_enough_data", needed=MIN_POINTS, available=len(boxes))
        rows = sample_rows(len(boxes), context.limits.density_samples, context.rng())
        points = boxes[["x_center", "y_center"]].to_numpy()[rows]
        min_size = max(MIN_CLUSTER_FLOOR, int(round(len(points) * params["min_cluster_pct"] / 100.0)))
        if params["method"] == "hdbscan":
            labels = HDBSCAN(min_cluster_size=min_size, copy=True).fit_predict(points)
        else:
            labels = DBSCAN(eps=params["eps"], min_samples=min_size).fit_predict(points)
        classes = boxes["class_id"].to_numpy()[rows]
        records = []
        for label in sorted(set(labels.tolist()) - {-1}):
            member = labels == label
            cluster_classes = pd.Series(classes[member]).value_counts()
            records.append({
                "cluster": label, "n": int(member.sum()), "share_pct": 100.0 * member.mean(),
                "x_center": float(points[member, 0].mean()), "y_center": float(points[member, 1].mean()),
                "x_spread": float(points[member, 0].std()), "y_spread": float(points[member, 1].std()),
                "top_class": int(cluster_classes.index[0]),
                "top_class_pct": 100.0 * cluster_classes.iloc[0] / member.sum(),
            })
        table = pd.DataFrame(records, columns=["cluster", "n", "share_pct", "x_center", "y_center", "x_spread",
                                               "y_spread", "top_class", "top_class_pct"])
        table = table.sort_values("n", ascending=False, kind="stable").reset_index(drop=True)
        return AlgorithmResult(
            self.id, params, n_findings=len(table), tables={"clusters": table},
            summary={"noise_pct": float(100.0 * (labels == -1).mean()), "min_cluster_size": min_size},
            sampled_from=sampled_from(len(boxes), len(points)), n_used=len(points),
        )
