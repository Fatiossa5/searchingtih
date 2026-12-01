"""K-Means on box sizes with ``1 - IoU`` distance (the YOLO anchor method).

Sizes are pixels at the training scale. Results are useful as anchors for anchor-based models
(YOLOv3/v5/v7) and, for anchor-free models (YOLOv8/YOLO11), as a summary of size diversity.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from searchingtih.core.algorithms.base import (Algorithm, AlgorithmContext, AlgorithmResult, ParamSpec, sample_rows,
                                               sampled_from)
from searchingtih.core.algorithms.registry import register
from searchingtih.core.errors import SearchingtihError

MAX_ITERATIONS = 300
#: Stop when fewer than this share of assignments change between iterations (median updates
#: can oscillate forever on a handful of boxes).
CONVERGENCE_SHARE = 0.001
#: IoU above which a box counts as 'covered' by an anchor in the recall summary.
RECALL_IOU = 0.5
#: Ultralytics autoanchor ratio threshold (``anchor_t``): a box is matchable by an anchor when
#: width and height ratios are within this factor.
ANCHOR_T = 4.0
#: Sizes are compared after rounding to this many pixel decimals when counting distinct sizes.
_DISTINCT_DECIMALS = 3


def wh_iou(sizes: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """IoU of boxes and centroids aligned at a common corner: ``(N, K)``."""
    inter = np.minimum(sizes[:, None, 0], centroids[None, :, 0]) * np.minimum(sizes[:, None, 1], centroids[None, :, 1])
    union = (sizes[:, 0] * sizes[:, 1])[:, None] + (centroids[:, 0] * centroids[:, 1])[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def _init_centroids(sizes: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ style seeding with ``1 - IoU`` distance."""
    centroids = [sizes[rng.integers(len(sizes))]]
    for _ in range(1, k):
        distance = 1.0 - wh_iou(sizes, np.array(centroids)).max(axis=1)
        weights = distance ** 2
        total = weights.sum()
        index = rng.choice(len(sizes), p=weights / total) if total > 0 else rng.integers(len(sizes))
        centroids.append(sizes[index])
    return np.array(centroids, dtype=float)


def iou_kmeans(sizes: np.ndarray, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Cluster ``(N, 2)`` width/height pairs into ``k`` centroids (median update).

    Returns:
        ``(centroids sorted by area, assignment of each size to a sorted centroid)``.
    """
    centroids = _init_centroids(sizes, k, rng)
    assignment = np.full(len(sizes), -1)
    for _ in range(MAX_ITERATIONS):
        new_assignment = wh_iou(sizes, centroids).argmax(axis=1)
        changed = int((new_assignment != assignment).sum())
        assignment = new_assignment
        if changed <= CONVERGENCE_SHARE * len(sizes):
            break
        for j in range(k):
            members = sizes[assignment == j]
            if len(members):
                centroids[j] = np.median(members, axis=0)
    order = np.argsort(centroids[:, 0] * centroids[:, 1])
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return centroids[order], remap[assignment]


@register
class KMeansAnchors(Algorithm):
    """IoU-based K-Means over box width/height.

    Tables: ``anchors`` (``cluster``, ``width_px``, ``height_px``, ``share_pct``) sorted by area.
    Summary: ``mean_iou`` (mean best IoU of boxes to anchors), ``recall_iou`` (share of boxes whose
    best IoU exceeds :data:`RECALL_IOU`), ``bpr`` (Ultralytics "best possible recall": share of boxes
    whose best width/height ratio to an anchor is within :data:`ANCHOR_T`; directly comparable
    with the autoanchor check of YOLOv5-style trainers). For three detection heads, anchors are
    used in groups of k/3 from small (P3) to large (P5).
    """

    id = "kmeans"
    order = 10
    params = (ParamSpec("k", "int", 9, 1, 30),)

    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        boxes = context.valid_boxes()
        k = params["k"]
        sizes_all = boxes[["w_px", "h_px"]].to_numpy()
        distinct = len(np.unique(np.round(sizes_all, _DISTINCT_DECIMALS), axis=0)) if len(sizes_all) else 0
        if distinct < k:
            raise SearchingtihError("not_enough_data", needed=k, available=distinct)
        rows = sample_rows(len(sizes_all), context.limits.kmeans_samples, context.rng())
        sizes = sizes_all[rows]
        centroids, assignment = iou_kmeans(sizes, k, context.rng())
        best_iou = wh_iou(sizes, centroids).max(axis=1)
        ratio = sizes[:, None, :] / centroids[None, :, :]
        worst_side = np.minimum(ratio, 1.0 / ratio).min(axis=2)  # min over w and h
        bpr = float((worst_side.max(axis=1) > 1.0 / ANCHOR_T).mean())
        counts = np.bincount(assignment, minlength=k)
        table = pd.DataFrame({
            "cluster": np.arange(k), "width_px": centroids[:, 0], "height_px": centroids[:, 1],
            "share_pct": 100.0 * counts / len(sizes),
        })
        return AlgorithmResult(
            self.id, params, n_findings=k, tables={"anchors": table},
            summary={"mean_iou": float(best_iou.mean()), "recall_iou": float((best_iou > RECALL_IOU).mean()),
                     "bpr": bpr},
            sampled_from=sampled_from(len(sizes_all), len(sizes)), n_used=len(sizes),
        )
