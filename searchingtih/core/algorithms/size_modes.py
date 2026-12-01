"""Gaussian Mixture on log box sizes per class: detects classes that appear at several scales."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from searchingtih.core.algorithms.base import (Algorithm, AlgorithmContext, AlgorithmResult, ParamSpec,
                                               iter_class_samples, largest_class_size)
from searchingtih.core.algorithms.features import box_shape_features
from searchingtih.core.algorithms.registry import register
from searchingtih.core.errors import SearchingtihError

CLASS_COLUMNS: tuple[str, ...] = ("class_id", "n", "modes")
MODE_COLUMNS: tuple[str, ...] = ("class_id", "mode", "width_px", "height_px", "weight_pct")


def _best_mixture(sizes: np.ndarray, max_components: int, seed: int) -> GaussianMixture:
    """Mixture with the lowest BIC among 1..max_components components."""
    best: tuple[float, GaussianMixture] | None = None
    for n in range(1, max_components + 1):
        model = GaussianMixture(n_components=n, random_state=seed).fit(sizes)
        bic = model.bic(sizes)
        if best is None or bic < best[0]:
            best = (bic, model)
    assert best is not None
    return best[1]


@register
class SizeModes(Algorithm):
    """Chooses 1..max_components Gaussians per class by BIC; >1 means distinct size groups.

    Works on log(width_px), log(height_px) at the training scale. Components holding less than
    ``min_weight_pct`` of a class are ignored. Tables: ``classes`` (:data:`CLASS_COLUMNS`) and
    ``modes`` (:data:`MODE_COLUMNS`, one row per kept component, smallest first).
    ``n_findings`` = classes with more than one mode.
    """

    id = "gmm"
    order = 80
    params = (
        ParamSpec("max_components", "int", 3, 2, 6),
        ParamSpec("min_boxes", "int", 50, 10, 10_000),
        ParamSpec("min_weight_pct", "float", 10.0, 1.0, 50.0),
    )

    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        boxes = context.valid_boxes()
        classes, modes = [], []
        for class_id, rows, _ in iter_class_samples(context, boxes, params["min_boxes"],
                                                    context.limits.per_class_samples):
            sizes = box_shape_features(boxes.iloc[rows])[:, :2]  # log w_px, log h_px
            model = _best_mixture(sizes, params["max_components"], context.seed)
            keep = model.weights_ * 100.0 >= params["min_weight_pct"]
            kept = sorted(zip(model.weights_[keep], np.exp(model.means_[keep])), key=lambda m: m[1][0] * m[1][1])
            classes.append({"class_id": class_id, "n": len(rows), "modes": len(kept)})
            modes += [{"class_id": class_id, "mode": i, "width_px": float(w), "height_px": float(h),
                       "weight_pct": float(100.0 * weight)} for i, (weight, (w, h)) in enumerate(kept)]
        if not classes:
            raise SearchingtihError("not_enough_data", needed=params["min_boxes"], available=largest_class_size(boxes))
        table = pd.DataFrame(classes, columns=list(CLASS_COLUMNS))
        return AlgorithmResult(self.id, params, n_findings=int((table["modes"] > 1).sum()),
                               tables={"classes": table, "modes": pd.DataFrame(modes, columns=list(MODE_COLUMNS))},
                               n_used=int(table["n"].sum()))
