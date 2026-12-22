"""Gaussian Mixture on log box sizes per class: detects classes that appear at several scales.

BIC alone over-splits broad, non-Gaussian size distributions (a uniform 10–250 px range is fitted
with ~3 components although it has one scale). Therefore neighbouring components (ordered by
size) only count as *separate* scales when the mixture density dips clearly between them
(valley ratio below ``valley_ratio_max``) **and** their means are far apart relative to their
spread (Ashman's D above ``ashman_d_min``). Components that are not separated are merged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from searchingtih.core.algorithms.base import (Algorithm, AlgorithmContext, AlgorithmResult, ParamSpec,
                                               iter_class_samples, largest_class_size)
from searchingtih.core.algorithms.features import box_shape_features
from searchingtih.core.algorithms.registry import register
from searchingtih.core.errors import SearchingtihError

if TYPE_CHECKING:
    from sklearn.mixture import GaussianMixture

CLASS_COLUMNS: tuple[str, ...] = ("class_id", "n", "modes", "size_ratio_p90_p10")
MODE_COLUMNS: tuple[str, ...] = ("class_id", "mode", "width_px", "height_px", "weight_pct")
#: Points sampled on the segment between two component means to find the density valley.
_VALLEY_STEPS = 64


def _best_mixture(sizes: np.ndarray, max_components: int, seed: int) -> GaussianMixture:
    """Mixture with the lowest BIC among 1..max_components components."""
    from sklearn.mixture import GaussianMixture  # noqa: PLC0415 - loaded on first use, see core/preload.py

    best: tuple[float, GaussianMixture] | None = None
    for n in range(1, max_components + 1):
        model = GaussianMixture(n_components=n, random_state=seed, init_params="k-means++").fit(sizes)
        bic = model.bic(sizes)
        if best is None or bic < best[0]:
            best = (bic, model)
    assert best is not None
    return best[1]


def valley_ratio(model: GaussianMixture, a: int, b: int) -> float:
    """Minimum mixture density between the means of components ``a`` and ``b`` divided by the
    smaller of the two peak densities (≈1: no dip, ≈0: clearly separate)."""
    t = np.linspace(0.0, 1.0, _VALLEY_STEPS)[:, None]
    line = model.means_[a] * (1 - t) + model.means_[b] * t
    density = np.exp(model.score_samples(line))
    return float(density.min() / min(density[0], density[-1]))


def ashman_d(model: GaussianMixture, a: int, b: int) -> float:
    """Ashman's D along the line joining the two means (> 2 suggests clean separation)."""
    diff = model.means_[b] - model.means_[a]
    norm = float(np.linalg.norm(diff))
    if norm == 0.0:
        return 0.0
    unit = diff / norm
    var_a = float(unit @ model.covariances_[a] @ unit)
    var_b = float(unit @ model.covariances_[b] @ unit)
    return float(np.sqrt(2.0) * norm / np.sqrt(var_a + var_b))


def separated_modes(model: GaussianMixture, valley_max: float, d_min: float) -> list[tuple[float, np.ndarray]]:
    """Merge neighbouring (by log area) components that are not clearly separated.

    Returns:
        ``(weight, mean_log_size)`` per resulting mode, smallest first. Merged means are
        weight-averaged in log space.
    """
    order = np.argsort(model.means_.sum(axis=1))  # log w + log h = log area
    groups: list[list[int]] = [[int(order[0])]]
    for prev, cur in zip(order[:-1], order[1:]):
        if valley_ratio(model, int(prev), int(cur)) < valley_max and ashman_d(model, int(prev), int(cur)) > d_min:
            groups.append([int(cur)])
        else:
            groups[-1].append(int(cur))
    modes = []
    for group in groups:
        weights = model.weights_[group]
        modes.append((float(weights.sum()), (model.means_[group] * weights[:, None]).sum(axis=0) / weights.sum()))
    return modes


@register
class SizeModes(Algorithm):
    """Finds classes whose sizes form several clearly separated groups (e.g. near and far objects).

    Works on log(width_px), log(height_px) at the training scale. Modes holding less than
    ``min_weight_pct`` of a class are ignored. Tables: ``classes`` (:data:`CLASS_COLUMNS`;
    ``size_ratio_p90_p10`` = p90/p10 of sqrt(area), a broad-but-single-scale indicator) and
    ``modes`` (:data:`MODE_COLUMNS`, smallest first). ``n_findings`` = classes with > 1 mode.
    """

    id = "gmm"
    order = 80
    params = (
        ParamSpec("max_components", "int", 3, 2, 6),
        ParamSpec("min_boxes", "int", 100, 10, 10_000),
        ParamSpec("min_weight_pct", "float", 10.0, 1.0, 50.0),
        ParamSpec("valley_ratio_max", "float", 0.5, 0.05, 1.0),
        ParamSpec("ashman_d_min", "float", 3.0, 1.0, 10.0),
    )

    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        boxes = context.valid_boxes()
        classes, modes = [], []
        for class_id, rows, _ in iter_class_samples(context, boxes, params["min_boxes"],
                                                    context.limits.gmm_per_class_samples):
            sizes = box_shape_features(boxes.iloc[rows])[:, :2]  # log w_px, log h_px
            model = _best_mixture(sizes, params["max_components"], context.seed)
            merged = separated_modes(model, params["valley_ratio_max"], params["ashman_d_min"])
            kept = [(w, m) for w, m in merged if w * 100.0 >= params["min_weight_pct"]]
            side = np.exp(sizes.sum(axis=1) / 2.0)  # sqrt(area)
            p10, p90 = np.percentile(side, [10, 90])
            classes.append({"class_id": class_id, "n": len(rows), "modes": len(kept),
                            "size_ratio_p90_p10": float(p90 / p10) if p10 > 0 else float("inf")})
            modes += [{"class_id": class_id, "mode": i, "width_px": float(np.exp(m[0])),
                       "height_px": float(np.exp(m[1])), "weight_pct": float(100.0 * w)}
                      for i, (w, m) in enumerate(kept)]
        if not classes:
            raise SearchingtihError("not_enough_data", needed=params["min_boxes"], available=largest_class_size(boxes))
        table = pd.DataFrame(classes, columns=list(CLASS_COLUMNS))
        return AlgorithmResult(self.id, params, n_findings=int((table["modes"] > 1).sum()),
                               tables={"classes": table, "modes": pd.DataFrame(modes, columns=list(MODE_COLUMNS))},
                               n_used=int(table["n"].sum()))
