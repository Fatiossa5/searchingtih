"""Gaussian Mixture on log box sizes per class: detects classes that appear at several scales."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from searchingtih.core.algorithms.base import Algorithm, AlgorithmContext, AlgorithmResult, ParamSpec, sample_rows
from searchingtih.core.algorithms.features import box_shape_features
from searchingtih.core.algorithms.registry import register
from searchingtih.core.errors import SearchingtihError

MAX_PER_CLASS = 20_000


@register
class SizeModes(Algorithm):
    """Chooses 1..max_components Gaussians per class by BIC; >1 means distinct size groups."""

    id = "gmm"
    order = 80
    params = (
        ParamSpec("max_components", "int", 3, 2, 6),
        ParamSpec("min_boxes", "int", 50, 10, 10_000),
        ParamSpec("min_weight_pct", "float", 10.0, 1.0, 50.0),
    )

    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        boxes = context.valid_boxes()
        rng = context.rng()
        records = []
        for class_id, positions in boxes.groupby("class_id").indices.items():
            context.check_cancel()
            if len(positions) < params["min_boxes"]:
                continue
            rows = positions[sample_rows(len(positions), MAX_PER_CLASS, rng)]
            sizes = box_shape_features(boxes.iloc[rows])[:, :2]  # log w_px, log h_px
            best = None
            for n in range(1, params["max_components"] + 1):
                model = GaussianMixture(n_components=n, random_state=context.seed).fit(sizes)
                bic = model.bic(sizes)
                if best is None or bic < best[0]:
                    best = (bic, model)
            model = best[1]
            # Ignore tiny components: a mode must hold a meaningful share of the class.
            keep = model.weights_ * 100.0 >= params["min_weight_pct"]
            modes = sorted(zip(model.weights_[keep], np.exp(model.means_[keep])), key=lambda m: m[1][0] * m[1][1])
            records.append({
                "class_id": int(class_id), "n": len(rows), "modes": len(modes),
                "sizes_px": "; ".join(f"{w:.0f}×{h:.0f} ({100 * share:.0f}%)" for share, (w, h) in modes),
            })
        if not records:
            raise SearchingtihError("not_enough_data", needed=params["min_boxes"],
                                    available=int(boxes["class_id"].value_counts().max()) if len(boxes) else 0)
        table = pd.DataFrame(records)
        return AlgorithmResult(self.id, params, n_findings=int((table["modes"] > 1).sum()),
                               tables={"classes": table}, n_used=int(table["n"].sum()))
