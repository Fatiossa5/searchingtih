"""Rules about class balance, object size, position, background images and algorithm findings."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from searchingtih.core.advisor.recommendation import AdvisorContext, Recommendation, rule, truncated
from searchingtih.core.issues import Severity
from searchingtih.core.models import TRAIN


def balance_target(counts: pd.Series, method: str, target_ratio: float) -> float:
    """Per-class object target in train for the chosen balancing method.

    Args:
        counts: Train object count per class (classes with zero objects excluded).
        method: ``median``, ``half_max`` or ``ratio`` (see ``AdvisorOptions``).
        target_ratio: Imbalance ratio aimed at by ``ratio``.
    """
    if method == "half_max":
        return 0.5 * float(counts.max())
    if method == "ratio":
        return float(counts.max()) / target_ratio
    return float(counts.median())


@rule("balance")
def balance(ctx: AdvisorContext) -> list[Recommendation]:
    """'Add about N labels of class X to train' for classes below the balancing target."""
    result = ctx.result
    stat = result.distribution.imbalance.get(TRAIN)
    rules = ctx.rules["balance"]
    if stat is None or stat.ratio < rules["warn_ratio"]:
        return []
    boxes = result.distribution.class_boxes[TRAIN]
    images = result.distribution.class_images[TRAIN]
    present = boxes[boxes > 0]
    method = ctx.options.balancing_target
    target = balance_target(present, method, ctx.options.target_ratio)
    # Long-tailed datasets (e.g. COCO) are trainable: imbalance is advice, never a blocking error.
    severity = Severity.WARNING
    names = result.dataset.class_names
    recs = []
    for class_id, count in present[present < target].sort_values().items():
        add = math.ceil(target - count)
        per_image = count / max(1, int(images.at[class_id]))
        recs.append(Recommendation("add_class_samples", "balance", severity, {
            "class_name": names[class_id], "count": int(count), "target": math.ceil(target), "add": add,
            "images": math.ceil(add / per_image), "method": method, "ratio": stat.ratio,
            "max_class": names[stat.max_class_id], "max_count": stat.max_count,
        }))
    return recs


@rule("small_objects")
def small_objects(ctx: AdvisorContext) -> list[Recommendation]:
    """Many small/tiny objects at the training scale."""
    geometry = ctx.result.geometry
    overall = geometry.overall["train_size_buckets"]
    rules = ctx.rules["size"]
    recs = []
    common = {"train_width": round(geometry.train_width), "train_height": round(geometry.train_height),
              "assumed": geometry.resolution_assumed}
    if overall["n"] and overall["small_pct"] >= rules["small_pct_warn"]:
        recs.append(Recommendation("many_small_objects", "size", Severity.WARNING,
                                   {**common, "percent": float(overall["small_pct"])}))
    if overall["n"] and overall["tiny_pct"] >= rules["tiny_pct_warn"]:
        boxes = ctx.result.dataset.boxes[ctx.result.validation.valid_mask]
        # The same expression as in geometry._size_buckets, so boxes exactly at the limit count the same.
        short_side = np.minimum(boxes["width"] * geometry.image_width, boxes["height"] * geometry.image_height) * (
            geometry.train_width / geometry.image_width)
        ids = boxes.loc[short_side < ctx.result.config.geometry.tiny_side_px, "file_id"].unique()
        table = ctx.result.dataset.files
        files, total = truncated(table.loc[table["file_id"].isin(ids), "file"].astype(str).tolist(),
                                 ctx.rules["data_quality"]["max_listed_files"])
        recs.append(Recommendation("tiny_boxes", "size", Severity.WARNING,
                                   {**common, "percent": float(overall["tiny_pct"]), "count": int(overall["tiny"])},
                                   files, total))
    return recs


@rule("position_bias")
def position_bias(ctx: AdvisorContext) -> list[Recommendation]:
    """Classes whose boxes concentrate in one half of the image."""
    if not ctx.rules["position"]["enabled"]:
        return []
    position = ctx.result.geometry.position
    names = ctx.result.dataset.class_names
    return [Recommendation("diversify_positions", "position", Severity.INFO,
                           {"class_name": names[class_id], "half_key": f"half.{row.dominant_half}",
                            "percent": float(row.dominant_pct), "count": int(row.n)})
            for class_id, row in position[position["biased"]].iterrows()]


@rule("background")
def background(ctx: AdvisorContext) -> list[Recommendation]:
    """Too few or too many background images in train: empty label files plus images without one (when the
    images were listed), which training uses as background too."""
    summary = ctx.result.distribution.split_summary
    if TRAIN not in summary.index or not summary.at[TRAIN, "files"]:
        return []
    unlabeled = sum(i.code == "image_without_label" and i.split == TRAIN for i in ctx.result.dataset.issues)
    pct = 100.0 * (summary.at[TRAIN, "background_files"] + unlabeled) / (summary.at[TRAIN, "files"] + unlabeled)
    rules = ctx.rules["background"]
    if pct < rules["min_pct"]:
        return [Recommendation("add_background_images", "background", Severity.INFO,
                               {"percent": float(pct), "min": rules["min_pct"], "max": rules["max_pct"]})]
    if pct > rules["max_pct"]:
        return [Recommendation("too_many_background_images", "background", Severity.WARNING,
                               {"percent": float(pct), "max": rules["max_pct"]})]
    return []


def _algorithm(result, algorithm_id: str):
    return next((a for a in result.algorithms if a.algorithm == algorithm_id and a.ok), None)


@rule("outlier_boxes")
def outlier_boxes(ctx: AdvisorContext) -> list[Recommendation]:
    """Candidate mis-drawn boxes found by Isolation Forest / LOF (a review list, not a count of errors)."""
    limit = ctx.rules["outliers"]["max_listed_files"]
    found = [r for r in (_algorithm(ctx.result, a) for a in ("isolation_forest", "lof"))
             if r is not None and not r.tables["outliers"].empty]
    if not found:
        return []
    # One review list: boxes flagged by both algorithms first, then the rest by score order.
    lists = [list(dict.fromkeys(r.tables["outliers"]["file"].astype(str))) for r in found]
    both = [f for f in lists[0] if len(lists) > 1 and f in set(lists[1])]
    merged = list(dict.fromkeys(both + [f for files in lists for f in files]))
    files, total = truncated(merged, limit)
    code = "review_outlier_boxes" if len(found) == 1 else "review_outlier_boxes_both"
    return [Recommendation(code, "outliers", Severity.INFO,
                           {"algorithm_key": f"algo.{found[0].algorithm}.name", "count": total,
                            "both": len(both), "contamination": found[0].params.get("contamination_pct"),
                            "contamination_2": found[-1].params.get("contamination_pct")},
                           files, total)]


@rule("out_of_distribution")
def out_of_distribution(ctx: AdvisorContext) -> list[Recommendation]:
    """Evaluation images unlike every training image, beyond what chance explains."""
    rules = ctx.rules["ood"]
    for algorithm_id in ("umap", "tsne", "pca"):
        found = _algorithm(ctx.result, algorithm_id)
        if found is None or not found.summary.get("ood_tested"):
            continue
        expected = found.summary["ood_expected"]
        if found.n_findings >= rules["min_count"] and found.n_findings > rules["excess_factor"] * expected:
            table = found.tables["out_of_distribution"]
            files, _ = truncated(table["file"].astype(str).tolist(), ctx.rules["outliers"]["max_listed_files"])
            return [Recommendation("eval_out_of_distribution", "outliers", Severity.WARNING,
                                   {"count": int(found.n_findings), "expected": float(expected),
                                    "algorithm_key": f"algo.{algorithm_id}.name"}, files, int(found.n_findings))]
        return []
    return []


@rule("multi_scale_classes")
def multi_scale_classes(ctx: AdvisorContext) -> list[Recommendation]:
    """Classes with separate size groups (GMM) or a very broad single size range."""
    found = _algorithm(ctx.result, "gmm")
    if found is None:
        return []
    names = ctx.result.dataset.class_names
    classes = found.tables["classes"]
    recs = []
    for row in classes[classes["modes"] > 1].itertuples():
        recs.append(Recommendation("multi_scale_class", "size", Severity.INFO,
                                   {"class_name": names[row.class_id], "modes": int(row.modes)}))
    broad = classes[(classes["modes"] == 1) & (classes["size_ratio_p90_p10"] >= ctx.rules["size"]["broad_scale_ratio"])]
    for row in broad.itertuples():
        recs.append(Recommendation("broad_scale_class", "size", Severity.INFO,
                                   {"class_name": names[row.class_id], "ratio": float(row.size_ratio_p90_p10)}))
    return recs


def mean_boxes_per_image(result) -> float:
    """Mean objects per labelled train image (0 if none)."""
    stats = result.distribution.boxes_per_image
    return float(stats.at[TRAIN, "mean"]) if TRAIN in stats.index and not np.isnan(stats.at[TRAIN, "mean"]) else 0.0
