"""Position and size analysis of valid boxes (normalized coordinates, no image access).

Pixel-based quantities (object area, S/M/L buckets, tiny boxes, aspect ratio) need the image
resolution. Images are never opened, so the user may enter it; otherwise
``GeometryOptions.default_image_size`` (640×640) is assumed and
:attr:`GeometryResult.resolution_assumed` is ``True`` so reports can say so.

Conventions:

* image coordinates: ``y`` grows downwards, so *top* means ``y_center < 0.5 - dead_zone`` and
  *bottom* ``y_center > 0.5 + dead_zone``; centers inside the dead zone count for neither half;
* *center region* is the middle third in both directions;
* S/M/L use the COCO thresholds (area < 32² px small, < 96² px medium, else large) applied to the
  **bounding-box** area (COCO itself uses mask area, which is never larger, so these buckets lean
  slightly towards larger objects);
* aspect ratio is ``width_px / height_px`` (> 1 = wide);
* ``size_buckets`` uses the original resolution; ``train_size_buckets`` uses the object scale seen
  during training (``train_imgsz / max(W, H)``) — recommendations about small objects should use it.

Per-class tables are indexed by class id and include an extra :data:`TOTAL` row for all classes
(over all splits).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from searchingtih.core.distribution import TOTAL
from searchingtih.core.models import Dataset
from searchingtih.core.options import GeometryOptions
from searchingtih.core.validation import ValidationResult

SIZE_BUCKETS: tuple[str, ...] = ("small", "medium", "large")
HALVES: tuple[str, ...] = ("top", "bottom", "left", "right")
_QUANTILES = {"p5": 0.05, "median": 0.5, "p95": 0.95}


@dataclass(frozen=True)
class Histogram:
    """Bin counts and the ``len(counts) + 1`` bin edges."""

    counts: np.ndarray
    edges: np.ndarray


@dataclass(frozen=True)
class GeometryResult:
    """Outcome of :func:`analyze_geometry`.

    Attributes:
        image_width: Resolution used for pixel quantities.
        image_height: Resolution used for pixel quantities.
        resolution_assumed: ``True`` if the default resolution was assumed.
        heatmap: Center counts, shape ``(bins, bins)``; row 0 is the image top.
        class_heatmaps: Same per class id (only classes with valid boxes).
        size_stats: Rows ``(class, metric)`` for metrics ``width``/``height`` (normalized),
            ``area_px``, ``aspect``; columns ``count, mean, min, p5, median, p95, max``.
        histograms: ``width``, ``height`` (linear 0–1), ``area_px`` (log bins), ``aspect`` (log2 bins).
        size_buckets: Per class: counts and percentages of small/medium/large plus ``tiny``
            at the original resolution.
        train_size_buckets: Same at the effective training scale (``train_width``×``train_height``).
        train_width: Effective image width during training (pixels).
        train_height: Effective image height during training (pixels).
        edges: Per class: boxes touching the border and boxes extending beyond it.
        position: Per class: percentage of boxes per image half and in the center region,
            the dominant half (highest share; vertical wins a vertical/horizontal tie; ``None``
            without boxes or when every center is in the dead zone) and whether the class is
            position-biased.
    """

    image_width: int
    image_height: int
    resolution_assumed: bool
    heatmap: np.ndarray
    class_heatmaps: dict[int, np.ndarray]
    size_stats: pd.DataFrame
    histograms: dict[str, Histogram]
    size_buckets: pd.DataFrame
    train_size_buckets: pd.DataFrame
    train_width: float
    train_height: float
    edges: pd.DataFrame
    position: pd.DataFrame


def _valid_frame(dataset: Dataset, validation: ValidationResult, width: int, height: int) -> pd.DataFrame:
    """Valid boxes with derived pixel columns (a local copy; the dataset is not modified)."""
    frame = dataset.boxes.loc[validation.valid_mask,
                              ["file_id", "line", "class_id", "x_center", "y_center", "width", "height"]].copy()
    frame["w_px"] = frame["width"] * width
    frame["h_px"] = frame["height"] * height
    frame["area_px"] = frame["w_px"] * frame["h_px"]
    frame["aspect"] = frame["w_px"] / frame["h_px"]  # valid boxes have height > 0
    return frame


def _per_class(frame: pd.DataFrame, func) -> pd.DataFrame:
    """Apply ``func(sub_frame) -> dict`` per class and to all boxes (row :data:`TOTAL`)."""
    rows = {int(cid): func(sub) for cid, sub in frame.groupby("class_id", sort=True)}
    rows[TOTAL] = func(frame)
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "class_id"
    return table


def _heatmap(x: np.ndarray, y: np.ndarray, bins: int) -> np.ndarray:
    """Center counts on a ``bins × bins`` grid; cell = ``floor(v · bins)`` (1.0 → last cell).

    Explicit flooring avoids ``histogram2d``'s floating-point bin edges (e.g. 0.15 landing in
    cell 2 instead of 3 for 20 bins).
    """
    counts = np.zeros((bins, bins), dtype=np.int64)
    if x.size:
        col = np.clip(np.floor(x * bins + 1e-9).astype(np.int64), 0, bins - 1)
        row = np.clip(np.floor(y * bins + 1e-9).astype(np.int64), 0, bins - 1)
        np.add.at(counts, (row, col), 1)
    return counts


def _describe(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"count": 0, "mean": np.nan, "min": np.nan, **{k: np.nan for k in _QUANTILES}, "max": np.nan}
    quantiles = np.quantile(values, list(_QUANTILES.values()))
    return {"count": int(values.size), "mean": float(values.mean()), "min": float(values.min()),
            **{k: float(q) for k, q in zip(_QUANTILES, quantiles)}, "max": float(values.max())}


def _size_stats(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = ("width", "height", "area_px", "aspect")
    rows = {}
    groups = [(int(cid), sub) for cid, sub in frame.groupby("class_id", sort=True)] + [(TOTAL, frame)]
    for key, sub in groups:
        for metric in metrics:
            rows[(key, metric)] = _describe(sub[metric].to_numpy())
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["class_id", "metric"])
    return table


def _histograms(frame: pd.DataFrame, width: int, height: int) -> dict[str, Histogram]:
    linear = np.linspace(0.0, 1.0, 51)
    area_edges = np.geomspace(1.0, float(width * height), 50)
    aspect_edges = 2.0 ** np.linspace(-5, 5, 41)
    result = {}
    for name, values, edges in (("width", frame["width"], linear), ("height", frame["height"], linear),
                                ("area_px", frame["area_px"].clip(area_edges[0], area_edges[-1]), area_edges),
                                ("aspect", frame["aspect"].clip(aspect_edges[0], aspect_edges[-1]), aspect_edges)):
        counts, _ = np.histogram(values.to_numpy(), bins=edges)
        result[name] = Histogram(counts.astype(np.int64), edges)
    return result


def _size_buckets(frame: pd.DataFrame, options: GeometryOptions, scale: float = 1.0) -> pd.DataFrame:
    """S/M/L and tiny counts per class; ``scale`` multiplies pixel lengths (training scale)."""
    def bucket(sub: pd.DataFrame) -> dict[str, float]:
        area, n = sub["area_px"].to_numpy() * scale * scale, len(sub)
        short_side = np.minimum(sub["w_px"].to_numpy(), sub["h_px"].to_numpy()) * scale
        counts = {"small": int((area < options.small_area_px).sum()),
                  "medium": int(((area >= options.small_area_px) & (area < options.medium_area_px)).sum()),
                  "large": int((area >= options.medium_area_px).sum()),
                  "tiny": int((short_side < options.tiny_side_px).sum())}
        return {"n": n, **counts, **{f"{k}_pct": (100.0 * v / n if n else 0.0) for k, v in counts.items()}}
    return _per_class(frame, bucket)


def _edges(frame: pd.DataFrame, validation: ValidationResult, margin: float) -> pd.DataFrame:
    exceeding = validation.findings.loc[validation.findings["code"] == "box_exceeds_image", ["file_id", "line"]]
    exceed_keys = set(zip(exceeding["file_id"].tolist(), exceeding["line"].tolist()))
    x, y, w, h = (frame[c].to_numpy() for c in ("x_center", "y_center", "width", "height"))
    touching = (x - w / 2 <= margin) | (x + w / 2 >= 1 - margin) | (y - h / 2 <= margin) | (y + h / 2 >= 1 - margin)
    marked = frame.assign(touching=touching,
                          exceeding=[k in exceed_keys for k in zip(frame["file_id"].tolist(), frame["line"].tolist())])

    def summarize(sub: pd.DataFrame) -> dict[str, float]:
        n = len(sub)
        t, e = int(sub["touching"].sum()), int(sub["exceeding"].sum())
        return {"n": n, "touching": t, "touching_pct": 100.0 * t / n if n else 0.0,
                "exceeding": e, "exceeding_pct": 100.0 * e / n if n else 0.0}
    return _per_class(marked, summarize)


def _position(frame: pd.DataFrame, options: GeometryOptions) -> pd.DataFrame:
    def summarize(sub: pd.DataFrame) -> dict[str, object]:
        n = len(sub)
        x, y = sub["x_center"].to_numpy(), sub["y_center"].to_numpy()
        dz = options.half_dead_zone
        share = {"top": (y < 0.5 - dz), "bottom": (y > 0.5 + dz), "left": (x < 0.5 - dz), "right": (x > 0.5 + dz)}
        pct = {k: (100.0 * v.sum() / n if n else 0.0) for k, v in share.items()}
        third = (x >= 1 / 3) & (x <= 2 / 3) & (y >= 1 / 3) & (y <= 2 / 3)
        best = max(pct.values())
        # Opposite halves can never both exceed 50 %, so a tie can only be vertical vs horizontal
        # (e.g. a corner class) — HALVES order then prefers the vertical half deterministically.
        dominant = next((k for k in HALVES if pct[k] == best), None) if n and best > 0 else None
        biased = dominant is not None and n >= options.min_boxes_for_bias and best >= options.position_bias_pct
        return {"n": n, **{f"{k}_pct": v for k, v in pct.items()},
                "center_pct": 100.0 * third.sum() / n if n else 0.0,
                "dominant_half": dominant, "dominant_pct": best, "biased": bool(biased)}
    return _per_class(frame, summarize)


def analyze_geometry(dataset: Dataset, validation: ValidationResult,
                     options: GeometryOptions | None = None) -> GeometryResult:
    """Compute position heatmaps, size distributions, S/M/L buckets and border statistics.

    Args:
        dataset: Loaded dataset (not modified).
        validation: Validation result; only boxes in ``validation.valid_mask`` are analysed.
        options: Resolution and thresholds; defaults (640×640 assumed) if omitted.

    Returns:
        All geometry tables, heatmaps and histograms.
    """
    options = options or GeometryOptions()
    width, height, assumed = options.resolution
    train_width, train_height = options.train_resolution
    frame = _valid_frame(dataset, validation, width, height)
    bins = options.heatmap_bins
    class_heatmaps = {int(cid): _heatmap(sub["x_center"].to_numpy(), sub["y_center"].to_numpy(), bins)
                      for cid, sub in frame.groupby("class_id", sort=True)}
    return GeometryResult(
        image_width=width, image_height=height, resolution_assumed=assumed,
        heatmap=_heatmap(frame["x_center"].to_numpy(), frame["y_center"].to_numpy(), bins),
        class_heatmaps=class_heatmaps,
        size_stats=_size_stats(frame),
        histograms=_histograms(frame, width, height),
        size_buckets=_size_buckets(frame, options),
        train_size_buckets=_size_buckets(frame, options, scale=train_width / width),
        train_width=train_width, train_height=train_height,
        edges=_edges(frame, validation, options.edge_margin),
        position=_position(frame, options),
    )
