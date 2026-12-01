"""Feature matrices built from labels only (boxes and per-image summaries)."""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Small constant keeping logarithms finite for tiny pixel sizes.
_EPS = 1e-6
#: Image features keep at most this many class-share columns (the most frequent classes).
MAX_CLASS_COLUMNS = 50


def standardize(matrix: np.ndarray) -> np.ndarray:
    """Z-score columns; constant columns become 0 instead of NaN."""
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std == 0] = 1.0
    return (matrix - mean) / std


def box_shape_features(boxes: pd.DataFrame) -> np.ndarray:
    """``[log w_px, log h_px, log aspect]`` per box (scale- and shape-only)."""
    log_w = np.log(boxes["w_px"].to_numpy() + _EPS)
    log_h = np.log(boxes["h_px"].to_numpy() + _EPS)
    return np.column_stack([log_w, log_h, log_w - log_h])


def box_outlier_features(boxes: pd.DataFrame) -> np.ndarray:
    """Shape, position and deviation from the class median size, per box.

    The class-relative columns let a model notice "a car box ten times smaller than other cars"
    even when that size is normal for other classes.
    """
    shape = box_shape_features(boxes)
    frame = pd.DataFrame(shape[:, :2], columns=["lw", "lh"])
    frame["class_id"] = boxes["class_id"].to_numpy()
    medians = frame.groupby("class_id")[["lw", "lh"]].transform("median").to_numpy()
    position = boxes[["x_center", "y_center"]].to_numpy()
    return np.column_stack([shape, position, shape[:, :2] - medians])


def image_features(dataset_files: pd.DataFrame, boxes: pd.DataFrame, num_classes: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Per-image feature matrix from valid boxes.

    Columns: share of each frequent class, log(1 + boxes), mean/std of log area, mean center x/y.
    Images without valid boxes get zeros (and a ``background`` flag column).

    Returns:
        ``(matrix, index_frame)`` where ``index_frame`` has ``file_id``, ``split``, ``file`` and
        ``dominant_class`` (``-1`` for background) aligned with the matrix rows.
    """
    files = dataset_files[["file_id", "split", "file"]].reset_index(drop=True).copy()
    files["split"] = files["split"].astype(str)
    files["file"] = files["file"].astype(str)
    position = pd.Series(np.arange(len(files)), index=files["file_id"].to_numpy())
    rows = position.loc[boxes["file_id"].to_numpy()].to_numpy() if len(boxes) else np.empty(0, dtype=np.int64)
    n_images = len(files)

    top = boxes["class_id"].value_counts().head(MAX_CLASS_COLUMNS).index.to_numpy()
    column_of = {int(c): i for i, c in enumerate(sorted(top.tolist()))}
    counts = np.zeros((n_images, len(column_of)), dtype=float)
    if len(boxes):
        cols = boxes["class_id"].map(column_of)
        keep = cols.notna().to_numpy()
        np.add.at(counts, (rows[keep], cols[keep].astype(int).to_numpy()), 1.0)
    n_boxes = np.bincount(rows, minlength=n_images).astype(float)
    shares = np.divide(counts, n_boxes[:, None], out=np.zeros_like(counts), where=n_boxes[:, None] > 0)

    log_area = np.log(boxes["width"].to_numpy() * boxes["height"].to_numpy() + _EPS) if len(boxes) else np.empty(0)
    sum_area = np.bincount(rows, weights=log_area, minlength=n_images)
    sum_sq = np.bincount(rows, weights=log_area ** 2, minlength=n_images)
    mean_area = np.divide(sum_area, n_boxes, out=np.zeros(n_images), where=n_boxes > 0)
    var_area = np.divide(sum_sq, n_boxes, out=np.zeros(n_images), where=n_boxes > 0) - mean_area ** 2
    mean_x = np.divide(np.bincount(rows, weights=boxes["x_center"].to_numpy() if len(boxes) else None,
                                   minlength=n_images), n_boxes, out=np.zeros(n_images), where=n_boxes > 0)
    mean_y = np.divide(np.bincount(rows, weights=boxes["y_center"].to_numpy() if len(boxes) else None,
                                   minlength=n_images), n_boxes, out=np.zeros(n_images), where=n_boxes > 0)
    background = (n_boxes == 0).astype(float)
    matrix = np.column_stack([shares, np.log1p(n_boxes), mean_area, np.sqrt(np.clip(var_area, 0, None)),
                              mean_x, mean_y, background])
    classes_sorted = np.array(sorted(column_of), dtype=np.int64)
    dominant = np.where(n_boxes > 0, classes_sorted[counts.argmax(axis=1)] if len(column_of) else -1, -1)
    files["dominant_class"] = dominant
    return matrix, files
