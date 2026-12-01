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


def _per_image_mean(rows: np.ndarray, values: np.ndarray, n_boxes: np.ndarray) -> np.ndarray:
    """Mean of ``values`` per image row (0 for images without boxes)."""
    sums = np.bincount(rows, weights=values, minlength=len(n_boxes)) if len(values) else np.zeros(len(n_boxes))
    return np.divide(sums, n_boxes, out=np.zeros(len(n_boxes)), where=n_boxes > 0)


def image_features(dataset_files: pd.DataFrame, boxes: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Per-image feature matrix from valid boxes (every label file is one image).

    Columns: share of each of the :data:`MAX_CLASS_COLUMNS` most frequent classes, log(1 + boxes),
    mean and std of log normalized area, mean center x and y, and a background flag. Images without
    valid boxes get zeros except the flag.

    Args:
        dataset_files: ``Dataset.files``.
        boxes: Valid boxes (``file_id``, ``class_id``, normalized coordinates).

    Returns:
        ``(matrix, index_frame)`` where ``index_frame`` has ``file_id``, ``split``, ``file`` and
        ``dominant_class`` (most frequent class over all classes, ties → smallest id, ``-1`` for
        images without valid boxes — including images whose boxes are all invalid) aligned with
        the matrix rows.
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
    mean_area = _per_image_mean(rows, log_area, n_boxes)
    var_area = _per_image_mean(rows, log_area ** 2, n_boxes) - mean_area ** 2
    mean_x = _per_image_mean(rows, boxes["x_center"].to_numpy(), n_boxes)
    mean_y = _per_image_mean(rows, boxes["y_center"].to_numpy(), n_boxes)
    background = (n_boxes == 0).astype(float)
    matrix = np.column_stack([shares, np.log1p(n_boxes), mean_area, np.sqrt(np.clip(var_area, 0, None)),
                              mean_x, mean_y, background])
    files["dominant_class"] = _dominant_classes(rows, boxes["class_id"].to_numpy(), n_images)
    return matrix, files


def _dominant_classes(rows: np.ndarray, classes: np.ndarray, n_images: int) -> np.ndarray:
    """Most frequent class per image over *all* classes (ties → smallest id; -1 without boxes)."""
    dominant = np.full(n_images, -1, dtype=np.int64)
    if not len(rows):
        return dominant
    counts = pd.DataFrame({"row": rows, "class_id": classes}).value_counts().reset_index(name="n")
    counts = counts.sort_values(["row", "n", "class_id"], ascending=[True, False, True], kind="stable")
    first = counts.drop_duplicates("row")
    dominant[first["row"].to_numpy()] = first["class_id"].to_numpy()
    return dominant
