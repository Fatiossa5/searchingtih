"""Vectorized box geometry helpers for normalized YOLO ``(x_center, y_center, width, height)`` boxes."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

PairChunk = tuple[np.ndarray, np.ndarray]


def xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    """Convert ``(N, 4)`` center-format boxes to corner format ``(x1, y1, x2, y2)``."""
    half = xywh[:, 2:4] / 2.0
    return np.concatenate([xywh[:, 0:2] - half, xywh[:, 0:2] + half], axis=1)


def paired_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of row-aligned box pairs.

    Inputs are expected to be finite with non-negative sizes; anything else yields ``0``
    (no warnings are emitted). Results are clipped to ``[0, 1]`` so floating-point error never
    exceeds 1; identical boxes may still give ``1 - ε`` (≈1e-13), which is why exact duplicates
    are detected by coordinate tolerance rather than ``IoU == 1``.

    Args:
        a: ``(N, 4)`` boxes in ``xywh`` format.
        b: ``(N, 4)`` boxes in ``xywh`` format; row ``i`` is compared with ``a[i]``.

    Returns:
        ``(N,)`` IoU values in ``[0, 1]``; pairs with zero union get ``0``.
    """
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        a_xyxy, b_xyxy = xywh_to_xyxy(a), xywh_to_xyxy(b)
        inter_w = np.clip(np.minimum(a_xyxy[:, 2], b_xyxy[:, 2]) - np.maximum(a_xyxy[:, 0], b_xyxy[:, 0]), 0.0, None)
        inter_h = np.clip(np.minimum(a_xyxy[:, 3], b_xyxy[:, 3]) - np.maximum(a_xyxy[:, 1], b_xyxy[:, 1]), 0.0, None)
        inter = inter_w * inter_h
        union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
        ok = np.isfinite(union) & np.isfinite(inter) & (union > 0)
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=ok)
    return np.clip(iou, 0.0, 1.0)


def count_group_pairs(group_ids: np.ndarray, max_group_size: int) -> int:
    """Total number of pairs :func:`group_pairs` will yield (for progress reporting)."""
    if group_ids.size < 2:
        return 0
    _, counts = np.unique(group_ids, return_counts=True)
    counts = counts[(counts >= 2) & (counts <= max_group_size)].astype(np.int64)
    return int((counts * (counts - 1) // 2).sum())


def _row_block_pairs(size: int, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairs ``(i, j)`` with ``first <= i < last`` and ``i < j < size`` (positions within one group)."""
    rows = np.arange(first, last)
    per_row = size - 1 - rows
    total = int(per_row.sum())
    i_idx = np.repeat(rows, per_row)
    offsets = np.arange(total) - np.repeat(np.cumsum(per_row) - per_row, per_row)
    return i_idx, i_idx + 1 + offsets


def _large_group_pairs(order: np.ndarray, start: int, size: int, max_pairs: int) -> Iterator[PairChunk]:
    """Split one big group's pairs into row blocks of at most ~``max_pairs`` pairs."""
    rows_per_block = max(1, max_pairs // max(size - 1, 1))
    for first in range(0, size - 1, rows_per_block):
        i_idx, j_idx = _row_block_pairs(size, first, min(first + rows_per_block, size - 1))
        yield order[start + i_idx], order[start + j_idx]


def group_pairs(group_ids: np.ndarray, max_group_size: int,
                max_pairs_per_chunk: int = 2_000_000) -> Iterator[PairChunk]:
    """Yield all index pairs ``(i, j)``, ``i`` before ``j``, of rows sharing the same group id.

    Pairs come in chunks of at most ``max_pairs_per_chunk`` (approximately, for very large
    groups), so memory stays flat even for crowded datasets. Groups larger than
    ``max_group_size`` are skipped (see :func:`oversized_groups`).

    Args:
        group_ids: Group id per row (e.g. ``file_id`` per box), any order.
        max_group_size: Largest group for which pairs are generated.
        max_pairs_per_chunk: Upper bound of pairs per yielded chunk.

    Yields:
        ``(left, right)`` arrays of row positions into ``group_ids``; ``left < right``.
    """
    if group_ids.size < 2:
        return
    order = np.argsort(group_ids, kind="stable")
    _, starts, counts = np.unique(group_ids[order], return_index=True, return_counts=True)
    for size in np.unique(counts):
        if size < 2 or size > max_group_size:
            continue
        size = int(size)
        group_starts = starts[counts == size]
        pairs_per_group = size * (size - 1) // 2
        if pairs_per_group > max_pairs_per_chunk:
            for start in group_starts:
                yield from _large_group_pairs(order, int(start), size, max_pairs_per_chunk)
            continue
        tri_i, tri_j = np.triu_indices(size, k=1)
        groups_per_chunk = max(1, max_pairs_per_chunk // pairs_per_group)
        for begin in range(0, group_starts.size, groups_per_chunk):
            block = group_starts[begin:begin + groups_per_chunk, None]
            yield order[(block + tri_i).ravel()], order[(block + tri_j).ravel()]


def oversized_groups(group_ids: np.ndarray, max_group_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Groups with more than ``max_group_size`` rows (skipped by :func:`group_pairs`).

    Returns:
        ``(group_ids, row_counts)`` of the oversized groups.
    """
    ids, counts = np.unique(group_ids, return_counts=True)
    mask = counts > max_group_size
    return ids[mask], counts[mask]
