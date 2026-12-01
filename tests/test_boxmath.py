"""Tests for searchingtih.core.boxmath (IoU and chunked pair generation)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from searchingtih.core.boxmath import group_pairs, oversized_groups, paired_iou, xywh_to_xyxy


def _pairs(group_ids: np.ndarray, max_group_size: int, **kwargs) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for left, right in group_pairs(group_ids, max_group_size, **kwargs):
        assert left.shape == right.shape
        out.extend(zip(left.tolist(), right.tolist()))
    return out


def _expected_pairs(group_ids: np.ndarray, max_group_size: int) -> set[frozenset[int]]:
    expected: set[frozenset[int]] = set()
    for gid in np.unique(group_ids):
        members = np.flatnonzero(group_ids == gid).tolist()
        if len(members) <= max_group_size:
            expected |= {frozenset(p) for p in combinations(members, 2)}
    return expected


def test_xywh_to_xyxy() -> None:
    """Center (0.5,0.5) size (0.2,0.4) -> corners (0.4,0.3,0.6,0.7)."""
    out = xywh_to_xyxy(np.array([[0.5, 0.5, 0.2, 0.4]]))
    np.testing.assert_allclose(out, [[0.4, 0.3, 0.6, 0.7]])


def test_paired_iou_identical_is_one() -> None:
    """Identical boxes have IoU 1."""
    a = np.array([[0.5, 0.5, 0.2, 0.2], [0.3, 0.7, 0.1, 0.4]])
    np.testing.assert_allclose(paired_iou(a, a.copy()), [1.0, 1.0])


def test_paired_iou_disjoint_and_touching_is_zero() -> None:
    """Disjoint boxes and boxes that only share an edge have IoU 0."""
    a = np.array([[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2]])
    b = np.array([[0.8, 0.8, 0.1, 0.1], [0.7, 0.5, 0.2, 0.2]])  # second: touches at x=0.6
    np.testing.assert_allclose(paired_iou(a, b), [0.0, 0.0], atol=1e-12)


def test_paired_iou_partial_overlap_hand_computed() -> None:
    """Shift by half a width: inter = 0.1*0.2 = 0.02, union = 0.04+0.04-0.02 = 0.06 -> 1/3."""
    a = np.array([[0.5, 0.5, 0.2, 0.2]])
    b = np.array([[0.6, 0.5, 0.2, 0.2]])
    np.testing.assert_allclose(paired_iou(a, b), [1 / 3])


def test_paired_iou_contained_box() -> None:
    """Small box fully inside a big one: IoU = area_small / area_big = 0.01/0.04 = 0.25."""
    a = np.array([[0.5, 0.5, 0.2, 0.2]])
    b = np.array([[0.5, 0.5, 0.1, 0.1]])
    np.testing.assert_allclose(paired_iou(a, b), [0.25])
    np.testing.assert_allclose(paired_iou(b, a), [0.25])  # symmetric


def test_paired_iou_zero_area_gives_zero_without_warning() -> None:
    """Zero-union pairs return 0 instead of NaN, and no division warning is raised."""
    a = np.array([[0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.0, 0.2]])
    b = np.array([[0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.2, 0.0]])
    with np.errstate(all="raise"):
        out = paired_iou(a, b)
    np.testing.assert_array_equal(out, [0.0, 0.0])


def test_paired_iou_empty_input() -> None:
    """Empty input returns an empty array."""
    empty = np.zeros((0, 4))
    assert paired_iou(empty, empty).shape == (0,)


def test_group_pairs_all_pairs_exactly_once() -> None:
    """Each within-group pair appears exactly once, left index before right in group order."""
    gids = np.array([0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
    got = _pairs(gids, max_group_size=100)
    assert len(got) == len(set(got))
    assert {frozenset(p) for p in got} == _expected_pairs(gids, 100)
    assert len(got) == 3 + 1 + 0 + 6
    assert all(gids[i] == gids[j] and i < j for i, j in got)


def test_group_pairs_unsorted_group_ids() -> None:
    """Interleaved group ids still produce exactly the within-group pairs."""
    gids = np.array([2, 0, 1, 2, 0, 2, 1, 5])
    got = _pairs(gids, max_group_size=10)
    assert len(got) == len(set(map(frozenset, got)))
    assert {frozenset(p) for p in got} == {
        frozenset({0, 3}), frozenset({0, 5}), frozenset({3, 5}),  # group 2
        frozenset({1, 4}),                                        # group 0
        frozenset({2, 6}),                                        # group 1
    }
    # stable sort keeps original order, so the left element is the earlier row
    assert all(i < j for i, j in got)


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 7])
def test_group_pairs_chunking_bounds_and_completeness(chunk: int) -> None:
    """With a tiny chunk limit, chunks stay bounded (≥ one group each) and the union is complete."""
    rng = np.random.default_rng(0)
    gids = rng.integers(0, 12, size=60)
    chunks = list(group_pairs(gids, max_group_size=100, max_pairs_per_chunk=chunk))
    sizes = np.bincount(gids)
    largest_group_pairs = max(int(s * (s - 1) // 2) for s in sizes)
    for left, _ in chunks:
        assert left.size <= max(chunk, largest_group_pairs)
    got = [p for left, right in chunks for p in zip(left.tolist(), right.tolist())]
    assert len(got) == len(set(got))
    assert {frozenset(p) for p in got} == _expected_pairs(gids, 100)


def test_group_pairs_chunk_count() -> None:
    """Five groups of 2 (1 pair each) with max 2 pairs per chunk -> 3 chunks of sizes 2, 2, 1."""
    gids = np.repeat(np.arange(5), 2)
    chunks = list(group_pairs(gids, max_group_size=10, max_pairs_per_chunk=2))
    assert [c[0].size for c in chunks] == [2, 2, 1]


def test_group_pairs_skips_oversized_groups() -> None:
    """Groups larger than max_group_size produce no pairs; groups at the limit still do."""
    gids = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    got = _pairs(gids, max_group_size=3)
    assert {frozenset(p) for p in got} == _expected_pairs(gids, 3)
    assert not any(gids[i] == 2 for i, _ in got)
    assert len(got) == 3 + 1


def test_group_pairs_trivial_inputs() -> None:
    """Empty, single-row and all-singleton inputs yield nothing."""
    assert _pairs(np.array([], dtype=np.int32), 10) == []
    assert _pairs(np.array([4]), 10) == []
    assert _pairs(np.array([1, 2, 3]), 10) == []


def test_oversized_groups() -> None:
    """Only group ids with more than max_group_size rows are returned, with their row counts."""
    gids = np.array([3, 3, 3, 1, 1, 7, 7, 7, 7])
    ids, counts = oversized_groups(gids, 3)
    assert ids.tolist() == [7] and counts.tolist() == [4]
    ids, counts = oversized_groups(gids, 2)
    assert ids.tolist() == [3, 7] and counts.tolist() == [3, 4]
    assert oversized_groups(gids, 10)[0].tolist() == []
    assert oversized_groups(np.array([], dtype=np.int32), 1)[0].tolist() == []
