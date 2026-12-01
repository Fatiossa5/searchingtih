"""Tests for searchingtih.core.geometry.analyze_geometry and GeometryOptions.

All expected values are derived by hand from the tiny label sets in this module. Coordinates
are chosen as dyadic fractions (0.5, 0.25, 0.0625, …) where pixel values must be exact, so
bucket boundaries can be tested at exactly 32² and 96² px.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from searchingtih.core.errors import SearchingtihError
from searchingtih.core.geometry import HALVES, SIZE_BUCKETS, GeometryResult, Histogram, analyze_geometry
from searchingtih.core.loader import load_dataset
from searchingtih.core.options import GeometryOptions
from searchingtih.core.validation import validate_dataset
from tests.fixtures.synthetic import DatasetSpec, box_line

CLASSES = ["a", "b", "c"]

# Invalid boxes (parse fine, fail validation): unknown id, center out of range, zero width,
# negative height, size > 1. None of them may show up in any geometry table.
INVALID = [
    "7 0.5 0.5 0.1 0.1",
    "0 1.5 0.5 0.1 0.1",
    "0 0.5 0.5 0 0.1",
    "1 0.5 0.5 0.1 -0.1",
    "1 0.5 0.5 1.5 0.1",
]


def _run(make_dataset: Callable[..., Path], splits: dict[str, dict[str, list[str]]],
         options: GeometryOptions | None = None, classes: list[str] | None = None,
         name: str = "ds"):
    spec = DatasetSpec(CLASSES if classes is None else classes, splits)
    dataset = load_dataset(make_dataset(spec, name))
    validation = validate_dataset(dataset)
    return dataset, validation, analyze_geometry(dataset, validation, options)


def _opts(**kwargs) -> GeometryOptions:
    return GeometryOptions(**kwargs)


# --------------------------------------------------------------------------- GeometryOptions


def test_options_default_resolution_is_assumed_640():
    """Without a resolution the default 640x640 is used and flagged as assumed."""
    assert GeometryOptions().resolution == (640, 640, True)


def test_options_given_resolution_not_assumed():
    """A given (W, H) is returned as-is with assumed=False."""
    assert GeometryOptions(image_width=1920, image_height=1080).resolution == (1920, 1080, False)


def test_options_custom_default_size():
    """default_image_size changes the assumed square resolution."""
    assert GeometryOptions(default_image_size=320).resolution == (320, 320, True)


@pytest.mark.parametrize("kwargs", [
    {"image_width": 640},
    {"image_height": 640},
    {"image_width": 0, "image_height": 640},
    {"image_width": 640, "image_height": 0},
    {"image_width": -640, "image_height": 640},
    {"image_width": 640, "image_height": -1},
    {"image_width": "640", "image_height": 640},
    {"image_width": 640, "image_height": "480"},
    {"image_width": 640.0, "image_height": 480},
    {"image_width": True, "image_height": 480},
    {"image_width": 100_001, "image_height": 480},
])
def test_options_bad_resolution_rejected(kwargs):
    """Only one side, zero, negative, str/float/bool or absurd sizes raise invalid_option."""
    with pytest.raises(SearchingtihError) as info:
        GeometryOptions(**kwargs)
    assert info.value.code == "invalid_option"


@pytest.mark.parametrize("kwargs", [
    {"small_area_px": 1024, "medium_area_px": 1024},
    {"small_area_px": 1024, "medium_area_px": 500},
    {"small_area_px": 0},
    {"position_bias_pct": 50},
    {"position_bias_pct": 50.0},
    {"position_bias_pct": 100.5},
    {"min_boxes_for_bias": 0},
    {"heatmap_bins": 1},
    {"edge_margin": -0.1},
    {"edge_margin": 0.6},
    {"tiny_side_px": float("nan")},
])
def test_options_bad_thresholds_rejected(kwargs):
    """medium <= small, bias pct of exactly 50 and other out-of-range values raise invalid_option."""
    with pytest.raises(SearchingtihError) as info:
        GeometryOptions(**kwargs)
    assert info.value.code == "invalid_option"


def test_options_bias_pct_just_above_50_and_100_accepted():
    """position_bias_pct is an open lower bound (50) and a closed upper bound (100)."""
    GeometryOptions(position_bias_pct=50.1)
    GeometryOptions(position_bias_pct=100)


# --------------------------------------------------------------------------- basic shape / valid_mask


def test_result_types_and_resolution_fields(make_dataset):
    """Result carries the resolution used and the documented container types."""
    _, _, res = _run(make_dataset, {"train": {"a": [box_line(0, 0.5, 0.5, 0.1, 0.1)]}},
                     _opts(image_width=200, image_height=100))
    assert isinstance(res, GeometryResult)
    assert (res.image_width, res.image_height, res.resolution_assumed) == (200, 100, False)
    assert set(res.histograms) == {"width", "height", "area_px", "aspect"}
    assert all(isinstance(h, Histogram) for h in res.histograms.values())
    assert SIZE_BUCKETS == ("small", "medium", "large")
    assert HALVES == ("top", "bottom", "left", "right")


def test_default_options_assume_640(make_dataset):
    """analyze_geometry without options uses 640x640 and marks it as assumed."""
    _, _, res = _run(make_dataset, {"train": {"a": [box_line(0, 0.5, 0.5, 0.1, 0.1)]}})
    assert (res.image_width, res.image_height, res.resolution_assumed) == (640, 640, True)


def test_only_valid_boxes_are_used(make_dataset):
    """Invalid boxes (unknown id, bad center, zero/negative/too large size) are ignored everywhere."""
    valid = [box_line(0, 0.25, 0.25, 0.1, 0.1), box_line(1, 0.75, 0.75, 0.1, 0.1)]
    dataset, validation, res = _run(make_dataset, {"train": {"a": valid + INVALID}})
    assert len(dataset.boxes) == 7
    assert int(validation.valid_mask.sum()) == 2
    assert int(res.heatmap.sum()) == 2
    assert set(res.class_heatmaps) == {0, 1}
    assert res.overall["size_buckets"]["n"] == 2
    assert res.overall["position"]["n"] == 2
    assert res.overall["edges"]["n"] == 2
    assert res.overall_size_stats.loc["width", "count"] == 2
    assert list(res.size_buckets.index) == [0, 1]


def test_dataset_not_modified(make_dataset):
    """analyze_geometry adds no columns to dataset.boxes."""
    dataset, validation, _ = _run(make_dataset, {"train": {"a": [box_line(0, 0.5, 0.5, 0.1, 0.1)]}})
    before = list(dataset.boxes.columns)
    analyze_geometry(dataset, validation)
    assert list(dataset.boxes.columns) == before


# --------------------------------------------------------------------------- heatmap


def test_heatmap_cells_row0_is_top(make_dataset):
    """With 4 bins: (0.125,0.125)->[0,0], (0.875,0.125)->[0,3] (top-right), (0.125,0.875)->[3,0]."""
    lines = [box_line(0, 0.125, 0.125, 0.05, 0.05),
             box_line(1, 0.875, 0.125, 0.05, 0.05),
             box_line(1, 0.125, 0.875, 0.05, 0.05),
             box_line(1, 0.135, 0.865, 0.05, 0.05)]
    _, _, res = _run(make_dataset, {"train": {"a": lines + INVALID}}, _opts(heatmap_bins=4))
    expected = np.zeros((4, 4), dtype=np.int64)
    expected[0, 0] = 1
    expected[0, 3] = 1
    expected[3, 0] = 2
    assert res.heatmap.shape == (4, 4)
    np.testing.assert_array_equal(res.heatmap, expected)
    assert int(res.heatmap.sum()) == 4


def test_class_heatmaps_keys_and_sums(make_dataset):
    """Per-class heatmaps exist only for classes with valid boxes and sum to the overall heatmap."""
    lines = [box_line(0, 0.125, 0.125, 0.05, 0.05),
             box_line(2, 0.875, 0.125, 0.05, 0.05),
             box_line(2, 0.625, 0.625, 0.05, 0.05)]
    _, _, res = _run(make_dataset, {"train": {"a": lines + INVALID}}, _opts(heatmap_bins=4))
    assert set(res.class_heatmaps) == {0, 2}  # class 1 only has invalid boxes
    assert int(res.class_heatmaps[0].sum()) == 1
    assert int(res.class_heatmaps[2].sum()) == 2
    assert res.class_heatmaps[2][0, 3] == 1 and res.class_heatmaps[2][2, 2] == 1
    np.testing.assert_array_equal(res.class_heatmaps[0] + res.class_heatmaps[2], res.heatmap)


def test_heatmap_includes_border_centers(make_dataset):
    """Centers exactly at 0 or 1 still fall into the outermost cells (total = valid count)."""
    lines = [box_line(0, 0.0, 0.0, 0.05, 0.05), box_line(0, 1.0, 1.0, 0.05, 0.05)]
    _, _, res = _run(make_dataset, {"train": {"a": lines}}, _opts(heatmap_bins=4))
    assert int(res.heatmap.sum()) == 2
    assert res.heatmap[0, 0] == 1 and res.heatmap[3, 3] == 1


# --------------------------------------------------------------------------- size buckets


def test_size_buckets_coco_boundaries_exact(make_dataset):
    """At 64x64: 0.5 side -> 32x32 = 1024 px = medium (not small); 0.25 -> 256 = small.
    At 192x192: 0.5 side -> 96x96 = 9216 = large (not medium)."""
    lines = [box_line(0, 0.5, 0.5, 0.5, 0.5), box_line(0, 0.5, 0.5, 0.25, 0.25)]
    _, _, r64 = _run(make_dataset, {"train": {"a": lines}}, _opts(image_width=64, image_height=64), name="a")
    assert r64.size_buckets.loc[0, ["small", "medium", "large"]].tolist() == [1, 1, 0]
    _, _, r192 = _run(make_dataset, {"train": {"a": lines}}, _opts(image_width=192, image_height=192), name="b")
    # 0.25 at 192 -> 48x48 = 2304 -> medium
    assert r192.size_buckets.loc[0, ["small", "medium", "large"]].tolist() == [0, 1, 1]


def test_size_buckets_change_with_resolution(make_dataset):
    """Same box (0.5x0.5): 32 px -> small, 64 px -> medium, 192 px -> large."""
    lines = [box_line(0, 0.5, 0.5, 0.5, 0.5)]
    expected = {32: "small", 64: "medium", 192: "large"}
    for size, bucket in expected.items():
        _, _, res = _run(make_dataset, {"train": {"a": lines}},
                         _opts(image_width=size, image_height=size), name=f"r{size}")
        row = res.size_buckets.loc[0]
        assert row[bucket] == 1, size
        assert sum(row[b] for b in SIZE_BUCKETS) == 1


def test_size_buckets_non_square_resolution(make_dataset):
    """Area uses W and H separately: 0.5x0.5 at 128x48 -> 64x24 = 1536 px -> medium."""
    _, _, res = _run(make_dataset, {"train": {"a": [box_line(0, 0.5, 0.5, 0.5, 0.5)]}},
                     _opts(image_width=128, image_height=48))
    assert res.size_buckets.loc[0, "medium"] == 1


def test_tiny_boxes_by_shorter_side(make_dataset):
    """At 64x64 (tiny < 4 px): 0.03125 side = 2 px -> tiny; 0.0625 = 4 px exactly -> not tiny;
    a 0.5 x 0.03125 box (32x2 px) is tiny because of its short side."""
    lines = [box_line(0, 0.5, 0.5, 0.03125, 0.03125),
             box_line(0, 0.25, 0.25, 0.0625, 0.0625),
             box_line(0, 0.5, 0.75, 0.5, 0.03125)]
    _, _, res = _run(make_dataset, {"train": {"a": lines}}, _opts(image_width=64, image_height=64))
    assert res.size_buckets.loc[0, "tiny"] == 2
    assert res.size_buckets.loc[0, "tiny_pct"] == pytest.approx(200 / 3)


def test_size_bucket_percentages_and_all_row(make_dataset):
    """At 64x64 with medium_area_px=4096: class 0 = {small, medium, medium, large}, class 1 = {small}.

    Sides: 0.25 -> 256 px small, 0.5 -> 1024 px medium, 1.0 -> 4096 px large (>= medium_area_px).
    """
    c0 = [box_line(0, 0.5, 0.5, 0.25, 0.25), box_line(0, 0.5, 0.5, 0.5, 0.5),
          box_line(0, 0.4, 0.4, 0.5, 0.5), box_line(0, 0.5, 0.5, 1.0, 1.0)]
    c1 = [box_line(1, 0.2, 0.2, 0.25, 0.25)]
    _, _, res = _run(make_dataset, {"train": {"a": c0 + c1 + INVALID}},
                     _opts(image_width=64, image_height=64, medium_area_px=4096))
    sb = res.size_buckets
    assert list(sb.index) == [0, 1]
    assert sb.loc[0, ["n", "small", "medium", "large"]].tolist() == [4, 1, 2, 1]
    assert sb.loc[0, "small_pct"] == pytest.approx(25.0)
    assert sb.loc[0, "medium_pct"] == pytest.approx(50.0)
    assert sb.loc[0, "large_pct"] == pytest.approx(25.0)
    assert sb.loc[1, ["n", "small", "medium", "large"]].tolist() == [1, 1, 0, 0]
    assert sb.loc[1, "small_pct"] == pytest.approx(100.0)
    assert res.overall["size_buckets"][["n", "small", "medium", "large"]].tolist() == [5, 2, 2, 1]
    assert res.overall["size_buckets"]["small_pct"] == pytest.approx(40.0)
    for row in (sb.loc[0], sb.loc[1], res.overall["size_buckets"]):
        assert sum(row[f"{b}_pct"] for b in SIZE_BUCKETS) == pytest.approx(100.0)


# --------------------------------------------------------------------------- size stats


def test_size_stats_multiindex_and_aspect_non_square(make_dataset):
    """At 200x100: w=0.5,h=0.5 -> 100x50 px, aspect 2 (w_px/h_px, not w/h); area 5000."""
    _, _, res = _run(make_dataset, {"train": {"a": [box_line(0, 0.5, 0.5, 0.5, 0.5)]}},
                     _opts(image_width=200, image_height=100))
    st = res.size_stats
    assert isinstance(st.index, pd.MultiIndex)
    assert list(st.index.names) == ["class_id", "metric"]
    assert set(st.index.get_level_values("metric")) == {"width", "height", "area_px", "aspect"}
    assert list(st.columns) == ["count", "mean", "min", "p5", "median", "p95", "max"]
    assert st.loc[(0, "aspect"), "median"] == pytest.approx(2.0)
    assert st.loc[(0, "area_px"), "median"] == pytest.approx(5000.0)
    assert st.loc[(0, "width"), "median"] == pytest.approx(0.5)  # width stays normalized


def test_size_stats_quantiles(make_dataset):
    """Widths 0.1, 0.2, 0.3 (linear quantiles): median 0.2, p5 0.11, p95 0.29, mean 0.2."""
    lines = [box_line(0, 0.5, 0.2, 0.1, 0.1), box_line(0, 0.5, 0.5, 0.2, 0.1),
             box_line(0, 0.5, 0.8, 0.3, 0.1)]
    _, _, res = _run(make_dataset, {"train": {"a": lines + INVALID}})
    row = res.size_stats.loc[(0, "width")]
    assert row["count"] == 3
    assert row["median"] == pytest.approx(0.2)
    assert row["p5"] == pytest.approx(0.11)
    assert row["p95"] == pytest.approx(0.29)
    assert row["mean"] == pytest.approx(0.2)
    assert row["min"] == pytest.approx(0.1) and row["max"] == pytest.approx(0.3)
    assert res.overall_size_stats.loc["width", "count"] == 3
    assert res.size_stats.loc[(0, "height"), "median"] == pytest.approx(0.1)


def test_size_stats_all_row_spans_classes(make_dataset):
    """Overall statistics describe every valid box across classes."""
    lines = [box_line(0, 0.3, 0.3, 0.1, 0.1), box_line(1, 0.7, 0.7, 0.3, 0.1)]
    _, _, res = _run(make_dataset, {"train": {"a": lines}})
    assert res.overall_size_stats.loc["width", "count"] == 2
    assert res.overall_size_stats.loc["width", "min"] == pytest.approx(0.1)
    assert res.overall_size_stats.loc["width", "max"] == pytest.approx(0.3)
    assert res.size_stats.loc[(1, "aspect"), "median"] == pytest.approx(3.0)


# --------------------------------------------------------------------------- histograms


def test_histograms_sum_to_valid_count_with_extremes(make_dataset):
    """Extreme values are clipped into the edge bins: area < 1 px, aspect 1000, width 1.0."""
    lines = [box_line(0, 0.5, 0.5, 0.01, 0.01),      # 0.64x0.64 px at 64 -> area < 1
             box_line(0, 0.5, 0.5, 1.0, 0.001),      # aspect 1000 (> 2^5)
             box_line(0, 0.5, 0.5, 0.001, 1.0),      # aspect 0.001 (< 2^-5), height 1.0
             box_line(0, 0.5, 0.5, 1.0, 1.0)]        # full-image box (area = W*H, top edge)
    _, _, res = _run(make_dataset, {"train": {"a": lines + INVALID}}, _opts(image_width=64, image_height=64))
    for name, hist in res.histograms.items():
        assert int(hist.counts.sum()) == 4, name
        assert len(hist.edges) == len(hist.counts) + 1, name
    assert res.histograms["area_px"].counts[0] >= 1          # area < 1 clipped into the first bin
    assert res.histograms["area_px"].counts[-1] >= 1         # area = W*H in the last bin
    assert res.histograms["aspect"].counts[0] == 1
    assert res.histograms["aspect"].counts[-1] == 1
    assert res.histograms["width"].counts[-1] == 2           # width 1.0 included in last bin


# --------------------------------------------------------------------------- edges


def test_edges_touching_and_exceeding(make_dataset):
    """Margin 0.005: left edge at 0.0 touches; left edge 0.05 does not; a box extending to -0.03 is
    both touching and exceeding; -0.0005 (within edge_tolerance) touches but does not exceed."""
    c0 = [box_line(0, 0.05, 0.5, 0.1, 0.1),     # left 0.0 -> touching
          box_line(0, 0.1, 0.5, 0.1, 0.1),      # left 0.05 -> no
          box_line(0, 0.5, 0.96, 0.1, 0.08),    # bottom 1.0 -> touching (>= 1 - 0.005)
          box_line(0, 0.5, 0.5, 0.1, 0.1)]      # interior
    c1 = [box_line(1, 0.02, 0.5, 0.1, 0.1),     # left -0.03 -> touching + exceeding
          box_line(1, 0.5, 0.0495, 0.1, 0.1)]   # top -0.0005 -> touching only
    _, validation, res = _run(make_dataset, {"train": {"a": c0, "b": c1 + INVALID}})
    e = res.edges
    assert e.loc[0, ["n", "touching", "exceeding"]].tolist() == [4, 2, 0]
    assert e.loc[0, "touching_pct"] == pytest.approx(50.0)
    assert e.loc[1, ["n", "touching", "exceeding"]].tolist() == [2, 2, 1]
    assert e.loc[1, "exceeding_pct"] == pytest.approx(50.0)
    assert res.overall["edges"][["n", "touching", "exceeding"]].tolist() == [6, 4, 1]
    n_findings = int((validation.findings["code"] == "box_exceeds_image").sum())
    assert n_findings == int(res.overall["edges"]["exceeding"]) == 1


def test_edges_exceeding_matches_findings_exactly(make_dataset):
    """Every box_exceeds_image finding is counted once, per class, across several files/splits."""
    train = {"a": [box_line(0, 0.02, 0.5, 0.1, 0.1), box_line(0, 0.98, 0.5, 0.1, 0.1),
                   box_line(1, 0.5, 0.5, 0.1, 0.1)],
             "b": [box_line(1, 0.5, 0.99, 0.1, 0.1)]}
    val = {"c": [box_line(0, 0.5, 0.5, 0.1, 0.1), box_line(2, 0.01, 0.01, 0.1, 0.1)]}
    _, validation, res = _run(make_dataset, {"train": train, "val": val})
    f = validation.findings[validation.findings["code"] == "box_exceeds_image"]
    per_class = f["class_id"].value_counts().to_dict()
    assert len(f) == 4
    for cid in (0, 1, 2):
        assert res.edges.loc[cid, "exceeding"] == per_class.get(cid, 0)
    assert res.overall["edges"]["exceeding"] == 4
    assert (res.edges["exceeding"] <= res.edges["touching"]).all()


def test_edges_margin_option(make_dataset):
    """A larger edge_margin (0.1) makes a box with left edge 0.05 touch the border."""
    lines = [box_line(0, 0.1, 0.5, 0.1, 0.1)]
    _, _, small = _run(make_dataset, {"train": {"a": lines}}, name="a")
    _, _, big = _run(make_dataset, {"train": {"a": lines}}, _opts(edge_margin=0.1), name="b")
    assert small.edges.loc[0, "touching"] == 0
    assert big.edges.loc[0, "touching"] == 1


# --------------------------------------------------------------------------- position


def test_position_halves_and_boundary(make_dataset):
    """Centers in the dead zone around 0.5 count for no half. Boxes: (0.5,0.5),(0.2,0.2),(0.2,0.8),(0.8,0.3)."""
    lines = [box_line(0, 0.5, 0.5, 0.05, 0.05), box_line(0, 0.2, 0.2, 0.05, 0.05),
             box_line(0, 0.2, 0.8, 0.05, 0.05), box_line(0, 0.8, 0.3, 0.05, 0.05)]
    _, _, res = _run(make_dataset, {"train": {"a": lines + INVALID}})
    p = res.position.loc[0]
    assert p["n"] == 4
    assert p["top_pct"] == pytest.approx(50.0)     # 0.2, 0.3
    assert p["bottom_pct"] == pytest.approx(25.0)  # 0.8 (0.5 is in the dead zone)
    assert p["left_pct"] == pytest.approx(50.0)    # 0.2, 0.2
    assert p["right_pct"] == pytest.approx(25.0)   # 0.8
    assert p["top_pct"] + p["bottom_pct"] == pytest.approx(75.0)


def test_position_single_box_on_center_line(make_dataset):
    """A box at (0.5, 0.5) counts for no half; dominant_half is None."""
    _, _, res = _run(make_dataset, {"train": {"a": [box_line(0, 0.5, 0.5, 0.05, 0.05)]}})
    p = res.position.loc[0]
    assert p["bottom_pct"] == p["top_pct"] == p["right_pct"] == p["left_pct"] == 0.0
    assert p["dominant_half"] is None and not p["biased"]


def test_centered_dataset_is_not_biased(make_dataset):
    """30 centered objects (product-photo style) must not be flagged as bottom/right biased."""
    files = {f"f{i}": [box_line(0, 0.5, 0.505, 0.3, 0.3)] for i in range(30)}
    _, _, res = _run(make_dataset, {"train": files})
    assert not res.position.loc[0, "biased"]


def test_corner_class_is_biased(make_dataset):
    """A class always in the bottom-left corner is biased; vertical half wins the tie."""
    files = {f"f{i}": [box_line(0, 0.15, 0.85, 0.05, 0.05)] for i in range(30)}
    _, _, res = _run(make_dataset, {"train": files})
    p = res.position.loc[0]
    assert p["biased"] and p["dominant_half"] == "bottom" and p["left_pct"] == pytest.approx(100.0)


def test_position_center_third(make_dataset):
    """Center region = middle third in both axes: (0.5,0.5),(0.4,0.6) inside; (0.2,0.5),(0.7,0.5),
    (0.5,0.9) outside -> 40 %."""
    lines = [box_line(0, 0.5, 0.5, 0.05, 0.05), box_line(0, 0.4, 0.6, 0.05, 0.05),
             box_line(0, 0.2, 0.5, 0.05, 0.05), box_line(0, 0.7, 0.5, 0.05, 0.05),
             box_line(0, 0.5, 0.9, 0.05, 0.05)]
    _, _, res = _run(make_dataset, {"train": {"a": lines}})
    assert res.position.loc[0, "center_pct"] == pytest.approx(40.0)


# class 0: (0.2,0.2),(0.8,0.2),(0.3,0.3),(0.7,0.7) -> top 75, bottom 25, left 50, right 50
BIAS_C0 = [box_line(0, 0.2, 0.2, 0.05, 0.05), box_line(0, 0.8, 0.2, 0.05, 0.05),
           box_line(0, 0.3, 0.3, 0.05, 0.05), box_line(0, 0.7, 0.7, 0.05, 0.05)]


def test_position_dominant_and_biased(make_dataset):
    """4 boxes, 75 % top: biased with bias_pct=75 and min_boxes=4 (both thresholds inclusive)."""
    _, _, res = _run(make_dataset, {"train": {"a": BIAS_C0}},
                     _opts(position_bias_pct=75, min_boxes_for_bias=4))
    p = res.position.loc[0]
    assert p["dominant_half"] == "top"
    assert p["dominant_pct"] == pytest.approx(75.0)
    assert bool(p["biased"]) is True


def test_position_not_biased_below_pct(make_dataset):
    """Same data with bias_pct=80: 75 % is not enough."""
    _, _, res = _run(make_dataset, {"train": {"a": BIAS_C0}},
                     _opts(position_bias_pct=80, min_boxes_for_bias=4))
    assert res.position.loc[0, "dominant_half"] == "top"
    assert bool(res.position.loc[0, "biased"]) is False


def test_position_not_biased_with_too_few_boxes(make_dataset):
    """100 % top but only 3 boxes < min_boxes_for_bias=4 -> not biased; with min 3 -> biased."""
    lines = [box_line(0, 0.2, 0.1, 0.05, 0.05), box_line(0, 0.5, 0.2, 0.05, 0.05),
             box_line(0, 0.8, 0.3, 0.05, 0.05)]
    _, _, few = _run(make_dataset, {"train": {"a": lines}},
                     _opts(position_bias_pct=80, min_boxes_for_bias=4), name="a")
    assert few.position.loc[0, "dominant_pct"] == pytest.approx(100.0)
    assert bool(few.position.loc[0, "biased"]) is False
    _, _, ok = _run(make_dataset, {"train": {"a": lines}},
                    _opts(position_bias_pct=80, min_boxes_for_bias=3), name="b")
    assert bool(ok.position.loc[0, "biased"]) is True


def test_position_default_min_boxes_blocks_small_classes(make_dataset):
    """With defaults (min 20), a perfectly one-sided class of 5 boxes is not biased; 20 boxes are."""
    five = [box_line(0, 0.1 + 0.15 * i, 0.9, 0.05, 0.05) for i in range(5)]
    twenty = [box_line(1, 0.05 + 0.045 * i, 0.9, 0.02, 0.02) for i in range(20)]
    _, _, res = _run(make_dataset, {"train": {"a": five, "b": twenty}})
    assert res.position.loc[0, "dominant_half"] == "bottom"
    assert bool(res.position.loc[0, "biased"]) is False
    assert res.position.loc[1, "n"] == 20
    assert res.position.loc[1, "dominant_half"] == "bottom"
    assert bool(res.position.loc[1, "biased"]) is True


def test_position_all_row(make_dataset):
    """The overall row pools classes: class 0 top x2, class 1 bottom x2 -> 50/50."""
    lines = [box_line(0, 0.2, 0.2, 0.05, 0.05), box_line(0, 0.3, 0.3, 0.05, 0.05),
             box_line(1, 0.8, 0.7, 0.05, 0.05), box_line(1, 0.7, 0.8, 0.05, 0.05)]
    _, _, res = _run(make_dataset, {"train": {"a": lines}})
    assert res.overall["position"]["n"] == 4
    assert res.overall["position"]["top_pct"] == pytest.approx(50.0)
    assert res.position.loc[0, "top_pct"] == pytest.approx(100.0)
    assert res.position.loc[1, "bottom_pct"] == pytest.approx(100.0)


# --------------------------------------------------------------------------- no valid boxes


@pytest.mark.parametrize("files", [
    {"a": INVALID, "b": []},  # only invalid boxes plus a background image
    {"a": [], "b": []},       # only background images
])
def test_no_valid_boxes_does_not_crash(make_dataset, files):
    """Without valid boxes every table is empty/zero and nothing raises."""
    _, validation, res = _run(make_dataset, {"train": files}, _opts(heatmap_bins=5))
    assert int(validation.valid_mask.sum()) == 0
    assert res.heatmap.shape == (5, 5) and int(res.heatmap.sum()) == 0
    assert res.class_heatmaps == {}
    for hist in res.histograms.values():
        assert int(hist.counts.sum()) == 0
    assert list(res.size_buckets.index) == []
    assert res.overall["size_buckets"]["n"] == 0
    for b in SIZE_BUCKETS:
        assert res.overall["size_buckets"][b] == 0
        assert res.overall["size_buckets"][f"{b}_pct"] == 0.0
    assert res.overall["edges"][["n", "touching", "exceeding"]].tolist() == [0, 0, 0]
    assert res.overall["edges"]["touching_pct"] == 0.0
    assert res.overall["position"]["n"] == 0
    assert bool(res.overall["position"]["biased"]) is False
    assert res.overall["position"]["center_pct"] == 0.0
    assert res.overall_size_stats.loc["width", "count"] == 0
    assert np.isnan(res.overall_size_stats.loc["width", "median"])


def test_heatmap_grid_boundaries_use_floor(make_dataset):
    """Centers exactly on grid lines (0.15, 0.85 with 20 bins) land in floor(v·bins), not the cell below."""
    lines = [box_line(0, 0.15, 0.85, 0.02, 0.02), box_line(0, 0.35, 0.7, 0.02, 0.02)]
    _, _, res = _run(make_dataset, {"train": {"a": lines}})
    assert sorted(map(tuple, np.argwhere(res.heatmap > 0).tolist())) == [(14, 7), (17, 3)]


def test_train_size_buckets_use_training_scale(make_dataset):
    """1920×1080 at imgsz 640 scales objects by 1/3: a 96×96 px box (large) becomes 32×32 (medium)."""
    from searchingtih.core.options import GeometryOptions

    w, h = 96 / 1920, 96 / 1080
    _, _, res = _run(make_dataset, {"train": {"a": [box_line(0, 0.5, 0.5, w, h)]}},
                     options=GeometryOptions(image_width=1920, image_height=1080, train_imgsz=640))
    assert (res.train_width, res.train_height) == (640.0, 360.0)
    assert res.size_buckets.loc[0, "large"] == 1
    assert res.train_size_buckets.loc[0, "medium"] == 1
