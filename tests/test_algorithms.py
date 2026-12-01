"""Tests for searchingtih.core.algorithms (Module 6) on small synthetic datasets.

Default geometry: 640x640 assumed resolution, train_imgsz 640 -> ``w_px = width * 640``.
"""

from __future__ import annotations

import importlib.util
import math
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from searchingtih.core.algorithms import (
    AlgorithmContext,
    ParamSpec,
    get_algorithm,
    is_available,
    list_algorithms,
    run_algorithms,
)
from searchingtih.core.algorithms.anchors import iou_kmeans, wh_iou
from searchingtih.core.algorithms.base import sample_rows
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.loader import load_dataset
from searchingtih.core.validation import validate_dataset
from searchingtih.i18n import load_catalog
from tests.fixtures.synthetic import DatasetSpec, box_line

ALL_IDS = {"kmeans", "density", "isolation_forest", "lof", "pca", "tsne", "umap", "gmm"}
OUTLIER_COLUMNS = ["split", "file", "line", "class_id", "x_center", "y_center", "width", "height", "score"]


# =========================================================================== helpers


def _chunk(lines: list[str], per_file: int, prefix: str = "f") -> dict[str, list[str]]:
    """Spread ``lines`` over label files holding ``per_file`` lines each."""
    return {f"{prefix}_{i // per_file:04d}": lines[i:i + per_file] for i in range(0, len(lines), per_file)}


def _ctx(make_dataset: Callable[..., Path], splits: dict[str, dict[str, list[str]]],
         classes: list[str] | None = None, name: str = "ds", **kwargs) -> AlgorithmContext:
    """Build, load and validate a dataset and wrap it in an AlgorithmContext."""
    root = make_dataset(DatasetSpec(classes or ["a", "b", "c"], splits), name)
    dataset = load_dataset(root)
    return AlgorithmContext(dataset, validate_dataset(dataset), **kwargs)


def _run_one(context: AlgorithmContext, algorithm_id: str, params: dict | None = None):
    """Run a single algorithm through the public runner."""
    (result,) = run_algorithms([algorithm_id], context, {algorithm_id: params or {}})
    return result


def _three_size_groups(rng: random.Random, per_group: int = 30) -> tuple[list[str], list[tuple[float, float]]]:
    """Boxes from three size groups (normalized w, h) with +-5 % jitter; returns lines and group centers in px."""
    groups = [(0.05, 0.05), (0.2, 0.1), (0.5, 0.6)]
    lines = []
    for w, h in groups:
        for _ in range(per_group):
            bw, bh = w * rng.uniform(0.95, 1.05), h * rng.uniform(0.95, 1.05)
            lines.append(box_line(0, 0.5, 0.5, bw, bh))
    return lines, [(w * 640, h * 640) for w, h in groups]


def _two_blobs(rng: random.Random, n: int = 40) -> list[str]:
    """``n`` tiny boxes around (0.2, 0.2) (class 0) and ``n`` around (0.8, 0.8) (class 1)."""
    lines = []
    for class_id, (cx, cy) in enumerate([(0.2, 0.2), (0.8, 0.8)]):
        for _ in range(n):
            lines.append(box_line(class_id, cx + rng.uniform(-0.02, 0.02), cy + rng.uniform(-0.02, 0.02), 0.01, 0.01))
    return lines


@pytest.fixture
def basic_ctx(make_dataset: Callable[..., Path]) -> AlgorithmContext:
    """A dataset on which kmeans (k=3) and density both succeed."""
    rng = random.Random(1)
    sizes, _ = _three_size_groups(rng)
    return _ctx(make_dataset, {"train": _chunk(sizes + _two_blobs(rng), 10)})


# =========================================================================== ParamSpec / resolve_params


class TestParamSpec:
    INT = ParamSpec("k", "int", 9, 1, 30)
    FLOAT = ParamSpec("eps", "float", 0.03, 0.001, 0.5)
    CHOICE = ParamSpec("method", "choice", "hdbscan", choices=("hdbscan", "dbscan"))

    @pytest.mark.parametrize("value, expected", [(5, 5), ("5", 5), (5.0, 5), (np.int64(7), 7), (1, 1), (30, 30)])
    def test_int_accepts_integral_values_and_bounds(self, value, expected) -> None:
        """Integral ints/strings/floats/numpy ints are coerced to int; both bounds are inclusive."""
        out = self.INT.coerce(value)
        assert out == expected and type(out) is int

    @pytest.mark.parametrize("value", [0, 31, -1, 5.5, "5.5", "abc", "", None, True, False,
                                       float("nan"), [5], {"k": 5}])
    def test_int_rejects(self, value) -> None:
        """Out of range, fractional, non-numeric, None, bool, NaN and containers -> invalid_option."""
        with pytest.raises(SearchingtihError) as exc:
            self.INT.coerce(value)
        assert exc.value.code == "invalid_option"
        assert exc.value.params["name"] == "k"

    @pytest.mark.parametrize("value", [float("inf"), float("-inf")])
    def test_int_rejects_infinity_as_invalid_option(self, value) -> None:
        """+-inf for an int parameter must be invalid_option (int(inf) raises OverflowError)."""
        with pytest.raises(SearchingtihError) as exc:
            self.INT.coerce(value)
        assert exc.value.code == "invalid_option"

    def test_int_rejects_numpy_bool(self) -> None:
        """numpy bools are booleans too and must not be silently read as 0/1."""
        with pytest.raises(SearchingtihError):
            self.INT.coerce(np.True_)

    @pytest.mark.parametrize("value, expected", [(0.1, 0.1), ("0.25", 0.25), (np.float32(0.25), 0.25), (0.001, 0.001), (0.5, 0.5)])
    def test_float_accepts(self, value, expected) -> None:
        """Numbers and numeric strings inside the inclusive range become float."""
        out = self.FLOAT.coerce(value)
        assert out == pytest.approx(expected) and type(out) is float

    @pytest.mark.parametrize("value", [0.0, 0.0009, 0.51, -1, float("nan"), float("inf"), "nan", "x", None, True])
    def test_float_rejects(self, value) -> None:
        """Out-of-range, NaN/inf (also as string), non-numeric, None and bool -> invalid_option."""
        with pytest.raises(SearchingtihError) as exc:
            self.FLOAT.coerce(value)
        assert exc.value.code == "invalid_option"

    def test_choice(self) -> None:
        """Only listed choices pass; others (also case variants) -> invalid_option."""
        assert self.CHOICE.coerce("dbscan") == "dbscan"
        for bad in ("DBSCAN", "kmeans", "", None, 1, ["dbscan"]):
            with pytest.raises(SearchingtihError) as exc:
                self.CHOICE.coerce(bad)
            assert exc.value.code == "invalid_option"

    def test_resolve_params_defaults_and_override(self) -> None:
        """resolve_params fills defaults for missing names and coerces given ones."""
        algo = get_algorithm("density")
        assert algo.resolve_params(None) == {"method": "hdbscan", "min_cluster_pct": 2.0, "eps": 0.03}
        assert algo.resolve_params({"eps": "0.1"}) == {"method": "hdbscan", "min_cluster_pct": 2.0, "eps": 0.1}

    def test_resolve_params_unknown_name(self) -> None:
        """An unknown parameter name -> invalid_option naming that parameter."""
        with pytest.raises(SearchingtihError) as exc:
            get_algorithm("kmeans").resolve_params({"kk": 3})
        assert exc.value.code == "invalid_option" and exc.value.params["name"] == "kk"

    def test_every_default_is_valid(self) -> None:
        """Each registered algorithm's defaults pass its own validation."""
        for algo in list_algorithms():
            resolved = algo.resolve_params({})
            assert set(resolved) == {p.name for p in algo.params}


def test_sample_rows() -> None:
    """sample_rows returns all rows under the limit, otherwise sorted unique positions of size limit."""
    rng = np.random.default_rng(0)
    assert sample_rows(5, 10, rng).tolist() == [0, 1, 2, 3, 4]
    rows = sample_rows(100, 10, rng)
    assert len(rows) == 10 and len(set(rows.tolist())) == 10 and (np.diff(rows) > 0).all()


# =========================================================================== registry


class TestRegistry:
    def test_all_ids_registered_and_ordered(self) -> None:
        """Every built-in id is registered; list_algorithms is sorted by display order."""
        algos = list_algorithms()
        assert {a.id for a in algos} == ALL_IDS
        orders = [a.order for a in algos]
        assert orders == sorted(orders)

    @pytest.mark.parametrize("language", ["tr", "en"])
    def test_locale_keys(self, language: str) -> None:
        """algo.<id>.name/.desc/.finding, param.<name> and runner error keys exist in tr and en."""
        catalog = load_catalog(language)
        missing = []
        for algo in list_algorithms():
            for suffix in ("name", "desc", "finding"):
                key = f"algo.{algo.id}.{suffix}"
                if not catalog.get(key):
                    missing.append(key)
            for spec in algo.params:
                if not catalog.get(f"param.{spec.name}"):
                    missing.append(f"param.{spec.name}")
        for code in ("unknown_algorithm", "not_enough_data", "optional_dependency_missing", "algorithm_failed",
                     "invalid_option", "cancelled"):
            if not catalog.get(f"error.{code}"):
                missing.append(f"error.{code}")
        assert missing == []

    def test_unknown_algorithm(self, basic_ctx: AlgorithmContext) -> None:
        """get_algorithm and run_algorithms raise unknown_algorithm for unregistered ids."""
        with pytest.raises(SearchingtihError) as exc:
            get_algorithm("nope")
        assert exc.value.code == "unknown_algorithm" and exc.value.params["name"] == "nope"
        with pytest.raises(SearchingtihError) as exc:
            run_algorithms(["kmeans", "nope"], basic_ctx)
        assert exc.value.code == "unknown_algorithm"

    def test_order_preserved(self, basic_ctx: AlgorithmContext) -> None:
        """Results come back in the requested order (not display order), one per id."""
        results = run_algorithms(["density", "kmeans"], basic_ctx, {"kmeans": {"k": 3}})
        assert [r.algorithm for r in results] == ["density", "kmeans"]
        assert all(r.ok for r in results)
        assert all(r.duration_s >= 0 for r in results)

    def test_invalid_param_fails_before_any_run(self, basic_ctx: AlgorithmContext,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
        """A bad parameter for the LAST algorithm aborts before the first one runs."""
        calls: list[str] = []
        kmeans = get_algorithm("kmeans")
        original = kmeans.run
        monkeypatch.setattr(kmeans, "run", lambda c, p: calls.append("kmeans") or original(c, p))
        with pytest.raises(SearchingtihError) as exc:
            run_algorithms(["kmeans", "density"], basic_ctx, {"kmeans": {"k": 3}, "density": {"eps": -1}})
        assert exc.value.code == "invalid_option"
        assert calls == []

    def test_umap_missing_dependency(self, basic_ctx: AlgorithmContext) -> None:
        """umap-learn is not installed -> result error optional_dependency_missing, package=umap."""
        if importlib.util.find_spec("umap") is not None:
            pytest.skip("umap-learn is installed")
        assert not is_available(get_algorithm("umap"))
        result = _run_one(basic_ctx, "umap")
        assert not result.ok
        assert result.error == "optional_dependency_missing"
        assert result.error_params == {"package": "umap", "pip_name": "umap-learn"}
        assert result.tables == {}

    def test_crashing_algorithm_isolated(self, basic_ctx: AlgorithmContext, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unexpected exception becomes algorithm_failed; the following algorithm still runs."""
        def boom(context, params):
            raise RuntimeError("boom")

        monkeypatch.setattr(get_algorithm("kmeans"), "run", boom)
        first, second = run_algorithms(["kmeans", "density"], basic_ctx)
        assert first.error == "algorithm_failed"
        assert first.error_params == {"algorithm_key": "algo.kmeans.name", "reason": "RuntimeError"}
        assert second.ok and second.algorithm == "density"

    def test_domain_error_becomes_result(self, make_dataset: Callable[..., Path]) -> None:
        """not_enough_data from one algorithm is recorded; the next one still runs."""
        ctx = _ctx(make_dataset, {"train": {"a": [box_line(0, 0.5, 0.5, 0.1, 0.1)]}})
        kmeans, pca = run_algorithms(["kmeans", "pca"], ctx)
        assert kmeans.error == "not_enough_data" and pca.error == "not_enough_data"

    def test_should_cancel_true_propagates(self, basic_ctx: AlgorithmContext) -> None:
        """should_cancel returning True -> SearchingtihError('cancelled') escapes the runner."""
        ctx = AlgorithmContext(basic_ctx.dataset, basic_ctx.validation, should_cancel=lambda: True)
        with pytest.raises(SearchingtihError) as exc:
            run_algorithms(["kmeans"], ctx, {"kmeans": {"k": 3}})
        assert exc.value.code == "cancelled"

    def test_cancel_raised_inside_run_propagates(self, basic_ctx: AlgorithmContext,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
        """'cancelled' raised inside run() is not swallowed into a result."""
        def cancel(context, params):
            raise SearchingtihError("cancelled")

        monkeypatch.setattr(get_algorithm("gmm"), "run", cancel)
        with pytest.raises(SearchingtihError) as exc:
            run_algorithms(["gmm"], basic_ctx)
        assert exc.value.code == "cancelled"

    def test_cancel_between_algorithms(self, basic_ctx: AlgorithmContext) -> None:
        """Cancellation requested after the first algorithm stops before the second."""
        state = {"n": 0}

        def should_cancel() -> bool:
            state["n"] += 1
            return state["n"] > 1

        ctx = AlgorithmContext(basic_ctx.dataset, basic_ctx.validation, should_cancel=should_cancel)
        with pytest.raises(SearchingtihError) as exc:
            run_algorithms(["kmeans", "density"], ctx, {"kmeans": {"k": 3}})
        assert exc.value.code == "cancelled"

    def test_progress_calls(self, basic_ctx: AlgorithmContext) -> None:
        """progress(i, n, id) before each algorithm, then progress(n, n, '')."""
        calls: list[tuple[int, int, str]] = []
        run_algorithms(["kmeans", "density", "umap"], basic_ctx, {"kmeans": {"k": 3}},
                       progress=lambda d, t, a: calls.append((d, t, a)))
        assert calls == [(0, 3, "kmeans"), (1, 3, "density"), (2, 3, "umap"), (3, 3, "")]

    def test_empty_selection(self, basic_ctx: AlgorithmContext) -> None:
        """No ids -> empty list, progress reports (0, 0, '')."""
        calls: list = []
        assert run_algorithms([], basic_ctx, progress=lambda *a: calls.append(a)) == []
        assert calls == [(0, 0, "")]


# =========================================================================== kmeans


def test_wh_iou_hand_values() -> None:
    """IoU at common corner: identical = 1, 10x10 vs 20x20 = 100/400, 10x40 vs 40x10 = 100/700, zero = 0."""
    sizes = np.array([[10.0, 10.0], [10.0, 40.0], [0.0, 0.0]])
    cents = np.array([[10.0, 10.0], [20.0, 20.0], [40.0, 10.0]])
    iou = wh_iou(sizes, cents)
    assert iou.shape == (3, 3)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(0.25)
    assert iou[1, 2] == pytest.approx(100 / 700)
    assert (iou[2] == 0).all()


def test_iou_kmeans_sorted_and_assignment_consistent() -> None:
    """iou_kmeans returns centroids sorted by area and assignments pointing to the best centroid."""
    rng = np.random.default_rng(0)
    sizes = np.vstack([rng.normal(m, 1.0, size=(20, 2)) for m in (10, 50, 200)]).clip(1)
    cents, assign = iou_kmeans(sizes, 3, np.random.default_rng(0))
    areas = cents[:, 0] * cents[:, 1]
    assert (np.diff(areas) > 0).all()
    assert (assign == wh_iou(sizes, cents).argmax(axis=1)).all()


class TestKMeans:
    def test_three_groups(self, make_dataset: Callable[..., Path]) -> None:
        """k=3 on three size groups -> each centroid within 10 % of its group, sorted by area, ~1/3 share."""
        lines, centers = _three_size_groups(random.Random(3))
        ctx = _ctx(make_dataset, {"train": _chunk(lines, 9)})
        result = _run_one(ctx, "kmeans", {"k": 3})
        assert result.ok, result.error
        table = result.tables["anchors"]
        assert list(table.columns) == ["cluster", "width_px", "height_px", "share_pct"]
        for (_, row), (gw, gh) in zip(table.iterrows(), centers):
            assert row["width_px"] == pytest.approx(gw, rel=0.1)
            assert row["height_px"] == pytest.approx(gh, rel=0.1)
            assert row["share_pct"] == pytest.approx(100 / 3)
        area = table["width_px"] * table["height_px"]
        assert area.is_monotonic_increasing
        assert table["share_pct"].sum() == pytest.approx(100.0)
        assert 0.0 <= result.summary["mean_iou"] <= 1.0
        assert result.summary["mean_iou"] > 0.8
        assert result.summary["recall_iou"] == pytest.approx(1.0)
        assert result.n_findings == 3 and result.n_used == 90 and result.sampled_from is None

    def test_not_enough_distinct_sizes(self, make_dataset: Callable[..., Path]) -> None:
        """Two distinct sizes and k=3 -> not_enough_data(needed=3, available=2)."""
        lines = [box_line(0, 0.5, 0.5, 0.1, 0.1)] * 5 + [box_line(0, 0.3, 0.3, 0.2, 0.2)] * 5
        ctx = _ctx(make_dataset, {"train": _chunk(lines, 1)})
        result = _run_one(ctx, "kmeans", {"k": 3})
        assert result.error == "not_enough_data"
        assert result.error_params == {"needed": 3, "available": 2}

    def test_no_boxes(self, make_dataset: Callable[..., Path]) -> None:
        """Only background images -> not_enough_data with available 0 (no crash)."""
        ctx = _ctx(make_dataset, {"train": {"a": [], "b": []}})
        result = _run_one(ctx, "kmeans", {"k": 1})
        assert result.error == "not_enough_data" and result.error_params["available"] == 0

    def test_invalid_boxes_ignored(self, make_dataset: Callable[..., Path]) -> None:
        """Boxes failing hard checks (unknown class, negative size) are not clustered."""
        lines, _ = _three_size_groups(random.Random(3), per_group=5)
        lines += ["9 0.5 0.5 0.9 0.9", "0 0.5 0.5 -0.3 0.3"]
        ctx = _ctx(make_dataset, {"train": _chunk(lines, 5)})
        result = _run_one(ctx, "kmeans", {"k": 3})
        assert result.ok and result.n_used == 15

    def test_deterministic(self, make_dataset: Callable[..., Path]) -> None:
        """Same seed -> identical tables and summaries on repeated runs."""
        rng = random.Random(5)
        lines = [box_line(0, 0.5, 0.5, rng.uniform(0.01, 0.6), rng.uniform(0.01, 0.6)) for _ in range(120)]
        ctx = _ctx(make_dataset, {"train": _chunk(lines, 10)}, seed=7)
        a, b = _run_one(ctx, "kmeans", {"k": 5}), _run_one(ctx, "kmeans", {"k": 5})
        pd.testing.assert_frame_equal(a.tables["anchors"], b.tables["anchors"])
        assert a.summary == b.summary

    def test_train_imgsz_scales_pixels(self, make_dataset: Callable[..., Path]) -> None:
        """Pixel sizes follow GeometryOptions.train_imgsz (320 -> half of the 640 values)."""
        from searchingtih.core.options import GeometryOptions

        lines, centers = _three_size_groups(random.Random(3))
        ctx = _ctx(make_dataset, {"train": _chunk(lines, 9)}, geometry=GeometryOptions(train_imgsz=320))
        table = _run_one(ctx, "kmeans", {"k": 3}).tables["anchors"]
        assert table["width_px"].iloc[0] == pytest.approx(centers[0][0] / 2, rel=0.1)


# =========================================================================== density


class TestDensity:
    @pytest.fixture
    def blobs_ctx(self, make_dataset: Callable[..., Path]) -> AlgorithmContext:
        """Two tight center blobs of 40 boxes each + 4 isolated points (corners/edges)."""
        lines = _two_blobs(random.Random(11))
        lines += [box_line(0, 0.05, 0.95, 0.01, 0.01), box_line(1, 0.95, 0.05, 0.01, 0.01),
                  box_line(0, 0.5, 0.05, 0.01, 0.01), box_line(1, 0.05, 0.5, 0.01, 0.01)]
        return _ctx(make_dataset, {"train": _chunk(lines, 7)})

    @pytest.mark.parametrize("method", ["hdbscan", "dbscan"])
    def test_two_blobs(self, blobs_ctx: AlgorithmContext, method: str) -> None:
        """Both methods find exactly 2 clusters near (0.2,0.2) and (0.8,0.8), each (almost) class-pure.

        HDBSCAN may absorb a few isolated points into the clusters, so its tolerances are looser.
        """
        result = _run_one(blobs_ctx, "density", {"method": method, "min_cluster_pct": 15, "eps": 0.05})
        assert result.ok, result.error
        table = result.tables["clusters"]
        assert len(table) == 2 and result.n_findings == 2
        centers = sorted(zip(table["x_center"], table["y_center"]))
        assert centers[0] == pytest.approx((0.2, 0.2), abs=0.03)
        assert centers[1] == pytest.approx((0.8, 0.8), abs=0.03)
        assert (table["top_class_pct"] >= 95.0).all()
        assert sorted(table["top_class"]) == [0, 1]
        assert table["n"].is_monotonic_decreasing
        assert 0 < result.summary["noise_pct"] <= 400 / 84 + 1e-9
        assert result.summary["min_cluster_size"] == round(84 * 0.15)

    def test_dbscan_noise_exact(self, blobs_ctx: AlgorithmContext) -> None:
        """DBSCAN: the 4 isolated points are noise -> noise_pct = 4/84*100; blobs keep 40 each."""
        result = _run_one(blobs_ctx, "density", {"method": "dbscan", "min_cluster_pct": 15, "eps": 0.05})
        assert result.summary["noise_pct"] == pytest.approx(400 / 84)
        assert result.tables["clusters"]["n"].tolist() == [40, 40]
        assert (result.tables["clusters"]["top_class_pct"] == 100.0).all()
        assert result.tables["clusters"]["share_pct"].sum() + result.summary["noise_pct"] == pytest.approx(100)

    def test_too_few_points(self, make_dataset: Callable[..., Path]) -> None:
        """Fewer than 20 valid boxes -> not_enough_data(needed=20, available=10)."""
        lines = [box_line(0, 0.1 * i + 0.05, 0.5, 0.01, 0.01) for i in range(10)]
        result = _run_one(_ctx(make_dataset, {"train": {"a": lines}}), "density")
        assert result.error == "not_enough_data"
        assert result.error_params == {"needed": 20, "available": 10}


# =========================================================================== isolation forest


def _normal_boxes(rng: random.Random, n: int, class_id: int = 0) -> list[str]:
    """Medium boxes (w,h in 0.1..0.2) centered in the middle of the image."""
    return [box_line(class_id, rng.uniform(0.35, 0.65), rng.uniform(0.35, 0.65),
                     rng.uniform(0.1, 0.2), rng.uniform(0.1, 0.2)) for _ in range(n)]


class TestIsolationForest:
    ANOMALIES = [box_line(0, 0.0026, 0.5, 0.005, 0.9),   # very thin and tall at the left edge
                 box_line(0, 0.5, 0.9974, 0.9, 0.005),   # very wide and flat at the bottom
                 box_line(0, 0.997, 0.003, 0.004, 0.004)]  # tiny in a corner

    def test_anomalies_ranked_first(self, make_dataset: Callable[..., Path]) -> None:
        """The three hand-made anomalies are the top 3 rows of the outliers table."""
        lines = _normal_boxes(random.Random(2), 200)
        splits = {"train": _chunk(lines, 10), "valid": {"odd": self.ANOMALIES}}
        result = _run_one(_ctx(make_dataset, splits), "isolation_forest", {"contamination_pct": 2.0})
        assert result.ok, result.error
        table = result.tables["outliers"]
        assert list(table.columns) == OUTLIER_COLUMNS
        top = table.head(3)
        assert set(top["file"]) == {"odd"} or top["file"].str.contains("odd").all()
        assert sorted(top["line"].tolist()) == [1, 2, 3]
        assert table["score"].is_monotonic_decreasing
        assert result.n_findings == len(table) and result.n_used == 203

    def test_too_few_boxes(self, make_dataset: Callable[..., Path]) -> None:
        """Fewer than 50 valid boxes -> not_enough_data."""
        ctx = _ctx(make_dataset, {"train": _chunk(_normal_boxes(random.Random(0), 49), 7)})
        assert _run_one(ctx, "isolation_forest").error == "not_enough_data"

    def test_table_capped_at_500(self, make_dataset: Callable[..., Path]) -> None:
        """3000 boxes at 20 % contamination flag ~600, but the table lists at most 500."""
        ctx = _ctx(make_dataset, {"train": _chunk(_normal_boxes(random.Random(4), 3000), 100)})
        result = _run_one(ctx, "isolation_forest", {"contamination_pct": 20.0})
        assert result.n_findings > 500
        assert len(result.tables["outliers"]) == 500


# =========================================================================== LOF


class TestLOF:
    def test_in_class_small_box(self, make_dataset: Callable[..., Path]) -> None:
        """A class-0 box ~10x smaller than its peers is the top LOF outlier; tiny class 1 is skipped."""
        rng = random.Random(8)
        lines = [box_line(0, 0.5, 0.5, rng.uniform(0.1, 0.15), rng.uniform(0.1, 0.15)) for _ in range(60)]
        # class 1: only 5 boxes, but these sizes are normal for class 0 -> must not matter
        lines += [box_line(1, 0.5, 0.5, 0.012, 0.012) for _ in range(5)]
        splits = {"train": _chunk(lines, 10), "valid": {"tiny": [box_line(0, 0.5, 0.5, 0.0125, 0.0125)]}}
        result = _run_one(_ctx(make_dataset, splits), "lof", {"n_neighbors": 20, "contamination_pct": 2.0})
        assert result.ok, result.error
        table = result.tables["outliers"]
        assert list(table.columns) == OUTLIER_COLUMNS
        assert table.iloc[0]["file"].endswith("tiny") or "tiny" in table.iloc[0]["file"]
        assert table.iloc[0]["class_id"] == 0
        assert (table["class_id"] == 0).all()
        assert result.summary["classes_skipped"] == 1.0
        assert result.tables["per_class"]["class_id"].tolist() == [0]
        assert result.tables["per_class"]["n"].tolist() == [61]
        assert result.n_used == 61

    def test_no_eligible_class(self, make_dataset: Callable[..., Path]) -> None:
        """Classes with 5 and 6 boxes, n_neighbors=6 (needs > k) -> not_enough_data(needed=7, available=6)."""
        lines = [box_line(c, 0.5, 0.5, 0.1 + 0.01 * i, 0.1) for c in (0, 1) for i in range(5 + c)]
        result = _run_one(_ctx(make_dataset, {"train": _chunk(lines, 3)}), "lof", {"n_neighbors": 6})
        assert result.error == "not_enough_data"
        assert result.error_params == {"needed": 7, "available": 6}

    def test_no_boxes(self, make_dataset: Callable[..., Path]) -> None:
        """No valid boxes -> not_enough_data with available 0."""
        result = _run_one(_ctx(make_dataset, {"train": {"a": []}}), "lof")
        assert result.error == "not_enough_data" and result.error_params["available"] == 0


# =========================================================================== embeddings


def _embedding_splits(rng: random.Random, n_train: int = 60, n_valid: int = 10, ood: int = 3,
                      with_train: bool = True) -> dict[str, dict[str, list[str]]]:
    """Train/valid images with 1-3 medium class-0 boxes; ``ood`` valid images with 20 tiny class-2 corner boxes."""
    def normal() -> list[str]:
        return _normal_boxes(rng, rng.randint(1, 3))

    splits: dict[str, dict[str, list[str]]] = {}
    if with_train:
        splits["train"] = {f"t{i:03d}": normal() for i in range(n_train)}
    valid = {f"v{i:03d}": normal() for i in range(n_valid)}
    for j in range(ood):
        valid[f"ood{j}"] = [box_line(2, 0.95 + rng.uniform(-0.01, 0.01), 0.95, 0.01, 0.01) for _ in range(20)]
    splits["valid"] = valid
    return splits


class TestEmbeddings:
    @pytest.mark.parametrize("algorithm_id", ["pca", "tsne"])
    def test_points_and_ood(self, make_dataset: Callable[..., Path], algorithm_id: str) -> None:
        """points has one row per image with split/dominant_class; the 3 OOD valid images top the OOD table."""
        ctx = _ctx(make_dataset, _embedding_splits(random.Random(21)))
        result = _run_one(ctx, algorithm_id)
        assert result.ok, result.error
        points = result.tables["points"]
        assert len(points) == 73 == len(ctx.dataset.files)
        assert list(points.columns) == ["split", "file", "dominant_class", "x", "y"]
        assert set(points["split"]) == {"train", "valid"}
        assert np.isfinite(points[["x", "y"]].to_numpy()).all()
        ood_rows = points["file"].str.contains("ood")
        assert (points.loc[ood_rows, "dominant_class"] == 2).all()
        assert (points.loc[~ood_rows, "dominant_class"] == 0).all()

        ood = result.tables["out_of_distribution"]
        assert list(ood.columns) == ["split", "file", "distance", "threshold"]
        assert ood.head(3)["file"].str.contains("ood").all()
        assert (ood["split"] == "valid").all()
        assert result.n_findings == len(ood) >= 3
        assert result.summary["ood_threshold"] == pytest.approx(ood["threshold"].iloc[0])
        assert result.sampled_from is None and result.n_used == 73

    def test_no_train_split(self, make_dataset: Callable[..., Path]) -> None:
        """Without a train split the OOD table is empty and the threshold is NaN; points still exist."""
        ctx = _ctx(make_dataset, _embedding_splits(random.Random(22), n_valid=12, with_train=False))
        result = _run_one(ctx, "pca")
        assert result.ok, result.error
        assert len(result.tables["out_of_distribution"]) == 0
        assert result.n_findings == 0
        assert math.isnan(result.summary["ood_threshold"])
        assert len(result.tables["points"]) == 15

    def test_too_few_images(self, make_dataset: Callable[..., Path]) -> None:
        """Fewer than 10 images -> not_enough_data for pca and tsne."""
        ctx = _ctx(make_dataset, {"train": {f"i{n}": [box_line(0, 0.5, 0.5, 0.1, 0.1)] for n in range(9)}})
        for result in run_algorithms(["pca", "tsne"], ctx):
            assert result.error == "not_enough_data"
            assert result.error_params == {"needed": 10, "available": 9}

    def test_pca_deterministic(self, make_dataset: Callable[..., Path]) -> None:
        """PCA coordinates are identical across runs."""
        ctx = _ctx(make_dataset, _embedding_splits(random.Random(23), n_train=20))
        a, b = _run_one(ctx, "pca"), _run_one(ctx, "pca")
        pd.testing.assert_frame_equal(a.tables["points"], b.tables["points"])

    def test_background_images_included(self, make_dataset: Callable[..., Path]) -> None:
        """Background (empty) images appear in points with dominant_class -1."""
        splits = _embedding_splits(random.Random(24), n_train=15, ood=0)
        splits["train"].update({"bg0": [], "bg1": []})
        result = _run_one(_ctx(make_dataset, splits), "pca")
        points = result.tables["points"]
        assert len(points) == 27
        bg = points[points["file"].str.contains("bg")]
        assert len(bg) == 2 and (bg["dominant_class"] == -1).all()


# =========================================================================== gmm


class TestGMM:
    def test_modes(self, make_dataset: Callable[..., Path]) -> None:
        """Class 0 with two separated size groups -> 2 modes; class 1 one group -> 1; class 2 (< min_boxes) absent."""
        rng = random.Random(31)

        def boxes(class_id: int, size: float, n: int) -> list[str]:
            return [box_line(class_id, 0.5, 0.5, size * math.exp(rng.gauss(0, 0.08)),
                             size * math.exp(rng.gauss(0, 0.08))) for _ in range(n)]

        lines = boxes(0, 0.03, 60) + boxes(0, 0.3, 60) + boxes(1, 0.1, 80) + boxes(2, 0.1, 20)
        result = _run_one(_ctx(make_dataset, {"train": _chunk(lines, 10)}), "gmm", {"min_boxes": 50})
        assert result.ok, result.error
        table = result.tables["classes"].set_index("class_id")
        assert sorted(table.index) == [0, 1]
        assert table.loc[0, "modes"] == 2
        assert table.loc[1, "modes"] == 1
        assert table.loc[0, "n"] == 120 and table.loc[1, "n"] == 80
        assert result.n_findings == 1 and result.n_used == 200
        modes = result.tables["modes"]
        assert list(modes.columns) == ["class_id", "mode", "width_px", "height_px", "weight_pct"]
        small, large = modes[modes["class_id"] == 0].sort_values("mode")[["width_px", "weight_pct"]].to_numpy()
        assert small[0] < large[0]  # modes are ordered smallest first
        assert small[1] + large[1] == pytest.approx(100.0, abs=0.5)

    def test_no_class_large_enough(self, make_dataset: Callable[..., Path]) -> None:
        """All classes under min_boxes -> not_enough_data(needed=min_boxes, available=largest class)."""
        lines = [box_line(0, 0.5, 0.5, 0.1, 0.1)] * 12
        result = _run_one(_ctx(make_dataset, {"train": _chunk(lines, 4)}), "gmm", {"min_boxes": 20})
        assert result.error == "not_enough_data"
        assert result.error_params == {"needed": 20, "available": 12}
