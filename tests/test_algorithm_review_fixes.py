"""Regression tests for the module-6 correctness review findings."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from pathlib import Path

import pytest

from searchingtih.core import load_dataset
from searchingtih.core.algorithms import AlgorithmContext, run_algorithms
from searchingtih.core.algorithms.features import image_features
from searchingtih.core.options import AlgorithmLimits
from searchingtih.core.validation import validate_dataset
from tests.fixtures.synthetic import DatasetSpec, box_line


def _context(make_dataset: Callable[..., Path], classes: list[str], splits: dict, **kwargs) -> AlgorithmContext:
    ds = load_dataset(make_dataset(DatasetSpec(classes, splits)))
    return AlgorithmContext(ds, validate_dataset(ds), **kwargs)


def test_tsne_identical_images_rejected_not_crashing(make_dataset: Callable[..., Path]) -> None:
    """All-identical feature rows crash sklearn's t-SNE natively; they must be rejected first."""
    files = {f"f{i}": [box_line(0, 0.5, 0.5, 0.1, 0.1)] for i in range(12)}
    result, = run_algorithms(["tsne"], _context(make_dataset, ["a"], {"train": files}))
    assert result.error == "no_variation"


def test_gmm_uniform_sizes_are_one_scale(make_dataset: Callable[..., Path]) -> None:
    """A uniform 10–250 px size range is one broad scale, not three modes; a true bimodal class is two."""
    rng = random.Random(0)
    files = {}
    for i in range(300):
        uniform = rng.uniform(10, 250) / 640
        bimodal = rng.choice([30, 150]) * math.exp(rng.gauss(0, 0.08)) / 640
        files[f"f{i}"] = [box_line(0, 0.5, 0.5, uniform, uniform), box_line(1, 0.3, 0.3, bimodal, bimodal)]
    result, = run_algorithms(["gmm"], _context(make_dataset, ["u", "b"], {"train": files}))
    modes = result.tables["classes"].set_index("class_id")["modes"]
    assert modes.to_dict() == {0: 1, 1: 2}
    assert result.n_findings == 1


def test_ood_count_not_truncated_and_threshold_reported(make_dataset: Callable[..., Path]) -> None:
    """n_findings counts every far image even when the table is cut to max_listed."""
    rng = random.Random(1)
    train = {f"t{i}": [box_line(0, rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7), 0.1, 0.1)] for i in range(60)}
    valid = {f"v{i}": [box_line(1, 0.05, 0.05, 0.9, 0.02)] * 3 for i in range(15)}
    ctx = _context(make_dataset, ["a", "b"], {"train": train, "valid": valid},
                   limits=AlgorithmLimits(max_listed=5))
    result, = run_algorithms(["pca"], ctx)
    assert result.n_findings == 15 and len(result.tables["out_of_distribution"]) == 5
    assert result.summary["ood_tested"] == 1 and result.summary["ood_threshold"] > 0


def test_ood_not_tested_without_train(make_dataset: Callable[..., Path]) -> None:
    files = {f"v{i}": [box_line(i % 2, 0.5, 0.5, 0.1 + 0.01 * i, 0.1)] for i in range(12)}
    result, = run_algorithms(["pca"], _context(make_dataset, ["a", "b"], {"valid": files}))
    assert result.summary["ood_tested"] == 0 and math.isnan(result.summary["ood_threshold"])


def test_dominant_class_beyond_top_50(make_dataset: Callable[..., Path]) -> None:
    """With more than 50 classes, images of rare classes still get their own dominant class."""
    classes = [f"c{i}" for i in range(55)]
    files = {f"f{i}": [box_line(i, 0.5, 0.5, 0.1, 0.1)] * 2 for i in range(55)}
    ctx = _context(make_dataset, classes, {"train": files})
    _, index = image_features(ctx.dataset.files, ctx.valid_boxes())
    expected = [int(f.split("/")[-1][1:-4]) for f in index["file"]]
    assert index["dominant_class"].tolist() == expected


def test_lof_duplicates_give_finite_scores(make_dataset: Callable[..., Path]) -> None:
    """Many identical boxes no longer produce astronomically large LOF scores."""
    files = {f"s{i}": [box_line(0, 0.5, 0.5, 0.1 + 0.001 * (i % 8), 0.1)] for i in range(130)}
    files["odd"] = [box_line(0, 0.5, 0.5, 0.5, 0.02)]
    result, = run_algorithms(["lof"], _context(make_dataset, ["a"], {"train": files}), {"lof": {"n_neighbors": 5}})
    table = result.tables["outliers"]
    assert table["width"].iloc[0] == pytest.approx(0.5)
    assert table["score"].max() < 1e4


def test_kmeans_reports_bpr(make_dataset: Callable[..., Path]) -> None:
    """BPR (Ultralytics ratio metric) is 1 when every size is an anchor."""
    files = {f"f{i}": [box_line(0, 0.5, 0.5, s, s)] for i, s in enumerate([0.05, 0.2, 0.6] * 10)}
    result, = run_algorithms(["kmeans"], _context(make_dataset, ["a"], {"train": files}), {"kmeans": {"k": 3}})
    assert result.summary["bpr"] == pytest.approx(1.0)
