"""2-D maps of images from their label features (PCA, t-SNE, UMAP) plus out-of-distribution check.

Each image (label file) becomes a vector (class shares, object count, size and position
summary). Besides the 2-D coordinates for plotting, every embedding algorithm reports
evaluation images whose nearest training image (in the full feature space) is farther away
than ``ood_percentile`` of train-to-train nearest-neighbour distances: content the model never
saw during training.
"""

from __future__ import annotations

import os
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from searchingtih.core.algorithms.base import (Algorithm, AlgorithmContext, AlgorithmResult, ParamSpec, sample_rows,
                                               sampled_from)
from searchingtih.core.algorithms.features import image_features, standardize
from searchingtih.core.algorithms.registry import register
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.models import TRAIN

MIN_IMAGES = 10
TSNE_MAX_ITER = 500
TSNE_THREADS = max(1, (os.cpu_count() or 2) // 2)
POINT_COLUMNS: tuple[str, ...] = ("split", "file", "dominant_class", "x", "y")
OOD_COLUMNS: tuple[str, ...] = ("split", "file", "distance", "threshold")


@dataclass(frozen=True)
class _OODOutcome:
    """Result of the out-of-distribution test."""

    table: pd.DataFrame      # farthest first, truncated to max_listed
    n_far: int               # all far images (before truncation)
    threshold: float         # NaN when the test could not run
    tested: bool             # False without at least 2 training and 1 evaluation image


def _empty_ood() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64" if c in ("distance", "threshold") else "object")
                         for c in OOD_COLUMNS})


def _ood(raw: np.ndarray, index: pd.DataFrame, percentile: float, rng: np.random.Generator,
         max_train: int, max_listed: int) -> _OODOutcome:
    """Evaluation images far from every training image (nearest-neighbour distance test).

    Features are scaled with **training** statistics only, so a shifted evaluation split cannot
    hide its own shift by changing the scale.
    """
    from sklearn.neighbors import NearestNeighbors  # noqa: PLC0415 - loaded on first use, see core/preload.py

    is_train = (index["split"] == TRAIN).to_numpy()
    if is_train.sum() < 2 or is_train.all():
        return _OODOutcome(_empty_ood(), 0, float("nan"), False)
    train_rows = np.flatnonzero(is_train)
    train_rows = train_rows[sample_rows(len(train_rows), max_train, rng)]
    mean = raw[train_rows].mean(axis=0)
    std = raw[train_rows].std(axis=0)
    std[std == 0] = 1.0
    matrix = (raw - mean) / std
    model = NearestNeighbors(n_neighbors=2, n_jobs=-1).fit(matrix[train_rows])
    train_distance = model.kneighbors(matrix[train_rows])[0][:, 1]  # skip the point itself
    threshold = float(np.percentile(train_distance, percentile))
    eval_rows = np.flatnonzero(~is_train)
    distance = model.kneighbors(matrix[eval_rows], n_neighbors=1)[0][:, 0]
    far = distance > threshold
    table = index.iloc[eval_rows[far]][["split", "file"]].reset_index(drop=True)
    table["distance"] = distance[far]
    table["threshold"] = threshold
    table = table.sort_values("distance", ascending=False, kind="stable").head(max_listed).reset_index(drop=True)
    return _OODOutcome(table, int(far.sum()), threshold, True)


class _Embedding(Algorithm):
    """Shared pipeline of the image-map algorithms; subclasses implement :meth:`embed`.

    Tables: ``points`` (:data:`POINT_COLUMNS`, one row per embedded image) and
    ``out_of_distribution`` (:data:`OOD_COLUMNS`, farthest first, at most ``limits.max_listed``).
    ``n_findings`` = all evaluation images unlike any training image (before truncation).
    Summary: ``ood_tested`` (1/0), ``ood_threshold`` (NaN if not tested), ``ood_expected``
    (false positives expected by chance: evaluation images × (1 − percentile / 100)).
    """

    #: Name of the :class:`~searchingtih.core.options.AlgorithmLimits` field capping the sample.
    limit_field = "pca_samples"

    @abstractmethod
    def embed(self, matrix: np.ndarray, params: dict[str, Any], seed: int) -> np.ndarray:
        """Project standardized image features.

        Args:
            matrix: ``(N, F)`` standardized features with some variation (never all-identical rows).
            params: Validated parameters.
            seed: Random seed.

        Returns:
            ``(N, 2)`` coordinates.
        """

    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        raw, index = context.cached("image_features",
                                    lambda: image_features(context.dataset.files, context.valid_boxes()))
        if len(index) < MIN_IMAGES:
            raise SearchingtihError("not_enough_data", needed=MIN_IMAGES, available=len(index))
        rng = context.rng()
        limits = context.limits
        percentile = params["ood_percentile"]
        # The OOD test does not depend on the embedding method: shared by pca/tsne/umap in one run.
        ood = context.cached(f"ood:{percentile}", lambda: _ood(raw, index, percentile, context.rng(),
                                                                limits.ood_train_samples, limits.max_listed))
        context.check_cancel()
        rows = sample_rows(len(index), getattr(limits, self.limit_field), rng)
        matrix = standardize(raw)[rows]
        # All-identical rows crash sklearn's Barnes-Hut t-SNE natively (stack overflow) and make
        # PCA/UMAP meaningless, so they are rejected before embedding.
        if np.ptp(matrix, axis=0).max(initial=0.0) == 0.0:
            raise SearchingtihError("no_variation")
        coords = self.embed(matrix, params, context.seed)
        points = index.iloc[rows][["split", "file", "dominant_class"]].reset_index(drop=True)
        points["x"], points["y"] = coords[:, 0], coords[:, 1]
        n_eval = int((index["split"] != TRAIN).sum())
        return AlgorithmResult(
            self.id, params, n_findings=ood.n_far, tables={"points": points, "out_of_distribution": ood.table},
            summary={"ood_tested": int(ood.tested), "ood_threshold": ood.threshold,
                     "ood_expected": n_eval * (1 - params["ood_percentile"] / 100.0) if ood.tested else 0.0},
            sampled_from=sampled_from(len(index), len(rows)), n_used=len(rows),
        )


_OOD_PARAM = ParamSpec("ood_percentile", "float", 99.0, 50.0, 99.9)


@register
class PCAEmbedding(_Embedding):
    """Linear, fast, deterministic 2-D projection."""

    id = "pca"
    order = 50
    limit_field = "pca_samples"
    params = (_OOD_PARAM,)

    def embed(self, matrix: np.ndarray, params: dict[str, Any], seed: int) -> np.ndarray:
        from sklearn.decomposition import PCA  # noqa: PLC0415 - loaded on first use, see core/preload.py

        components = min(2, matrix.shape[1], matrix.shape[0])
        coords = PCA(n_components=components, random_state=seed).fit_transform(matrix)
        return coords if components == 2 else np.column_stack([coords, np.zeros(len(coords))])


@register
class TSNEEmbedding(_Embedding):
    """Non-linear map that keeps similar images close (slower; sampled)."""

    id = "tsne"
    order = 60
    limit_field = "tsne_samples"
    params = (ParamSpec("perplexity", "float", 30.0, 2.0, 100.0), _OOD_PARAM)

    def embed(self, matrix: np.ndarray, params: dict[str, Any], seed: int) -> np.ndarray:
        from sklearn.manifold import TSNE  # noqa: PLC0415 - loaded on first use, see core/preload.py
        from threadpoolctl import threadpool_limits  # noqa: PLC0415 - loaded on first use, see core/preload.py

        perplexity = min(params["perplexity"], max(1.0, (len(matrix) - 1) / 3.0))
        # Bounded iterations and threads: unbounded OpenMP threads made run time swing 14–84 s on busy machines.
        with threadpool_limits(limits=TSNE_THREADS):
            return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed,
                        max_iter=TSNE_MAX_ITER).fit_transform(matrix)


@register
class UMAPEmbedding(_Embedding):
    """Non-linear map like t-SNE but faster and better at global structure (optional package)."""

    id = "umap"
    order = 70
    requires = "umap"
    pip_name = "umap-learn"
    limit_field = "umap_samples"
    params = (ParamSpec("n_neighbors", "int", 15, 2, 200), _OOD_PARAM)

    def embed(self, matrix: np.ndarray, params: dict[str, Any], seed: int) -> np.ndarray:
        import umap  # optional dependency, checked by the registry before run()

        neighbors = min(params["n_neighbors"], len(matrix) - 1)
        return umap.UMAP(n_neighbors=neighbors, random_state=seed).fit_transform(matrix)
