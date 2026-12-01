"""2-D maps of images from their label features (PCA, t-SNE, UMAP) plus out-of-distribution check.

Each image (label file) becomes a vector (class shares, object count, size and position
summary). Besides the 2-D coordinates for plotting, every embedding algorithm reports
evaluation images whose nearest training image (in the full feature space) is farther away
than ``ood_percentile`` of train-to-train nearest-neighbour distances: content the model never
saw during training.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from searchingtih.core.algorithms.base import (Algorithm, AlgorithmContext, AlgorithmResult, ParamSpec, sample_rows,
                                               sampled_from)
from searchingtih.core.algorithms.features import image_features, standardize
from searchingtih.core.algorithms.registry import register
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.models import TRAIN

MIN_IMAGES = 10
POINT_COLUMNS: tuple[str, ...] = ("split", "file", "dominant_class", "x", "y")
OOD_COLUMNS: tuple[str, ...] = ("split", "file", "distance", "threshold")


def _ood(matrix: np.ndarray, index: pd.DataFrame, percentile: float, rng: np.random.Generator,
         max_train: int, max_listed: int) -> pd.DataFrame:
    """Evaluation images far from every training image (nearest-neighbour distance test)."""
    is_train = (index["split"] == TRAIN).to_numpy()
    if is_train.sum() < 2 or is_train.all():
        return pd.DataFrame({c: pd.Series(dtype="float64" if c in ("distance", "threshold") else "object")
                             for c in OOD_COLUMNS})
    train_rows = np.flatnonzero(is_train)
    train_rows = train_rows[sample_rows(len(train_rows), max_train, rng)]
    model = NearestNeighbors(n_neighbors=2).fit(matrix[train_rows])
    train_distance = model.kneighbors(matrix[train_rows])[0][:, 1]  # skip the point itself
    threshold = float(np.percentile(train_distance, percentile))
    eval_rows = np.flatnonzero(~is_train)
    distance = model.kneighbors(matrix[eval_rows], n_neighbors=1)[0][:, 0]
    far = distance > threshold
    table = index.iloc[eval_rows[far]][["split", "file"]].reset_index(drop=True)
    table["distance"] = distance[far]
    table["threshold"] = threshold
    return table.sort_values("distance", ascending=False, kind="stable").head(max_listed).reset_index(drop=True)


class _Embedding(Algorithm):
    """Shared pipeline of the image-map algorithms; subclasses implement :meth:`embed`.

    Tables: ``points`` (:data:`POINT_COLUMNS`, one row per embedded image) and
    ``out_of_distribution`` (:data:`OOD_COLUMNS`, farthest first). ``n_findings`` = evaluation
    images unlike any training image. Summary: ``ood_threshold``.
    """

    #: Name of the :class:`~searchingtih.core.options.AlgorithmLimits` field capping the sample.
    limit_field = "pca_samples"

    @abstractmethod
    def embed(self, matrix: np.ndarray, params: dict[str, Any], seed: int) -> np.ndarray:
        """Project standardized image features.

        Args:
            matrix: ``(N, F)`` standardized features.
            params: Validated parameters.
            seed: Random seed.

        Returns:
            ``(N, 2)`` coordinates.
        """

    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        boxes = context.valid_boxes()
        matrix, index = image_features(context.dataset.files, boxes)
        if len(index) < MIN_IMAGES:
            raise SearchingtihError("not_enough_data", needed=MIN_IMAGES, available=len(index))
        matrix = standardize(matrix)
        rng = context.rng()
        limits = context.limits
        ood = _ood(matrix, index, params["ood_percentile"], rng, limits.ood_train_samples, limits.max_listed)
        context.check_cancel()
        rows = sample_rows(len(index), getattr(limits, self.limit_field), rng)
        coords = self.embed(matrix[rows], params, context.seed)
        points = index.iloc[rows][["split", "file", "dominant_class"]].reset_index(drop=True)
        points["x"], points["y"] = coords[:, 0], coords[:, 1]
        return AlgorithmResult(
            self.id, params, n_findings=len(ood), tables={"points": points, "out_of_distribution": ood},
            summary={"ood_threshold": float(ood["threshold"].iloc[0]) if len(ood) else float("nan")},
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
        perplexity = min(params["perplexity"], max(1.0, (len(matrix) - 1) / 3.0))
        return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(matrix)


@register
class UMAPEmbedding(_Embedding):
    """Non-linear map like t-SNE but faster and better at global structure (optional package)."""

    id = "umap"
    order = 70
    requires = "umap"
    limit_field = "umap_samples"
    params = (ParamSpec("n_neighbors", "int", 15, 2, 200), _OOD_PARAM)

    def embed(self, matrix: np.ndarray, params: dict[str, Any], seed: int) -> np.ndarray:
        import umap  # optional dependency, checked by the registry before run()

        neighbors = min(params["n_neighbors"], len(matrix) - 1)
        return umap.UMAP(n_neighbors=neighbors, random_state=seed).fit_transform(matrix)
