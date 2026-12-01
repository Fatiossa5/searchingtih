"""Selectable ML algorithms working on label features only.

Importing this package registers every built-in algorithm. Each has an id, typed parameters,
and locale keys ``algo.<id>.name`` / ``algo.<id>.desc`` (one sentence on when it helps) /
``algo.<id>.finding`` (what its headline count means).
"""

from searchingtih.core.algorithms import anchors, density, embedding, outliers, size_modes  # noqa: F401  (registration)
from searchingtih.core.algorithms.base import Algorithm, AlgorithmContext, AlgorithmResult, ParamSpec
from searchingtih.core.algorithms.registry import get_algorithm, is_available, list_algorithms, run_algorithms

__all__ = ["Algorithm", "AlgorithmContext", "AlgorithmResult", "ParamSpec", "get_algorithm", "is_available",
           "list_algorithms", "run_algorithms"]
