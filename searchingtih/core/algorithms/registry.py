"""Algorithm registry and runner.

Adding an algorithm = one new module defining an :class:`Algorithm` subclass decorated with
:func:`register`, plus its import in ``algorithms/__init__.py`` and its locale keys.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from searchingtih.core.algorithms.base import Algorithm, AlgorithmContext, AlgorithmResult
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.preload import preload_engine

logger = logging.getLogger(__name__)

_REGISTRY: dict[str, Algorithm] = {}

#: ``progress(done, total, algorithm_id)`` — called before each algorithm starts and at the end.
ProgressCallback = Callable[[int, int, str], None]


def register(cls: type[Algorithm]) -> type[Algorithm]:
    """Class decorator adding an algorithm (one instance) to the registry."""
    if not cls.id or cls.id in _REGISTRY:
        raise ValueError(f"Algorithm id missing or duplicated: {cls.id!r}")
    _REGISTRY[cls.id] = cls()
    return cls


def get_algorithm(algorithm_id: str) -> Algorithm:
    """Return a registered algorithm.

    Raises:
        SearchingtihError: ``unknown_algorithm`` if the id is not registered.
    """
    try:
        return _REGISTRY[algorithm_id]
    except KeyError:
        raise SearchingtihError("unknown_algorithm", name=algorithm_id) from None


def list_algorithms() -> list[Algorithm]:
    """All registered algorithms in display order."""
    return sorted(_REGISTRY.values(), key=lambda a: (a.order, a.id))


def is_available(algorithm: Algorithm) -> bool:
    """``True`` if the algorithm's optional dependency (if any) is installed."""
    return algorithm.requires is None or importlib.util.find_spec(algorithm.requires) is not None


def run_algorithms(algorithm_ids: Sequence[str], context: AlgorithmContext,
                   params: Mapping[str, Mapping[str, Any]] | None = None,
                   progress: ProgressCallback | None = None) -> list[AlgorithmResult]:
    """Run the selected algorithms one after another.

    A failing algorithm never stops the others: its result carries an error code instead.
    Cancellation (``cancelled``) and invalid parameters are the only errors that propagate.

    Args:
        algorithm_ids: Ids to run, in order.
        context: Shared read-only inputs.
        params: Optional ``{algorithm_id: {param: value}}`` overrides.
        progress: Optional ``progress(done, total, algorithm_id)`` callback.

    Returns:
        One result per requested id, in the same order.

    Raises:
        SearchingtihError: ``unknown_algorithm``, ``invalid_option`` (checked before anything
            runs) or ``cancelled``.
    """
    params = params or {}
    plan = [(get_algorithm(i), get_algorithm(i).resolve_params(params.get(i))) for i in algorithm_ids]
    if plan:
        preload_engine()                 # not part of the first algorithm's duration
    results: list[AlgorithmResult] = []
    for index, (algorithm, resolved) in enumerate(plan):
        context.check_cancel()
        if progress is not None:
            progress(index, len(plan), algorithm.id)
        start = time.perf_counter()
        if not is_available(algorithm):
            result = AlgorithmResult(algorithm.id, resolved, error="optional_dependency_missing",
                                     error_params={"package": algorithm.requires,
                                                   "pip_name": algorithm.pip_name or algorithm.requires})
        else:
            try:
                result = algorithm.run(context, resolved)
            except SearchingtihError as exc:
                if exc.code == "cancelled":
                    raise
                result = AlgorithmResult(algorithm.id, resolved, error=exc.code, error_params=exc.params)
            except Exception as exc:  # noqa: BLE001 - one broken algorithm must not abort the analysis
                logger.exception("Algorithm %s failed", algorithm.id)
                result = AlgorithmResult(algorithm.id, resolved, error="algorithm_failed",
                                         error_params={"algorithm_key": f"algo.{algorithm.id}.name",
                                                       "reason": type(exc).__name__})
        results.append(dataclasses.replace(result, duration_s=time.perf_counter() - start))
    if progress is not None:
        progress(len(plan), len(plan), "")
    return results
