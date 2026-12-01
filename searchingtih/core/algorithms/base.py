"""Common types for selectable ML algorithms that run on label features.

An algorithm declares its parameters as :class:`ParamSpec` objects (so any UI can render input
fields generically), receives an :class:`AlgorithmContext`, and returns an
:class:`AlgorithmResult`. Names and one-sentence descriptions live in the locale files under
``algo.<id>.name`` / ``algo.<id>.desc``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from searchingtih.core.errors import SearchingtihError
from searchingtih.core.models import Dataset
from searchingtih.core.options import AlgorithmLimits, GeometryOptions
from searchingtih.core.validation import ValidationResult


@dataclass(frozen=True)
class ParamSpec:
    """Declaration of one tunable algorithm parameter.

    Attributes:
        name: Parameter key (i18n label: ``param.<name>``).
        kind: ``"int"``, ``"float"`` or ``"choice"``.
        default: Default value.
        minimum: Inclusive lower bound for numbers.
        maximum: Inclusive upper bound for numbers.
        choices: Allowed values for ``"choice"``.
    """

    name: str
    kind: Literal["int", "float", "choice"]
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()

    def coerce(self, value: Any) -> Any:
        """Validate ``value`` and convert it to the declared type.

        Raises:
            SearchingtihError: ``invalid_option`` if the value is unusable.
        """
        try:
            if self.kind == "choice":
                if value not in self.choices:
                    raise ValueError
                return value
            if isinstance(value, (bool, np.bool_)):
                raise ValueError
            as_float = float(value)
            if not math.isfinite(as_float):
                raise ValueError
            number = int(as_float) if self.kind == "int" else as_float
            if self.kind == "int" and as_float != number:
                raise ValueError
            if (self.minimum is not None and number < self.minimum) or (
                    self.maximum is not None and number > self.maximum):
                raise ValueError
            return number
        except (TypeError, ValueError, OverflowError):
            raise SearchingtihError("invalid_option", name=self.name, value=repr(value)) from None


@dataclass(frozen=True)
class AlgorithmContext:
    """Everything an algorithm may read. Nothing in here is modified.

    Attributes:
        dataset: Loaded dataset.
        validation: Validation result; algorithms use only valid boxes.
        geometry: Resolution settings (pixel sizes use the training scale).
        limits: Sampling caps (performance settings).
        seed: Random seed for reproducible sampling and models.
        should_cancel: Optional cancellation check for long loops.
    """

    dataset: Dataset
    validation: ValidationResult
    geometry: GeometryOptions = field(default_factory=GeometryOptions)
    limits: AlgorithmLimits = field(default_factory=AlgorithmLimits)
    seed: int = 0
    should_cancel: Callable[[], bool] | None = None
    #: Per-run memo shared by algorithms (valid boxes, image features); not part of equality.
    _cache: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def cached(self, key: str, compute: Callable[[], Any]) -> Any:
        """Compute a value once per context (algorithms must treat it as read-only)."""
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    def valid_boxes(self) -> pd.DataFrame:
        """Valid boxes with ``w_px``/``h_px`` at the training scale (cached; do not modify)."""
        def build() -> pd.DataFrame:
            frame = self.dataset.boxes.loc[self.validation.valid_mask].reset_index(drop=True).copy()
            train_w, train_h = self.geometry.train_resolution
            frame["w_px"] = frame["width"] * train_w
            frame["h_px"] = frame["height"] * train_h
            return frame
        return self.cached("valid_boxes", build)

    def rng(self) -> np.random.Generator:
        """Fresh seeded generator (same results on every run)."""
        return np.random.default_rng(self.seed)

    def check_cancel(self) -> None:
        """Raise ``cancelled`` if the caller asked to stop."""
        if self.should_cancel is not None and self.should_cancel():
            raise SearchingtihError("cancelled")


@dataclass(frozen=True)
class AlgorithmResult:
    """Outcome of one algorithm run.

    Attributes:
        algorithm: Algorithm id.
        params: Parameters actually used (after defaults and validation).
        n_findings: Headline count shown in the per-algorithm chart (meaning per algorithm,
            described by ``algo.<id>.finding``).
        tables: Named result tables for reports.
        summary: Small scalar facts (e.g. mean IoU, noise share).
        sampled_from: Population size if a random sample was used, else ``None``.
        n_used: Number of items (boxes or images) the algorithm actually ran on.
        duration_s: Wall-clock seconds (set by the runner).
        error: Error code (``error.<code>`` i18n key) if the run failed; other fields are then empty.
        error_params: Parameters for the error message.
    """

    algorithm: str
    params: dict[str, Any] = field(default_factory=dict)
    n_findings: int = 0
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    summary: dict[str, float | int] = field(default_factory=dict)
    sampled_from: int | None = None
    n_used: int = 0
    duration_s: float = 0.0
    error: str | None = None
    error_params: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """``True`` if the run succeeded."""
        return self.error is None


class Algorithm(ABC):
    """Base class of a selectable algorithm.

    Subclasses set :attr:`id`, :attr:`params` and implement :meth:`run`. Register them with
    :func:`searchingtih.core.algorithms.registry.register`.
    """

    #: Stable identifier (also the i18n key part).
    id: str = ""
    #: Declared parameters.
    params: tuple[ParamSpec, ...] = ()
    #: Import name of an optional dependency (``None`` if only core dependencies are needed).
    requires: str | None = None
    #: pip package name of that dependency (when it differs from the import name).
    pip_name: str | None = None
    #: Display order in UIs.
    order: int = 100

    def resolve_params(self, values: Mapping[str, Any] | None) -> dict[str, Any]:
        """Merge ``values`` over defaults and validate every parameter.

        Raises:
            SearchingtihError: ``invalid_option`` for unknown names or bad values.
        """
        values = dict(values or {})
        known = {spec.name: spec for spec in self.params}
        for name in values:
            if name not in known:
                raise SearchingtihError("invalid_option", name=name, value=repr(values[name]))
        return {name: spec.coerce(values.get(name, spec.default)) for name, spec in known.items()}

    @abstractmethod
    def run(self, context: AlgorithmContext, params: dict[str, Any]) -> AlgorithmResult:
        """Execute on ``context`` with already-validated ``params``."""


def sample_rows(n_rows: int, limit: int, rng: np.random.Generator) -> np.ndarray:
    """Sorted random row positions (all rows if ``n_rows <= limit``)."""
    if n_rows <= limit:
        return np.arange(n_rows)
    return np.sort(rng.choice(n_rows, size=limit, replace=False))


def sampled_from(n_total: int, n_used: int) -> int | None:
    """Value for :attr:`AlgorithmResult.sampled_from`: the population size if a sample was used."""
    return n_total if n_used < n_total else None


def largest_class_size(boxes: pd.DataFrame) -> int:
    """Number of boxes of the most frequent class (0 without boxes)."""
    return int(boxes["class_id"].value_counts().max()) if len(boxes) else 0


def iter_class_samples(context: AlgorithmContext, boxes: pd.DataFrame, min_size: int, limit: int
                       ) -> Iterator[tuple[int, np.ndarray, bool]]:
    """Yield ``(class_id, row positions, was_sampled)`` for classes with at least ``min_size`` boxes.

    Checks for cancellation before each class; at most ``limit`` rows per class (random, seeded).
    """
    rng = context.rng()
    for class_id, positions in boxes.groupby("class_id").indices.items():
        context.check_cancel()
        if len(positions) < min_size:
            continue
        rows = positions[sample_rows(len(positions), limit, rng)]
        yield int(class_id), rows, len(rows) < len(positions)
