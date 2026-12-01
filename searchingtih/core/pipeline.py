"""End-to-end analysis: one call, one result object, progress and cancellation.

The GUI and CLI only talk to the engine through :func:`run_analysis` (and its result), so the
presentation layer can change without touching the analysis modules.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from searchingtih import __version__
from searchingtih.core.advisor import ModelAdvice, Recommendation, advise
from searchingtih.core.algorithms import AlgorithmContext, AlgorithmResult, run_algorithms
from searchingtih.core.config import AnalysisConfig
from searchingtih.core.distribution import DistributionResult, analyze_distribution
from searchingtih.core.geometry import GeometryResult, analyze_geometry
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.leakage import LeakageResult, analyze_leakage
from searchingtih.core.loader import load_dataset
from searchingtih.core.models import Dataset
from searchingtih.core.progress import CancelCheck, ProgressCallback, ProgressEvent, check_cancel
from searchingtih.core.validation import ValidationResult, validate_dataset


@dataclass(frozen=True)
class StageTiming:
    """Wall-clock duration of one stage."""

    stage: str
    seconds: float


@dataclass(frozen=True)
class AnalysisResult:
    """Everything computed for one dataset.

    Attributes:
        config: Settings used.
        dataset: The loaded dataset (needed to interpret masks and file ids).
        validation: Label validation.
        distribution: Class/split distribution.
        geometry: Position and size analysis.
        leakage: Leakage analysis, or ``None`` if disabled.
        algorithms: Results of the selected algorithms, in run order.
        recommendations: Advisor output, most important first.
        model_advice: Suggested model and training parameters (``None`` if it could not be made).
        timings: Duration of each stage.
        created_at: ISO-8601 UTC timestamp.
        tool_version: Searchingtih version that produced the result.
    """

    config: AnalysisConfig
    dataset: Dataset
    validation: ValidationResult
    distribution: DistributionResult
    geometry: GeometryResult
    leakage: LeakageResult | None
    algorithms: tuple[AlgorithmResult, ...]
    recommendations: tuple[Recommendation, ...] = ()
    model_advice: ModelAdvice | None = None
    timings: tuple[StageTiming, ...] = ()
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    tool_version: str = __version__

    @property
    def n_errors(self) -> int:
        """Number of error-level recommendations."""
        return sum(1 for r in self.recommendations if r.severity is Severity.ERROR)

    @property
    def issues(self) -> list[Issue]:
        """Dataset-level and file-level issues from loading, validation and leakage."""
        issues = list(self.dataset.issues) + list(self.validation.issues)
        if self.leakage is not None:
            issues += self.leakage.issues
        return issues


class _Stages:
    """Runs stages with progress events, cancellation checks and timings."""

    def __init__(self, progress: ProgressCallback | None, should_cancel: CancelCheck | None) -> None:
        self.progress = progress
        self.should_cancel = should_cancel
        self.timings: list[StageTiming] = []

    def emit(self, stage: str, done: int, total: int, detail: str = "") -> None:
        if self.progress is not None:
            self.progress(ProgressEvent(stage, done, total, detail))

    def run(self, stage: str, func, *args, **kwargs):
        """Run ``func`` as ``stage``: cancel check, start/end events, timing."""
        check_cancel(self.should_cancel)
        self.emit(stage, 0, 1)
        start = time.perf_counter()
        result = func(*args, **kwargs)
        self.timings.append(StageTiming(stage, time.perf_counter() - start))
        self.emit(stage, 1, 1)
        return result


def run_analysis(path: str | Path, config: AnalysisConfig | None = None, *,
                 progress: ProgressCallback | None = None,
                 should_cancel: CancelCheck | None = None) -> AnalysisResult:
    """Load and analyse one dataset folder.

    Args:
        path: Dataset root folder.
        config: Settings; defaults if omitted.
        progress: Optional callback receiving :class:`ProgressEvent` objects.
        should_cancel: Optional cancellation check (e.g. a :class:`~searchingtih.core.progress.CancelToken`).

    Returns:
        The complete analysis result.

    Raises:
        SearchingtihError: For fatal input problems, invalid settings, or ``cancelled``.
    """
    config = config or AnalysisConfig()
    stages = _Stages(progress, should_cancel)
    dataset = stages.run("load", load_dataset, path, config.load,
                         progress=lambda d, t: stages.emit("load", d, t), should_cancel=should_cancel)
    validation = stages.run("validate", validate_dataset, dataset, config.validation,
                            progress=lambda d, t: stages.emit("validate", d, t), should_cancel=should_cancel)
    distribution = stages.run("distribution", analyze_distribution, dataset, validation, config.distribution)
    geometry = stages.run("geometry", analyze_geometry, dataset, validation, config.geometry)
    leakage = stages.run("leakage", analyze_leakage, dataset, config.leakage) if config.run_leakage else None
    selection = config.algorithms
    context = AlgorithmContext(dataset, validation, geometry=config.geometry, limits=selection.limits,
                               seed=selection.seed, should_cancel=should_cancel)
    algorithms = stages.run("algorithms", run_algorithms, selection.enabled, context, selection.params,
                            progress=lambda d, t, name: stages.emit("algorithms", d, t, name))
    result = AnalysisResult(config=config, dataset=dataset, validation=validation, distribution=distribution,
                            geometry=geometry, leakage=leakage, algorithms=tuple(algorithms))
    advice = stages.run("advise", advise, result, config.advisor)
    return dataclasses.replace(result, recommendations=advice.recommendations, model_advice=advice.model,
                               timings=tuple(stages.timings))
