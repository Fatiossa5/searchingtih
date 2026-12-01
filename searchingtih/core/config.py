"""One serializable configuration object for a whole analysis.

``AnalysisConfig`` bundles every options class plus the algorithm selection. It round-trips
through plain dicts / JSON (for the settings screen and saved presets); every value is validated
by the options' own ``__post_init__`` and by the algorithms' :class:`ParamSpec` declarations.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from searchingtih.core.errors import SearchingtihError
from searchingtih.core.fileio import write_atomic
from searchingtih.core.options import (AdvisorOptions, AlgorithmLimits, DistributionOptions, GeometryOptions,
                                       LeakageOptions, LoadOptions, ValidationOptions)

CONFIG_VERSION = 1
#: Algorithms run when the user has not chosen any (fast, broadly useful).
DEFAULT_ALGORITHMS: tuple[str, ...] = ("kmeans", "isolation_forest", "lof", "pca")
#: Maximum size of a config file accepted by :func:`load_config`.
MAX_CONFIG_BYTES = 1_000_000


@dataclass(frozen=True)
class AlgorithmSelection:
    """Which algorithms run, with which parameters and seed.

    Attributes:
        enabled: Algorithm ids in run order.
        params: ``{algorithm_id: {param: value}}`` overrides (validated at run time).
        seed: Random seed for sampling and models.
        limits: Sampling caps.
    """

    enabled: tuple[str, ...] = DEFAULT_ALGORITHMS
    params: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    seed: int = 0
    limits: AlgorithmLimits = field(default_factory=AlgorithmLimits)

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise SearchingtihError("invalid_option", name="seed", value=repr(self.seed))
        object.__setattr__(self, "enabled", tuple(self.enabled))
        # Validate ids and parameters now (not only at run time): a bad settings file must not
        # leave the UI in a half-built state later.
        from searchingtih.core.algorithms import get_algorithm   # local import: registry loads sklearn
        if not isinstance(self.params, Mapping):
            raise SearchingtihError("invalid_option", name="params", value=repr(self.params))
        for algorithm_id in self.enabled:
            get_algorithm(algorithm_id)
        for algorithm_id, values in self.params.items():
            if not isinstance(values, Mapping):
                raise SearchingtihError("invalid_option", name=str(algorithm_id), value=repr(values))
            get_algorithm(algorithm_id).resolve_params(values)


#: Section name → options class (order = display order in settings).
SECTIONS: dict[str, type] = {
    "load": LoadOptions,
    "validation": ValidationOptions,
    "distribution": DistributionOptions,
    "geometry": GeometryOptions,
    "leakage": LeakageOptions,
    "advisor": AdvisorOptions,
}


@dataclass(frozen=True)
class AnalysisConfig:
    """All settings of one analysis run.

    Attributes:
        load, validation, distribution, geometry, leakage, advisor: Options of each stage.
        algorithms: Algorithm selection.
        run_leakage: Whether the leakage stage runs.
    """

    load: LoadOptions = field(default_factory=LoadOptions)
    validation: ValidationOptions = field(default_factory=ValidationOptions)
    distribution: DistributionOptions = field(default_factory=DistributionOptions)
    geometry: GeometryOptions = field(default_factory=GeometryOptions)
    leakage: LeakageOptions = field(default_factory=LeakageOptions)
    advisor: AdvisorOptions = field(default_factory=AdvisorOptions)
    algorithms: AlgorithmSelection = field(default_factory=AlgorithmSelection)
    run_leakage: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Plain, JSON-compatible representation (includes ``version``)."""
        data = dataclasses.asdict(self)
        data["algorithms"]["enabled"] = list(self.algorithms.enabled)
        data["algorithms"]["params"] = {k: dict(v) for k, v in self.algorithms.params.items()}
        return {"version": CONFIG_VERSION, **data}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnalysisConfig:
        """Build a config from :meth:`to_dict` output; missing keys take defaults.

        Raises:
            SearchingtihError: ``invalid_option`` for unknown sections/fields or invalid values.
        """
        data = dict(data)
        data.pop("version", None)
        kwargs: dict[str, Any] = {}
        for name, options_cls in SECTIONS.items():
            if name in data:
                kwargs[name] = _build(options_cls, data.pop(name), name)
        if "algorithms" in data:
            raw = dict(_require_mapping(data.pop("algorithms"), "algorithms"))
            if "limits" in raw:
                raw["limits"] = _build(AlgorithmLimits, raw["limits"], "algorithms.limits")
            kwargs["algorithms"] = _build(AlgorithmSelection, raw, "algorithms")
        if "run_leakage" in data:
            value = data.pop("run_leakage")
            if not isinstance(value, bool):
                raise SearchingtihError("invalid_option", name="run_leakage", value=repr(value))
            kwargs["run_leakage"] = value
        if data:
            raise SearchingtihError("invalid_option", name=", ".join(sorted(data)), value="?")
        return cls(**kwargs)

    def replace(self, **changes: Any) -> AnalysisConfig:
        """Copy with some sections replaced (e.g. ``config.replace(geometry=GeometryOptions(...))``)."""
        return dataclasses.replace(self, **changes)


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SearchingtihError("invalid_option", name=name, value=type(value).__name__)
    return value


def _build(options_cls: type, values: Any, section: str) -> Any:
    """Instantiate an options dataclass from a mapping, rejecting unknown fields."""
    values = _require_mapping(values, section)
    known = {f.name for f in dataclasses.fields(options_cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise SearchingtihError("invalid_option", name=f"{section}.{unknown[0]}", value=repr(values[unknown[0]]))
    return options_cls(**values)


def save_config(config: AnalysisConfig, path: str | Path) -> None:
    """Write ``config`` as UTF-8 JSON (atomically)."""
    write_atomic(Path(path), json.dumps(config.to_dict(), ensure_ascii=False, indent=2))


def load_config(path: str | Path) -> AnalysisConfig:
    """Read a JSON config written by :func:`save_config`.

    Raises:
        SearchingtihError: ``config_unreadable`` for missing/oversized/non-JSON files,
            ``invalid_option`` for invalid content.
    """
    path = Path(path)
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_CONFIG_BYTES + 1)   # bounded read (no stat/read race)
        if len(raw) > MAX_CONFIG_BYTES:
            raise SearchingtihError("config_unreadable", path=str(path))
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SearchingtihError("config_unreadable", path=str(path)) from exc
    return AnalysisConfig.from_dict(_require_mapping(data, "config"))
