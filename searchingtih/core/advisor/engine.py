"""Load the rule thresholds and run every recommendation rule."""

from __future__ import annotations

import copy
import functools
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from searchingtih.core.advisor.model_advice import ModelAdvice, suggest_model
from searchingtih.core.advisor.recommendation import CATEGORIES, AdvisorContext, Recommendation, registered_rules
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.issues import Severity
from searchingtih.core.options import AdvisorOptions

logger = logging.getLogger(__name__)

#: Top-level sections every rules file must define.
REQUIRED_SECTIONS: tuple[str, ...] = ("data_quality", "balance", "splits", "leakage", "position", "size",
                                      "background", "outliers", "ood", "model")
MAX_RULES_BYTES = 200_000


@dataclass(frozen=True)
class AdviceResult:
    """Advisor output: ordered recommendations plus the model suggestion."""

    recommendations: tuple[Recommendation, ...]
    model: ModelAdvice | None


def load_rules(path: str | Path | None = None) -> dict[str, Any]:
    """Read and validate ``rules.yaml`` (the packaged one unless ``path`` is given).

    The packaged file is parsed once per process; every call returns its own copy.

    Raises:
        SearchingtihError: ``rules_invalid`` if the file is unreadable or misses sections.
    """
    if path is None:
        return copy.deepcopy(_packaged_rules())
    return _read_rules(path)


@functools.cache
def _packaged_rules() -> dict[str, Any]:
    """The packaged ``rules.yaml``, parsed once (callers get copies, see :func:`load_rules`)."""
    return _read_rules(None)


def _read_rules(path: str | Path | None) -> dict[str, Any]:
    """Read, size-check and validate a rules file (``None`` = the packaged one)."""
    try:
        if path is None:
            text = resources.files("searchingtih.core.advisor").joinpath("rules.yaml").read_text(encoding="utf-8")
        else:
            with Path(path).open("rb") as handle:
                raw = handle.read(MAX_RULES_BYTES + 1)
            if len(raw) > MAX_RULES_BYTES:
                raise SearchingtihError("rules_invalid", detail="size")
            text = raw.decode("utf-8")
        if any(isinstance(event, yaml.AliasEvent) for event in yaml.parse(text, Loader=yaml.SafeLoader)):
            raise SearchingtihError("rules_invalid", detail="alias")
        data = yaml.safe_load(text)
    except (OSError, UnicodeDecodeError, yaml.YAMLError, RecursionError, ValueError, TypeError) as exc:
        raise SearchingtihError("rules_invalid", detail=type(exc).__name__) from exc
    if not isinstance(data, dict):
        raise SearchingtihError("rules_invalid", detail="root")
    missing = [s for s in REQUIRED_SECTIONS if not isinstance(data.get(s), Mapping)]
    if missing:
        raise SearchingtihError("rules_invalid", detail=", ".join(missing))
    return data


def _sort_key(rec: Recommendation) -> tuple[int, int]:
    category = CATEGORIES.index(rec.category) if rec.category in CATEGORIES else len(CATEGORIES)
    return -rec.severity.rank, category


def advise(result: Any, options: AdvisorOptions | None = None,
           rules: Mapping[str, Any] | None = None) -> AdviceResult:
    """Run every registered rule and the model suggestion.

    A failing rule never stops the others; it yields an INFO ``rule_failed`` recommendation.

    Args:
        result: ``AnalysisResult`` (without recommendations).
        options: User choices (balancing target, GPU memory, model family).
        rules: Thresholds; the packaged ``rules.yaml`` if omitted.

    Returns:
        Recommendations sorted by severity (errors first) then category, and the model advice.
    """
    options = options or AdvisorOptions()
    rules = rules if rules is not None else load_rules()
    context = AdvisorContext(result, rules, options)
    recommendations: list[Recommendation] = []
    for rule_id, func in registered_rules().items():
        try:
            recommendations += func(context)
        except Exception:  # noqa: BLE001 - one broken rule must not hide the others
            logger.exception("Advisor rule %s failed", rule_id)
            recommendations.append(Recommendation("rule_failed", "data_quality", Severity.INFO, {"rule": rule_id}))
    try:
        model = suggest_model(result, rules, options)
    except Exception:  # noqa: BLE001
        logger.exception("Model suggestion failed")
        model = None
    return AdviceResult(tuple(sorted(recommendations, key=_sort_key)), model)
