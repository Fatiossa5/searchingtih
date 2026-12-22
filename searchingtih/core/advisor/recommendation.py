"""Recommendation type, rule registry and the context rules read from."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from searchingtih.core.issues import Severity

#: Display order of recommendation categories (i18n: ``rec.category.<name>``).
CATEGORIES: tuple[str, ...] = ("data_quality", "leakage", "splits", "balance", "size", "position",
                               "background", "outliers")


@dataclass(frozen=True)
class Recommendation:
    """One actionable, reasoned suggestion.

    Attributes:
        code: Stable id; message key ``rec.<code>``, reason key ``rec.<code>.why``.
        category: One of :data:`CATEGORIES`.
        severity: Importance (ERROR = fix before training).
        params: Values for both message templates.
        files: Related label files (relative paths), most relevant first, possibly truncated.
        n_files: Total number of related files (``len(files)`` may be smaller).
    """

    code: str
    category: str
    severity: Severity
    params: Mapping[str, Any] = field(default_factory=dict)
    files: tuple[str, ...] = ()
    n_files: int = 0

    @property
    def message_key(self) -> str:
        return f"rec.{self.code}"

    @property
    def tip_key(self) -> str:
        return f"rec.{self.code}.tip"

    @property
    def reason_key(self) -> str:
        return f"rec.{self.code}.why"


@dataclass(frozen=True)
class AdvisorContext:
    """Inputs of every rule.

    Attributes:
        result: The analysis result (``AnalysisResult``; typed loosely to avoid an import cycle).
        rules: Validated contents of ``rules.yaml``.
        options: Advisor options (balancing target, GPU memory, …).
    """

    result: Any
    rules: Mapping[str, Any]
    options: Any


RuleFunc = Callable[[AdvisorContext], list[Recommendation]]
_RULES: dict[str, RuleFunc] = {}


def rule(rule_id: str) -> Callable[[RuleFunc], RuleFunc]:
    """Decorator registering a recommendation rule under ``rule_id``."""
    def decorator(func: RuleFunc) -> RuleFunc:
        if rule_id in _RULES:
            raise ValueError(f"Duplicate rule id: {rule_id}")
        _RULES[rule_id] = func
        return func
    return decorator


def registered_rules() -> dict[str, RuleFunc]:
    """All registered rules (id → function), in registration order."""
    return dict(_RULES)


def truncated(files: list[str], limit: int) -> tuple[tuple[str, ...], int]:
    """``(first `limit` files, total count)`` for a recommendation."""
    return tuple(files[:limit]), len(files)
