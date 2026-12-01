"""Recommendation engine: turns analysis results into reasoned, actionable suggestions.

Thresholds live in ``rules.yaml``; each rule is a function registered with ``@rule``.
"""

from searchingtih.core.advisor import rules_dataset, rules_quality  # noqa: F401  (rule registration)
from searchingtih.core.advisor.engine import AdviceResult, advise, load_rules
from searchingtih.core.advisor.model_advice import ModelAdvice, Reason
from searchingtih.core.advisor.recommendation import CATEGORIES, Recommendation

__all__ = ["CATEGORIES", "AdviceResult", "ModelAdvice", "Reason", "Recommendation", "advise", "load_rules"]
