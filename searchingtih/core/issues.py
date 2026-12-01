"""Non-fatal findings (warnings, data errors) shared by all analysis modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """How serious a finding is.

    Note: string comparison of members is alphabetical; use :attr:`rank` to order by severity.
    """

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"

    @property
    def rank(self) -> int:
        """Numeric severity: higher is more severe (``ERROR`` = 2, ``INFO`` = 0)."""
        return _SEVERITY_RANK[self]


_SEVERITY_RANK: dict[Severity, int] = {Severity.ERROR: 2, Severity.WARNING: 1, Severity.INFO: 0}


@dataclass(frozen=True)
class Issue:
    """A single finding tied (optionally) to a split, file and line.

    Issues are hashable on their location and code; ``params`` is excluded from the hash.

    Attributes:
        code: Stable identifier; its message is the i18n key ``issue.<code>``.
        severity: How serious the finding is.
        split: Canonical split name (``train``/``valid``/``test``) or ``None`` for dataset-wide.
        file: Path relative to the dataset root, if applicable.
        line: 1-based line number inside ``file``, if applicable.
        params: Extra values for the message placeholders.
    """

    code: str
    severity: Severity
    split: str | None = None
    file: str | None = None
    line: int | None = None
    params: dict[str, Any] = field(default_factory=dict, hash=False)

    @property
    def message_key(self) -> str:
        """The i18n key describing this issue."""
        return f"issue.{self.code}"
