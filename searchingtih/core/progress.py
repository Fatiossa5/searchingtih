"""UI-independent progress reporting and cancellation shared by the whole engine."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

from searchingtih.core.errors import SearchingtihError

#: Pipeline stages in execution order (i18n label: ``stage.<name>``).
STAGES: tuple[str, ...] = ("load", "validate", "distribution", "geometry", "leakage", "algorithms", "advise")


@dataclass(frozen=True)
class ProgressEvent:
    """Progress of one pipeline stage.

    Attributes:
        stage: One of :data:`STAGES`.
        done: Work units finished in this stage.
        total: Work units of this stage (``0`` if unknown).
        detail: Optional sub-step, e.g. the algorithm id being run.
    """

    stage: str
    done: int
    total: int
    detail: str = ""

    @property
    def fraction(self) -> float:
        """Completed share of the stage in ``[0, 1]``."""
        return min(1.0, self.done / self.total) if self.total > 0 else 0.0


ProgressCallback = Callable[[ProgressEvent], None]
#: Returns ``True`` when the caller wants to abort.
CancelCheck = Callable[[], bool]


class CancelToken:
    """Thread-safe cancellation flag; usable directly as a :data:`CancelCheck`.

    A GUI keeps the token, calls :meth:`cancel` from its "Cancel" button and passes the token as
    ``should_cancel`` to the worker running the analysis.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        """Request cancellation."""
        self._event.set()

    def is_cancelled(self) -> bool:
        """``True`` once :meth:`cancel` was called."""
        return self._event.is_set()

    def __call__(self) -> bool:
        return self.is_cancelled()


def check_cancel(should_cancel: CancelCheck | None) -> None:
    """Raise ``SearchingtihError("cancelled")`` if cancellation was requested."""
    if should_cancel is not None and should_cancel():
        raise SearchingtihError("cancelled")
