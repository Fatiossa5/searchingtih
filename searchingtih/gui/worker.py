"""Background analysis: runs :func:`run_analysis` in a QThread so the window never freezes."""

from __future__ import annotations

import logging
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal

from searchingtih.core.config import AnalysisConfig
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.pipeline import AnalysisResult, run_analysis
from searchingtih.core.progress import STAGES, CancelToken, ProgressEvent
from searchingtih.gui.logs import LOG_FILE

logger = logging.getLogger(__name__)

#: Share of the overall progress bar per stage (algorithms dominate on large datasets).
STAGE_WEIGHTS = {"load": 0.30, "validate": 0.10, "distribution": 0.05, "geometry": 0.05,
                 "leakage": 0.05, "algorithms": 0.40, "advise": 0.05}


def overall_fraction(event: ProgressEvent) -> float:
    """Map a stage event to the overall progress in [0, 1]."""
    done = sum(STAGE_WEIGHTS[s] for s in STAGES[:STAGES.index(event.stage)])
    return min(1.0, done + STAGE_WEIGHTS[event.stage] * event.fraction)


class _Job(QObject):
    """Lives in the worker thread; reports through signals only."""

    progress = Signal(str, float, str)      # stage, overall fraction, detail
    finished = Signal(object)                # AnalysisResult
    failed = Signal(str, dict)               # error message key, params

    def __init__(self, path: Path, config: AnalysisConfig, token: CancelToken) -> None:
        super().__init__()
        self.path, self.config, self.token = path, config, token

    def run(self) -> None:
        try:
            result = run_analysis(self.path, self.config, should_cancel=self.token,
                                  progress=lambda e: self.progress.emit(e.stage, overall_fraction(e), e.detail))
        except SearchingtihError as exc:
            self.failed.emit(exc.message_key, dict(exc.params))
        except Exception as exc:  # noqa: BLE001 - never crash the UI; details go to the log
            logger.error("Unexpected analysis error:\n%s", traceback.format_exc())
            self.failed.emit("gui.error.unexpected", {"reason": type(exc).__name__, "log": str(LOG_FILE)})
        else:
            self.finished.emit(result)


class AnalysisRunner(QObject):
    """Starts one analysis at a time and forwards its signals to the UI thread."""

    progress = Signal(str, float, str)
    finished = Signal(object)
    failed = Signal(str, dict)

    def __init__(self) -> None:
        super().__init__()
        self._thread: QThread | None = None
        self._job: _Job | None = None
        self._token: CancelToken | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def start(self, path: Path, config: AnalysisConfig) -> None:
        """Run the analysis in a new thread; ignored while another one runs."""
        if self.busy:
            return
        self._token = CancelToken()
        self._thread = QThread()
        self._job = _Job(path, config, self._token)
        self._job.moveToThread(self._thread)
        self._thread.started.connect(self._job.run)
        self._job.progress.connect(self.progress)
        self._job.finished.connect(self._on_finished)
        self._job.failed.connect(self._on_failed)
        self._thread.start()

    def cancel(self) -> None:
        if self._token is not None:
            self._token.cancel()

    def shutdown(self, timeout_ms: int = 15_000) -> None:
        """Cancel and wait for the worker thread (call before the window/app is destroyed)."""
        if self._thread is None:
            return
        self.cancel()
        self._thread.quit()
        self._thread.wait(timeout_ms)

    def _cleanup(self) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait()
        self._thread = self._job = self._token = None

    def _on_finished(self, result: AnalysisResult) -> None:
        self._cleanup()
        self.finished.emit(result)

    def _on_failed(self, key: str, params: dict) -> None:
        self._cleanup()
        self.failed.emit(key, params)


class _Task(QObject):
    """Runs one callable in a worker thread; reports through signals only, tagged with its generation."""

    finished = Signal(int, object)
    failed = Signal(int, str, dict)

    def __init__(self, func, generation: int) -> None:
        super().__init__()
        self.func = func
        self.generation = generation

    def run(self) -> None:
        try:
            value = self.func()
        except SearchingtihError as exc:
            self.failed.emit(self.generation, exc.message_key, dict(exc.params))
        except Exception as exc:  # noqa: BLE001 - never crash the UI; details go to the log
            logger.error("Unexpected background task error:\n%s", traceback.format_exc())
            self.failed.emit(self.generation, "gui.error.unexpected",
                             {"reason": type(exc).__name__, "log": str(LOG_FILE)})
        else:
            self.finished.emit(self.generation, value)


#: Threads that did not stop in time; kept for the rest of the process (rare).
_ORPHANS: list = []


class BackgroundTask(QObject):
    """One short job at a time (e.g. the prediction check) off the UI thread.

    ``start(func)`` calls ``func(token)`` in a worker thread, where ``token`` is a
    :class:`~searchingtih.core.progress.CancelToken` the job should pass on as ``should_cancel``.
    After :meth:`shutdown` the job's outcome is dropped, even if it was already on its way.
    """

    finished = Signal(object)
    failed = Signal(str, dict)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._task: _Task | None = None
        self._token: CancelToken | None = None
        self._generation = 0                     # outcomes of older jobs are ignored

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def start(self, func) -> bool:
        """Run ``func(token)``; returns False (and does nothing) while another job runs."""
        if self.busy:
            return False
        self._generation += 1
        generation = self._generation
        self._token = CancelToken()
        token = self._token
        self._thread = QThread()
        self._task = _Task(lambda: func(token), generation)
        self._task.moveToThread(self._thread)
        self._thread.started.connect(self._task.run)
        # Bound slots of this (UI-thread) object: queued, so they run in the UI thread. A lambda would
        # run in the worker thread, which would then wait for itself in _cleanup.
        self._task.finished.connect(self._on_finished)
        self._task.failed.connect(self._on_failed)
        self._thread.start()
        return True

    def shutdown(self, timeout_ms: int = 15_000) -> None:
        """Cancel, drop the outcome and wait (call before the owner is destroyed)."""
        if self._thread is None:
            return
        self._generation += 1                    # a result already queued for delivery is now stale
        thread, task = self._thread, self._task
        self._token.cancel()
        try:
            task.finished.disconnect()
            task.failed.disconnect()
        except (RuntimeError, TypeError):
            pass
        thread.quit()
        if not thread.wait(timeout_ms):          # destroying a running QThread aborts the process
            logger.warning("Background task did not stop in time; it is left to finish on its own")
            _ORPHANS.append((thread, task))   # outlives this object and its page: never destroyed running
        self._thread = self._task = self._token = None

    def _cleanup(self) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait()
        self._thread = self._task = self._token = None

    def _on_finished(self, generation: int, value: object) -> None:
        if generation != self._generation:
            return
        self._cleanup()
        self.finished.emit(value)

    def _on_failed(self, generation: int, key: str, params: dict) -> None:
        if generation != self._generation:
            return
        self._cleanup()
        if key != "error.cancelled":
            self.failed.emit(key, params)
