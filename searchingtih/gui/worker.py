"""Background work: the analysis runs in a separate process, short jobs in a QThread, so the window
never freezes."""

from __future__ import annotations

import atexit
import logging
import multiprocessing
import multiprocessing.util  # noqa: F401 - registers its exit handler before ours (see _stop_all)
import threading
import time
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from searchingtih.core.config import AnalysisConfig
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.progress import CancelToken
from searchingtih.core.pipeline import AnalysisResult
from searchingtih.gui.analysis_process import STAGE_WEIGHTS, overall_fraction, process_main
from searchingtih.gui.logs import LOG_FILE

__all__ = ["STAGE_WEIGHTS", "AnalysisRunner", "BackgroundTask", "overall_fraction"]

logger = logging.getLogger(__name__)

#: Threads that did not stop in time, with their job; kept for the rest of the process (rare).
_ORPHANS: list[tuple[QThread, QObject]] = []

#: How long a cancelled analysis may take to stop on its own before its process is ended.
CANCEL_GRACE_S = 3.0
#: How often the reader looks at the cancel flag while waiting for the next message.
POLL_S = 0.05
#: Delay before a new idle process is started, so its start-up does not compete with drawing results.
SPARE_DELAY_MS = 3_000

_CONTEXT = multiprocessing.get_context("spawn")   # the same on every OS; never forks a Qt process

#: Analysis processes not stopped yet. They are not daemons, and multiprocessing waits for such
#: processes at exit: an idle one (its window never closed) would wait for a job forever.
_LIVE: dict[multiprocessing.Process, Connection] = {}
_LIVE_LOCK = threading.Lock()              # _stop runs in reader threads and in the exit handler

Job = tuple[str, AnalysisConfig, "str | None"]     # dataset path, configuration, cache folder
Outcome = tuple                                    # ("done", result) | ("failed", message_key, params)


def _unexpected(reason: str) -> Outcome:
    """The outcome shown for an unexpected error (details are in the log file)."""
    return "failed", "gui.error.unexpected", {"reason": reason, "log": str(LOG_FILE)}


def _spawn() -> tuple[multiprocessing.Process, Connection]:
    """Start an analysis process that waits for its job; returns it with the window's pipe end."""
    ours, theirs = _CONTEXT.Pipe(duplex=True)
    # Not a daemon: scikit-learn runs its algorithms single-threaded inside daemon processes.
    process = _CONTEXT.Process(target=process_main, args=(theirs,), name="searchingtih-analysis")
    process.start()
    theirs.close()                               # the child holds its own copy
    with _LIVE_LOCK:
        _LIVE[process] = ours
    return process, ours


def _stop(process: multiprocessing.Process, conn: Connection, timeout_s: float = 1.0) -> None:
    """Close the pipe (an idle child then exits) and make sure the process is gone."""
    with _LIVE_LOCK:                             # the reader thread and the exit handler may race here
        _LIVE.pop(process, None)
        conn.close()                             # closing twice is harmless; at the same time it is not
    process.join(timeout_s)
    if process.is_alive():
        process.terminate()
        process.join(timeout_s)
    if process.is_alive():
        process.kill()
        process.join(timeout_s)


@atexit.register        # registered after multiprocessing's own exit handler, so it runs before it
def _stop_all() -> None:
    """End every analysis process still running (exit of an application whose window was not closed)."""
    with _LIVE_LOCK:
        live = list(_LIVE.items())
    for process, conn in live:
        _stop(process, conn, timeout_s=0.5)


class _Job(QObject):
    """Lives in the reader thread: sends the job to the analysis process and relays its messages."""

    progress = Signal(str, float, str)      # stage, overall fraction, detail
    finished = Signal(object)                # AnalysisResult
    failed = Signal(str, dict)               # error message key, params

    def __init__(self, process: multiprocessing.Process, conn: Connection, job: Job, token: CancelToken) -> None:
        super().__init__()
        self.process, self.conn, self.job, self.token = process, conn, job, token
        self.grace_s = CANCEL_GRACE_S            # 0 when the window closes: end the process at once

    def run(self) -> None:
        try:
            outcome = self._relay()
        except Exception as exc:  # noqa: BLE001 - never crash the UI; details go to the log
            logger.error("Analysis process failed:\n%s", traceback.format_exc())
            outcome = _unexpected(type(exc).__name__)
        if outcome[0] == "done":                 # reported first: the process may take a moment to end
            self.finished.emit(outcome[1])
        else:
            self.failed.emit(outcome[1], outcome[2])
        _stop(self.process, self.conn)

    def _relay(self) -> Outcome:
        """Forward progress until the outcome."""
        cancelled = ("failed", "error.cancelled", {})
        self.conn.send(self.job)
        cancel_sent: float | None = None
        while True:
            if self.token.is_cancelled() and cancel_sent is None:
                cancel_sent = time.monotonic()
                try:
                    self.conn.send("cancel")
                except OSError:
                    return cancelled             # the process already ended
            if cancel_sent is not None and time.monotonic() - cancel_sent > self.grace_s:
                return cancelled                 # e.g. inside a long algorithm step: the process is ended
            try:
                if not self.conn.poll(POLL_S):
                    continue
                message = self.conn.recv()
            except (EOFError, OSError):
                if cancel_sent is not None:
                    return cancelled
                self.process.join(1.0)
                raise ChildProcessError(f"analysis process ended (exit code {self.process.exitcode})") from None
            kind = message[0]
            if kind == "progress":
                self.progress.emit(*message[1:])
            elif cancel_sent is not None:
                return cancelled                 # the result of a cancelled run is not shown
            elif kind in ("done", "failed"):
                return message
            else:                                # "error": unexpected exception in the engine
                logger.error("Unexpected analysis error (%s):\n%s", message[1], message[2])
                return _unexpected(message[1])


class AnalysisRunner(QObject):
    """Runs one analysis at a time in its own process and forwards its signals to the UI thread.

    ``prewarm``: keep one idle process ready, so the engine is already imported when an analysis starts
    (the desktop application uses this; tests start processes on demand).
    """

    progress = Signal(str, float, str)
    finished = Signal(object)
    failed = Signal(str, dict)

    def __init__(self, prewarm: bool = False) -> None:
        super().__init__()
        self.prewarm = prewarm
        self._thread: QThread | None = None
        self._job: _Job | None = None
        self._token: CancelToken | None = None
        self._spare: tuple[multiprocessing.Process, Connection] | None = None
        if prewarm:
            QTimer.singleShot(SPARE_DELAY_MS, self, self._ensure_spare)   # after the window is on screen

    @property
    def busy(self) -> bool:
        """True while an analysis runs."""
        return self._thread is not None

    def start(self, path: Path, config: AnalysisConfig, cache_dir: Path | None = None) -> None:
        """Run the analysis of ``path``; ignored while another one runs.

        ``cache_dir``: result cache the process stores the result in before reporting it (None = none).
        """
        if self.busy:
            return
        process, conn = self._take_process()
        self._token = CancelToken()
        self._thread = QThread()
        job: Job = (str(path), config, None if cache_dir is None else str(cache_dir))
        self._job = _Job(process, conn, job, self._token)
        self._job.moveToThread(self._thread)
        self._thread.started.connect(self._job.run)
        self._job.progress.connect(self.progress)
        self._job.finished.connect(self._on_finished)
        self._job.failed.connect(self._on_failed)
        self._thread.start()

    def cancel(self) -> None:
        """Ask the running analysis to stop; ``failed("error.cancelled")`` follows."""
        if self._token is not None:
            self._token.cancel()

    def shutdown(self, timeout_ms: int = 15_000) -> None:
        """End the analysis at once (no outcome is reported any more) and the idle process.

        Call before the window/app is destroyed.
        """
        self.prewarm = False
        if self._spare is not None:
            _stop(*self._spare)
            self._spare = None
        thread, job = self._thread, self._job
        if thread is None:
            return
        self._thread = self._job = None
        job.grace_s = 0.0
        self.cancel()
        self._token = None
        try:
            job.progress.disconnect()
            job.finished.disconnect()
            job.failed.disconnect()
        except (RuntimeError, TypeError):
            pass
        thread.quit()
        if not thread.wait(timeout_ms):          # destroying a running QThread aborts the process
            logger.warning("Analysis reader did not stop in time; it is left to finish on its own")
            _ORPHANS.append((thread, job))

    def _ensure_spare(self) -> None:
        if self.prewarm and self._spare is None:
            try:
                self._spare = _spawn()
            except OSError:                      # only a head start is lost; the next analysis tries again
                logger.warning("No analysis process could be prepared", exc_info=True)

    def _take_process(self) -> tuple[multiprocessing.Process, Connection]:
        """The idle process if it is still alive, else a new one."""
        spare, self._spare = self._spare, None
        if spare is not None and spare[0].is_alive():
            return spare
        if spare is not None:
            _stop(*spare)
        return _spawn()

    def _cleanup(self) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait()
        self._thread = self._job = self._token = None
        if self.prewarm:
            QTimer.singleShot(SPARE_DELAY_MS, self, self._ensure_spare)   # ready for the next analysis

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
            self.failed.emit(self.generation, *_unexpected(type(exc).__name__)[1:])
        else:
            self.finished.emit(self.generation, value)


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
