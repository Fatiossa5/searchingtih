"""Child-process side of the background analysis (no Qt here: the child only imports the engine).

(A "spawn" child also imports the parent's main module; the packaged app and ``python -m searchingtih``
keep that free of Qt, while ``python -m searchingtih.gui.app`` makes the child import Qt as well.)

The analysis runs in its own process so it never competes with the window for Python's global
interpreter lock: the interface stays smooth however heavy the analysis is. The window starts the
process (often ahead of time, so the engine is already imported when the user presses "Start"), sends
one job and reads messages until the outcome arrives.

Protocol on the duplex pipe:

* parent → child: ``(path, config, cache_dir)`` once, then any message means "cancel".
* child → parent: ``("progress", stage, overall_fraction, detail)`` while running, then exactly one of
  ``("done", result)``, ``("failed", message_key, params)`` or ``("error", exception_name, traceback)``.

The result is stored in the cache *before* "done" is sent, so a result shown in the window is always
already cached; a cancelled analysis is not stored.
"""

from __future__ import annotations

import os
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

from searchingtih.core.cache import ResultCache, fingerprint
from searchingtih.core.config import AnalysisConfig
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.pipeline import run_analysis
from searchingtih.core.preload import preload_engine
from searchingtih.core.progress import STAGES, ProgressEvent

#: Share of the overall progress bar per stage (algorithms dominate on large datasets).
STAGE_WEIGHTS = {"load": 0.30, "validate": 0.10, "distribution": 0.05, "geometry": 0.05,
                 "leakage": 0.05, "algorithms": 0.40, "advise": 0.05}


def overall_fraction(event: ProgressEvent) -> float:
    """Map a stage event to the overall progress in [0, 1]."""
    done = sum(STAGE_WEIGHTS[s] for s in STAGES[:STAGES.index(event.stage)])
    return min(1.0, done + STAGE_WEIGHTS[event.stage] * event.fraction)


def process_main(conn: Connection) -> None:
    """Target of the analysis process: :func:`serve`, then end at once.

    Skipping the interpreter's clean-up (several hundred milliseconds with the engine's libraries
    loaded) lets the window reuse the process slot without waiting; everything was already sent.
    """
    serve(conn)
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.flush()
    os._exit(0)


def serve(conn: Connection) -> None:
    """Process entry point: wait for one job, run it, report the outcome, exit.

    The engine's libraries are loaded first, i.e. usually before the job arrives. A closed pipe
    (window gone, spare process no longer needed) ends the process quietly.
    """
    preload_engine()
    try:
        path, config, cache_dir = conn.recv()
    except (EOFError, OSError):
        return
    try:
        conn.send(_run(conn, Path(path), config, cache_dir))
    except (BrokenPipeError, EOFError, OSError):
        pass                                     # the window stopped listening (closed or cancelled)


def _run(conn: Connection, path: Path, config: AnalysisConfig, cache_dir: str | None) -> tuple:
    """Run the analysis (storing it in the result cache when ``cache_dir`` is given); the final message."""
    try:
        # Taken before the analysis: a label edited meanwhile makes the stored result stale.
        stamp = fingerprint(path, config) if cache_dir is not None else None
    except OSError:
        stamp = None                             # not cached, but the analysis still runs
    try:
        result = run_analysis(path, config, should_cancel=conn.poll,
                              progress=lambda e: conn.send(("progress", e.stage, overall_fraction(e), e.detail)))
    except SearchingtihError as exc:
        return "failed", exc.message_key, dict(exc.params)
    except Exception as exc:  # noqa: BLE001 - reported to the window, which logs it
        return "error", type(exc).__name__, traceback.format_exc()
    if stamp is not None and not conn.poll():   # a cancelled run is neither shown nor stored
        ResultCache(Path(cache_dir)).store(result, fingerprint_value=stamp)   # never raises
    return "done", result
