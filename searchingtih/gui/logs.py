"""Log file of the desktop app (errors are explained to users, details go here)."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

#: ~/.searchingtih/searchingtih.log (a per-user folder; never inside a dataset).
LOG_FILE = Path.home() / ".searchingtih" / "searchingtih.log"


def setup_logging() -> None:
    """Send warnings and errors to stderr and to :data:`LOG_FILE` (best effort)."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        LOG_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)   # paths in the log stay private
        handlers.append(RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=2, encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers, force=True)
