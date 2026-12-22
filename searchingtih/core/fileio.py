"""Safe file writing shared by settings files and reports."""

from __future__ import annotations

import os
import secrets
from pathlib import Path


def write_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text via a uniquely named temporary file in the same folder + replace.

    The temporary name never collides with an existing file and never stays behind. The file gets the
    user's normal permissions (``tempfile`` would make it private, unreadable for e.g. a web server).
    """
    path = Path(path)
    temporary = path.parent / f".{path.name}.{secrets.token_hex(4)}.tmp"
    stream = open(temporary, "x", encoding="utf-8", newline="")   # "x": never an existing file or link
    try:
        with stream:
            stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
