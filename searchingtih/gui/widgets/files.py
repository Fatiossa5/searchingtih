"""Acting on files named in findings: show them in the file manager, open folders, copy text.

Only paths inside a known dataset root are revealed (finding tables and saved settings could
otherwise point anywhere); files are never opened, only shown in the system file manager.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication


def inside(path: Path, root: Path) -> Path | None:
    """``path`` resolved if it lies inside ``root`` (symlinks followed), else None."""
    try:
        resolved, base = path.resolve(), root.resolve()
    except OSError:
        return None
    return resolved if resolved == base or resolved.is_relative_to(base) else None


def dataset_file(root: Path, relative: str) -> Path | None:
    """The file a finding names (``relative`` to the dataset root, optionally ``path:line``), if it
    exists inside the root; else its nearest existing folder inside the root."""
    text = relative.strip()
    head, sep, tail = text.rpartition(":")
    if sep and tail.isdigit() and head:
        text = head                                 # "labels/a.txt:12" → "labels/a.txt"
    candidate = inside(root / text, root) if text else None
    while candidate is not None and not candidate.exists() and candidate != root.resolve():
        candidate = candidate.parent
    return candidate


def reveal(path: Path) -> bool:
    """Show ``path`` in the system file manager (selected where the platform supports it)."""
    try:
        if sys.platform == "win32":
            if path.is_file():
                # One pre-quoted string: explorer splits an unquoted argument at commas ('a,b.txt').
                # '"' cannot occur in Windows file names, so the quotes cannot be closed early.
                subprocess.Popen(f'explorer /select,"{path}"')        # noqa: S603,S607 - fixed program, no shell
                return True
            return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        if sys.platform == "darwin" and path.is_file():
            subprocess.Popen(["open", "-R", str(path)])            # noqa: S603,S607 - fixed program, no shell
            return True
        return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path if path.is_dir() else path.parent)))
    except OSError:
        logging.getLogger(__name__).warning("Could not open the file manager for %s", path)
        return False


def copy_text(text: str) -> None:
    """Put ``text`` on the clipboard."""
    QGuiApplication.clipboard().setText(text)
