"""Feedback: checks the entries and sends them, with the attached files, to the developer's mailbox.

The message goes over HTTPS to a small Google Apps Script (``packaging/feedback_service/Code.gs``) that
e-mails it to its owner. Neither this code nor the script contains the owner's address. Nothing is sent
until the user presses "Send", and nothing but what is on the page (plus the version of the application).
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QEventLoop, QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QImage
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

from searchingtih import __version__
from searchingtih.gui.logs import LOG_FILE

#: Web address of the deployed script (public by nature: it can only be written to).
FEEDBACK_URL = "https://script.google.com/macros/s/AKfycbw50BchMtZ0nFquyRX7jT2SBox-Ux86xgp5wSqXuOWV9GEtg_PZA43Undi_7Tbr8MLIWw/exec"
CATEGORIES = ("idea", "bug", "like", "question")
SECTIONS = ("general", "datasets", "basic", "validation", "algorithms", "results", "compare", "reports", "settings")
MIN_CHARS, MAX_CHARS = 10, 9500
MAX_FILES, MAX_FILE_BYTES = 5, 10 * 1024 * 1024
#: All files together: Gmail takes 25 MB, encoding included.
MAX_TOTAL_BYTES = 17 * 1024 * 1024
#: Without any progress for this long the attempt counts as failed (ms).
TIMEOUT_MS = 120_000
#: Closing the window waits at most this long for a message on its way (ms).
CLOSE_WAIT_MS = 120_000
#: Pasted screenshots are kept this long (s).
KEEP_PASTED_S = 24 * 3600

_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
Translate = Callable[..., str]


@dataclass(frozen=True)
class Feedback:
    """What the user entered (``rating`` 0: not rated)."""

    category: str
    section: str
    rating: int
    message: str
    name: str = ""
    email: str = ""
    files: tuple[Path, ...] = ()


def problem(feedback: Feedback) -> tuple[str, str] | None:
    """(text key, field: ``message`` or ``email``) of the first entry to correct, else None."""
    if len(feedback.message) > MAX_CHARS:
        return "gui.feedback.error.long", "message"
    if len(feedback.message) < MIN_CHARS:
        return "gui.feedback.error.short", "message"
    if feedback.email and not _EMAIL.fullmatch(feedback.email):
        return "gui.feedback.error.email", "email"
    return None


def size_text(t: Translate, size: int) -> str:
    """``size`` bytes in B, KB or MB."""
    if size < 1024:
        return t("gui.feedback.size.b", value=size)
    if size < 1024 * 1024:
        return t("gui.feedback.size.kb", value=size / 1024)
    return t("gui.feedback.size.mb", value=size / (1024 * 1024))


def section_key(section: str) -> str:
    """Text key of ``section``: the name of its tab, except for the two that have none."""
    return {"general": "gui.feedback.section.general", "settings": "gui.top.settings"}.get(section, f"gui.nav.{section}")


def file_problem(files: tuple[Path, ...]) -> tuple[str, dict[str, str | int]] | None:
    """(text key, its values) of a file that vanished or grew after it was attached, else None."""
    total = 0
    for path in files:
        try:
            size = path.stat().st_size
        except OSError:
            return "gui.feedback.error.unreadable", {"name": path.name}
        total += size
        if size > MAX_FILE_BYTES:
            return "gui.feedback.error.too_big", {"name": path.name, "size": MAX_FILE_BYTES // 1024 ** 2}
        if total > MAX_TOTAL_BYTES:
            return "gui.feedback.error.too_much", {"name": path.name, "size": MAX_TOTAL_BYTES // 1024 ** 2}
    return None


def payload(feedback: Feedback, t: Translate) -> bytes:
    """The message as the script expects it.

    Raises:
        OSError: an attached file can no longer be read.
    """
    rating = f"{feedback.rating}/5 ({t(f'gui.feedback.rating.{feedback.rating}')})" if feedback.rating else ""
    files = [{"name": path.name, "type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
              "data": base64.b64encode(path.read_bytes()).decode("ascii")} for path in feedback.files]
    return json.dumps({"category": t(f"gui.feedback.category.{feedback.category}"),
                       "section": t(section_key(feedback.section)), "rating": rating, "message": feedback.message,
                       "name": feedback.name, "email": feedback.email, "version": __version__,
                       "files": files}).encode("ascii")


class FeedbackSender(QObject):
    """Sends one message at a time in the background. It belongs to the window, not to the page, so a page
    built again in another theme or language does not interrupt it. ``finished(ok)`` follows every :meth:`send`."""

    finished = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.busy = False
        self._reply: QNetworkReply | None = None
        self._network: QNetworkAccessManager | None = None      # made on first use: the window opens faster

    def send(self, data: bytes) -> None:
        self.busy = True
        if not FEEDBACK_URL:
            QTimer.singleShot(0, self, lambda: self._finish(False))
            return
        if self._network is None:
            self._network = QNetworkAccessManager(self)
        request = QNetworkRequest(QUrl(FEEDBACK_URL))
        request.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
        request.setTransferTimeout(TIMEOUT_MS)
        reply = self._reply = self._network.post(request, data)
        reply.finished.connect(lambda: self._on_reply(reply))

    def _on_reply(self, reply: QNetworkReply) -> None:
        ok = False
        if reply.error() == QNetworkReply.NetworkError.NoError:
            try:                       # a script that failed answers with a web page and "200 OK"
                ok = json.loads(bytes(reply.readAll().data())) == {"ok": True}
            except (ValueError, RecursionError):
                pass
        reply.deleteLater()
        self._reply = None
        self._finish(ok)

    def _finish(self, ok: bool) -> None:
        self.busy = False
        self.finished.emit(ok)

    def wait(self) -> bool:
        """Let the message on its way arrive before the application ends; False if it did not."""
        results: list[bool] = []
        loop, limit = QEventLoop(), QTimer(singleShot=True)
        self.finished.connect(results.append)
        self.finished.connect(loop.quit)
        limit.timeout.connect(lambda: self._reply is not None and self._reply.abort())
        limit.start(CLOSE_WAIT_MS)
        loop.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        self.finished.disconnect(results.append)
        return results == [True]


def pasted_folder() -> Path:
    """Where pasted screenshots become files (a private folder of the user, never inside a dataset)."""
    return LOG_FILE.parent / "feedback"


def clean_pasted() -> None:
    """Delete the screenshots pasted more than a day ago."""
    for old in pasted_folder().glob("*.png"):
        try:
            if time.time() - old.stat().st_mtime > KEEP_PASTED_S:
                old.unlink()
        except OSError:                                # e.g. still open in another program: next time
            continue


def save_pasted(image: QImage, stem: str) -> Path | None:
    """Write a pasted picture as PNG; None if that fails."""
    folder = pasted_folder()
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError:
        return None
    name = f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    number, target = 1, folder / f"{name}.png"
    while target.exists():
        number += 1
        target = folder / f"{name}-{number}.png"
    return target if image.save(str(target), "PNG") else None
