"""Feedback page: checks, sending, attached files, stars, and what survives a rebuild of the interface.

Messages go to a small server on this computer that behaves like the deployed script (redirect included); the
clipboard is the one of Qt's offscreen platform.
"""

from __future__ import annotations

import ast
import base64
import json
import os
import re
import string
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QGuiApplication, QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget  # noqa: E402

from searchingtih import __version__  # noqa: E402
from searchingtih.core.config import save_config  # noqa: E402
from searchingtih.gui import feedback as mail  # noqa: E402
from searchingtih.gui.feedback import Feedback, FeedbackSender  # noqa: E402
from searchingtih.gui.main_window import FEEDBACK_INDEX, NAV, NAV_INDEX, MainWindow  # noqa: E402
from searchingtih.gui.pages import dashboard  # noqa: E402
from searchingtih.gui.pages.feedback_page import TIPS, FeedbackPage  # noqa: E402
from searchingtih.gui.theme import DARK_UI, LIGHT_UI  # noqa: E402
from searchingtih.gui.widgets import feedback as feedback_widgets  # noqa: E402
from searchingtih.gui.widgets.animation import set_reduced_motion  # noqa: E402
from searchingtih.gui.widgets.feedback import STAR_GAP_PX, STAR_PX, FileChip  # noqa: E402
from searchingtih.i18n import Translator, load_catalog  # noqa: E402

_APP = QApplication.instance() or QApplication([])
TR, EN = Translator("tr").t, Translator("en").t
MB = 1024 * 1024
MESSAGE = "Çok güzel bir uygulama"
LEFT = Qt.MouseButton.LeftButton


# ---------------------------------------------------------------------- helpers
class _Mailbox:
    """Stand-in for the deployed script: keeps the messages and answers after a redirect, like Google does."""

    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.answer, self.status = b'{"ok":true}', 200
        self.gate = threading.Event()                             # cleared: the answer waits
        self.gate.set()
        box = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server API
                box.messages.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                box.gate.wait(20)
                self.send_response(302)
                self.send_header("Location", "/answer")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802 - http.server API
                self.send_response(box.status)
                self.send_header("Content-Length", str(len(box.answer)))
                self.end_headers()
                self.wfile.write(box.answer)

            def log_message(self, *_) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}/exec"

    def close(self) -> None:
        self.gate.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def mailbox(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Mailbox]:
    box = _Mailbox()
    monkeypatch.setattr(mail, "FEEDBACK_URL", box.url)
    yield box
    box.close()


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """No animations, pasted pictures below ``tmp_path``, an empty clipboard that is not the system's."""
    assert QGuiApplication.platformName() == "offscreen", "these tests must not touch the real clipboard"
    set_reduced_motion(True)
    monkeypatch.setattr(mail, "pasted_folder", lambda: tmp_path / "pasted")
    QGuiApplication.clipboard().clear()
    yield
    set_reduced_motion(False)


@pytest.fixture
def page() -> Iterator[FeedbackPage]:
    sender = FeedbackSender()
    made = FeedbackPage(TR, DARK_UI, sender)
    made.resize(1100, 900)
    made.show()
    _APP.processEvents()
    yield made
    made.close()


@pytest.fixture
def window() -> Iterator[MainWindow]:
    made = MainWindow()
    made.state.set_prefs(reduce_motion=True, show_overlay=True)
    made.show()
    _APP.processEvents()
    yield made
    made.close()


def _wait(condition: Callable[[], bool], what: str) -> None:
    end = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < end, f"timed out: {what}"
        _APP.processEvents()
        time.sleep(0.002)


def _entry(message: str = MESSAGE, **changes) -> Feedback:
    return Feedback(**{"category": "idea", "section": "general", "rating": 0, "message": message, **changes})


def _file(folder: Path, name: str, size: int = 10) -> Path:
    """A file of ``size`` bytes (written sparsely)."""
    path = folder / name
    with path.open("wb") as handle:
        handle.truncate(size)
    return path


def _picture() -> QImage:
    image = QImage(8, 6, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.red)
    return image


def _urls(*paths: Path) -> QMimeData:
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    return data


def _paste(page: FeedbackPage, data: QMimeData) -> None:
    """Ctrl+V in the message field."""
    QGuiApplication.clipboard().setMimeData(data)
    page.message.editor.setFocus()
    QTest.keyClick(page.message.editor, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)


def _drag(target: QWidget, data: QMimeData) -> QDragEnterEvent:
    event = QDragEnterEvent(QPoint(20, 20), Qt.DropAction.CopyAction, data, LEFT, Qt.KeyboardModifier.NoModifier)
    event.ignore()
    QApplication.sendEvent(target, event)
    return event


def _drop(target: QWidget, data: QMimeData) -> None:
    """Drag over ``target`` and let go: Qt delivers the drop to the widget that accepted the drag."""
    assert _drag(target, data).isAccepted()
    QApplication.sendEvent(target, QDropEvent(QPointF(20, 20), Qt.DropAction.CopyAction, data, LEFT,
                                              Qt.KeyboardModifier.NoModifier))


def _send(page: FeedbackPage) -> None:
    """Click "Send" and wait for the answer."""
    QTest.mouseClick(page.send, LEFT)
    _wait(lambda: not page.sender.busy, "answer")


def _shown_texts(page: FeedbackPage) -> list[str]:
    return [label.text() for label in page._done.findChildren(QLabel) if label.text()]


def _star(page: FeedbackPage, number: int) -> QPoint:
    return QPoint(3 + (number - 1) * (STAR_PX + STAR_GAP_PX) + STAR_PX // 2, page.stars.height() // 2)


def _chips(page: FeedbackPage) -> list[FileChip]:
    _APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return page.message.findChildren(FileChip)


# ---------------------------------------------------------------------- checks of the entries
@pytest.mark.parametrize("length, expected", [
    (0, "gui.feedback.error.short"), (9, "gui.feedback.error.short"), (10, None),
    (9500, None), (9501, "gui.feedback.error.long")])
def test_message_length_limits(length: int, expected: str | None) -> None:
    """10 to 9500 characters are accepted, one less or more is not."""
    assert mail.problem(_entry("x" * length)) == (expected and (expected, "message"))


@pytest.mark.parametrize("address, valid", [
    ("", True), ("a@b.co", True), ("ad.soyad+etiket@posta.example.com", True),
    ("a@b", False), ("a.b.co", False), ("@b.co", False), ("a@.", False), ("a b@c.de", False), ("a@@b.co", False),
    ("a@b.co\n", False), ("a@b.co\nBcc:x@y.zz", False)])
def test_email_is_optional_but_must_look_valid(address: str, valid: bool) -> None:
    """An empty address is fine; anything else needs name@domain.tld without spaces or line breaks."""
    assert mail.problem(_entry(email=address)) == (None if valid else ("gui.feedback.error.email", "email"))


def test_wrong_entries_are_reported_on_the_page_and_nothing_is_sent(page: FeedbackPage, mailbox) -> None:
    """Too short (spaces do not count), too long and a wrong address: message, focus on the field, nothing sent."""
    page.message.editor.setPlainText("  123456789  \n")
    QTest.mouseClick(page.send, LEFT)
    assert page.error.text() == TR("gui.feedback.error.short", min=10)
    page.message.editor.setPlainText("x" * 9501)
    assert page.error.text() == ""                               # typing removes the old message
    QTest.mouseClick(page.send, LEFT)
    assert "9500" in page.error.text()
    page.message.editor.setPlainText(MESSAGE)
    page.email.setText("yanlis@adres")
    QTest.mouseClick(page.send, LEFT)
    assert page.error.text() == TR("gui.feedback.error.email")
    assert page.focusWidget() is page.email
    QTest.keyClicks(page.email, ".com")
    assert page.error.text() == ""
    _APP.processEvents()
    assert mailbox.messages == [] and page._form.isVisible() and not page.sender.busy


def test_counter_names_the_minimum_only_while_it_is_missed(page: FeedbackPage) -> None:
    """"9 karakter · en az 10", then "10 karakter"."""
    page.message.editor.setPlainText("x" * 9)
    assert page.message.counter.text() == "9 karakter · en az 10"
    page.message.editor.setPlainText("x" * 10)
    assert page.message.counter.text() == "10 karakter"


# ---------------------------------------------------------------------- the message
NASTY = "Şığ öçü İ & 100% +1 = a?b#c {body} {0} %0D%0A \"tırnak\" 😀\nikinci satır\n\n</script>"


def test_line_breaks_in_the_name_become_spaces(page: FeedbackPage) -> None:
    """A pasted name cannot add lines to the message's list of facts."""
    page.name.setText("  Ali\r\nVeli   Can ")
    assert page.entries().name.split() == ["Ali", "Veli", "Can"]
    assert not re.search(r"[\r\n]", page.entries().name)


@pytest.mark.parametrize("t, category, section, rating", [
    (TR, "Hata bildirimi", TR("gui.nav.results"), "4/5 (İyi)"),
    (EN, "Problem report", EN("gui.nav.results"), f"4/5 ({EN('gui.feedback.rating.4')})")])
def test_payload_holds_exactly_what_was_entered(t, category: str, section: str, rating: str, tmp_path: Path) -> None:
    """Text and files arrive unchanged; no folder of the user is named."""
    file = tmp_path / "a ğ.png"
    file.write_bytes(bytes(range(256)))
    data = json.loads(mail.payload(_entry(NASTY, category="bug", section="results", rating=4, name="Ayşe",
                                          email="a@b.co", files=(file,)), t))
    assert data == {"category": category, "section": section, "rating": rating, "message": NASTY, "name": "Ayşe",
                    "email": "a@b.co", "version": __version__,
                    "files": [{"name": "a ğ.png", "type": "image/png",
                               "data": base64.b64encode(bytes(range(256))).decode()}]}
    assert json.loads(mail.payload(_entry(), t))["rating"] == ""


def test_limits_are_the_same_in_the_script_and_no_address_is_public() -> None:
    """The script must accept what the page accepts; the developer's address is in neither."""
    root = Path(mail.__file__).parents[2]
    script = (root / "packaging" / "feedback_service" / "Code.gs").read_text(encoding="utf-8")
    values = {name: eval(value, {}) for name, value in re.findall(r"^var (\w+) = ([\d *]+);", script, re.M)}
    assert values["MAX_TEXT"] == mail.MAX_CHARS and values["MAX_FILES"] == mail.MAX_FILES
    assert values["MAX_FILE_BYTES"] == mail.MAX_FILE_BYTES and values["MAX_TOTAL_BYTES"] == mail.MAX_TOTAL_BYTES
    assert f"length < {mail.MIN_CHARS} ||" in script
    texts = [script, Path(mail.__file__).read_text(encoding="utf-8"), *load_catalog("tr").values(),
             *load_catalog("en").values()]
    assert not [text for text in texts if re.search(r"[\w.]+@(gmail|icloud|hotmail|outlook)\.", text)]


# ---------------------------------------------------------------------- files
def test_at_most_five_files(page: FeedbackPage, tmp_path: Path) -> None:
    """The sixth file is refused with a message; the first five stay, each with its chip."""
    files = [_file(tmp_path, f"{n}.txt") for n in range(6)]
    page.message.add_files(files[:5])
    assert page.error.text() == ""
    page.message.add_files(files[5:])
    assert page.message.files == files[:5] and len(_chips(page)) == 5
    assert page.error.text() == TR("gui.feedback.error.too_many", files=5)
    page.message.add_files(files[:1])                            # already there: nothing to refuse
    assert page.message.files == files[:5] and page.error.text() == ""


def test_ten_megabytes_per_file(page: FeedbackPage, tmp_path: Path) -> None:
    """Exactly 10 MB is accepted, one byte more is not; the other files of the same choice are still added."""
    exact, large, small = (_file(tmp_path, "tam.bin", 10 * MB), _file(tmp_path, "buyuk.bin", 10 * MB + 1),
                           _file(tmp_path, "kucuk.txt"))
    page.message.add_files([exact, large, small])
    assert page.message.files == [exact, small]
    assert page.error.text() == TR("gui.feedback.error.too_big", name="buyuk.bin", size=10)


def test_repeated_and_missing_files(page: FeedbackPage, tmp_path: Path) -> None:
    """A file is attached once; one that has disappeared is reported by name; same name elsewhere is another file."""
    (tmp_path / "x").mkdir()
    first, second = _file(tmp_path, "a.txt"), _file(tmp_path / "x", "a.txt")
    page.message.add_files([first, first, second])
    page.message.add_files([first])
    assert page.message.files == [first, second] and page.error.text() == ""
    page.message.add_files([tmp_path / "yok.txt"])
    assert page.message.files == [first, second]
    assert page.error.text() == TR("gui.feedback.error.unreadable", name="yok.txt")


def test_removing_a_file(page: FeedbackPage, tmp_path: Path) -> None:
    """The × of a chip takes exactly that file off, makes room for another one and keeps the file on disk."""
    files = [_file(tmp_path, f"{n}.txt") for n in range(5)]
    page.message.add_files(files)
    QTest.mouseClick(_chips(page)[1].remove, LEFT)
    assert page.message.files == [files[0], *files[2:]] and len(_chips(page)) == 4 and files[1].exists()
    page.message.add_files([files[1]])
    assert page.message.files[-1] == files[1] and page.error.text() == ""
    for chip in _chips(page):
        chip.remove.click()
    assert page.message.files == [] and _chips(page) == [] and not page.message._chips.isVisible()


def test_file_dialog_adds_files_and_cancel_adds_none(page: FeedbackPage, tmp_path: Path, monkeypatch) -> None:
    """"Add a file" attaches what the dialog returns."""
    from searchingtih.gui.widgets import feedback as parts
    chosen = [str(_file(tmp_path, "a.txt"))]
    monkeypatch.setattr(parts.QFileDialog, "getOpenFileNames", lambda *_: (chosen, ""))
    page.message.attach.click()
    assert page.message.files == [Path(chosen[0])]
    monkeypatch.setattr(parts.QFileDialog, "getOpenFileNames", lambda *_: ([], ""))
    page.message.attach.click()
    assert page.message.files == [Path(chosen[0])] and page.error.text() == ""


def test_broken_picture_gets_the_file_icon(page: FeedbackPage, tmp_path: Path) -> None:
    """A .png that is no picture is attached like any other file."""
    path = _file(tmp_path, "bozuk.png", 50)
    page.message.add_files([path])
    assert page.message.files == [path] and len(_chips(page)) == 1


@pytest.mark.parametrize("size, text", [(0, "0 B"), (1023, "1023 B"), (1024, "1 KB"), (MB, "1.0 MB"),
                                        (10 * MB, "10.0 MB")])
def test_size_text(size: int, text: str) -> None:
    """Sizes change their unit at 1024."""
    assert mail.size_text(EN, size) == text


# ---------------------------------------------------------------------- dropping and pasting
def test_files_dropped_on_the_text_field_are_attached(window: MainWindow, tmp_path: Path) -> None:
    """Dragging a file over the field shows the frame; letting go attaches it and inserts no text."""
    window._go(FEEDBACK_INDEX)
    box, path = window.feedback_page.message, _file(tmp_path, "a.txt")
    data = _urls(path)
    assert _drag(box.editor.viewport(), data).isAccepted() and box._hint.isVisible()
    _drop(box.editor.viewport(), data)
    assert box.files == [path] and box.text() == "" and not box._hint.isVisible()
    assert window.state.datasets == []


def test_folder_dropped_on_the_message_box_goes_to_the_window(window: MainWindow, tmp_path: Path) -> None:
    """A dataset folder is loaded as everywhere else in the window instead of being attached."""
    window._go(FEEDBACK_INDEX)
    folder = tmp_path / "veri"
    folder.mkdir()
    box, data = window.feedback_page.message, _urls(folder)
    _drop(box.editor.viewport(), data)
    assert box.files == [] and not box._hint.isVisible()
    assert [entry.path for entry in window.state.datasets] == [folder.resolve()]


def test_pasting_files_attaches_them(page: FeedbackPage, tmp_path: Path) -> None:
    """Files copied in the file manager become attachments, not text; folders among them are left out."""
    path = _file(tmp_path, "a.txt")
    _paste(page, _urls(path, tmp_path))
    assert page.message.files == [path] and page.message.text() == ""


def test_pasting_a_screenshot_attaches_a_png(page: FeedbackPage) -> None:
    """The picture is saved unchanged under a translated name; two in the same second get two files."""
    for _ in range(2):
        data = QMimeData()
        data.setImageData(_picture())
        _paste(page, data)
    first, second = page.message.files
    assert first != second and first.name.startswith("ekran-goruntusu-") and first.suffix == ".png"
    saved = QImage(str(first))
    assert (saved.width(), saved.height()) == (8, 6) and saved.pixelColor(0, 0) == _picture().pixelColor(0, 0)
    assert page.message.text() == ""


def test_pasting_text_with_a_picture_of_it_pastes_the_text(page: FeedbackPage) -> None:
    """Spreadsheets put both on the clipboard."""
    data = QMimeData()
    data.setText("a\tb")
    data.setImageData(_picture())
    _paste(page, data)
    assert page.message.text() == "a\tb" and page.message.files == [] and not mail.pasted_folder().exists()


def test_pasting_plain_and_rich_text(page: FeedbackPage) -> None:
    """Formatting is dropped, the words stay."""
    data = QMimeData()
    data.setHtml("<b>kalın</b>")
    data.setText("kalın")
    _paste(page, data)
    assert page.message.editor.toPlainText() == "kalın"


def test_screenshot_beyond_the_fifth_file_is_refused_and_not_saved(page: FeedbackPage, tmp_path: Path) -> None:
    """No file is written for a picture that cannot be added."""
    page.message.add_files([_file(tmp_path, f"{n}.txt") for n in range(5)])
    data = QMimeData()
    data.setImageData(_picture())
    _paste(page, data)
    assert len(page.message.files) == 5 and page.error.text() == TR("gui.feedback.error.too_many", files=5)
    assert not mail.pasted_folder().exists()


def test_screenshot_that_cannot_be_saved_is_reported(page: FeedbackPage, tmp_path: Path) -> None:
    """The folder's name is taken by a file: a message instead of an exception."""
    _file(tmp_path, "pasted")
    data = QMimeData()
    data.setImageData(_picture())
    _paste(page, data)
    assert page.message.files == [] and page.error.text() == TR("gui.feedback.error.paste")


def test_only_old_screenshots_are_deleted() -> None:
    """Pictures older than a day are removed and nothing else; one that is in use does not stop the rest."""
    folder = mail.pasted_folder()
    folder.mkdir()
    old, recent, other = (_file(folder, name) for name in ("old.png", "recent.png", "old.txt"))
    now = time.time()
    for path, age in ((old, mail.KEEP_PASTED_S + 60), (recent, mail.KEEP_PASTED_S - 60), (other, 10 * 24 * 3600)):
        os.utime(path, (now - age, now - age))
    mail.clean_pasted()
    assert set(folder.iterdir()) == {recent, other}
    saved = mail.save_pasted(_picture(), "ekran")
    assert saved is not None and saved.is_file()


# ---------------------------------------------------------------------- stars
def test_star_click_and_second_click(page: FeedbackPage) -> None:
    """A click rates, a click on another star changes it, a second click on the same one takes it back."""
    for star, value in ((4, 4), (2, 2), (5, 5), (5, 0), (1, 1)):
        QTest.mouseClick(page.stars, LEFT, pos=_star(page, star))
        assert page.stars.value == page.entries().rating == value
    QTest.mouseClick(page.stars, Qt.MouseButton.RightButton, pos=_star(page, 3))
    assert page.stars.value == 1


def test_star_words_and_accessible_name(page: FeedbackPage) -> None:
    """The words follow the rating and, while the mouse is over the stars, the star below it."""
    page.stars.set_value(4)
    assert page.rating_text.text() == "İyi" and "4/5" in page.stars.accessibleName()
    page.stars._set_hover(1)
    assert page.rating_text.text() == "Çok kötü" and page.stars.value == 4
    page.stars._set_hover(0)
    assert page.rating_text.text() == "İyi"
    page.stars.set_value(0)
    assert page.rating_text.text() == "" and page.stars.accessibleName() == TR("gui.feedback.rating")


def test_star_keyboard(page: FeedbackPage) -> None:
    """Arrows move by one within 0–5, digits 0–5 set the rating, other keys do nothing."""
    right, left = Qt.Key.Key_Right, Qt.Key.Key_Left
    for key, value in ((left, 0), (right, 1), (right, 2), (left, 1), (Qt.Key.Key_5, 5), (right, 5), (Qt.Key.Key_3, 3),
                       (Qt.Key.Key_6, 3), (Qt.Key.Key_A, 3), (Qt.Key.Key_0, 0)):
        QTest.keyClick(page.stars, key)
        assert page.stars.value == value


# ---------------------------------------------------------------------- sending
def test_send_delivers_the_message_and_says_thanks(page: FeedbackPage, tmp_path: Path, mailbox) -> None:
    """One click: the script gets every entry and the file, the page thanks and shows no address."""
    page.categories.button(1).click()
    page.section.setCurrentIndex(mail.SECTIONS.index("results"))
    page.stars.set_value(4)
    page.message.editor.setPlainText(f"  {MESSAGE}\n")
    page.name.setText("Ayşe")
    page.email.setText(" a@b.co ")
    file = _file(tmp_path, "a.txt")
    page.message.add_files([file])
    _send(page)
    expected = Feedback("bug", "results", 4, MESSAGE, "Ayşe", "a@b.co", (file,))
    assert mailbox.messages == [json.loads(mail.payload(expected, TR))]
    assert _shown_texts(page) == [TR("gui.feedback.done.title"), TR("gui.feedback.done.text")]
    assert page._done.isVisible() and not page._form.isVisible()


@pytest.mark.parametrize("answer, status", [
    (b'{"ok":false}', 200), (b"<html>Script error</html>", 200), (b"", 200), (b"true", 200), (b'{"ok":true}', 500)])
def test_no_thanks_without_a_confirmed_delivery(page: FeedbackPage, tmp_path: Path, mailbox, answer: bytes,
                                                status: int) -> None:
    """Refused or broken answers: the form stays with all entries, and a second try works."""
    entries = _fill(page, tmp_path)
    mailbox.answer, mailbox.status = answer, status
    _send(page)
    assert page._form.isVisible() and page.error.text() == TR("gui.feedback.error.send")
    assert page.entries() == entries and page._fields.isEnabled() and page.send.text() == TR("gui.feedback.send")
    mailbox.answer, mailbox.status = b'{"ok":true}', 200
    _send(page)
    assert page._done.isVisible() and len(mailbox.messages) == 2 and mailbox.messages[0] == mailbox.messages[1]


@pytest.mark.parametrize("url", ["", "http://127.0.0.1:9/exec"])
def test_unreachable_mailbox_is_reported(page: FeedbackPage, monkeypatch, url: str) -> None:
    monkeypatch.setattr(mail, "FEEDBACK_URL", url)
    page.message.editor.setPlainText(MESSAGE)
    _send(page)
    assert page.error.text() == TR("gui.feedback.error.send") and page.entries().message == MESSAGE


def test_silent_server_ends_in_an_error(page: FeedbackPage, mailbox, monkeypatch) -> None:
    monkeypatch.setattr(mail, "TIMEOUT_MS", 200)
    mailbox.gate.clear()
    page.message.editor.setPlainText(MESSAGE)
    _send(page)
    assert page.error.text() == TR("gui.feedback.error.send")


def test_file_deleted_before_sending_is_named(page: FeedbackPage, tmp_path: Path, mailbox) -> None:
    file = _file(tmp_path, "a.txt")
    page.message.editor.setPlainText(MESSAGE)
    page.message.add_files([file])
    file.unlink()
    QTest.mouseClick(page.send, LEFT)
    assert page.error.text() == TR("gui.feedback.error.unreadable", name="a.txt")
    assert mailbox.messages == [] and not page.sender.busy and page._fields.isEnabled()


def test_all_files_together_stay_below_the_mail_limit(page: FeedbackPage, tmp_path: Path) -> None:
    """17 MB in total; removing a file makes room again."""
    first = _file(tmp_path, "a.bin", 10 * MB)
    page.message.add_files([first, _file(tmp_path, "b.bin", 7 * MB)])
    assert page.error.text() == ""
    small = _file(tmp_path, "c.txt", 1)
    page.message.add_files([small])
    assert page.error.text() == TR("gui.feedback.error.too_much", name="c.txt", size=17)
    assert len(page.message.files) == 2
    _chips(page)[0].remove.click()
    page.message.add_files([small])
    assert [path.name for path in page.message.files] == ["b.bin", "c.txt"]
    page.message.clear()
    page.message.add_files([first])
    assert page.message.files == [first]


def test_entries_rest_while_the_message_is_on_its_way(page: FeedbackPage, mailbox) -> None:
    """A second click sends nothing more, and what is being sent cannot be changed."""
    mailbox.gate.clear()
    page.message.editor.setPlainText(MESSAGE)
    QTest.mouseClick(page.send, LEFT)
    assert page.sender.busy and page.send.text() == TR("gui.feedback.sending") and not page._fields.isEnabled()
    QTest.mouseClick(page.send, LEFT)
    _wait(lambda: bool(mailbox.messages), "message")
    mailbox.gate.set()
    _wait(lambda: not page.sender.busy, "answer")
    QTest.qWait(50)
    assert len(mailbox.messages) == 1 and page._done.isVisible() and page._fields.isEnabled()
    assert page.send.text() == TR("gui.feedback.send")


def test_whole_way_with_animations(page: FeedbackPage, tmp_path: Path, mailbox) -> None:
    """Shaking field, popping stars, flying plane and check mark: all are drawn, end, and leave the page in order."""
    set_reduced_motion(False)
    home = page.message.pos()
    for _ in range(2):                                            # the second one starts while the first runs
        QTest.mouseClick(page.send, LEFT)
        QTest.qWait(60)
    _wait(lambda: page.message._shake.state() == page.message._shake.State.Stopped, "end of the shaking")
    assert page.message.pos() == home
    QTest.mouseClick(page.stars, LEFT, pos=_star(page, 5))
    page.message.editor.setPlainText(MESSAGE)
    page.message.add_files([_file(tmp_path, "a.txt")])
    _send(page)
    QTest.qWait(1000)
    assert len(mailbox.messages) == 1 and page._done.isVisible()
    _wait(lambda: page._done.graphicsEffect() is None, "end of the fade")


def _fill(page: FeedbackPage, folder: Path) -> Feedback:
    """Enter something everywhere."""
    page.categories.button(2).click()
    page.section.setCurrentIndex(3)
    page.stars.set_value(5)
    page.message.editor.setPlainText("İlk satır\nikinci satır")
    page.name.setText("Ayşe")
    page.email.setText("a@b.co")
    page.message.add_files([_file(folder, "a.txt"), _file(folder, "b.txt")])
    entries = page.entries()
    assert (entries.category, entries.section, entries.rating, len(entries.files)) == ("like", "validation", 5, 2)
    return entries


def test_new_feedback_keeps_only_the_sender(page: FeedbackPage, tmp_path: Path, mailbox) -> None:
    """"Send new feedback" shows an empty form, name and e-mail excepted."""
    _fill(page, tmp_path)
    _send(page)
    page.again.click()
    assert page._form.isVisible() and not page._done.isVisible()
    assert page.entries() == Feedback("idea", "general", 0, "", "Ayşe", "a@b.co")
    assert _chips(page) == [] and page.error.text() == "" and page.rating_text.text() == ""
    assert page.message.counter.text() == "0 karakter · en az 10"


# ---------------------------------------------------------------------- in the main window
def _change_theme(window: MainWindow) -> None:
    window._set_theme("light" if window.palette_ == DARK_UI else "dark")
    _APP.processEvents()                                          # the new widgets are shown


def _change_language(window: MainWindow) -> None:
    window._change_look(lambda: window.state.set_language("en"))
    _APP.processEvents()


@pytest.mark.parametrize("change", [_change_theme, _change_language])
def test_entries_survive_a_new_look(window: MainWindow, tmp_path: Path, change) -> None:
    """The rebuilt page shows the same entries, files and page; the work buttons stay hidden."""
    window._go(FEEDBACK_INDEX)
    old = window.feedback_page
    entries = _fill(old, tmp_path)
    change(window)
    page = window.feedback_page
    assert page is not old and page.entries() == entries and len(_chips(page)) == 2
    assert page._form.isVisible() and page.error.text() == ""
    assert window.pages.currentIndex() == FEEDBACK_INDEX and window.feedback_button.isChecked()
    assert not any(button.isVisible() for button in window._work_buttons)
    assert window.nav.group.checkedButton() is None


@pytest.mark.parametrize("change", [_change_theme, _change_language])
def test_thanks_survive_a_new_look(window: MainWindow, tmp_path: Path, mailbox, change) -> None:
    """The last screen stays (in the new language) and nothing is sent again."""
    window._go(FEEDBACK_INDEX)
    _fill(window.feedback_page, tmp_path)
    _send(window.feedback_page)
    change(window)
    page = window.feedback_page
    assert page._done.isVisible() and not page._form.isVisible()
    assert window.t("gui.feedback.done.title") in _shown_texts(page) and len(mailbox.messages) == 1


def test_work_buttons_and_tab_highlight(window: MainWindow) -> None:
    """Load and report are hidden on this page only; the tab highlight goes and comes back."""
    work = [button.text() for button in window._work_buttons]
    assert work == [TR("gui.top.load"), TR("gui.top.report")]
    window._go(NAV_INDEX["results"])
    assert all(button.isVisible() for button in window._work_buttons) and not window.feedback_button.isChecked()
    for _ in range(2):                                            # a second click must not switch the button off
        QTest.mouseClick(window.feedback_button, LEFT)
        assert window.pages.currentWidget().widget() is window.feedback_page and window.feedback_button.isChecked()
        assert not any(button.isVisible() for button in window._work_buttons)
        assert window.nav.group.checkedButton() is None and not window.nav.indicator.isVisible()
        assert window.settings_button.isVisible() and window.theme_switch.isVisible()
    window.resize(window.width() - 200, window.height())          # the highlight follows resizes: not here
    _APP.processEvents()
    assert not window.nav.indicator.isVisible()
    tab = window.nav.button(NAV_INDEX["basic"])
    QTest.mouseClick(tab, LEFT)
    _APP.processEvents()
    assert window.pages.currentIndex() == NAV_INDEX["basic"] and tab.isChecked()
    assert window.nav.indicator.isVisible() and window.nav.indicator.geometry() == tab.geometry()
    assert all(button.isVisible() for button in window._work_buttons) and not window.feedback_button.isChecked()


def test_shortcut_ctrl_8(window: MainWindow, monkeypatch) -> None:
    """Ctrl+8 opens the page and types nothing in its text field, Ctrl+1 leaves it; ignored below the overlay."""
    window.activateWindow()
    _wait(window.isActiveWindow, "active window")
    ctrl = Qt.KeyboardModifier.ControlModifier
    QTest.keyClick(window, Qt.Key.Key_8, ctrl)
    assert window.pages.currentIndex() == FEEDBACK_INDEX == len(NAV) == 7
    editor = window.feedback_page.message.editor
    editor.setFocus()
    QTest.keyClick(editor, Qt.Key.Key_8, ctrl)
    assert window.pages.currentIndex() == FEEDBACK_INDEX and editor.toPlainText() == ""
    QTest.keyClick(editor, Qt.Key.Key_1, ctrl)
    assert window.pages.currentIndex() == 0
    with monkeypatch.context() as patch:
        patch.setattr(type(window.overlay), "mode", property(lambda self: "running"))
        QTest.keyClick(window, Qt.Key.Key_8, ctrl)
        assert window.pages.currentIndex() == 0
    assert "Ctrl+8" in window.feedback_button.toolTip()


def test_entries_survive_loading_a_settings_file(window: MainWindow, tmp_path: Path, monkeypatch) -> None:
    """Loading analysis settings on another page rebuilds the interface: the unsent message must not be lost."""
    entries = _fill(window.feedback_page, tmp_path)
    settings = tmp_path / "ayarlar.json"
    save_config(window.state.config, settings)
    monkeypatch.setattr(dashboard.QFileDialog, "getOpenFileName", lambda *_: (str(settings), ""))
    window.dashboard._load_file()
    assert window.feedback_page.entries() == entries


@pytest.mark.parametrize("ok", [True, False])
def test_new_look_while_sending(window: MainWindow, tmp_path: Path, mailbox, ok: bool) -> None:
    """The rebuilt page waits for the same message and shows how it ended."""
    mailbox.gate.clear()
    mailbox.answer = json.dumps({"ok": ok}).encode()
    window._go(FEEDBACK_INDEX)
    entries = _fill(window.feedback_page, tmp_path)
    QTest.mouseClick(window.feedback_page.send, LEFT)
    _change_theme(window)
    page = window.feedback_page
    assert page.send.text() == TR("gui.feedback.sending") and not page._fields.isEnabled()
    mailbox.gate.set()
    _wait(lambda: not page.sender.busy, "answer")
    assert page._done.isVisible() is ok and len(mailbox.messages) == 1
    assert page.error.text() == ("" if ok else TR("gui.feedback.error.send")) and page.entries() == entries


def test_closing_waits_for_the_message(window: MainWindow, mailbox) -> None:
    mailbox.gate.clear()
    window._go(FEEDBACK_INDEX)
    window.feedback_page.message.editor.setPlainText(MESSAGE)
    QTest.mouseClick(window.feedback_page.send, LEFT)
    threading.Timer(0.3, mailbox.gate.set).start()
    assert window.close()
    assert not window.isVisible() and not window.feedback_sender.busy and len(mailbox.messages) == 1


@pytest.mark.parametrize("silent", [True, False])
def test_closing_brings_an_unsent_message_back(window: MainWindow, tmp_path: Path, mailbox, monkeypatch,
                                               silent: bool) -> None:
    """Refused, or no answer in time: the window returns with the text; closing again ends the application."""
    monkeypatch.setattr(mail, "CLOSE_WAIT_MS", 150)
    mailbox.answer = b'{"ok":false}'
    entries = _fill(window.feedback_page, tmp_path)
    if silent:
        mailbox.gate.clear()
    window.feedback_page._send()
    assert not window.close() and window.isVisible() and window.pages.currentIndex() == FEEDBACK_INDEX
    page = window.feedback_page
    assert page.entries() == entries and page.error.text() == TR("gui.feedback.error.send")
    assert not page.sender.busy and page._fields.isEnabled()
    assert window.close() and not window.isVisible()


# ---------------------------------------------------------------------- texts
def _used_keys() -> set[str]:
    """Every literal text key in the three feedback modules, and those built from lists."""
    root = Path(mail.__file__).parent
    keys = {"gui.top.feedback", "gui.top.settings"}
    for path in (root / "feedback.py", root / "pages" / "feedback_page.py", root / "widgets" / "feedback.py"):
        keys |= {node.value for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                 if isinstance(node, ast.Constant) and isinstance(node.value, str)
                 and re.fullmatch(r"gui\.[a-z_.0-9]*[a-z0-9]", node.value)}
    keys |= {f"gui.feedback.category.{name}" for name in mail.CATEGORIES}
    keys |= {mail.section_key(name) for name in mail.SECTIONS}
    keys |= {f"gui.feedback.rating.{n}" for n in range(1, 6)}
    keys |= {f"gui.feedback.tip.{name}{end}" for name, _ in TIPS for end in ("", ".text")}
    return keys


def test_every_text_exists_in_both_languages() -> None:
    """Used keys exist in tr and en, with the same placeholders; no text of the page is left unused."""
    turkish, english, used = load_catalog("tr"), load_catalog("en"), _used_keys()
    assert len(used) > 50
    assert sorted(used - set(turkish)) == [] and sorted(used - set(english)) == []

    def names(template: str) -> set[str]:
        return {name for _, name, _, _ in string.Formatter().parse(template) if name}

    page_keys = {key for catalog in (turkish, english) for key in catalog if key.startswith("gui.feedback.")}
    for key in page_keys | used:
        assert turkish[key].strip() and english[key].strip()
        assert names(turkish[key]) == names(english[key]), key
    assert sorted(page_keys - used) == []


@pytest.mark.parametrize("t, palette", [(TR, DARK_UI), (EN, LIGHT_UI)])
def test_no_raw_key_or_placeholder_is_shown(t, palette, tmp_path: Path, caplog, mailbox) -> None:
    """Form and last screen show finished texts, and no translation is reported as missing."""
    sender = FeedbackSender()
    page = FeedbackPage(t, palette, sender)
    page.show()
    _fill(page, tmp_path)
    _send(page)
    texts = [w.text() for w in page.findChildren(QLabel) + page.findChildren(QPushButton)]
    assert not [text for text in texts if "gui." in text or re.search(r"[{}]", text)]
    assert not [record for record in caplog.records if "translation key" in record.message
                or "placeholders" in record.message]
    page.close()


# ---------------------------------------------------------------------- found by the reviews
def test_space_pressed_twice_sends_one_message_and_nothing_else(window: MainWindow, mailbox, monkeypatch) -> None:
    """The second press must not reach another button, neither while sending nor on the last screen."""
    monkeypatch.setattr(window, "load_dataset", lambda *_: pytest.fail("another button was pressed"))
    window._go(FEEDBACK_INDEX)
    window.activateWindow()
    _wait(window.isActiveWindow, "active window")
    page = window.feedback_page
    page.message.editor.setPlainText(MESSAGE)
    page.send.setFocus()
    for _ in range(2):
        QTest.keyClick(window.focusWidget(), Qt.Key.Key_Space)
    _wait(lambda: not page.sender.busy, "answer")
    assert window.focusWidget() is window.pages.currentWidget()
    QTest.keyClick(window.focusWidget(), Qt.Key.Key_Space)
    assert len(mailbox.messages) == 1 and page._done.isVisible()


@pytest.mark.parametrize("ok", [True, False])
def test_answer_that_comes_later_leaves_the_other_page_alone(window: MainWindow, mailbox, ok: bool) -> None:
    mailbox.gate.clear()
    mailbox.answer = json.dumps({"ok": ok}).encode()
    window._go(FEEDBACK_INDEX)
    page = window.feedback_page
    page.message.editor.setPlainText(MESSAGE)
    QTest.mouseClick(page.send, LEFT)
    window._go(NAV_INDEX["basic"])
    mailbox.gate.set()
    _wait(lambda: not page.sender.busy, "answer")
    focus = window.focusWidget()
    assert window.pages.currentIndex() == NAV_INDEX["basic"] and (focus is None or not page.isAncestorOf(focus))
    assert page._done.isVisibleTo(page) is ok
    assert window.toast.label.text() == TR("gui.status.feedback_sent" if ok else "gui.status.feedback_failed")


def test_last_screen_starts_at_its_top(window: MainWindow, mailbox) -> None:
    window.resize(1136, 600)
    window._go(FEEDBACK_INDEX)
    page, bar = window.feedback_page, window.pages.currentWidget().verticalScrollBar()
    page.message.editor.setPlainText(MESSAGE)
    _APP.processEvents()
    bar.setValue(bar.maximum())
    assert bar.value() > 0
    _send(page)
    _APP.processEvents()
    assert bar.value() == 0


def test_tab_goes_from_the_text_to_the_files(page: FeedbackPage, tmp_path: Path) -> None:
    page.message.add_files([_file(tmp_path, "a.txt"), _file(tmp_path, "b.txt")])
    _APP.processEvents()                                         # the files appear
    page.message.editor.setFocus()
    order = []
    for _ in range(3):
        QTest.keyClick(page.window().focusWidget(), Qt.Key.Key_Tab)
        order.append(page.window().focusWidget())
    assert order == [*(chip.remove for chip in _chips(page)), page.message.attach]


def test_double_click_rates_and_a_removed_rating_shows_at_once(page: FeedbackPage) -> None:
    QTest.mouseClick(page.stars, LEFT, pos=_star(page, 2))       # Qt: press, release, double click, release
    QTest.mouseDClick(page.stars, LEFT, pos=_star(page, 2))
    assert page.stars.value == 2
    page.stars._set_hover(2)
    QTest.mouseClick(page.stars, LEFT, pos=_star(page, 2))
    assert page.stars.value == 0 and page.rating_text.text() == ""


def test_preview_opens_only_what_the_name_promises(tmp_path: Path) -> None:
    """An SVG named .png could load other files; a picture one pixel wide would need gigabytes."""
    svg = tmp_path / "a.png"
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"><rect width="9" height="9"/></svg>')
    line, good = tmp_path / "line.png", tmp_path / "good.png"
    assert QImage(1, 3000, QImage.Format.Format_RGB32).save(str(line)) and _picture().save(str(good))
    assert feedback_widgets._picture(svg, 1.0) is None and feedback_widgets._picture(line, 1.0) is None
    assert feedback_widgets._picture(good, 1.0).width() == feedback_widgets.THUMB_PX


def test_network_paths_are_not_touched_while_dragging(monkeypatch) -> None:
    monkeypatch.setattr(Path, "is_file", lambda self: pytest.fail("the network was asked"))
    data = QMimeData()
    data.setUrls([QUrl("file://server/share/a.png"), QUrl.fromLocalFile("//server/share/b.png")])
    assert feedback_widgets.local_files(data) == []


def test_folder_dropped_together_with_a_file_is_reported(page: FeedbackPage, tmp_path: Path) -> None:
    folder, file = tmp_path / "set", _file(tmp_path, "a.txt")
    folder.mkdir()
    _drop(page.message, _urls(folder, file))
    assert page.message.files == [file] and page.error.text() == TR("gui.feedback.error.folder")


def test_error_and_cursor_survive_a_new_look(window: MainWindow) -> None:
    window._go(FEEDBACK_INDEX)
    page = window.feedback_page
    page.message.editor.setPlainText("kısa")
    cursor = page.message.editor.textCursor()
    cursor.setPosition(2)
    page.message.editor.setTextCursor(cursor)
    QTest.mouseClick(page.send, LEFT)
    _change_language(window)
    page = window.feedback_page
    assert page.error.text() == EN("gui.feedback.error.short", min=mail.MIN_CHARS)
    assert page.message.editor.textCursor().position() == 2


# ---------------------------------------------------------------------- the script itself (Google's services replaced)
_GOOGLE = """
var sent = [], logged = 0, counts = {};
var console = { error: function () { logged++; } };
var Session = { getEffectiveUser: function () { return { getEmail: function () { return 'owner@example.com'; } }; } };
var MailApp = { sendEmail: function (mail) { sent.push(mail); } };
var LockService = { getScriptLock: function () { return { waitLock: function () {}, releaseLock: function () {} }; } };
var PropertiesService = { getScriptProperties: function () { return {
  getProperty: function (key) { return counts[key] || null; },
  setProperty: function (key, value) { counts[key] = value; } }; } };
var Utilities = { base64Decode: function (text) { return { length: Math.floor(text.length * 3 / 4) }; },
                  newBlob: function (bytes, type, name) { return { size: bytes.length, type: type, name: name }; } };
var ContentService = { MimeType: { JSON: 'json' }, createTextOutput: function (text) {
  return { text: text, setMimeType: function () { return this; } }; } };
function run(body) { return doPost({ postData: { contents: body } }).text; }
"""


@pytest.fixture
def script() -> Iterator[Callable[[str], str]]:
    """Runs an expression next to Code.gs."""
    qml = pytest.importorskip("PySide6.QtQml")
    engine = qml.QJSEngine()
    code = (Path(mail.__file__).parents[2] / "packaging" / "feedback_service" / "Code.gs").read_text(encoding="utf-8")
    for part in (_GOOGLE, code):
        assert not engine.evaluate(part).isError()

    def run(expression: str) -> str:
        result = engine.evaluate(expression)
        assert not result.isError(), result.toString()
        return result.toString()
    yield run


def _post(run: Callable[[str], str], body: bytes | str) -> bool:
    text = body if isinstance(body, str) else body.decode()
    return json.loads(run(f"run({json.dumps(text)})"))["ok"]


def test_script_mails_the_message_to_its_owner(script, tmp_path: Path) -> None:
    """The page's own message becomes one e-mail; "Reply" goes to the user."""
    entry = _entry(NASTY, category="bug", section="results", rating=4, name="Ayşe", email="a@b.co",
                   files=(_file(tmp_path, "a.png", 300),))
    assert _post(script, mail.payload(entry, TR))
    (sent,) = json.loads(script("JSON.stringify(sent)"))
    assert sent["to"] == "owner@example.com" and sent["replyTo"] == "a@b.co"
    assert sent["subject"] == f"Searchingtih: Hata bildirimi · {TR('gui.nav.results')}"
    assert sent["body"].startswith(NASTY + "\n\n—\nKonu: Hata bildirimi\n") and "Ad: Ayşe\nE-posta: a@b.co" in sent["body"]
    assert sent["attachments"] == [{"size": 300, "type": "image/png", "name": "a.png"}]


def test_script_refuses_what_the_page_would_never_send(script) -> None:
    good = json.loads(mail.payload(_entry(), TR))
    file = {"name": "a", "type": "text/plain", "data": "AAAA"}
    for change in ({"message": "kısa"}, {"message": "x" * (mail.MAX_CHARS + 1)}, {"files": [file] * 6}):
        assert not _post(script, json.dumps({**good, **change}))
    assert not _post(script, "not json") and not _post(script, "null")
    assert script("sent.length") == "0"


def test_script_allows_no_extra_recipients_or_lines(script) -> None:
    data = {**json.loads(mail.payload(_entry(), TR)), "to": "x@y.zz", "cc": "x@y.zz", "bcc": "x@y.zz",
            "category": "Boo\r\nBcc: x@y.zz", "email": "a@b.co,x@y.zz"}
    assert _post(script, json.dumps(data))
    (sent,) = json.loads(script("JSON.stringify(sent)"))
    assert sent["to"] == "owner@example.com" and not {"cc", "bcc", "replyTo"} & set(sent)
    assert "\n" not in sent["subject"] and "\r" not in sent["subject"]


def test_script_stops_a_flood(script) -> None:
    """30 messages an hour, 60 a day; refused ones do not count."""
    script("var now = 1800000000000; Date.now = function () { return now; }")
    body, refused = mail.payload(_entry(), TR), json.dumps({"message": "kısa"})
    assert not any(_post(script, refused) for _ in range(40))
    for hour, passed in enumerate([30, 30, 0]):
        script(f"now = 1800000000000 + {hour} * 3600000")
        assert sum(_post(script, body) for _ in range(35)) == passed
    script("now += 24 * 3600000")
    assert _post(script, body)


def test_mailbox_address_is_googles() -> None:
    """Read from the source: the tests themselves run without an address."""
    (url,) = re.findall(r'^FEEDBACK_URL = "(.*)"$', Path(mail.__file__).read_text(encoding="utf-8"), re.M)
    assert url == "" or re.fullmatch(r"https://script\.google\.com/macros/s/[\w-]+/exec", url)


def test_file_that_grew_after_attaching_is_named(page: FeedbackPage, tmp_path: Path, mailbox) -> None:
    file = _file(tmp_path, "a.log")
    page.message.editor.setPlainText(MESSAGE)
    page.message.add_files([file])
    _file(tmp_path, "a.log", 10 * MB + 1)
    QTest.mouseClick(page.send, LEFT)
    assert page.error.text() == TR("gui.feedback.error.too_big", name="a.log", size=10) and mailbox.messages == []


# ---------------------------------------------------------------------- page and script together
def test_pasted_screenshot_and_other_files_arrive_in_order(page: FeedbackPage, tmp_path: Path, mailbox) -> None:
    """Every attached file is sent, byte for byte; the pasted picture arrives as a PNG that can be opened."""
    first, last = tmp_path / "a.txt", tmp_path / "b.bin"
    first.write_bytes(b"bir")
    last.write_bytes(b"\x00\xff")
    page.message.editor.setPlainText(MESSAGE)
    page.message.add_files([first])
    data = QMimeData()
    data.setImageData(_picture())
    _paste(page, data)
    page.message.add_files([last])
    _send(page)
    (message,) = mailbox.messages
    text, picture, binary = message["files"]
    assert [base64.b64decode(file["data"]) for file in (text, binary)] == [b"bir", b"\x00\xff"]
    assert picture["name"].startswith("ekran-goruntusu-") and picture["type"] == "image/png"
    arrived = QImage.fromData(base64.b64decode(picture["data"]), "PNG")
    assert (arrived.width(), arrived.height()) == (8, 6)


def test_file_dropped_while_sending_is_refused(window: MainWindow, tmp_path: Path, mailbox) -> None:
    """It would look attached although the message left without it; after a failure dropping works again."""
    mailbox.gate.clear()
    mailbox.answer = b'{"ok":false}'
    window._go(FEEDBACK_INDEX)
    page = window.feedback_page
    entries, late = _fill(page, tmp_path), _urls(_file(tmp_path, "late.txt"))
    QTest.mouseClick(page.send, LEFT)
    target = page.message.editor.viewport()
    assert not _drag(target, late).isAccepted() and not page.message._hint.isVisible()
    assert page.entries() == entries
    mailbox.gate.set()
    _wait(lambda: not page.sender.busy, "answer")
    _drop(target, late)
    assert [path.name for path in page.message.files] == ["a.txt", "b.txt", "late.txt"]


@pytest.mark.parametrize("message", ["x" * mail.MAX_CHARS, "x" * (mail.MAX_CHARS - 1) + "😀"])
def test_script_accepts_the_longest_message_of_the_page(script, message: str) -> None:
    """Python counts an emoji as one character, JavaScript as two: what the page lets through must be mailed."""
    entry = _entry(message)
    assert mail.problem(entry) is None
    assert _post(script, mail.payload(entry, TR))
    assert json.loads(script("JSON.stringify(sent[0].body)")).startswith(message + "\n\n—\n")


def test_script_checks_the_size_of_each_file_and_of_all(script, tmp_path: Path) -> None:
    """Limits lowered to 6 and 9 bytes: exactly at the limit passes, above it nothing is mailed."""
    script("MAX_FILE_BYTES = 6; MAX_TOTAL_BYTES = 9")
    for number, (sizes, passes) in enumerate([((6, 3), True), ((9,), False), ((6, 6), False)]):
        files = tuple(_file(tmp_path, f"{number}-{n}.bin", size) for n, size in enumerate(sizes))
        assert _post(script, mail.payload(_entry(files=files), TR)) is passes, sizes
    (sent,) = json.loads(script("JSON.stringify(sent)"))
    assert [(file["name"], file["size"]) for file in sent["attachments"]] == [("0-0.bin", 6), ("0-1.bin", 3)]


def test_file_that_disappeared_is_named_after_a_new_look(window: MainWindow, tmp_path: Path) -> None:
    """The rebuilt page cannot attach it again and must say so instead of dropping it silently."""
    window._go(FEEDBACK_INDEX)
    _fill(window.feedback_page, tmp_path)
    (tmp_path / "a.txt").unlink()
    _change_theme(window)
    page = window.feedback_page
    assert [path.name for path in page.message.files] == ["b.txt"]
    assert page.error.text() == TR("gui.feedback.error.unreadable", name="a.txt")


def test_file_deleted_while_sending_is_no_error(window: MainWindow, tmp_path: Path, mailbox) -> None:
    """Its content is already on the way: a new look must not show an error above "Sending"."""
    mailbox.gate.clear()
    _fill(window.feedback_page, tmp_path)
    window.feedback_page._send()
    (tmp_path / "a.txt").unlink()
    _change_theme(window)
    assert window.feedback_page.error.text() == ""
    mailbox.gate.set()
    _wait(lambda: not window.feedback_sender.busy, "answer")
    assert window.feedback_page._done.isVisibleTo(window.feedback_page)


def test_https_is_available() -> None:
    """Qt finds a TLS library on this system (OpenSSL on Linux, Schannel on Windows)."""
    from PySide6.QtNetwork import QSslSocket
    assert QSslSocket.supportsSsl(), QSslSocket.availableBackends()
