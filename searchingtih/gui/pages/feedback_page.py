"""Feedback page (docs/GORUS_ONERILER.md): what the user writes goes straight to the developer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (QBoxLayout, QButtonGroup, QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QVBoxLayout, QWidget)

from searchingtih.gui import feedback as mail
from searchingtih.gui.feedback import CATEGORIES, SECTIONS, Feedback, FeedbackSender
from searchingtih.gui.theme import UiPalette
from searchingtih.gui.widgets.animation import fade_in
from searchingtih.gui.widgets.common import panel
from searchingtih.gui.widgets.feedback import DoneMark, FlowLayout, MessageBox, SendButton, StarRating, shake
from searchingtih.gui.widgets.icons import icon
from searchingtih.gui.widgets.wheel_guard import enclosing_scroll_area

Translate = Callable[..., str]
#: Page width below which the notes move under the form (px).
TWO_COLUMNS_PX = 900
TIPS = (("read", "mail"), ("private", "lock"), ("sender", "person"), ("good", "check"))


def _text(text: str, name: str, center: bool = False) -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(True)
    if center:
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label


class FeedbackPage(QWidget):
    """Form on the left, how the feedback is used on the right; thanks once the message has arrived."""

    def __init__(self, t: Translate, palette: UiPalette, sender: FeedbackSender) -> None:
        super().__init__()
        self.t, self.palette_, self.sender = t, palette, sender
        sender.finished.connect(self._on_sent)
        self._problem: tuple[str, dict[str, Any]] = ("", {})
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 4, 24, 20)
        layout.setSpacing(14)
        self._hero = QWidget()
        hero = QVBoxLayout(self._hero)
        hero.setContentsMargins(0, 0, 0, 0)
        hero.setSpacing(4)
        hero.addWidget(_text(t("gui.feedback.title"), "welcomeTitle"))
        hero.addWidget(_text(t("gui.feedback.intro"), "welcomeText"))
        layout.addWidget(self._hero)
        self._columns = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self._columns.setSpacing(14)
        self._main, main, _ = panel()
        self._form = self._build_form()
        self._done = self._build_done()
        self._done.hide()
        main.addWidget(self._form)
        main.addWidget(self._done)
        self._notes = self._build_notes()
        self._columns.addWidget(self._main, 3, Qt.AlignmentFlag.AlignTop)
        self._columns.addWidget(self._notes, 2, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(self._columns)
        layout.addStretch(1)

    def parts(self) -> list[QWidget]:
        """Parts that appear one after the other."""
        return [self._hero, self._main, self._notes]

    # ------------------------------------------------------------------ building
    def _build_form(self) -> QWidget:
        t, palette = self.t, self.palette_
        form = QWidget()
        outer = QVBoxLayout(form)
        outer.setContentsMargins(2, 4, 2, 2)
        outer.setSpacing(8)
        self._fields = QWidget()                      # everything that rests while the message is on its way
        layout = QVBoxLayout(self._fields)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        def heading(key: str, field: QWidget | None = None, above: int = 10) -> QLabel:
            label = QLabel(t(key))
            label.setObjectName("fieldLabel")
            if field is not None:
                label.setBuddy(field)
                field.setAccessibleName(t(key))
            if above:
                layout.addSpacing(above)
            return label

        layout.addWidget(heading("gui.feedback.category", above=0))
        chips = QWidget()
        flow = FlowLayout()
        chips.setLayout(flow)
        self.categories = QButtonGroup(self)
        for index, category in enumerate(CATEGORIES):
            chip = QPushButton(icon(category, palette.muted, palette.accent_ink, gap=4),
                               t(f"gui.feedback.category.{category}"))
            chip.setIconSize(QSize(22, 18))
            chip.setObjectName("chip")
            chip.setCheckable(True)
            chip.setChecked(index == 0)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            self.categories.addButton(chip, index)
            flow.addWidget(chip)
        layout.addWidget(chips)

        self.section = QComboBox()
        self.section.setMinimumHeight(40)
        for section in SECTIONS:
            self.section.addItem(t(mail.section_key(section)), section)
        layout.addWidget(heading("gui.feedback.section", self.section))
        layout.addWidget(self.section)

        self.stars = StarRating(palette, t("gui.feedback.rating"), [t(f"gui.feedback.rating.{n}") for n in range(1, 6)])
        layout.addWidget(heading("gui.feedback.rating"))
        rating = QHBoxLayout()
        self.rating_text = QLabel()
        self.rating_text.setObjectName("ratingText")
        self.stars.changed.connect(lambda: self.rating_text.setText(self.stars.text()))
        rating.addWidget(self.stars)
        rating.addWidget(self.rating_text, 1)
        layout.addLayout(rating)

        self.message = MessageBox(palette, t)
        self.message.changed.connect(lambda: self._error())
        self.message.refused.connect(lambda key, params: self._error(key, **params))
        layout.addWidget(heading("gui.feedback.message"))
        layout.addWidget(self.message)

        self.name, self.email = QLineEdit(), QLineEdit()
        self.name.setMaxLength(60)
        self.email.setMaxLength(80)
        self.email.setPlaceholderText(t("gui.feedback.email_hint"))
        self.email.textEdited.connect(lambda: self._error())
        layout.addSpacing(10)
        row = QHBoxLayout()
        row.setSpacing(12)
        for key, field in (("gui.feedback.name", self.name), ("gui.feedback.email", self.email)):
            field.setMinimumHeight(40)
            column = QVBoxLayout()
            column.addWidget(heading(key, field, above=0))
            column.addWidget(field)
            row.addLayout(column, 1)
        layout.addLayout(row)

        self.error = _text("", "formError")
        self.error.setTextFormat(Qt.TextFormat.PlainText)            # file names appear in it
        self.error.setMinimumHeight(20)
        self.send = SendButton(palette, t("gui.feedback.send"))
        self.send.clicked.connect(self._send)
        for widget in (self._fields, self.error, self.send):
            outer.addWidget(widget)
        return form

    def _build_done(self) -> QWidget:
        """Thanks, shown once the message has arrived."""
        done = QWidget()
        layout = QVBoxLayout(done)
        layout.setContentsMargins(10, 24, 10, 34)
        self.mark = DoneMark(self.palette_)
        self.again = QPushButton(self.t("gui.feedback.done.again"))
        self.again.setCursor(Qt.CursorShape.PointingHandCursor)
        self.again.clicked.connect(self._again)
        layout.addWidget(self.mark, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(_text(self.t("gui.feedback.done.title"), "settingsHeading", True))
        layout.addWidget(_text(self.t("gui.feedback.done.text"), "welcomeText", True))
        layout.addSpacing(12)
        layout.addWidget(self.again, 0, Qt.AlignmentFlag.AlignHCenter)
        return done

    def _build_notes(self) -> QFrame:
        frame, layout, _ = panel(self.t("gui.feedback.tips"))
        layout.setSpacing(12)
        for key, picture in TIPS:
            row = QHBoxLayout()
            row.setSpacing(12)
            badge = QLabel()
            badge.setObjectName("tipIcon")
            badge.setFixedSize(38, 38)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setPixmap(icon(picture, self.palette_.accent_text).pixmap(20, 20))
            texts = QVBoxLayout()
            texts.setSpacing(2)
            texts.addWidget(_text(self.t(f"gui.feedback.tip.{key}"), "barValue"))
            texts.addWidget(_text(self.t(f"gui.feedback.tip.{key}.text"), "muted"))
            row.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
            row.addLayout(texts, 1)
            layout.addLayout(row)
        return frame

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._columns.setDirection(QBoxLayout.Direction.LeftToRight if event.size().width() >= TWO_COLUMNS_PX
                                   else QBoxLayout.Direction.TopToBottom)

    # ------------------------------------------------------------------ sending
    def _error(self, key: str = "", **params: Any) -> None:
        """Show the text ``key`` above the button (none: remove it)."""
        self._problem = (key, params)
        self.error.setText(self.t(key, **params) if key else "")

    def _reveal(self, field: QWidget) -> None:
        area = enclosing_scroll_area(self)
        if area is not None:
            area.ensureWidgetVisible(field)

    def entries(self) -> Feedback:
        return Feedback(CATEGORIES[self.categories.checkedId()], self.section.currentData(), self.stars.value,
                        self.message.text(), " ".join(self.name.text().split()), self.email.text().strip(),
                        tuple(self.message.files))

    def _send(self) -> None:
        if self.sender.busy:                              # a second click while the message is on its way
            return
        entries = self.entries()
        wrong = mail.problem(entries)
        if wrong is not None:
            key, name = wrong
            self._error(key, min=mail.MIN_CHARS, max=mail.MAX_CHARS)
            field = self.message.editor if name == "message" else self.email
            field.setFocus()
            self._reveal(field)
            shake(self.message if name == "message" else self.email)
            return
        bad_file = mail.file_problem(entries.files)
        if bad_file is not None:
            self._error(bad_file[0], **bad_file[1])
            return
        try:
            data = mail.payload(entries, self.t)
        except OSError as exc:
            self._error("gui.feedback.error.unreadable", name=Path(exc.filename or "").name)
            return
        self._error()
        self._show_sending(True)
        self.send.fly()
        self.sender.send(data)

    def _show_sending(self, sending: bool) -> None:
        """The entries stay as they are while the message is on its way."""
        self.send.setText(self.t("gui.feedback.sending" if sending else "gui.feedback.send"))
        self._fields.setEnabled(not sending)
        self.send.setCursor(Qt.CursorShape.WaitCursor if sending else Qt.CursorShape.PointingHandCursor)

    def _on_sent(self, ok: bool) -> None:
        self._show_sending(False)
        if ok:
            self._show_done()
        else:                                             # nothing is lost: try again
            self._error("gui.feedback.error.send")
            self._reveal(self.send)
            shake(self.send)

    def _show_done(self, animate: bool = True) -> None:
        focus = self.window().focusWidget()
        focused = self.isVisible() and focus is not None and self.isAncestorOf(focus)
        self._form.hide()
        self._done.show()
        if not animate:
            return
        area = enclosing_scroll_area(self)
        if area is not None:
            area.verticalScrollBar().setValue(0)
            if focused:                  # no button: a second press of the space bar must not trigger it
                area.setFocus()
        fade_in(self._done, slide=True)
        self.mark.play()

    def _again(self) -> None:
        """An empty form (name and e-mail stay)."""
        self.categories.button(0).setChecked(True)
        self.section.setCurrentIndex(0)
        self.stars.set_value(0)
        self.message.clear()
        self._done.hide()
        self._form.show()
        self.message.editor.setFocus()
        self._reveal(self.message.editor)

    # ------------------------------------------------------------------ kept when the pages are rebuilt
    def view(self) -> dict[str, Any]:
        """Everything that must survive when the page is built again (theme, language, loaded settings)."""
        return {"category": self.categories.checkedId(), "section": self.section.currentIndex(),
                "rating": self.stars.value, "message": self.message.editor.toPlainText(),
                "cursor": self.message.editor.textCursor().position(), "files": list(self.message.files),
                "name": self.name.text(), "email": self.email.text(), "problem": self._problem,
                "done": self._done.isVisibleTo(self)}

    def restore(self, view: dict[str, Any]) -> None:
        self.categories.button(view["category"]).setChecked(True)
        self.section.setCurrentIndex(view["section"])
        self.stars.set_value(view["rating"])
        self.message.editor.setPlainText(view["message"])
        cursor = self.message.editor.textCursor()
        cursor.setPosition(view["cursor"])
        self.message.editor.setTextCursor(cursor)
        self.message.add_files(view["files"])
        self.name.setText(view["name"])
        self.email.setText(view["email"])
        if self.sender.busy or not self._problem[0]:      # else: a file that is gone meanwhile
            key, params = view["problem"]
            self._error(key, **params)
        if view["done"]:
            self._show_done(animate=False)
        elif self.sender.busy:
            self._show_sending(True)
