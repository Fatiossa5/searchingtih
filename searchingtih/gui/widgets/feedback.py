"""Parts of the feedback page (docs/GORUS_ONERILER.md): stars, message box with files, send button, check mark."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import (QEasingCurve, QMimeData, QPoint, QPointF, QRect, QRectF, QSize, Qt, QVariantAnimation,
                            Signal)
from PySide6.QtGui import QColor, QImage, QImageReader, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QLayout, QLayoutItem, QPlainTextEdit,
                               QPushButton, QVBoxLayout, QWidget)

from searchingtih.gui import feedback as mail
from searchingtih.gui.theme import UiPalette, mix_color
from searchingtih.gui.widgets.animation import ease, fade_in, reduced_motion
from searchingtih.gui.widgets.common import plain_tip
from searchingtih.gui.widgets.icons import draw_icon, icon

Translate = Callable[..., str]
#: Outline of one star on a 24 × 24 grid.
_STAR = ((12, 2.8), (14.8, 8.6), (21.1, 9.5), (16.5, 13.9), (17.6, 20.2), (12, 17.2), (6.4, 20.2), (7.5, 13.9),
         (2.9, 9.5), (9.2, 8.6))
STARS, STAR_PX, STAR_GAP_PX = 5, 38, 6
#: Star pop: one star, and the delay to the next (ms).
POP_MS, POP_STEP_MS = 550, 70
SHAKE_MS, SHAKE_PX = 450, 7
FLY_MS, SHINE_MS, PULSE_MS = 800, 900, 1000
#: The check mark on the last screen: whole drawing (ms) and size with room for the dots (px).
DONE_MS, DONE_PX = 1650, 150
#: Height of the text field: at least, and at most while it grows with the text (px).
TEXT_PX, TEXT_MAX_PX = 130, 320
CHIP_NAME_PX, THUMB_PX = 130, 34
#: Files shown as a small picture; everything else gets the file icon.
PREVIEWS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"})
#: Pictures longer than this many times their width get no preview (scaling them would take gigabytes).
MAX_ASPECT = 20


class FlowLayout(QLayout):
    """Items side by side, continued in the next row when there is no more room."""

    def __init__(self, spacing: int = 8) -> None:
        super().__init__()
        self._items: list[QLayoutItem] = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802 - Qt API
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802 - Qt API
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802 - Qt API
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802 - Qt API
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        return self._arrange(QRect(0, 0, width, 0), move=False)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802 - Qt API
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        return size.grownBy(self.contentsMargins())

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 - Qt API
        super().setGeometry(rect)
        self._arrange(rect, move=True)

    def _arrange(self, rect: QRect, move: bool) -> int:
        """Place the items inside ``rect``; returns the height they need."""
        margins, top = self.contentsMargins(), rect.y()
        rect = rect.marginsRemoved(margins)
        x, y, row = rect.x(), rect.y(), 0
        for item in self._items:
            size = item.sizeHint()
            if x > rect.x() and x + size.width() > rect.right() + 1:
                x, y, row = rect.x(), y + row + self.spacing(), 0
            if move:
                item.setGeometry(QRect(QPoint(x, y), size))
            x += size.width() + self.spacing()
            row = max(row, size.height())
        return y + row + margins.bottom() - top


def shake(widget: QWidget) -> None:
    """Draw the eye to an entry that has to be corrected."""
    if reduced_motion():
        return
    running = getattr(widget, "_shake", None)
    if running is not None:
        running.stop()
        widget.move(widget._shake_home)
    home = widget._shake_home = widget.pos()
    animation = widget._shake = QVariantAnimation(widget)
    animation.setDuration(SHAKE_MS)
    animation.setStartValue(0.0)
    animation.setEndValue(1.0)
    animation.valueChanged.connect(
        lambda v: widget.move(home.x() - round(SHAKE_PX * math.sin(v * 4 * math.pi)), widget.y()))
    animation.finished.connect(widget.updateGeometry)      # the layout may have changed meanwhile
    animation.start()


class StarRating(QWidget):
    """Five stars; a second click on the chosen one takes the rating back. Arrow keys and 0–5 work too."""

    changed = Signal()

    def __init__(self, palette: UiPalette, name: str, texts: list[str]) -> None:
        super().__init__()
        self.palette_, self._name, self._texts = palette, name, texts
        self.value, self._hover = 0, 0
        self.setFixedSize(STARS * STAR_PX + (STARS - 1) * STAR_GAP_PX + 6, STAR_PX + 10)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._pop = QVariantAnimation(self)
        self._pop.setDuration(POP_MS + (STARS - 1) * POP_STEP_MS)
        self._pop.setStartValue(0.0)
        self._pop.setEndValue(float(self._pop.duration()))
        self._pop.valueChanged.connect(lambda _: self.update())
        self._describe()

    def text(self) -> str:
        """Words for the star under the mouse, else for the rating."""
        shown = self._hover or self.value
        return self._texts[shown - 1] if shown else ""

    def set_value(self, value: int, animate: bool = False) -> None:
        self.value = value
        self._pop.stop()
        if animate and value and not reduced_motion():
            self._pop.start()
        self._describe()
        self.update()
        self.changed.emit()

    def _describe(self) -> None:
        self.setAccessibleName(f"{self._name}: {self._texts[self.value - 1]} ({self.value}/{STARS})"
                               if self.value else self._name)

    def _star_at(self, x: float) -> int:
        return max(1, min(STARS, int((x - 3) // (STAR_PX + STAR_GAP_PX)) + 1))

    def _set_hover(self, hover: int) -> None:
        if hover != self._hover:
            self._hover = hover
            self.update()
            self.changed.emit()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._set_hover(self._star_at(event.position().x()))

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._set_hover(0)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            star = self._star_at(event.position().x())
            if star == self.value:
                self._hover = 0                         # shows at once that the rating is gone
                self.set_value(0)
            else:
                self.set_value(star, animate=True)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        """A double click rates like a single one instead of taking the rating back."""

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        step = {Qt.Key.Key_Right: 1, Qt.Key.Key_Left: -1}.get(event.key())
        if step is not None:
            self.set_value(max(0, min(STARS, self.value + step)), animate=step > 0)
        elif event.text() in tuple("012345"):
            self.set_value(int(event.text()), animate=True)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        palette, painter = self.palette_, QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath(QPointF(*_STAR[0]))
        for point in _STAR[1:]:
            path.lineTo(*point)
        path.closeSubpath()
        popping = self._pop.state() == QVariantAnimation.State.Running
        for index in range(STARS):
            lit, hovered = index < self.value, index < self._hover
            color = QColor(mix_color(palette.amber, palette.toast_text, 0.3) if hovered
                           else palette.amber if lit else palette.border)
            scale, turn = 1.08 if hovered else 1.0, 0.0
            if popping and lit:
                progress = (self._pop.currentValue() - index * POP_STEP_MS) / POP_MS
                wave = math.sin(math.pi * max(0.0, min(1.0, progress)))
                scale, turn = 1 + 0.25 * wave, -14 * wave
            painter.save()
            painter.translate(3 + index * (STAR_PX + STAR_GAP_PX) + STAR_PX / 2, self.height() / 2)
            painter.rotate(turn)
            painter.scale(scale * STAR_PX / 24, scale * STAR_PX / 24)
            painter.translate(-12, -12)
            painter.setPen(QPen(color, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(color)
            painter.drawPath(path)
            painter.restore()
        if self.hasFocus():
            painter.setPen(QPen(QColor(palette.accent_text), 1.5, Qt.PenStyle.DotLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 8, 8)


def _picture(path: Path, ratio: float) -> QPixmap | None:
    """Small square preview of a picture the user attached, None if it is not one."""
    if path.suffix.lower() not in PREVIEWS:
        return None
    side = round(THUMB_PX * ratio)
    # Only the format the name promises: an SVG named .png could load other files or run for minutes.
    reader = QImageReader(str(path), path.suffix[1:].lower().encode())
    reader.setAutoDetectImageFormat(False)
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isEmpty() or max(size.toTuple()) > MAX_ASPECT * min(size.toTuple()):
        return None
    reader.setScaledSize(size.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatioByExpanding))
    image = reader.read()
    if image.isNull():
        return None
    image = image.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                         Qt.TransformationMode.SmoothTransformation)
    result = QPixmap(side, side)
    result.fill(Qt.GlobalColor.transparent)
    painter = QPainter(result)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    clip = QPainterPath()
    clip.addRoundedRect(QRectF(0, 0, side, side), 8 * ratio, 8 * ratio)
    painter.setClipPath(clip)
    painter.drawImage((side - image.width()) // 2, (side - image.height()) // 2, image)
    painter.end()
    result.setDevicePixelRatio(ratio)
    return result


class FileChip(QFrame):
    """One attached file: preview or icon, name, size and a button that takes it off."""

    removed = Signal()

    def __init__(self, path: Path, size: int, palette: UiPalette, t: Translate) -> None:
        super().__init__()
        self.setObjectName("fileChip")
        self.setToolTip(plain_tip(path.name))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 5, 6, 5)
        layout.setSpacing(8)
        thumb = QLabel()
        thumb.setObjectName("fileThumb")
        thumb.setFixedSize(THUMB_PX, THUMB_PX)
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setPixmap(_picture(path, self.devicePixelRatioF()) or icon("file", palette.accent_text).pixmap(18, 18))
        texts = QVBoxLayout()
        texts.setSpacing(0)
        name = QLabel()
        name.setObjectName("fileName")
        name.setTextFormat(Qt.TextFormat.PlainText)
        name.ensurePolished()
        name.setText(name.fontMetrics().elidedText(path.name, Qt.TextElideMode.ElideMiddle, CHIP_NAME_PX))
        amount = QLabel(mail.size_text(t, size))
        amount.setObjectName("fileSize")
        texts.addWidget(name)
        texts.addWidget(amount)
        self.remove = QPushButton("×")
        self.remove.setObjectName("fileRemove")
        self.remove.setFixedSize(24, 24)
        self.remove.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove.setToolTip(t("gui.feedback.remove_file"))
        self.remove.setAccessibleName(f"{t('gui.feedback.remove_file')}: {path.name}")
        self.remove.clicked.connect(self.removed)
        layout.addWidget(thumb)
        layout.addLayout(texts)
        layout.addWidget(self.remove)


class _Editor(QPlainTextEdit):
    """Plain text; pasted files and pictures are handed over instead of being inserted."""

    files_pasted = Signal(list)
    picture_pasted = Signal(QImage)
    focus_changed = Signal(bool)

    def canInsertFromMimeData(self, source: QMimeData) -> bool:  # noqa: N802 - Qt API
        return source.hasImage() or bool(local_files(source)) or super().canInsertFromMimeData(source)

    def insertFromMimeData(self, source: QMimeData) -> None:  # noqa: N802 - Qt API
        files = local_files(source)
        if files:
            self.files_pasted.emit(files)
        elif source.hasImage() and not source.hasText():      # spreadsheets copy text and a picture of it
            self.picture_pasted.emit(QImage(source.imageData()))
        else:
            super().insertFromMimeData(source)

    def focusInEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().focusInEvent(event)
        self.focus_changed.emit(True)

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().focusOutEvent(event)
        self.focus_changed.emit(False)


def _local_paths(data: QMimeData) -> list[Path]:
    """Dropped or pasted paths on this computer. Network paths are left out: only asking whether such a file
    exists can block the window for a minute (the file dialog accepts them)."""
    return [Path(url.toLocalFile()) for url in data.urls()
            if url.isLocalFile() and not url.host() and not url.toLocalFile().startswith("//")]


def local_files(data: QMimeData) -> list[Path]:
    """The files (no folders) in dropped or pasted data."""
    return [path for path in _local_paths(data) if path.is_file()]


class _DropHint(QWidget):
    """Blinking dashed frame over the message box while files are dragged above it."""

    def __init__(self, parent: QWidget, palette: UiPalette, text: str) -> None:
        super().__init__(parent)
        self.palette_, self._text = palette, text
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._pulse = QVariantAnimation(self)
        self._pulse.setDuration(PULSE_MS)
        self._pulse.setLoopCount(-1)
        self._pulse.setStartValue(0.0)
        self._pulse.setEndValue(1.0)
        self._pulse.valueChanged.connect(lambda _: self.update())
        self.hide()

    def set_active(self, active: bool) -> None:
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.setVisible(active)
        if active and not reduced_motion():
            self._pulse.start()
        else:
            self._pulse.stop()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        palette, painter = self.palette_, QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        wave = math.sin(math.pi * (self._pulse.currentValue() or 0.0))
        box = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setBrush(QColor(mix_color(palette.accent_soft, palette.accent, 0.12 * wave)))
        painter.setPen(QPen(QColor(palette.accent), 2, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(box, 12, 12)
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(palette.accent_text))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, self._text)


class MessageBox(QFrame):
    """Text field with the attached files below it; files can be chosen, dropped or pasted.

    ``changed``: the text or the files changed. ``refused(key, params)``: a file could not be added.
    """

    changed = Signal()
    refused = Signal(str, dict)

    def __init__(self, palette: UiPalette, t: Translate) -> None:
        super().__init__()
        self.palette_, self.t = palette, t
        self.files: list[Path] = []
        self.setObjectName("messageBox")
        self.setAcceptDrops(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(0)
        self.editor = _Editor()
        self.editor.setObjectName("messageText")
        self.editor.setAcceptDrops(False)             # the whole box takes the files
        self.editor.setTabChangesFocus(True)
        self.editor.setPlaceholderText(t("gui.feedback.message_hint"))
        self.editor.setAccessibleName(t("gui.feedback.message"))
        self.editor.setFixedHeight(TEXT_PX)
        self.editor.textChanged.connect(self._on_text)
        self.editor.files_pasted.connect(self.add_files)
        self.editor.picture_pasted.connect(self._add_picture)
        self.editor.focus_changed.connect(self._show_focus)
        self._chips = QWidget()
        self._flow = FlowLayout()
        self._flow.setContentsMargins(12, 0, 12, 8)
        self._chips.setLayout(self._flow)
        self._chips.hide()
        bar = QFrame()
        bar.setObjectName("messageBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(10, 8, 12, 8)
        row.setSpacing(10)
        self.attach = QPushButton(icon("clip", palette.accent_text, gap=4), t("gui.feedback.attach"))
        self.attach.setIconSize(QSize(20, 16))
        self.attach.setObjectName("attach")
        self.attach.setCursor(Qt.CursorShape.PointingHandCursor)
        self.attach.clicked.connect(self._choose)
        hint = QLabel(t("gui.feedback.attach_hint", files=mail.MAX_FILES, size=mail.MAX_FILE_BYTES // 1024 ** 2))
        hint.setObjectName("fileSize")
        hint.setWordWrap(True)
        self.counter = QLabel()
        self.counter.setObjectName("fileSize")
        row.addWidget(self.attach)
        row.addWidget(hint, 1)
        row.addWidget(self.counter)
        layout.addWidget(self.editor)
        layout.addWidget(self._chips)
        layout.addWidget(bar)
        self._hint = _DropHint(self, palette, t("gui.feedback.drop"))
        self._count()

    def text(self) -> str:
        return self.editor.toPlainText().strip()

    def _count(self) -> None:
        n = len(self.text())
        self.counter.setText(self.t("gui.feedback.count" if n >= mail.MIN_CHARS else "gui.feedback.count_min",
                                    n=n, min=mail.MIN_CHARS))

    def _on_text(self) -> None:
        self._count()
        self._fit()
        self.changed.emit()

    def _fit(self) -> None:
        """The field grows with the text."""
        lines = self.editor.document().size().height()          # in lines, wrapped ones included
        height = math.ceil(lines * self.editor.fontMetrics().lineSpacing()) + 30
        self.editor.setFixedHeight(max(TEXT_PX, min(TEXT_MAX_PX, height)))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._fit()

    def _show_focus(self, focused: bool) -> None:
        self.setProperty("focused", focused)
        self.style().unpolish(self)
        self.style().polish(self)

    # ------------------------------------------------------------------ files
    def _choose(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, self.t("gui.feedback.attach"), "", self.t("gui.feedback.filter"))
        self.add_files([Path(path) for path in paths])

    def _add_picture(self, image: QImage) -> None:
        if len(self.files) >= mail.MAX_FILES:
            self.refused.emit("gui.feedback.error.too_many", {"files": mail.MAX_FILES})
            return
        path = mail.save_pasted(image, self.t("gui.feedback.pasted_name"))
        if path is None:
            self.refused.emit("gui.feedback.error.paste", {})
        else:
            self.add_files([path])

    def add_files(self, paths: list[Path]) -> None:
        """Attach ``paths``; what exceeds the limits is left out and reported."""
        refusal: tuple[str, dict] | None = None
        for path in paths:
            if path in self.files:
                continue
            if len(self.files) >= mail.MAX_FILES:
                refusal = ("gui.feedback.error.too_many", {"files": mail.MAX_FILES})
                break
            wrong = mail.file_problem((*self.files, path))
            if wrong is not None:
                refusal = wrong
                continue
            size = path.stat().st_size
            self.files.append(path)
            chip = FileChip(path, size, self.palette_, self.t)
            chip.removed.connect(lambda c=chip, p=path: self._remove(c, p))
            before = self._flow.itemAt(self._flow.count() - 1)
            self._flow.addWidget(chip)
            QWidget.setTabOrder(self.editor if before is None else before.widget().remove, chip.remove)
            self._chips.show()
            fade_in(chip, slide=True)
        self.changed.emit()
        if refusal is not None:
            self.refused.emit(*refusal)

    def _remove(self, chip: FileChip, path: Path) -> None:
        self.files.remove(path)
        self._flow.removeWidget(chip)
        chip.hide()
        chip.deleteLater()
        self._chips.setVisible(bool(self.files))
        self._chips.updateGeometry()
        self.attach.setFocus()
        self.changed.emit()

    def clear(self) -> None:
        """Remove the text and all files."""
        for index in reversed(range(self._flow.count())):
            self._flow.takeAt(index).widget().deleteLater()
        self.files.clear()
        self._chips.hide()
        self.editor.clear()

    # ------------------------------------------------------------------ drag and drop
    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt API
        if local_files(event.mimeData()):
            event.acceptProposedAction()
            self._hint.set_active(True)
        else:
            event.ignore()                              # a dataset folder: the window takes it

    def dragLeaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hint.set_active(False)

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hint.set_active(False)
        event.acceptProposedAction()
        self.add_files(local_files(event.mimeData()))
        if any(path.is_dir() for path in _local_paths(event.mimeData())):
            self.refused.emit("gui.feedback.error.folder", {})


class SendButton(QPushButton):
    """Wide button; a light runs over it under the mouse and its paper plane flies off when it is used."""

    def __init__(self, palette: UiPalette, text: str) -> None:
        super().__init__(text)
        self.palette_ = palette
        self.setObjectName("send")
        self.setMinimumHeight(50)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._shine = self._animation(SHINE_MS, ease())
        self._fly = self._animation(FLY_MS, QEasingCurve(QEasingCurve.Type.InCubic))

    def _animation(self, duration: int, curve: QEasingCurve) -> QVariantAnimation:
        animation = QVariantAnimation(self)
        animation.setDuration(duration)
        animation.setEasingCurve(curve)
        animation.setStartValue(0.0)
        animation.setEndValue(1.0)
        animation.valueChanged.connect(lambda _: self.update())
        return animation

    def fly(self) -> int:
        """Let the plane take off; returns how long that takes (ms)."""
        if reduced_motion():
            return 0
        self._fly.start()
        return FLY_MS

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().enterEvent(event)
        if not reduced_motion():
            self._shine.start()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        palette, painter = self.palette_, QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(box, 14, 14)
        painter.setClipPath(clip)
        fill = QLinearGradient(box.topLeft(), box.bottomRight())
        fill.setColorAt(0, QColor(palette.accent))
        fill.setColorAt(1, QColor(palette.accent_hover))
        painter.fillRect(box, fill)
        if self._shine.state() == QVariantAnimation.State.Running:
            left = -box.width() + 2 * box.width() * self._shine.currentValue()
            light = QLinearGradient(left, 0, left + box.width(), 0)
            for position, alpha in ((0.3, 0), (0.5, 70), (0.7, 0)):
                light.setColorAt(position, QColor(255, 255, 255, alpha))
            painter.fillRect(box, light)
        font = painter.font()
        font.setPixelSize(15)
        font.setBold(True)
        painter.setFont(font)
        width = painter.fontMetrics().horizontalAdvance(self.text())
        left = (box.width() - width - 30) / 2
        painter.setPen(QColor(palette.accent_ink))
        painter.drawText(QRectF(left + 30, 0, width + 4, box.height()), Qt.AlignmentFlag.AlignVCenter, self.text())
        flown = self._fly.currentValue() if self._fly.state() == QVariantAnimation.State.Running else 0.0
        painter.save()
        painter.setOpacity(1 - flown)
        painter.translate(left + 10 + 170 * flown, box.height() / 2 - 60 * flown)
        painter.rotate(20 * flown)
        painter.scale(1 - 0.4 * flown, 1 - 0.4 * flown)
        draw_icon(painter, "send", QRectF(-10, -10, 20, 20), palette.accent_ink, 2.2)
        painter.restore()
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(palette.accent_ink), 1.5, Qt.PenStyle.DotLine))
            painter.drawRoundedRect(box.adjusted(4, 4, -4, -4), 10, 10)


class DoneMark(QWidget):
    """Circle and check mark that draw themselves, then a small burst of dots."""

    def __init__(self, palette: UiPalette) -> None:
        super().__init__()
        self.palette_ = palette
        self.setFixedSize(DONE_PX, DONE_PX)
        self._time = QVariantAnimation(self)
        self._time.setDuration(DONE_MS)
        self._time.setStartValue(0.0)
        self._time.setEndValue(float(DONE_MS))
        self._time.valueChanged.connect(lambda _: self.update())

    def play(self) -> None:
        if not reduced_motion():
            self._time.start()

    def _part(self, start: float, duration: float) -> float:
        """Eased progress of a part that starts after ``start`` ms."""
        now = self._time.currentValue() if self._time.state() == QVariantAnimation.State.Running else DONE_MS
        return ease().valueForProgress(max(0.0, min(1.0, (now - start) / duration)))

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        palette, painter = self.palette_, QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(DONE_PX / 2, DONE_PX / 2)
        painter.setPen(QPen(QColor(palette.accent), 4.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(QRectF(-42, -42, 84, 84), 90 * 16, -round(self._part(100, 800) * 360 * 16))
        drawn = self._part(700, 500)
        if drawn > 0:
            check = QPainterPath(QPointF(-18, 2))
            check.lineTo(-5, 15)
            check.lineTo(18, -13)
            part = QPainterPath(check.pointAtPercent(0))
            for step in range(1, 21):
                part.lineTo(check.pointAtPercent(drawn * step / 20))
            painter.setPen(QPen(QColor(palette.accent), 5.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                                Qt.PenJoinStyle.RoundJoin))
            painter.drawPath(part)
        burst = self._part(750, 900)
        if 0 < burst < 1:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setOpacity(1 - burst)
            colors = (palette.accent, palette.amber, palette.info, palette.error, palette.warning, palette.accent_text)
            for index in range(12):
                angle = index / 12 * 2 * math.pi
                painter.setBrush(QColor(colors[index % len(colors)]))
                painter.drawEllipse(QPointF(math.cos(angle) * 68 * burst, math.sin(angle) * 68 * burst),
                                    4 * (1 - 0.6 * burst), 4 * (1 - 0.6 * burst))
