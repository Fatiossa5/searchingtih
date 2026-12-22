"""Animated figures of docs/ARAYUZ.md (section 3): gauge ring, donuts, bars, share strip, terminal line.

They are drawn with ``QPainter`` in palette colors, so they appear at once — unlike the matplotlib charts,
which are only loaded for the detail tabs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QTextDocument, QTextOption
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from searchingtih.gui.theme import UiPalette
from searchingtih.gui.widgets.animation import ease, reduced_motion

#: Durations (ms): gauge ring, donut rings, bars and strips.
GAUGE_MS, DONUT_MS, BAR_MS = 1600, 1100, 1000
#: View boxes of the two figures, and ring radii and widths in them.
_GAUGE_BOX, GAUGE_RADIUS, GAUGE_WIDTH = 124, 54, 14
_BOX, DONUT_RADIUS, DONUT_WIDTH = 120, 46, 16
#: Characters typed per step, and the step / cursor blink (ms).
TYPE_CHARS, TYPE_MS, BLINK_MS = 4, 22, 500

#: Legend: most columns, room for them, and longest shown name (px).
LEGEND_COLUMNS, LEGEND_PX, LEGEND_NAME_PX = 5, 440, 150
#: Command line: preferred width and cursor width (px).
TERMINAL_PX, CURSOR_PX = 400, 7

@dataclass(frozen=True)
class Slice:
    """One part of a donut or strip."""

    label: str
    value: float
    color: str


class _Grow(QWidget):
    """Base: ``self.grown`` runs from 0 to 1 when the widget gets new contents while visible, or is shown."""

    def __init__(self, palette: UiPalette, duration_ms: int) -> None:
        super().__init__()
        self.palette_ = palette
        self.grown = 1.0
        self._growth = QVariantAnimation(self)
        self._growth.setStartValue(0.0)
        self._growth.setEndValue(1.0)
        self._growth.setDuration(duration_ms)
        self._growth.setEasingCurve(ease())
        self._growth.valueChanged.connect(self._on_growth)

    def grow(self) -> None:
        self._growth.stop()
        if reduced_motion() or not self.isVisible():
            self._on_growth(1.0)
        else:
            self._on_growth(0.0)       # the first frame would otherwise show the full figure
            self._growth.start()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self.grow()

    def _on_growth(self, value: float) -> None:
        self.grown = float(value)
        self.update()

    def _font(self, pixels: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(max(1, round(pixels)))
        font.setWeight(weight)
        return font


def _arc(painter: QPainter, box: QRectF, start: float, share: float, pen: QPen) -> None:
    """Arc of ``share`` of the circle beginning ``start`` (0–1) clockwise from the top."""
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawArc(box, round((90 - start * 360) * 16), round(-share * 360 * 16))


class Gauge(_Grow):
    """Ring filled to a score of 100 with the number in the middle (``.gw``)."""

    def __init__(self, palette: UiPalette, size: int = 132) -> None:
        super().__init__(palette, GAUGE_MS)
        self.score: int | None = None
        self.setFixedSize(size, size)

    def set_score(self, score: int | None) -> None:
        self.score = score
        self.setAccessibleName("–" if score is None else f"{score}/100")
        self.grow()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = self.width() / _GAUGE_BOX
        margin = (_GAUGE_BOX / 2 - GAUGE_RADIUS) * scale
        box = QRectF(self.rect()).adjusted(margin, margin, -margin, -margin)
        _arc(painter, box, 0, 1, QPen(QColor(self.palette_.track), GAUGE_WIDTH * scale))
        if self.score:
            cap = GAUGE_WIDTH / 2 / (2 * math.pi * GAUGE_RADIUS) if self.score < 100 else 0.0    # the round ends count
            _arc(painter, box, cap, max(0.001, self.score / 100 * self.grown - 2 * cap),
                 QPen(QColor(self.palette_.amber), GAUGE_WIDTH * scale, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setPen(QColor(self.palette_.text))
        painter.setFont(self._font(30 * scale, QFont.Weight.Bold))
        painter.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter,
                         "–" if self.score is None else str(round(self.score * self.grown)))


class Donut(_Grow):
    """Ring of shares with a total in the middle (``.dnw``); the slice under the pointer stands out."""

    def __init__(self, palette: UiPalette, slices: Sequence[Slice], title: str, total: str,
                 percent: Callable[[float], str] = "{:.0f}%".format) -> None:
        super().__init__(palette, DONUT_MS)
        self.slices, self.title, self.total = list(slices), title, total
        self._percent, self._hovered = percent, -1
        self.setMouseTracking(True)
        self.setMinimumSize(130, 130)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setMaximumSize(200, 200)
        self.setAccessibleName(f"{title}: {total}")
        self.setAccessibleDescription(", ".join(f"{piece.label} {percent(100 * share)}"
                                                for piece, (_, share) in zip(self.slices, self._shares())))

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        return min(200, width)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(180, 180)

    def _square(self) -> QRectF:
        side = min(self.width(), self.height())
        return QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)

    def _shares(self) -> list[tuple[float, float]]:
        whole = sum(s.value for s in self.slices) or 1.0
        result, start = [], 0.0
        for piece in self.slices:
            result.append((start, piece.value / whole))
            start += piece.value / whole
        return result

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        square = self._square()
        scale = square.width() / _BOX
        margin = (_BOX / 2 - DONUT_RADIUS) * scale
        box = square.adjusted(margin, margin, -margin, -margin)
        _arc(painter, box, 0, 1, QPen(QColor(self.palette_.track), DONUT_WIDTH * scale))
        for index, ((start, share), piece) in enumerate(zip(self._shares(), self.slices)):
            painter.setOpacity(1.0 if self._hovered in (-1, index) else 0.3)
            _arc(painter, box, start * self.grown, share * self.grown,
                 QPen(QColor(piece.color), DONUT_WIDTH * scale, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        painter.setOpacity(1.0)
        first, second = self.total, self.title
        if self._hovered >= 0:
            share = self._shares()[self._hovered][1]
            first, second = self._percent(100 * share), self.slices[self._hovered].label
        painter.setPen(QColor(self.palette_.text))
        painter.setFont(self._font(20 * scale, QFont.Weight.Bold))
        painter.drawText(square.adjusted(0, -8 * scale, 0, -8 * scale), Qt.AlignmentFlag.AlignCenter, first)
        painter.setFont(self._font(max(10.0, 8.5 * scale)))
        painter.setPen(QColor(self.palette_.muted))
        room = int(2 * (DONUT_RADIUS - DONUT_WIDTH / 2) * scale * 0.96)
        text = painter.fontMetrics().elidedText(second, Qt.TextElideMode.ElideMiddle, room)
        painter.drawText(square.adjusted(0, 13 * scale, 0, 13 * scale), Qt.AlignmentFlag.AlignCenter, text)

    def slice_at(self, x: float, y: float) -> int:
        """Index of the slice at a point, -1 for none."""
        square = self._square()
        scale = square.width() / _BOX
        dx, dy = x - square.center().x(), y - square.center().y()
        if not abs(math.hypot(dx, dy) - DONUT_RADIUS * scale) <= DONUT_WIDTH / 2 * scale:
            return -1
        turn = (math.atan2(dx, -dy) / (2 * math.pi)) % 1.0
        return next((i for i, (start, share) in enumerate(self._shares()) if start <= turn < start + share), -1)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hover(self.slice_at(event.position().x(), event.position().y()))

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hover(-1)

    def _hover(self, index: int) -> None:
        if index != self._hovered:
            self._hovered = index
            self.update()


class Legend(QWidget):
    """Color and name of each slice, in as many columns as fit (long names are shortened, in full in the tooltip)."""

    def __init__(self, palette: UiPalette, slices: Sequence[Slice]) -> None:
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(4)
        metrics = QFontMetrics(self.font())
        shown = [metrics.elidedText(piece.label, Qt.TextElideMode.ElideMiddle, LEGEND_NAME_PX) for piece in slices]
        widest = max((metrics.horizontalAdvance(text) for text in shown), default=0) + 31       # with dot and spacing
        columns = max(1, min(LEGEND_COLUMNS, LEGEND_PX // widest))
        for index, (piece, text) in enumerate(zip(slices, shown)):
            item = QWidget()
            row = QHBoxLayout(item)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            dot = QLabel()
            dot.setFixedSize(9, 9)
            dot.setStyleSheet(f"background:{piece.color};border-radius:4px")
            name = QLabel(text)
            name.setTextFormat(Qt.TextFormat.PlainText)      # names come from the data
            name.setToolTip("" if text == piece.label else piece.label.replace("<", "&lt;"))
            name.setObjectName("muted")
            row.addWidget(dot)
            row.addWidget(name, 1)
            grid.addWidget(item, index // columns, index % columns)


class DonutRow(QWidget):
    """One donut per split and a common legend."""

    def __init__(self, palette: UiPalette, percent: Callable[[float], str] = "{:.0f}%".format) -> None:
        super().__init__()
        self.palette_, self._percent = palette, percent
        self.donuts: list[Donut] = []
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 6, 0, 0)
        self._layout.setSpacing(10)
        self._body: QWidget | None = None

    def _replace(self, body: QWidget) -> None:
        if self._body is not None:
            self._layout.removeWidget(self._body)
            self._body.hide()
            self._body.deleteLater()
        self._body = body
        self._layout.addWidget(body)

    def set_placeholder(self, text: str) -> None:
        self.donuts = []
        label = QLabel(text)
        label.setObjectName("muted")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setMinimumHeight(160)
        self._replace(label)

    def set_donuts(self, donuts: Sequence[tuple[str, str, Sequence[Slice]]]) -> None:
        """``(title, total, slices)`` per donut; all use the same slices in the same order."""
        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)
        row = QHBoxLayout()
        row.setSpacing(18)
        self.donuts = [Donut(self.palette_, slices, title, total, self._percent) for title, total, slices in donuts]
        row.addStretch(1)
        for donut in self.donuts:
            row.addWidget(donut, 4)
        row.addStretch(1)
        column.addLayout(row, 1)
        if donuts:
            column.addWidget(Legend(self.palette_, donuts[0][2]), 0, Qt.AlignmentFlag.AlignHCenter)
        self._replace(body)


class _Bar(_Grow):
    """A thin track filled to a share (``.bar``)."""

    def __init__(self, palette: UiPalette, share: float, color: str = "") -> None:
        super().__init__(palette, BAR_MS)
        self.share, self.color = max(0.0, min(1.0, share)), color or palette.accent
        self.setFixedHeight(6)
        self.setMinimumWidth(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self.palette_.track))
        painter.drawRoundedRect(QRectF(self.rect()), 3, 3)
        width = self.width() * self.share * self.grown
        if width > 0:
            painter.setBrush(QColor(self.color))
            painter.drawRoundedRect(QRectF(0, 0, max(6.0, width), self.height()), 3, 3)


class BarList(QWidget):
    """Rows of 'name — bar — value'; bars are relative to the largest value."""

    def __init__(self, palette: UiPalette, placeholder: str = "") -> None:
        super().__init__()
        self.palette_ = palette
        self.rows: list[tuple[str, float, str]] = []
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 4, 0, 4)
        self._grid.setHorizontalSpacing(12)
        self._grid.setVerticalSpacing(9)
        self._grid.setColumnStretch(1, 1)
        self.set_placeholder(placeholder)

    def _clear(self) -> None:
        while self._grid.count():
            widget = self._grid.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        for row in range(self._grid.rowCount()):
            self._grid.setRowStretch(row, 0)

    def set_placeholder(self, text: str) -> None:
        self.rows = []
        self._clear()
        label = QLabel(text)
        label.setObjectName("muted")
        label.setWordWrap(True)
        self._grid.addWidget(label, 0, 0, 1, 3)

    def set_rows(self, rows: Sequence[tuple[str, float, str]], heading: str = "") -> None:
        """``(name, value, shown value)`` per row; ``heading`` explains the shown values."""
        self.rows = list(rows)
        self._clear()
        largest = max((value for _, value, _ in rows), default=0.0) or 1.0
        if heading:
            top = QLabel(heading)
            top.setObjectName("muted")
            self._grid.addWidget(top, 0, 0, 1, 3, Qt.AlignmentFlag.AlignRight)
        for index, (name, value, shown) in enumerate(rows, start=1):
            label = QLabel()
            label.setTextFormat(Qt.TextFormat.PlainText)     # names come from the data
            label.setText(QFontMetrics(label.font()).elidedText(name, Qt.TextElideMode.ElideMiddle, 170))
            label.setToolTip("" if label.text() == name else name.replace("<", "&lt;"))
            number = QLabel(shown)
            number.setObjectName("barValue")
            number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self._grid.addWidget(label, index, 0)
            self._grid.addWidget(_Bar(self.palette_, value / largest), index, 1)
            self._grid.addWidget(number, index, 2)
        self._grid.setRowStretch(len(rows) + 1, 1)


class ShareStrip(_Grow):
    """One rounded strip divided into shares (``.seg``)."""

    def __init__(self, palette: UiPalette) -> None:
        super().__init__(palette, BAR_MS)
        self.slices: list[Slice] = []
        self.setFixedHeight(16)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_slices(self, slices: Sequence[Slice]) -> None:
        self.slices = [s for s in slices if s.value > 0]
        self.setAccessibleName(", ".join(f"{s.label} {s.value:.0f}%" for s in self.slices))
        self.grow()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()), 8, 8)
        painter.setClipPath(clip)
        painter.fillRect(self.rect(), QColor(self.palette_.track))
        gap = 3.0
        whole = sum(s.value for s in self.slices) or 1.0
        room = self.width() - gap * max(0, len(self.slices) - 1)
        x = 0.0
        for piece in self.slices:
            width = room * piece.value / whole
            painter.fillRect(QRectF(x, 0, width * self.grown, self.height()), QColor(piece.color))
            x += width + gap


class TerminalLine(QLabel):
    """A command on a dark plate, typed out with a blinking cursor (``.term``); ``text()`` is always complete."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("terminal")
        self.setTextFormat(Qt.TextFormat.PlainText)          # names come from the data
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.setIndent(0)                                    # the automatic one would cut the last line off
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._full, self._typed, self._cursor = "", 0, False
        self._typing, self._blinking = QTimer(self), QTimer(self)
        self._typing.setInterval(TYPE_MS)
        self._typing.timeout.connect(self._type)
        self._blinking.setInterval(BLINK_MS)
        self._blinking.timeout.connect(self._blink)

    def text(self) -> str:
        return self._full

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self._full = text
        self.setAccessibleName(text)
        self._start()

    def _start(self) -> None:
        animate = self.isVisible() and not reduced_motion() and bool(self._full)
        self._typed = 0 if animate else len(self._full)
        self._cursor = animate
        (self._typing.start if animate else self._typing.stop)()
        (self._blinking.start if animate else self._blinking.stop)()
        super().setText(self._full[:self._typed])

    def _finish(self) -> None:
        self._typing.stop()
        if self._typed < len(self._full):
            self._typed = len(self._full)
            super().setText(self._full)

    def _type(self) -> None:
        if self._typed + TYPE_CHARS >= len(self._full):
            self._finish()
        else:
            self._typed += TYPE_CHARS
            super().setText(self._full[:self._typed])

    def _blink(self) -> None:
        self._cursor = self._typing.isActive() or not self._cursor
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._finish()                                       # typing on would drop the selection
        super().mousePressEvent(event)

    def _document(self, text: str, width: int) -> QTextDocument:
        """``text`` laid out the way the label does it."""
        document = QTextDocument()
        document.setDocumentMargin(0)
        document.setDefaultFont(self.font())
        document.setDefaultTextOption(QTextOption(self.alignment()))
        document.setPlainText(text)
        margins = self.contentsMargins()
        document.setTextWidth(max(1, width - margins.left() - margins.right()))
        return document

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        """Height of the complete text: the page does not jump while it is typed."""
        self.ensurePolished()
        margins = self.contentsMargins()
        return math.ceil(self._document(self._full, width).size().height()) + margins.top() + margins.bottom()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(TERMINAL_PX, self.heightForWidth(TERMINAL_PX))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(TERMINAL_PX // 2, self.fontMetrics().height() + 24)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().paintEvent(event)
        if not self._cursor or not self._blinking.isActive():
            return
        document = self._document(self._full[:self._typed], self.width())      # owns the layout: keep it
        document.size()                                                        # lays the text out
        layout = document.firstBlock().layout()
        line = layout.lineAt(layout.lineCount() - 1)
        left, top = self.contentsMargins().left(), self.contentsMargins().top()
        QPainter(self).fillRect(QRectF(left + line.naturalTextWidth() + 2, top + line.y(), CURSOR_PX, line.height()),
                                self.palette().color(self.foregroundRole()))

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._start()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().hideEvent(event)
        self._typing.stop()
        self._blinking.stop()


def class_slices(boxes, names: Sequence[str], splits: Sequence[str], colors: Sequence[str], other_color: str,
                 other_label: Callable[[int], str], minimum_pct: float = 2.0) -> dict[str, list[Slice]]:
    """Slices per split: the largest classes get the colors in fixed order, the rest is one gray 'other'."""
    table = boxes[list(splits)].astype(float)
    totals = table.sum(axis=1).sort_values(ascending=False, kind="stable")
    grand = float(totals.sum())
    keep = [int(c) for c, v in totals.items() if grand > 0 and 100.0 * v / grand >= minimum_pct][:len(colors) - 1]
    rest = [c for c, v in totals.items() if v > 0 and int(c) not in keep]
    result = {}
    for split in splits:
        slices = [Slice(names[c] if c < len(names) else str(c), float(table.at[c, split]), colors[i])
                  for i, c in enumerate(keep)]
        if rest:
            slices.append(Slice(other_label(len(rest)), float(table.loc[rest, split].sum()), other_color))
        result[split] = slices
    return result
