"""Three-way theme switch: light (sun), dark (moon), system (screen) with a sliding highlight.

Desktop counterpart of the web switch in ``docs/ARAYUZ.md``: same order, sizes, timings and curves.
All colors come from the palette; during a theme change :meth:`ThemeSwitch.set_palette_colors` mixes them.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QTransform
from PySide6.QtWidgets import QAbstractButton, QButtonGroup, QHBoxLayout, QWidget

from searchingtih.gui.theme import UiPalette
from searchingtih.gui.widgets.animation import bezier, ease, reduced_motion

#: Order on screen (sun, moon, screen).
ORDER: tuple[str, ...] = ("light", "dark", "system")
BUTTON = QSize(32, 30)
GAP_PX, PADDING_PX = 2, 4
#: Highlight slide and icon animations (ms), as in docs/ARAYUZ.md.
SLIDE_MS = 550
POP_MS = {"light": 900, "dark": 900, "system": 700}


def _keyframes(progress: float, *frames: tuple[float, float]) -> float:
    """Value at ``progress`` between ``(position, value)`` key frames (like CSS ``@keyframes``)."""
    for (start, a), (end, b) in zip(frames, frames[1:]):
        if progress <= end:
            return a + (b - a) * (progress - start) / (end - start)
    return frames[-1][1]


def _scaled(painter: QPainter, center: QPointF, scale: float) -> None:
    painter.translate(center)
    painter.scale(scale, scale)
    painter.translate(-center)


def _sun(painter: QPainter, progress: float) -> None:
    """Disc and rays; the rays shoot out and settle (``rays``)."""
    painter.drawEllipse(QPointF(12, 12), 4.2, 4.2)
    painter.save()
    painter.setOpacity(_keyframes(progress, (0.0, 0.0), (0.6, 1.0), (1.0, 1.0)))
    _scaled(painter, QPointF(12, 12), _keyframes(progress, (0.0, 0.3), (0.6, 1.3), (1.0, 1.0)))
    for x1, y1, x2, y2 in ((12, 2.5, 12, 4.7), (12, 19.3, 12, 21.5), (2.5, 12, 4.7, 12), (19.3, 12, 21.5, 12),
                           (5.3, 5.3, 6.9, 6.9), (17.1, 17.1, 18.7, 18.7), (5.3, 18.7, 6.9, 17.1), (17.1, 6.9, 18.7, 5.3)):
        painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
    painter.restore()


def _moon(painter: QPainter, progress: float) -> None:
    """Crescent and two stars that twinkle (``tw``)."""
    disc, bite = QPainterPath(), QPainterPath()
    disc.addEllipse(QPointF(11.5, 12.5), 8.5, 8.5)
    bite.addEllipse(QPointF(17.2, 6.8), 7.6, 7.6)
    painter.drawPath(disc.subtracted(bite))
    for x, y, arm, width in ((17.0, 4.5, 1.5, 1.8), (20.5, 9.5, 1.0, 1.6)):
        painter.save()
        painter.setOpacity(_keyframes(progress, (0.0, 1.0), (0.3, 0.0), (0.6, 1.0), (1.0, 1.0)))
        _scaled(painter, QPointF(x, y), _keyframes(progress, (0.0, 1.0), (0.3, 0.2), (0.6, 1.8), (1.0, 1.0)))
        pen = painter.pen()
        pen.setWidthF(width)
        painter.setPen(pen)
        painter.drawLine(QPointF(x, y - arm), QPointF(x, y + arm))
        painter.drawLine(QPointF(x - arm, y), QPointF(x + arm, y))
        painter.restore()


def _screen(painter: QPainter, progress: float) -> None:
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(QRectF(3, 4, 18, 12), 2, 2)
    painter.drawLine(QPointF(8, 20), QPointF(16, 20))
    painter.drawLine(QPointF(12, 16), QPointF(12, 20))


_ICONS: dict[str, Callable[[QPainter, float], None]] = {"light": _sun, "dark": _moon, "system": _screen}


class _ThemeButton(QAbstractButton):
    """One icon; :meth:`pop` plays its short animation (sun spins, moon rocks, screen flips)."""

    def __init__(self, value: str, title: str) -> None:
        super().__init__()
        self.value = value
        self.setCheckable(True)
        self.setFixedSize(BUTTON)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)     # a click leaves the focus on the page (PgDn keeps working)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(title)
        self.setAccessibleName(title)
        self.color = QColor()
        self._progress = 1.0
        self._pop = QVariantAnimation(self)
        self._pop.setStartValue(0.0)
        self._pop.setEndValue(1.0)
        self._pop.setDuration(POP_MS[value])
        self._pop.setEasingCurve(ease())
        self._pop.valueChanged.connect(self._on_pop)

    def pop(self) -> None:
        if not reduced_motion():
            self._pop.start()

    def _on_pop(self, value: float) -> None:
        self._progress = float(value)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rest = 1.0 - self._progress
        if self.value == "dark":
            painter.setOpacity(1.0 - 0.7 * rest)
        transform = QTransform()
        transform.translate(self.width() / 2, self.height() / 2)
        if self.value == "system":
            transform.rotate(180.0 * rest, Qt.Axis.YAxis)
        else:
            transform.rotate((-90.0 if self.value == "light" else -40.0) * rest)
            transform.scale(1.0 - 0.4 * rest, 1.0 - 0.4 * rest)
        transform.scale(18 / 24, 18 / 24)                       # 18 px icon drawn on a 24 × 24 grid
        transform.translate(-12, -12)
        painter.setTransform(transform, True)
        painter.setPen(QPen(self.color, 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(self.color)
        _ICONS[self.value](painter, self._progress)
        if self.hasFocus():                                      # keyboard users see where they are
            painter.resetTransform()
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(self.color, 1, Qt.PenStyle.DotLine))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(3.5, 3.5, -3.5, -3.5), 6, 6)


class ThemeSwitch(QWidget):
    """``chosen(theme)`` is emitted when the user picks another theme; ``value()`` is the checked one."""

    chosen = Signal(str)
    #: Palette tokens the switch is painted with.
    TOKENS = ("panel", "line", "accent", "accent_ink", "muted")

    def __init__(self, palette: UiPalette, titles: dict[str, str], current: str) -> None:
        super().__init__()
        self.palette_ = palette
        layout = QHBoxLayout(self)
        layout.setContentsMargins(PADDING_PX, PADDING_PX, PADDING_PX, PADDING_PX)
        layout.setSpacing(GAP_PX)
        self.group = QButtonGroup(self)
        for index, value in enumerate(ORDER):
            button = _ThemeButton(value, titles[value])
            button.setChecked(value == current)
            self.group.addButton(button, index)
            layout.addWidget(button)
        self.setFixedSize(self.sizeHint())
        self._position = float(self.group.checkedId())
        self._slide = QVariantAnimation(self)
        self._slide.setDuration(SLIDE_MS)
        self._slide.setEasingCurve(bezier(0.34, 1.45, 0.64, 1.0))      # overshoots a little, like a spring
        self._slide.valueChanged.connect(self._on_slide)
        self.group.idClicked.connect(self._on_click)
        self._shown = current
        self.set_palette_colors(palette)

    def value(self) -> str:
        return ORDER[self.group.checkedId()]

    def set_value(self, theme: str) -> None:
        """Follow a choice made elsewhere (no signal)."""
        previous, self._shown = self._shown, theme
        self.group.button(ORDER.index(theme)).setChecked(True)
        self.slide_from(previous)

    def _on_click(self, index: int) -> None:
        if ORDER[index] != self._shown:
            previous, self._shown = self._shown, ORDER[index]
            self.slide_from(previous)
            self.chosen.emit(self._shown)

    def slide_from(self, previous: str) -> None:
        """Move the highlight from ``previous`` to the checked button and play its icon animation."""
        target = float(self.group.checkedId())
        self._slide.stop()
        if reduced_motion() or ORDER.index(previous) == target:
            self._on_slide(target)
            return
        self._slide.setStartValue(float(ORDER.index(previous)))
        self._slide.setEndValue(target)
        self._slide.start()
        self.group.checkedButton().pop()

    def _on_slide(self, value: float) -> None:
        self._position = float(value)
        self._color_icons()
        self.update()

    def set_palette_colors(self, palette: UiPalette) -> None:
        """Paint with ``palette`` (a mix of two palettes while a theme change fades)."""
        self.palette_ = palette
        self._color_icons()
        self.update()

    def _color_icons(self) -> None:
        for index, button in enumerate(self.group.buttons()):
            covered = abs(self._position - index) < 0.5          # the highlight is (mostly) below this icon
            button.color = QColor(self.palette_.accent_ink if covered else self.palette_.muted)
            button.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(self.palette_.line), 1))
        painter.setBrush(QColor(self.palette_.panel))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 12, 12)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self.palette_.accent))
        left = PADDING_PX + self._position * (BUTTON.width() + GAP_PX)
        painter.drawRoundedRect(QRectF(left, PADDING_PX, BUTTON.width(), BUTTON.height()), 9, 9)
