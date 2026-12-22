"""Centered, animated circle shown over the window while a dataset is analysed and when it is done."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEasingCurve, QEvent, QObject, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsOpacityEffect, QPushButton, QWidget

from searchingtih.gui.theme import UiPalette
from searchingtih.gui.widgets.animation import reduced_motion

#: Diameter of the circle (px).
CIRCLE_PX = 190
#: One turn of the spinning arc (ms).
SPIN_MS = 1100
#: Check-mark drawing / fade durations and how long the "done" state stays visible (ms).
CHECK_MS = 650
FADE_MS = 300
DONE_HOLD_MS = 1300
#: Card behind the circle and its captions (px).
CARD_W = 520
CARD_ABOVE_PX = 34
CARD_BELOW_PX = 150
#: The circle sits this much above the window center; the buttons this far below the circle (px).
CIRCLE_LIFT_PX = 30
BUTTON_GAP_PX = 78
#: Space between the "cancel" and "continue in background" buttons (px).
BUTTON_SPACING_PX = 12
#: Glide of the progress ring to a new value (ms).
PROGRESS_MS = 400


class AnalysisOverlay(QWidget):
    """Covers its parent: a dimmed backdrop and a circle with a spinning arc and the progress
    (``show_running`` / ``set_progress``), then a drawn check mark (``show_done``) before fading out."""

    cancel_requested = Signal()
    background_requested = Signal()

    def __init__(self, parent: QWidget, palette: UiPalette, cancel_text: str,
                 percent: Callable[[int], str] = lambda value: f"{value}%", background_text: str = "") -> None:
        """``percent`` formats the number in the circle (translated: '%42' in Turkish);
        ``background_text``: label of the button that hides the overlay while the analysis goes on
        (no button if empty)."""
        super().__init__(parent)
        self.palette = palette
        self._percent = percent
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)   # keys never reach the window behind
        self._mode = "hidden"
        self._fraction = 0.0
        self._angle = 0.0
        self._check = 0.0
        self._title = ""
        self._detail = ""
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self.cancel_button = QPushButton(cancel_text, self)
        self.cancel_button.clicked.connect(self.cancel_requested)
        self.background_button = QPushButton(background_text, self)
        self.background_button.setObjectName("primary")
        self.background_button.clicked.connect(self.background_requested)
        self._has_background = bool(background_text)
        self.setAccessibleName(cancel_text)
        self._spin = QVariantAnimation(self)
        self._spin.setStartValue(0.0)
        self._spin.setEndValue(360.0)
        self._spin.setDuration(SPIN_MS)
        self._spin.setLoopCount(-1)
        self._spin.valueChanged.connect(self._on_spin)
        self._progress = QVariantAnimation(self)
        self._progress.setDuration(PROGRESS_MS)
        self._progress.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._progress.valueChanged.connect(self._on_progress)
        self._check_anim = QVariantAnimation(self)
        self._check_anim.setStartValue(0.0)
        self._check_anim.setEndValue(1.0)
        self._check_anim.setDuration(CHECK_MS)
        self._check_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._check_anim.valueChanged.connect(self._on_check)
        self._fade = QGraphicsOpacityEffect(self)
        self._fade.setOpacity(1.0)
        self.setGraphicsEffect(self._fade)
        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setDuration(FADE_MS)
        self._fade_anim.valueChanged.connect(lambda v: self._fade.setOpacity(float(v)))
        self._fade_anim.finished.connect(self._after_fade)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._fade_out)
        parent.installEventFilter(self)
        self.hide()

    # ------------------------------------------------------------------ state
    @property
    def mode(self) -> str:
        """``hidden``, ``running`` or ``done``."""
        return self._mode

    def show_running(self, title: str, fraction: float = 0.0) -> None:
        """Show the spinner (called when an analysis starts, or after a rebuild while one runs)."""
        self._hide_timer.stop()
        self._fade_anim.stop()
        self._mode, self._title, self._detail = "running", title, ""
        self._progress.stop()
        self._fraction = max(0.0, min(1.0, fraction))
        self.cancel_button.show()
        self.background_button.setVisible(self._has_background)
        if not reduced_motion():
            self._spin.start()
        self._appear()

    def resume_motion(self) -> None:
        """Turn the arc again after animations were held back (:meth:`show_running` during a rebuild)."""
        if self._mode == "running" and not reduced_motion():
            self._spin.start()

    def set_progress(self, fraction: float, detail: str) -> None:
        """Glide the progress ring to ``fraction`` (0–1) and show the current stage."""
        self._detail = detail
        self.setAccessibleDescription(detail)
        self._progress.stop()
        if reduced_motion():
            self._fraction = max(self._fraction, min(1.0, fraction))
            self.update()
            return
        self._progress.setStartValue(self._fraction)
        self._progress.setEndValue(max(self._fraction, min(1.0, fraction)))
        self._progress.start()
        self.update()

    def show_done(self, title: str, detail: str) -> None:
        """Fill the ring, draw a check mark, then fade out."""
        self._spin.stop()
        self._progress.stop()
        self._mode, self._title, self._detail, self._fraction = "done", title, detail, 1.0
        self.cancel_button.hide()
        self.background_button.hide()
        self._appear()
        if reduced_motion():
            self._check = 1.0
        else:
            self._check_anim.start()
        self._hide_timer.start(CHECK_MS + DONE_HOLD_MS)

    def dismiss(self) -> None:
        """Hide at once (failure or cancel)."""
        for animation in (self._spin, self._progress, self._check_anim, self._fade_anim):
            animation.stop()
        self._hide_timer.stop()
        self._mode = "hidden"
        self.hide()

    def _appear(self) -> None:
        self.setGeometry(self.parentWidget().rect())
        self.setAccessibleName(self._title)
        if not self.isVisible():
            self._fade.setOpacity(1.0 if reduced_motion() else 0.0)
            self.show()
        if reduced_motion():
            self._fade_anim.stop()
            self._fade.setOpacity(1.0)
        elif self._fade.opacity() < 1.0:     # hidden, or caught in the middle of a fade-out
            self._fade_anim.stop()
            self._fade_anim.setStartValue(self._fade.opacity())
            self._fade_anim.setEndValue(1.0)
            self._fade_anim.start()
        self.raise_()
        self.setFocus()
        self._place_button()
        self.update()

    def _fade_out(self) -> None:
        if reduced_motion():
            self.dismiss()
            return
        self._fade_anim.stop()
        self._fade_anim.setStartValue(self._fade.opacity())
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _after_fade(self) -> None:
        if self._mode == "done" and self._fade.opacity() <= 0.01:   # end of the fade-out, not the fade-in
            self.dismiss()

    # ------------------------------------------------------------------ animation slots
    def _on_spin(self, value: float) -> None:
        self._angle = float(value)
        self.update(self._circle().toAlignedRect().adjusted(-4, -4, 4, 4))   # not the whole window

    def _on_progress(self, value: float) -> None:
        self._fraction = float(value)
        self.update(self._circle().toAlignedRect().adjusted(-4, -4, 4, 4))

    def _on_check(self, value: float) -> None:
        self._check = float(value)
        self.update(self._circle().toAlignedRect().adjusted(-4, -4, 4, 4))

    # ------------------------------------------------------------------ geometry / painting
    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if obj is self.parentWidget() and event.type() == QEvent.Type.Resize and self.isVisible():
            self.setGeometry(obj.rect())
            self._place_button()
        return False

    def _circle(self) -> QRectF:
        center = self.rect().center()
        return QRectF(center.x() - CIRCLE_PX / 2, center.y() - CIRCLE_PX / 2 - CIRCLE_LIFT_PX, CIRCLE_PX, CIRCLE_PX)

    def _place_button(self) -> None:
        """Center the visible buttons side by side under the circle's captions."""
        buttons = [self.cancel_button] + ([self.background_button] if self._has_background else [])
        for button in buttons:
            button.adjustSize()
        total = sum(b.width() for b in buttons) + BUTTON_SPACING_PX * (len(buttons) - 1)
        circle = self._circle()
        x = circle.center().x() - total / 2
        for button in buttons:
            button.move(int(x), int(circle.bottom() + BUTTON_GAP_PX))
            x += button.width() + BUTTON_SPACING_PX

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        palette = self.palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(palette.backdrop))
        circle = self._circle()
        accent = QColor(palette.accent)
        card = QRectF(circle.center().x() - CARD_W / 2, circle.top() - CARD_ABOVE_PX, CARD_W,
                      CIRCLE_PX + CARD_ABOVE_PX + CARD_BELOW_PX)
        painter.setPen(QPen(QColor(palette.panel_border), 1))
        painter.setBrush(QColor(palette.panel))
        painter.drawRoundedRect(card, 18, 18)
        ring = circle.adjusted(8, 8, -8, -8)
        painter.setPen(QPen(QColor(palette.border), 8))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(ring)
        pen = QPen(accent, 8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        if self._mode == "running":
            if self._fraction > 0:
                painter.drawArc(ring, 90 * 16, -int(self._fraction * 360 * 16))
            spin = QPen(QColor(palette.accent_hover), 3)
            spin.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(spin)
            inner = ring.adjusted(16, 16, -16, -16)
            painter.drawArc(inner, int((90 - self._angle) * 16), 100 * 16)
            painter.drawArc(inner, int((270 - self._angle) * 16), 40 * 16)
            self._text(painter, ring, self._percent(int(round(self._fraction * 100))), 30)
        else:
            painter.drawEllipse(ring)
            self._draw_check(painter, ring)
        self._caption(painter, circle)
        painter.end()

    def _draw_check(self, painter: QPainter, ring: QRectF) -> None:
        if self._check <= 0:
            return
        c, r = ring.center(), ring.width() / 2
        points = [(c.x() - r * 0.38, c.y() + r * 0.02), (c.x() - r * 0.1, c.y() + r * 0.3),
                  (c.x() + r * 0.42, c.y() - r * 0.28)]
        first = ((points[1][0] - points[0][0]) ** 2 + (points[1][1] - points[0][1]) ** 2) ** 0.5
        second = ((points[2][0] - points[1][0]) ** 2 + (points[2][1] - points[1][1]) ** 2) ** 0.5
        drawn = self._check * (first + second)
        path = QPainterPath()
        path.moveTo(*points[0])
        if drawn <= first:
            t = drawn / first
            path.lineTo(points[0][0] + (points[1][0] - points[0][0]) * t, points[0][1] + (points[1][1] - points[0][1]) * t)
        else:
            t = (drawn - first) / second
            path.lineTo(*points[1])
            path.lineTo(points[1][0] + (points[2][0] - points[1][0]) * t, points[1][1] + (points[2][1] - points[1][1]) * t)
        pen = QPen(QColor(self.palette.accent), 10)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawPath(path)

    def _text(self, painter: QPainter, rect: QRectF, text: str, size: int) -> None:
        font = QFont(self.font())
        font.setPixelSize(size)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(self.palette.text_strong))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _caption(self, painter: QPainter, circle: QRectF) -> None:
        width = CARD_W - 40
        font = QFont(self.font())
        font.setPixelSize(17)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(self.palette.text_strong))
        title = QRectF(circle.center().x() - width / 2, circle.bottom() + 22, width, 26)
        painter.drawText(title, Qt.AlignmentFlag.AlignCenter, self._title)
        font.setPixelSize(13)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        painter.setPen(QColor(self.palette.muted))
        detail = QRectF(title.left(), title.bottom() + 2, width, 22)
        painter.drawText(detail, Qt.AlignmentFlag.AlignCenter,
                         painter.fontMetrics().elidedText(self._detail, Qt.TextElideMode.ElideMiddle, int(width)))

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.key_pressed(event.key() == Qt.Key.Key_Escape)
        event.accept()   # never passed on to the window behind

    def key_pressed(self, escape: bool) -> None:
        """Esc cancels a running analysis; any key skips the rest of the "done" pause."""
        if escape and self._mode == "running":
            self.cancel_requested.emit()
        elif self._mode == "done":
            self._hide_timer.stop()
            self._fade_out()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        event.accept()   # the window behind stays untouched while the overlay is shown
        if self._mode == "done":
            self._hide_timer.stop()
            self._fade_out()     # a click skips the rest of the "done" pause
