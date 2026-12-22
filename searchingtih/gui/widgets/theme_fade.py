"""One soft, simultaneous transition for changes that rebuild whole windows (theme, language).

Before the change every window is covered by a picture of itself. The rebuild happens unseen below
it, then all covers fade from the old to the new picture on one clock — title bars included, through
the ``step`` callback — so no part of the interface changes earlier than another. Widgets passed as ``live`` (the
theme switch) stay visible through the cover, so their own movement is seen during the fade.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import QElapsedTimer, QEvent, QObject, QPoint, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QPainter, QPainterPath, QPixmap, QRegion
from PySide6.QtWidgets import QWidget
from shiboken6 import isValid

from searchingtih.gui.widgets.animation import bezier, reduced_motion
from searchingtih.gui.widgets.common import charts_pending

#: Duration of the fade (ms) and its curve below: the values of docs/ARAYUZ.md.
FADE_MS = 550
#: Corner radius of the opening left for a live widget (px).
LIVE_RADIUS_PX = 12
#: Longest wait for the visible charts of the rebuilt page before the fade starts anyway (ms).
CHARTS_WAIT_MS = 900
#: Time for the layout of the last chart before the new picture is taken (ms).
SETTLE_MS = 30


class _Cover(QWidget):
    """Opaque picture over a whole window; blends from ``old`` to ``new``."""

    def __init__(self, window: QWidget) -> None:
        old = window.grab()
        super().__init__(window)
        self.old, self.new, self.progress = old, None, 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)       # nothing below is repainted per frame
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setGeometry(window.rect())
        window.installEventFilter(self)
        self.show()
        self.raise_()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Resize:
            self.setGeometry(self.parentWidget().rect())
        return False

    def capture(self, live: Sequence[QWidget]) -> None:
        """Take the picture of the rebuilt window (without this cover) and leave openings for ``live``."""
        self.hide()
        self.new: QPixmap | None = self.parentWidget().grab()
        region = QRegion(self.rect())
        for widget in live:
            if isValid(widget) and widget.window() is self.parentWidget().window() and widget.isVisible():
                path = QPainterPath()
                # One pixel inside the widget's edge, so nothing of the new background shows around it.
                area = QRectF(widget.rect()).translated(widget.mapTo(self.parentWidget(), QPoint(0, 0)))
                path.addRoundedRect(area.adjusted(1, 1, -1, -1), LIVE_RADIUS_PX - 1, LIVE_RADIUS_PX - 1)
                region -= QRegion(path.toFillPolygon().toPolygon())
        self.setMask(region)
        self.show()
        self.raise_()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        for picture, opacity in ((self.new, 1.0), (self.old, 1.0 - self.progress)):
            if picture is not None and opacity > 0:
                painter.setOpacity(opacity)
                painter.drawPixmap(QRectF(self.rect()), picture, QRectF(picture.rect()))


class LookTransition(QObject):
    """Covers ``windows`` on creation; :meth:`start` fades to their new look and deletes itself."""

    def __init__(self, windows: Sequence[QWidget], owner: QObject) -> None:
        super().__init__(owner)
        self._covers = [] if reduced_motion() else [_Cover(w) for w in windows if w.isVisible()]
        self._step: Callable[[float], None] = lambda _: None
        self._live: list[QWidget] = []
        self._on_fade: Callable[[], None] = lambda: None
        self._waited = QElapsedTimer()
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(FADE_MS)
        self._animation.setStartValue(0.0)
        self._animation.setEndValue(1.0)
        self._animation.setEasingCurve(bezier(0.4, 0.0, 0.2, 1.0))
        self._animation.valueChanged.connect(self._on_value)
        self._animation.finished.connect(self.finish)

    @property
    def active(self) -> bool:
        """False when nothing is covered (animations off, or no visible window)."""
        return bool(self._covers)

    def start(self, step: Callable[[float], None], live: Sequence[QWidget] = (),
              on_fade: Callable[[], None] = lambda: None) -> None:
        """Fade to the current look.

        ``step(progress)`` is called for every frame, last with ``1.0``; ``on_fade`` once when the fade
        begins; ``live`` widgets are not covered during the fade.
        """
        self._step, self._live, self._on_fade = step, list(live), on_fade
        for cover in self._covers:
            cover.raise_()                       # above everything that was rebuilt
        if not self.active:
            self.finish()
            return
        self._waited.start()
        QTimer.singleShot(0, self, self._begin)

    def _begin(self) -> None:
        if charts_pending() and self._waited.elapsed() < CHARTS_WAIT_MS:
            QTimer.singleShot(0, self, self._begin)
            return
        QTimer.singleShot(SETTLE_MS, self, self._fade)

    def _fade(self) -> None:
        self._covers = [cover for cover in self._covers if isValid(cover)]     # a dialog may have closed
        for cover in self._covers:
            cover.capture(self._live)
        self._step(0.0)
        self._on_fade()
        self._animation.start()

    def _on_value(self, value: float) -> None:
        for cover in self._covers:
            if isValid(cover):
                cover.progress = float(value)
                cover.update()
        self._step(float(value))

    def finish(self) -> None:
        """Show the final look at once and remove the covers (also ends a running fade)."""
        self._animation.stop()
        step, self._step = self._step, lambda _: None
        step(1.0)
        for cover in self._covers:
            if isValid(cover):
                cover.hide()
                cover.deleteLater()
        self._covers = []
        self.deleteLater()
