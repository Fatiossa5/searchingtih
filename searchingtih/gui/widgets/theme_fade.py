"""One soft, simultaneous transition for changes that rebuild whole windows (theme, language).

Before the change every window is covered by a picture of itself. The rebuild happens unseen below
it, then all covers fade from the old to the new picture on one clock — title bars included, through
the ``step`` callback — so no part of the interface changes earlier than another.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import QEasingCurve, QElapsedTimer, QEvent, QObject, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import QWidget
from shiboken6 import isValid

from searchingtih.gui.widgets.animation import reduced_motion
from searchingtih.gui.widgets.common import charts_pending

#: Duration of the fade (ms).
FADE_MS = 320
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

    def capture(self) -> None:
        """Take the picture of the rebuilt window (without this cover)."""
        self.hide()
        self.new: QPixmap | None = self.parentWidget().grab()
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
        self._waited = QElapsedTimer()
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(FADE_MS)
        self._animation.setStartValue(0.0)
        self._animation.setEndValue(1.0)
        self._animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._animation.valueChanged.connect(self._on_value)
        self._animation.finished.connect(self.finish)

    @property
    def active(self) -> bool:
        """False when nothing is covered (animations off, or no visible window)."""
        return bool(self._covers)

    def start(self, step: Callable[[float], None]) -> None:
        """Fade to the current look; ``step(progress)`` is called for every frame, last with ``1.0``."""
        self._step = step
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
            cover.capture()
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
