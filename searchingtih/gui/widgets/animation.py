"""Light UI animations (about 250 ms): page fade-in and smooth progress bar."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QTimer
from PySide6.QtWidgets import QGraphicsOpacityEffect, QProgressBar, QWidget

#: Duration of every UI animation (ms).
DURATION_MS = 250


def fade_in(widget: QWidget) -> None:
    """Fade a newly shown page in; the opacity effect is removed afterwards (charts render normally)."""
    effect = QGraphicsOpacityEffect(widget)
    effect.setOpacity(0.0)
    widget.setGraphicsEffect(effect)
    animation = QPropertyAnimation(effect, b"opacity", effect)   # owned by the effect: both go together
    animation.setDuration(DURATION_MS)
    animation.setStartValue(0.0)
    animation.setEndValue(1.0)
    animation.setEasingCurve(QEasingCurve.Type.OutCubic)
    # Remove the effect on the next event-loop turn, never inside the animation's own signal
    # (deleting the animation's target there crashes Qt); skipped if the widget is gone.
    animation.finished.connect(lambda: QTimer.singleShot(0, widget, lambda: _drop_effect(widget, effect)))
    animation.start()


def _drop_effect(widget: QWidget, effect: QGraphicsOpacityEffect) -> None:
    if widget.graphicsEffect() is effect:
        widget.setGraphicsEffect(None)   # deletes the effect and its animation


class SmoothProgress(QProgressBar):
    """Progress bar that glides to each new value instead of jumping."""

    def __init__(self) -> None:
        super().__init__()
        self._animation = QPropertyAnimation(self, b"value", self)
        self._animation.setDuration(DURATION_MS)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)

    def animate_to(self, value: int) -> None:
        """Move smoothly to ``value`` (0–100); going back (a new run) jumps."""
        self._animation.stop()
        if value <= self.value():
            self.setValue(value)
            return
        self._animation.setStartValue(self.value())
        self._animation.setEndValue(value)
        self._animation.start()

    def reset_to(self, value: int) -> None:
        """Set immediately (no animation)."""
        self._animation.stop()
        self.setValue(value)
