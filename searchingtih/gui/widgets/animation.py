"""Light UI animations: page and tab fade/slide-in, counting numbers.

``set_reduced_motion(True)`` (the "Reduce animations" setting) turns every animation here and in the
widgets that ask :func:`reduced_motion` into an immediate change.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import QEasingCurve, QPointF, QPropertyAnimation, QRectF, QTimer, QVariantAnimation
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QGraphicsOpacityEffect, QTabWidget, QWidget

#: Duration of page / tab transitions (ms).
DURATION_MS = 600
#: Distance a page slides up while it fades in (px).
SLIDE_PX = 14
#: Duration of a counting number (ms).
COUNT_MS = 1200
#: Delay between the parts of a page that enters (ms), and how many are animated.
STEP_MS, MAX_STEPS = 80, 9

_reduced = False


def bezier(x1: float, y1: float, x2: float, y2: float) -> QEasingCurve:
    """The CSS ``cubic-bezier(x1, y1, x2, y2)`` timing function."""
    curve = QEasingCurve(QEasingCurve.Type.BezierSpline)
    curve.addCubicBezierSegment(QPointF(x1, y1), QPointF(x2, y2), QPointF(1.0, 1.0))
    return curve


def ease() -> QEasingCurve:
    """``--ease`` of docs/ARAYUZ.md: fast start, long soft end."""
    return bezier(0.22, 0.8, 0.3, 1.0)


def set_reduced_motion(enabled: bool) -> None:
    """Switch all interface animations off (``True``) or on."""
    global _reduced
    _reduced = bool(enabled)


def reduced_motion() -> bool:
    """True when animations are switched off."""
    return _reduced


class _Rise(QGraphicsOpacityEffect):
    """Fades in while rising to its place; only the picture moves, so layouts are not disturbed."""

    def boundingRectFor(self, rect: QRectF) -> QRectF:  # noqa: N802 - Qt API
        return rect.adjusted(0, 0, 0, SLIDE_PX)

    def draw(self, painter: QPainter) -> None:
        painter.save()
        painter.translate(0, SLIDE_PX * (1 - self.opacity()))
        super().draw(painter)
        painter.restore()


def fade_in(widget: QWidget, slide: bool = False, delay_ms: int = 0) -> None:
    """Fade a newly shown widget in (optionally sliding up); the opacity effect is removed afterwards
    so charts render normally."""
    if _reduced:
        return
    effect = _Rise(widget) if slide else QGraphicsOpacityEffect(widget)
    effect.setOpacity(0.0)
    widget.setGraphicsEffect(effect)
    animation = QPropertyAnimation(effect, b"opacity", effect)   # owned by the effect: both go together
    animation.setDuration(DURATION_MS)
    animation.setStartValue(0.0)
    animation.setEndValue(1.0)
    animation.setEasingCurve(ease())
    # Remove the effect on the next event-loop turn, never inside the animation's own signal
    # (deleting the animation's target there crashes Qt); skipped if the widget is gone.
    animation.finished.connect(lambda: QTimer.singleShot(0, widget, lambda: _drop_effect(widget, effect)))
    if delay_ms:
        QTimer.singleShot(delay_ms, animation, animation.start)
    else:
        animation.start()


def enter(page: QWidget, parts: Sequence[QWidget]) -> None:
    """Page entrance (``.view`` / ``.st`` of docs/ARAYUZ.md): its parts appear one shortly after the other."""
    if _reduced:
        return
    shown = [part for part in parts if part.isVisible() and not part.visibleRegion().isEmpty()][:MAX_STEPS]
    for index, part in enumerate(shown):
        fade_in(part, slide=True, delay_ms=index * STEP_MS)


def _drop_effect(widget: QWidget, effect: QGraphicsOpacityEffect) -> None:
    if widget.graphicsEffect() is effect:
        widget.setGraphicsEffect(None)   # deletes the effect and its animation


def animate_tabs(tabs: QTabWidget) -> None:
    """Fade every newly selected tab of ``tabs`` in."""
    tabs.currentChanged.connect(lambda _: tabs.isVisible() and fade_in(tabs.currentWidget()))


def count_up(owner: QWidget, value: int, show: Callable[[int], None]) -> None:
    """Show ``value`` counting up from 0 (``show`` receives each intermediate integer)."""
    if _reduced:
        animation = getattr(owner, "_count_animation", None)
        if animation is not None:
            animation.stop()
        show(int(value))
        return
    animation = getattr(owner, "_count_animation", None)
    if animation is None:                     # one animation per owner, reused on every refresh
        animation = QVariantAnimation(owner)
        animation.setDuration(COUNT_MS)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        animation.valueChanged.connect(lambda v: owner._count_show(int(v)))
        owner._count_animation = animation
    animation.stop()
    owner._count_show = show
    animation.setStartValue(0)
    animation.setEndValue(int(value))
    show(0)
    animation.start()
