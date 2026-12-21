"""Light UI animations: page and tab fade/slide-in, counting numbers.

``set_reduced_motion(True)`` (the "Reduce animations" setting) turns every animation here and in the
widgets that ask :func:`reduced_motion` into an immediate change.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, QTimer, QVariantAnimation
from PySide6.QtWidgets import QGraphicsOpacityEffect, QTabWidget, QWidget
from shiboken6 import isValid

#: Duration of page / tab transitions (ms).
DURATION_MS = 250
#: Distance a page slides up while it fades in (px).
SLIDE_PX = 14
#: Duration of a counting number (ms).
COUNT_MS = 700

_reduced = False


def set_reduced_motion(enabled: bool) -> None:
    """Switch all interface animations off (``True``) or on."""
    global _reduced
    _reduced = bool(enabled)


def reduced_motion() -> bool:
    """True when animations are switched off."""
    return _reduced


def fade_in(widget: QWidget, slide: bool = False) -> None:
    """Fade a newly shown widget in (optionally sliding up); the opacity effect is removed afterwards
    so charts render normally."""
    if _reduced:
        return
    effect = QGraphicsOpacityEffect(widget)
    effect.setOpacity(0.0)
    widget.setGraphicsEffect(effect)
    animation = QPropertyAnimation(effect, b"opacity", effect)   # owned by the effect: both go together
    animation.setDuration(DURATION_MS)
    animation.setStartValue(0.0)
    animation.setEndValue(1.0)
    animation.setEasingCurve(QEasingCurve.Type.OutCubic)
    if slide:
        running = getattr(widget, "_slide_animation", None)
        if running is not None and isValid(running) and running.state() == QPropertyAnimation.State.Running:
            home = running.endValue()                # a slide is still running: its target is home
            running.stop()                           # (deletes it: DeleteWhenStopped)
            widget.move(home)
        home = widget.pos()
        move = QPropertyAnimation(widget, b"pos", widget)
        move.setDuration(DURATION_MS)
        move.setStartValue(home + QPoint(0, SLIDE_PX))
        move.setEndValue(home)
        move.setEasingCurve(QEasingCurve.Type.OutCubic)
        widget._slide_animation = move
        move.start(QPropertyAnimation.DeletionPolicy.DeleteWhenStopped)
    # Remove the effect on the next event-loop turn, never inside the animation's own signal
    # (deleting the animation's target there crashes Qt); skipped if the widget is gone.
    animation.finished.connect(lambda: QTimer.singleShot(0, widget, lambda: _drop_effect(widget, effect)))
    animation.start()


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
