"""Mouse-wheel guard: scrolling a page never changes an unfocused spin box or combo box."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QScrollArea, QWidget

_GUARDED = (QAbstractSpinBox, QComboBox)


class WheelGuard(QObject):
    """Application-wide event filter.

    A wheel event over an unfocused spin box / combo box is not given to it; it scrolls the
    enclosing scroll area instead. Guarded widgets get ``Qt.StrongFocus`` so the wheel cannot focus
    them either: click (or Tab) first, then the wheel changes the value as usual.
    """

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Wheel and isinstance(obj, _GUARDED):
            obj.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            if not obj.hasFocus():
                area = _scroll_area(obj)
                if area is not None:
                    QApplication.sendEvent(area.verticalScrollBar(), event)
                return True      # consumed: the value never changes
        return False


def _scroll_area(widget: QWidget) -> QScrollArea | None:
    parent = widget.parentWidget()
    while parent is not None and not isinstance(parent, QScrollArea):
        parent = parent.parentWidget()
    return parent


def install_wheel_guard(app: QApplication) -> None:
    """Install the guard once per application (idempotent)."""
    if getattr(app, "_wheel_guard", None) is None:
        app._wheel_guard = WheelGuard(app)
        app.installEventFilter(app._wheel_guard)
