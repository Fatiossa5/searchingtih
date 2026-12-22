"""Mouse-wheel guard: scrolling a page never changes an unfocused spin box or combo box, nor a tab."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QScrollArea, QTabBar, QWidget

_GUARDED = (QAbstractSpinBox, QComboBox)


class WheelGuard(QObject):
    """Event filter installed on each guarded widget (never application-wide: a Python filter on the
    application would run for every event of every widget and slow the whole interface down).

    A wheel event over an unfocused spin box / combo box is not given to it; it scrolls the
    enclosing scroll area instead. Guarded widgets get ``Qt.StrongFocus`` so the wheel cannot focus
    them either: click (or Tab) first, then the wheel changes the value as usual. Tab bars never take
    the wheel: tabs are clicked, and a page scrolling past must not switch them.
    """

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Wheel and (
                isinstance(obj, QTabBar) or isinstance(obj, _GUARDED) and not obj.hasFocus()):
            area = enclosing_scroll_area(obj)
            if area is not None:
                QApplication.sendEvent(area.verticalScrollBar(), event)
            return True      # consumed: the value never changes
        return False


_GUARD: WheelGuard | None = None


def enclosing_scroll_area(widget: QWidget) -> QScrollArea | None:
    """The page ``widget`` scrolls with."""
    parent = widget.parentWidget()
    while parent is not None and not isinstance(parent, QScrollArea):
        parent = parent.parentWidget()
    return parent


def guard_wheel(root: QWidget) -> None:
    """Guard ``root`` and every spin box / combo box inside it (call again for widgets added later)."""
    global _GUARD
    if _GUARD is None:
        _GUARD = WheelGuard()
    widgets = [root] if isinstance(root, _GUARDED) else []
    widgets += root.findChildren(QAbstractSpinBox) + root.findChildren(QComboBox)
    for widget in widgets:
        widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        widget.installEventFilter(_GUARD)   # installing twice keeps a single filter
    for bar in root.findChildren(QTabBar):
        bar.installEventFilter(_GUARD)
