"""Keeps what the user sees and typed when the pages are rebuilt in another theme or language."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import (QAbstractSpinBox, QComboBox, QDoubleSpinBox, QLineEdit, QScrollArea, QSpinBox, QTabWidget, QWidget)

from searchingtih.gui.widgets.common import DataTable, charts_pending

#: Widget class → (read, write) of the part that belongs to the user, not to the page's data.
_FIELDS: tuple[tuple[type[QWidget], Callable[[Any], Any], Callable[[Any, Any], None]], ...] = (
    (QTabWidget, QTabWidget.currentIndex, QTabWidget.setCurrentIndex),
    (QLineEdit, QLineEdit.text, QLineEdit.setText),
    (QComboBox, QComboBox.currentIndex, QComboBox.setCurrentIndex),
    (QSpinBox, QSpinBox.value, QSpinBox.setValue),
    (QDoubleSpinBox, QDoubleSpinBox.value, QDoubleSpinBox.setValue),
    (DataTable, DataTable.sorting, DataTable.set_sorting),         # last: filters above fill the tables again
)
#: Quiet time after which a rebuilt page counts as laid out (ms).
SETTLED_MS = 500


class ScrollKeeper(QObject):
    """Holds a rebuilt page at ``value`` until its layout has settled.

    The page gets its height step by step (texts, charts; hidden pages only when shown) and may even be too
    tall for a moment, so setting the value once is not enough. Ends when nothing has changed for
    :data:`SETTLED_MS` while the page is visible, or as soon as the user scrolls or opens another tab.
    """

    def __init__(self, page: QScrollArea, value: int) -> None:
        super().__init__(page.verticalScrollBar())
        self.value = value
        self._active = True
        self._page, self._bar = page, page.verticalScrollBar()
        self._settled = QTimer(self)
        self._settled.setSingleShot(True)
        self._settled.setInterval(SETTLED_MS)
        self._settled.timeout.connect(self._check)
        self._bar.rangeChanged.connect(self._apply)
        self._bar.actionTriggered.connect(self.end)       # wheel, keys, arrows and dragging the handle
        for tabs in page.findChildren(QTabWidget):
            tabs.currentChanged.connect(self.end)
        self._apply()

    def _apply(self, *_: object) -> None:
        if not self._active:
            return
        self._bar.setValue(self.value)
        self._settled.start()

    def _check(self) -> None:
        if self._page.isVisible() and not charts_pending():
            self.end()
        else:
            self._settled.start()

    def end(self, *_: object) -> None:
        self._active = False                              # deleteLater leaves the connections for a moment
        self._settled.stop()
        self.setParent(None)                              # no longer found by capture()
        self.deleteLater()


def _fields(root: QWidget, kind: type[QWidget]) -> list[QWidget]:
    """The ``kind`` widgets below ``root`` without the editors inside spin and combo boxes."""
    return [w for w in root.findChildren(kind) if not isinstance(w.parentWidget(), (QAbstractSpinBox, QComboBox))]


def capture(page: QScrollArea) -> tuple[int, list[list[Any]]]:
    """Scroll position (also one still being restored), open tabs and entered values of ``page``."""
    bar = page.verticalScrollBar()
    keeper = bar.findChild(ScrollKeeper)
    return keeper.value if keeper is not None else bar.value(), [
        [read(widget) for widget in _fields(page, kind)] for kind, read, _ in _FIELDS]


def restore(page: QScrollArea, state: tuple[int, list[list[Any]]]) -> None:
    """Apply :func:`capture`'s result to the rebuilt ``page``; parts that no longer match are left alone."""
    scroll, values = state
    for (kind, read, write), old in zip(_FIELDS, values):
        widgets = _fields(page, kind)
        if len(widgets) == len(old):
            for widget, value in zip(widgets, old):
                if read(widget) != value:
                    write(widget, value)
    if scroll:
        ScrollKeeper(page, scroll)
