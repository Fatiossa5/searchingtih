"""Message that slides in from the right (``.toast`` of docs/ARAYUZ.md), optionally with one action."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, QPoint, QPropertyAnimation, Qt, QTimer
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from searchingtih.gui.widgets.animation import ease, reduced_motion
from searchingtih.gui.widgets.common import plain_tip

#: Slide (ms), distance to the window edges (px), widest message (px).
SLIDE_MS, EDGE_PX, MAX_PX = 600, 20, 460
#: How long a plain message / one with an action stays (ms).
PLAIN_MS, ACTION_MS = 2800, 8000


class Toast(QFrame):
    """Child of the window's root widget, always above the pages."""

    def __init__(self, parent: QWidget, close_text: str) -> None:
        super().__init__(parent)
        self.setObjectName("toast")
        self.top = EDGE_PX
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 12, 12, 12)
        layout.setSpacing(10)
        self.label = QLabel()
        self.label.setObjectName("toastText")
        self.label.setTextFormat(Qt.TextFormat.PlainText)        # names come from the data
        self.label.setWordWrap(True)
        self.action = QPushButton()
        self.action.setObjectName("toastAction")
        self.action.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_button = QPushButton("×")
        self.close_button.setObjectName("toastClose")
        self.close_button.setFixedSize(26, 26)
        self.close_button.setAccessibleName(close_text)
        self.close_button.setToolTip(close_text)
        layout.addWidget(self.label, 1)
        layout.addWidget(self.action)
        layout.addWidget(self.close_button)
        self._slide = QPropertyAnimation(self, b"pos", self)
        self._slide.setDuration(SLIDE_MS)
        self._slide.setEasingCurve(ease())
        self._slide.finished.connect(self._after_slide)
        self._leaving = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._timeout)
        self.on_timeout: Callable[[], None] = self.leave
        self.wheel_target: Callable[[], QWidget] | None = None    # what the wheel turns below the message
        parent.installEventFilter(self)
        self.hide()

    def show_message(self, text: str, action: str = "", animate: bool = True, tip: str = "") -> None:
        """Slide in with ``text``; ``action`` is the label of the button, ``tip`` a tooltip (none if empty)."""
        self.label.setText(text)
        self.label.setToolTip(plain_tip(tip) if tip else "")
        self.label.setMinimumWidth(min(MAX_PX - 90, self.label.fontMetrics().horizontalAdvance(text) + 4))
        self.action.setText(action)
        self.action.setVisible(bool(action))
        self.setMaximumWidth(MAX_PX + 120)
        self.adjustSize()
        self._leaving = False
        self._slide.stop()
        target = self._place()
        self.show()
        self.raise_()
        if animate and not reduced_motion():
            self.move(self.parentWidget().width() + EDGE_PX, target.y())
            self._slide.setStartValue(self.pos())
            self._slide.setEndValue(target)
            self._slide.start()
        else:
            self.move(target)
        self._timer.start(ACTION_MS if action else PLAIN_MS)

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self.wheel_target is not None:
            QApplication.sendEvent(self.wheel_target(), event)

    def leave(self) -> None:
        """Slide out again."""
        self._timer.stop()
        if not self.isVisible() or self._leaving:
            return
        self._slide.stop()
        if reduced_motion() or not self.window().isVisible():
            self.hide()
            return
        self._leaving = True
        self._slide.setStartValue(self.pos())
        self._slide.setEndValue(QPoint(self.parentWidget().width() + EDGE_PX, self.y()))
        self._slide.start()

    def _timeout(self) -> None:
        if not self.window().isActiveWindow() and self.action.isVisible() or self.underMouse():
            self._timer.start(PLAIN_MS)                 # nobody has seen it yet, or it is being read
        else:
            self.on_timeout()

    def _after_slide(self) -> None:
        if self._leaving:
            self._leaving = False
            self.hide()

    def _place(self) -> QPoint:
        return QPoint(self.parentWidget().width() - self.width() - EDGE_PX, self.top)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Resize and self.isVisible() and not self._leaving:
            self._slide.stop()
            self.move(self._place())
        return False
