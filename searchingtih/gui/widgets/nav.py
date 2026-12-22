"""Top navigation tabs with a sliding underline, and an animated on/off switch."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import (QEasingCurve, QEvent, QObject, QPropertyAnimation, QRect, QRectF, QSize, Qt, Signal,
                            QVariantAnimation)
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QButtonGroup, QFrame, QHBoxLayout, QPushButton, QWidget

from searchingtih.gui.theme import UiPalette
from searchingtih.gui.widgets.animation import DURATION_MS, reduced_motion

#: Height of the underline under the selected tab (px).
INDICATOR_PX = 3
#: Slide of a toggle switch's knob (ms).
TOGGLE_MS = 160


class NavBar(QWidget):
    """A row of checkable tab buttons; ``selected(index)`` is emitted when the user picks one."""

    selected = Signal(int)

    def __init__(self, labels: Sequence[str]) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, INDICATOR_PX + 2)
        layout.setSpacing(2)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        for index, text in enumerate(labels):
            button = QPushButton(text)
            button.setObjectName("navTab")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _=False, i=index: self.selected.emit(i))
            button.installEventFilter(self)
            self.group.addButton(button, index)
            layout.addWidget(button)
        self.indicator = QFrame(self)
        self.indicator.setObjectName("navIndicator")
        self.indicator.hide()
        self._slide = QPropertyAnimation(self.indicator, b"geometry", self)
        self._slide.setDuration(DURATION_MS)
        self._slide.setEasingCurve(QEasingCurve.Type.OutCubic)

    def button(self, index: int) -> QAbstractButton | None:
        return self.group.button(index)

    def set_current(self, index: int, animate: bool = True) -> None:
        """Check tab ``index`` and move the underline under it."""
        button = self.group.button(index)
        if button is None:
            return
        button.setChecked(True)
        self._move_indicator(animate and self.indicator.isVisible())

    def _target(self) -> QRect | None:
        button = self.group.checkedButton()
        if button is None:
            return None
        geometry = button.geometry()
        return QRect(geometry.left() + 10, self.height() - INDICATOR_PX - 1, geometry.width() - 20, INDICATOR_PX)

    def _move_indicator(self, animate: bool) -> None:
        target = self._target()
        if target is None or target.width() <= 0:
            return
        self._slide.stop()
        if animate and not reduced_motion():
            self._slide.setStartValue(self.indicator.geometry())
            self._slide.setEndValue(target)
            self._slide.start()
        else:
            self.indicator.setGeometry(target)
        self.indicator.show()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move) and obj is self.group.checkedButton():
            self._move_indicator(False)    # first layout and window resizes: follow the tab at once
        return False


class ToggleSwitch(QAbstractButton):
    """Checkable pill switch whose knob slides between off and on."""

    def __init__(self, palette: UiPalette, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.palette_ = palette
        self.setCheckable(True)
        self.setFixedSize(self.sizeHint())          # never stretched by a form layout
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._position = 0.0
        self._anim = QVariantAnimation(self)        # one animation, restarted on every toggle
        self._anim.setDuration(TOGGLE_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_value)
        self.toggled.connect(self._animate)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(42, 24)

    def setChecked(self, checked: bool) -> None:  # noqa: N802 - Qt API
        """Programmatic change: jump to the new state (a click animates)."""
        super().setChecked(checked)
        self._anim.stop()
        self._position = 1.0 if checked else 0.0
        self.update()

    def _animate(self, checked: bool) -> None:
        self._anim.stop()
        if reduced_motion():
            self._on_value(1.0 if checked else 0.0)
            return
        self._anim.setStartValue(self._position)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def _on_value(self, value: float) -> None:
        self._position = float(value)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        palette = self.palette_
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        track = QRectF(1, 2, self.width() - 2, self.height() - 4)
        off, on = QColor(palette.border), QColor(palette.accent)
        p = self._position
        color = QColor(int(off.red() + (on.red() - off.red()) * p), int(off.green() + (on.green() - off.green()) * p),
                       int(off.blue() + (on.blue() - off.blue()) * p))
        if not self.isEnabled():
            color.setAlpha(110)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(track, track.height() / 2, track.height() / 2)
        knob = track.height() - 6
        x = track.left() + 3 + (track.width() - knob - 6) * p
        painter.setPen(QPen(QColor(palette.indicator), 0.8))     # visible on the light theme's pale track
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QRectF(x, track.top() + 3, knob, knob))
        painter.end()
