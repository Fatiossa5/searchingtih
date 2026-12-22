"""Page tabs with a sliding pill, and an animated on/off switch (docs/ARAYUZ.md, section 3)."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import (QEvent, QObject, QPropertyAnimation, QRect, QRectF, QSize, Qt, Signal,
                            QVariantAnimation)
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QButtonGroup, QFrame, QHBoxLayout, QPushButton, QWidget

from searchingtih.gui.theme import UiPalette, mix_color
from searchingtih.gui.widgets.animation import ease, reduced_motion

#: Room around the tabs inside their rounded plate (px), and the pill's slide (ms).
PILL_INSET_PX, PILL_MS = 5, 500
#: Toggle switch: size, knob diameter and its slide (ms).
SWITCH, KNOB_PX, TOGGLE_MS = QSize(44, 26), 20, 400


class NavBar(QFrame):
    """A row of checkable tab buttons; ``selected(index)`` is emitted when the user picks one."""

    selected = Signal(int)

    def __init__(self, labels: Sequence[str]) -> None:
        super().__init__()
        self.setObjectName("navBar")
        self.indicator = QFrame(self)              # first child: below the buttons
        self.indicator.setObjectName("navIndicator")
        self.indicator.hide()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(PILL_INSET_PX, PILL_INSET_PX, PILL_INSET_PX, PILL_INSET_PX)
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
        self._slide = QPropertyAnimation(self.indicator, b"geometry", self)
        self._slide.setDuration(PILL_MS)
        self._slide.setEasingCurve(ease())

    def button(self, index: int) -> QAbstractButton | None:
        return self.group.button(index)

    def set_current(self, index: int, animate: bool = True) -> None:
        """Check tab ``index`` and move the pill below it."""
        button = self.group.button(index)
        if button is None:
            return
        button.setChecked(True)
        self._move_indicator(animate and self.indicator.isVisible())

    def clear(self) -> None:
        """No tab is selected: the shown page has none."""
        self._slide.stop()
        self.indicator.hide()
        self.group.setExclusive(False)
        for tab in self.group.buttons():
            tab.setChecked(False)
        self.group.setExclusive(True)

    def _target(self) -> QRect | None:
        button = self.group.checkedButton()
        if button is None:
            return None
        return button.geometry()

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
        self._anim.setEasingCurve(ease())
        self._anim.valueChanged.connect(self._on_value)
        self.toggled.connect(self._animate)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return SWITCH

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
        painter.setPen(Qt.PenStyle.NoPen)
        if not self.isEnabled():
            painter.setOpacity(0.5)
        track = QRectF(self.rect())
        painter.setBrush(QColor(mix_color(palette.border, palette.accent, self._position)))
        painter.drawRoundedRect(track, track.height() / 2, track.height() / 2)
        gap = (track.height() - KNOB_PX) / 2
        left = gap + self._position * (track.width() - KNOB_PX - 2 * gap)
        painter.setBrush(QColor(0, 0, 0, 40))                          # the knob's soft shadow
        painter.drawEllipse(QRectF(left, gap + 1.5, KNOB_PX, KNOB_PX))
        painter.setBrush(QColor(palette.toast_text))
        painter.drawEllipse(QRectF(left, gap, KNOB_PX, KNOB_PX))
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(palette.accent_text), 1.5))
            painter.drawRoundedRect(track.adjusted(1, 1, -1, -1), track.height() / 2 - 1, track.height() / 2 - 1)
