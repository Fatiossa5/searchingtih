"""Algorithm selection cards and a parameter form generated from ParamSpec declarations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QSpinBox,
                               QVBoxLayout, QWidget)

from searchingtih.core.algorithms import Algorithm, ParamSpec, is_available
from searchingtih.core.errors import SearchingtihError
from searchingtih.gui.theme import UiPalette, mix_color
from searchingtih.gui.widgets.animation import ease, reduced_motion
from searchingtih.gui.widgets.common import setting_row
from searchingtih.gui.widgets.icons import draw_icon
from searchingtih.gui.widgets.wheel_guard import guard_wheel

Translate = Callable[..., str]
#: Icon tile and check mark (px); a card rises this far, above a shadow this deep (px).
ICON_PX, CHECK_PX, RISE_PX, SHADOW_PX = 34, 24, 4, 7
#: Animations of a card: rise, selection, check mark (ms).
RISE_MS, CHOOSE_MS, CHECK_MS = 450, 400, 350


class CheckMark(QCheckBox):
    """The check box in a card's corner (``.chk``): fills and draws its tick."""

    def __init__(self, palette: UiPalette, checked: bool) -> None:
        super().__init__()
        self.palette_ = palette
        self.setFixedSize(CHECK_PX, CHECK_PX)
        self._filled = float(checked)
        self._fill = QVariantAnimation(self)
        self._fill.setDuration(CHECK_MS)
        self._fill.setEasingCurve(ease())
        self._fill.valueChanged.connect(self._on_fill)
        self.setChecked(checked)
        self.toggled.connect(self._animate)

    def _animate(self, checked: bool) -> None:
        self._fill.stop()
        if reduced_motion() or not self.isVisible():
            self._on_fill(float(checked))
            return
        self._fill.setStartValue(self._filled)
        self._fill.setEndValue(float(checked))
        self._fill.start()

    def _on_fill(self, value: float) -> None:
        self._filled = float(value)
        self.update()

    def hitButton(self, position) -> bool:  # noqa: N802 - Qt API
        return self.rect().contains(position)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        palette, filled = self.palette_, self._filled
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(1.0 if self.isEnabled() else 0.5)
        painter.setPen(QPen(QColor(mix_color(palette.line, palette.accent, filled)), 2))
        painter.setBrush(QColor(mix_color(palette.panel, palette.accent, filled)))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 8, 8)
        if filled > 0:
            painter.setOpacity(filled)
            painter.translate(self.width() / 2, self.height() / 2)
            painter.scale(0.4 + 0.6 * filled, 0.4 + 0.6 * filled)
            painter.setPen(QPen(QColor(palette.accent_ink), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                                Qt.PenJoinStyle.RoundJoin))
            painter.drawPolyline([QPointF(-5, 0.3), QPointF(-1.6, 3.8), QPointF(5.2, -3.6)])
            painter.resetTransform()
        if self.hasFocus():
            painter.setOpacity(1.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(palette.accent_text), 1, Qt.PenStyle.DotLine))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(3.5, 3.5, -3.5, -3.5), 5, 5)


class _Icon(QWidget):
    """The algorithm's sign on a rounded tile (``.ic``): fills and tilts when selected."""

    def __init__(self, palette: UiPalette, name: str, selected: float) -> None:
        super().__init__()
        self.palette_, self.name, self.selected = palette, name, selected
        self.setFixedSize(ICON_PX + 6, ICON_PX + 6)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        palette = self.palette_
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(1.0 if self.isEnabled() else 0.5)
        painter.translate(self.width() / 2, self.height() / 2)
        painter.rotate(-6 * self.selected)
        painter.scale(1 + 0.05 * self.selected, 1 + 0.05 * self.selected)
        tile = QRectF(-ICON_PX / 2, -ICON_PX / 2, ICON_PX, ICON_PX)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(mix_color(palette.accent_bg, palette.accent, self.selected)))
        painter.drawRoundedRect(tile, 11, 11)
        draw_icon(painter, self.name, tile.adjusted(8, 8, -8, -8),
                  mix_color(palette.accent_text, palette.accent_ink, self.selected))


class AlgorithmCard(QFrame):
    """Selectable card (``.card``): icon, name, check mark, one-sentence description, what a finding is.

    A click anywhere on the card toggles it (when its package is installed) and shows its parameters; it rises
    while the pointer is on it.
    """

    toggled = Signal(str, bool)
    focused = Signal(str)

    def __init__(self, algorithm: Algorithm, t: Translate, checked: bool, palette: UiPalette) -> None:
        super().__init__()
        self.algorithm_id = algorithm.id
        self.palette_ = palette
        self.setObjectName("algoCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        available = is_available(algorithm)
        self.setProperty("available", "true" if available else "false")
        checked = checked and available
        self.name = QLabel(t(f"algo.{algorithm.id}.name"))
        self.name.setObjectName("algoName")
        self.name.setWordWrap(True)
        self.check = CheckMark(palette, checked)
        self.check.setAccessibleName(self.name.text())
        self.check.setEnabled(available)
        self.check.toggled.connect(self._on_toggle)
        self.icon = _Icon(palette, algorithm.id, float(checked))
        self.icon.setEnabled(available)
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self.icon)
        head.addWidget(self.name, 1)
        head.addWidget(self.check, 0, Qt.AlignmentFlag.AlignVCenter)
        description = QLabel(t(f"algo.{algorithm.id}.desc"))
        description.setObjectName("algoDesc")
        description.setWordWrap(True)
        description.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        # What one finding of this algorithm is (shown on the card: a tooltip would cover the next card).
        footer = QLabel(t("gui.algo.finding_line", finding=t(f"algo.{algorithm.id}.finding")) if available
                        else t("gui.algo.not_installed", package=algorithm.pip_name or algorithm.requires))
        footer.setObjectName("algoFooter")
        footer.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setSpacing(4)
        layout.addLayout(head)
        layout.addWidget(description, 1)
        layout.addWidget(footer)
        self._raised, self._chosen = 0.0, float(checked)
        self._rise, self._choose = QVariantAnimation(self), QVariantAnimation(self)
        for animation, slot, duration in ((self._rise, self._on_rise, RISE_MS), (self._choose, self._on_choose, CHOOSE_MS)):
            animation.setDuration(duration)
            animation.setEasingCurve(ease())
            animation.valueChanged.connect(slot)
        self._on_rise(0.0)

    def _run(self, animation: QVariantAnimation, start: float, end: float, slot: Callable[[float], None]) -> None:
        animation.stop()
        if reduced_motion() or not self.isVisible():
            slot(end)
            return
        animation.setStartValue(start)
        animation.setEndValue(end)
        animation.start()

    def _on_rise(self, value: float) -> None:
        self._raised = float(value)
        lift = round(RISE_PX * self._raised)
        self.layout().setContentsMargins(14, 10 + RISE_PX - lift, 14, 9 + SHADOW_PX - RISE_PX + lift)
        self.update()

    def _on_choose(self, value: float) -> None:
        self._chosen = self.icon.selected = float(value)
        self.icon.update()
        self.update()

    def _on_toggle(self, checked: bool) -> None:
        self._run(self._choose, self._chosen, float(checked), self._on_choose)
        self.toggled.emit(self.algorithm_id, checked)
        self.focused.emit(self.algorithm_id)

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._run(self._rise, self._raised, 1.0, self._on_rise)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._run(self._rise, self._raised, 0.0, self._on_rise)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and self.check.isEnabled():
            self.check.toggle()                  # emits toggled and focused
        else:
            self.focused.emit(self.algorithm_id)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        palette = self.palette_
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        lift = RISE_PX * self._raised
        body = QRectF(self.rect()).adjusted(1, 1 + RISE_PX - lift, -1, -1 - SHADOW_PX + RISE_PX - lift)
        if self._raised > 0:                     # a few translucent layers instead of a slow blur effect
            shadow = QColor(palette.shadow)
            strength = shadow.alphaF() * self._raised / SHADOW_PX
            painter.setPen(Qt.PenStyle.NoPen)
            for step in range(SHADOW_PX):
                shadow.setAlphaF(strength)
                painter.setBrush(shadow)
                painter.drawRoundedRect(body.adjusted(step, step + 4, -step, step), 18, 18)
        available = self.property("available") == "true"
        border = QColor(palette.accent) if available else QColor(palette.border)
        border.setAlphaF(self._chosen if available else 1.0)
        painter.setPen(QPen(border, 1.5, Qt.PenStyle.SolidLine if available else Qt.PenStyle.DashLine))
        painter.setBrush(QColor(palette.panel if available else palette.page))
        painter.drawRoundedRect(body, 18, 18)


def _editor(spec: ParamSpec, value: Any) -> QWidget:
    """Input widget matching a ParamSpec (wheel-guarded: it is created after the page was built)."""
    box = _new_editor(spec, value)
    guard_wheel(box)
    return box


def _new_editor(spec: ParamSpec, value: Any) -> QWidget:
    if spec.kind == "choice":
        box = QComboBox()
        box.addItems(list(spec.choices))
        box.setCurrentText(str(value))
        return box
    if spec.kind == "int":
        box = QSpinBox()
        box.setRange(int(spec.minimum if spec.minimum is not None else -10**9),
                     int(spec.maximum if spec.maximum is not None else 10**9))
        box.setValue(int(value))
        return box
    box = QDoubleSpinBox()
    box.setDecimals(3)
    box.setRange(float(spec.minimum if spec.minimum is not None else -1e9),
                 float(spec.maximum if spec.maximum is not None else 1e9))
    box.setSingleStep(0.1)
    box.setValue(float(value))
    return box


def _value(widget: QWidget) -> Any:
    if isinstance(widget, QComboBox):
        return widget.currentText()
    return widget.value()


class ParamForm(QWidget):
    """Parameters of one algorithm, built from its ParamSpec list."""

    changed = Signal(str, dict)

    def __init__(self, t: Translate) -> None:
        super().__init__()
        self.t = t
        self._layout = QFormLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._algorithm_id = ""
        self._editors: dict[str, QWidget] = {}

    def show_algorithm(self, algorithm: Algorithm, values: dict[str, Any]) -> None:
        while self._layout.rowCount():
            self._layout.removeRow(0)
        self._algorithm_id = algorithm.id
        self._editors = {}
        title = QLabel(self.t(f"algo.{algorithm.id}.name"))
        title.setObjectName("muted")
        self._layout.addRow(title)
        for spec in algorithm.params:
            try:   # values from a settings file may be invalid: fall back to the default
                value = spec.coerce(values.get(spec.name, spec.default))
            except SearchingtihError:
                value = spec.default
            editor = _editor(spec, value)
            signal = editor.currentTextChanged if isinstance(editor, QComboBox) else editor.valueChanged
            signal.connect(self._emit)
            self._editors[spec.name] = editor
            self._layout.addRow(setting_row(self.t(f"param.{spec.name}"), editor))

    def _emit(self, *_: object) -> None:
        self.changed.emit(self._algorithm_id, {name: _value(w) for name, w in self._editors.items()})
