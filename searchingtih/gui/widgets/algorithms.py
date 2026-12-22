"""Algorithm selection cards and a parameter form generated from ParamSpec declarations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QLabel, QSpinBox,
                               QVBoxLayout, QWidget)

from searchingtih.core.algorithms import Algorithm, ParamSpec, is_available
from searchingtih.core.errors import SearchingtihError
from searchingtih.gui.widgets.common import setting_row
from searchingtih.gui.widgets.wheel_guard import guard_wheel

Translate = Callable[..., str]


class AlgorithmCard(QFrame):
    """Checkable card: name, one-sentence "when it helps" description and what its findings count.

    A click anywhere on the card toggles it (when its package is installed) and shows its parameters.
    """

    toggled = Signal(str, bool)
    focused = Signal(str)

    def __init__(self, algorithm: Algorithm, t: Translate, checked: bool) -> None:
        super().__init__()
        self.algorithm_id = algorithm.id
        self.setObjectName("algoCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        available = is_available(algorithm)
        self.setProperty("available", "true" if available else "false")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)
        self.check = QCheckBox(t(f"algo.{algorithm.id}.name"))
        self.check.setObjectName("algoName")
        self.check.setChecked(checked and available)
        self.check.setEnabled(available)
        self.check.toggled.connect(self._on_toggle)
        description = QLabel(t(f"algo.{algorithm.id}.desc"))
        description.setObjectName("algoDesc")
        description.setWordWrap(True)
        description.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        # What one finding of this algorithm is (shown on the card: a tooltip would cover the next card).
        footer = QLabel(t("gui.algo.finding_line", finding=t(f"algo.{algorithm.id}.finding")) if available
                        else t("gui.algo.not_installed", package=algorithm.pip_name or algorithm.requires))
        footer.setObjectName("algoFooter")
        footer.setWordWrap(True)
        layout.addWidget(self.check)
        layout.addWidget(description, 1)
        layout.addWidget(footer)
        self._sync()

    def _on_toggle(self, checked: bool) -> None:
        self._sync()
        self.toggled.emit(self.algorithm_id, checked)
        self.focused.emit(self.algorithm_id)

    def _sync(self) -> None:
        self.setProperty("selected", "true" if self.check.isChecked() else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and self.check.isEnabled():
            self.check.toggle()                  # emits toggled and focused
        else:
            self.focused.emit(self.algorithm_id)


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
