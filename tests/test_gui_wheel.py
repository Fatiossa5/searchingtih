"""Mouse wheel over unfocused spin/combo boxes scrolls the page instead of changing values."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QComboBox, QScrollArea, QSpinBox, QVBoxLayout, QWidget  # noqa: E402

from searchingtih.gui.widgets.wheel_guard import install_wheel_guard  # noqa: E402


def _wheel(widget: QWidget) -> None:
    event = QWheelEvent(QPointF(5, 5), QPointF(widget.mapToGlobal(QPoint(5, 5))), QPoint(0, 0), QPoint(0, -120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


def test_wheel_scrolls_page_not_value() -> None:
    app = QApplication.instance() or QApplication([])
    install_wheel_guard(app)
    install_wheel_guard(app)                       # idempotent
    page = QWidget()
    layout = QVBoxLayout(page)
    spin, combo = QSpinBox(), QComboBox()
    spin.setValue(5)
    combo.addItems(["a", "b", "c"])
    layout.addWidget(spin)
    layout.addWidget(combo)
    page.setMinimumHeight(3000)
    area = QScrollArea()
    area.setWidget(page)
    area.resize(300, 200)
    area.show()
    app.processEvents()
    area.setFocus()                                # show() focuses the first spin box
    app.processEvents()
    assert not spin.hasFocus()
    _wheel(spin)
    _wheel(combo)
    assert spin.value() == 5 and combo.currentIndex() == 0
    assert area.verticalScrollBar().value() > 0
    assert spin.focusPolicy() == Qt.FocusPolicy.StrongFocus
    spin.setFocus()                                # focused: the wheel edits the value as usual
    app.processEvents()
    _wheel(spin)
    assert spin.value() != 5
    area.close()
