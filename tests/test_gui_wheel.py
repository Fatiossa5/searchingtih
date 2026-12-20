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

# One QApplication for the whole module: a local one is destroyed when the test returns and breaks later tests.
_APP = QApplication.instance() or QApplication([])


def _wheel(widget: QWidget) -> None:
    event = QWheelEvent(QPointF(5, 5), QPointF(widget.mapToGlobal(QPoint(5, 5))), QPoint(0, 0), QPoint(0, -120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


def test_wheel_scrolls_page_not_value() -> None:
    app = _APP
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


def test_animations_finish_and_clean_up() -> None:
    import time

    from searchingtih.gui.widgets.animation import COUNT_MS, DURATION_MS, count_up, fade_in
    app = _APP
    page, shown = QWidget(), []
    page.show()
    fade_in(page, slide=True)
    count_up(page, 60, shown.append)
    deadline = time.time() + max(DURATION_MS, COUNT_MS) / 1000 + 2
    while time.time() < deadline and (page.graphicsEffect() is not None or shown[-1] != 60):
        app.processEvents()
    assert page.graphicsEffect() is None and page.pos().y() == 0      # slid back home, effect removed
    assert shown[0] == 0 and shown[-1] == 60
    page.close()
