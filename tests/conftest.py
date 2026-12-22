"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.fixtures.synthetic import DatasetSpec, build_dataset


@pytest.fixture
def make_dataset(tmp_path: Path) -> Callable[[DatasetSpec, str], Path]:
    """Return a factory that builds a synthetic dataset under ``tmp_path``."""

    def factory(spec: DatasetSpec, name: str = "ds") -> Path:
        return build_dataset(tmp_path / name, spec)

    return factory


@pytest.fixture
def real_font():
    """The font of the interface: the substitute of the offscreen platform is much wider."""
    from PySide6.QtGui import QFontDatabase
    files = [Path("C:/Windows/Fonts") / name for name in ("segoeui.ttf", "seguisb.ttf", "segoeuib.ttf")]
    if not all(file.is_file() for file in files):
        pytest.skip("Segoe UI is not installed")
    loaded = [QFontDatabase.addApplicationFont(str(file)) for file in files]
    yield
    for number in loaded:
        QFontDatabase.removeApplicationFont(number)


@pytest.fixture(autouse=True)
def _no_feedback_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test reaches the developer's mailbox."""
    if "PySide6.QtGui" in sys.modules:
        from searchingtih.gui import feedback
        monkeypatch.setattr(feedback, "FEEDBACK_URL", "")


def _qt_widgets():
    """The QtWidgets module if this process runs a Qt application, else ``None`` (never imports Qt itself)."""
    widgets = sys.modules.get("PySide6.QtWidgets")
    return widgets if widgets is not None and widgets.QApplication.instance() is not None else None


@pytest.fixture(autouse=True)
def _delete_closed_windows():
    """Really delete the windows a test opened and closed: signal connections keep them alive, and without a
    running event loop Qt never carries out ``deleteLater``. They would pile up and every later theme change
    would restyle all of them (tests became slower and slower)."""
    widgets = _qt_widgets()
    before = set(widgets.QApplication.topLevelWidgets()) if widgets is not None else set()
    yield
    widgets = _qt_widgets()
    if widgets is None:
        return
    from PySide6.QtCore import QEvent

    for window in widgets.QApplication.topLevelWidgets():
        if window not in before and window.isHidden() and window.parent() is None:
            window.deleteLater()
    widgets.QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
