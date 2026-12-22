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


@pytest.fixture(autouse=True)
def _delete_closed_windows():
    """Carry out ``deleteLater`` after every test: without a running event loop Qt never does, so closed windows
    pile up and every later theme change restyles all of them (tests became slower and slower)."""
    yield
    widgets = sys.modules.get("PySide6.QtWidgets")
    if widgets is not None and widgets.QApplication.instance() is not None:
        from PySide6.QtCore import QEvent

        widgets.QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
