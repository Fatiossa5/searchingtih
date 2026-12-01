"""Shared pytest fixtures."""

from __future__ import annotations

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
