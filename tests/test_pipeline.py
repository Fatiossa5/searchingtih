"""Tests for the end-to-end pipeline, configuration round-trips and progress/cancel plumbing."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path

import pytest

from searchingtih.core import SearchingtihError
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig, load_config, save_config
from searchingtih.core.options import GeometryOptions, ValidationOptions
from searchingtih.core.pipeline import run_analysis
from searchingtih.core.progress import STAGES, CancelToken, ProgressEvent
from searchingtih.i18n import load_catalog
from tests.fixtures.synthetic import DatasetSpec, random_split


def _spec() -> DatasetSpec:
    rng = random.Random(7)
    return DatasetSpec(["a", "b", "c"], {"train": random_split(80, 3, rng), "valid": random_split(20, 3, rng)})


def test_run_analysis_end_to_end(make_dataset: Callable[..., Path]) -> None:
    """All stages run, progress covers every stage in order, results are populated."""
    events: list[ProgressEvent] = []
    result = run_analysis(make_dataset(_spec()), progress=events.append)
    started = list(dict.fromkeys(e.stage for e in events))  # first appearance order
    assert started == [s for s in STAGES if s != "advise"]
    assert [t.stage for t in result.timings] == started
    assert result.dataset.num_label_files == 100
    assert result.leakage is not None
    assert [a.algorithm for a in result.algorithms] == list(AlgorithmSelection().enabled)
    assert all(a.ok for a in result.algorithms)


def test_leakage_stage_can_be_disabled(make_dataset: Callable[..., Path]) -> None:
    result = run_analysis(make_dataset(_spec()), AnalysisConfig(run_leakage=False,
                                                                 algorithms=AlgorithmSelection(enabled=())))
    assert result.leakage is None and result.algorithms == ()


def test_cancel_token_stops_pipeline(make_dataset: Callable[..., Path]) -> None:
    token = CancelToken()
    token.cancel()
    with pytest.raises(SearchingtihError) as exc:
        run_analysis(make_dataset(_spec()), should_cancel=token)
    assert exc.value.code == "cancelled"


def test_config_round_trip(tmp_path: Path) -> None:
    """to_dict → JSON → from_dict reproduces the config exactly."""
    config = AnalysisConfig(geometry=GeometryOptions(image_width=1920, image_height=1080, train_imgsz=1024),
                            validation=ValidationOptions(near_duplicate_iou=0.8),
                            algorithms=AlgorithmSelection(enabled=("kmeans", "tsne"),
                                                          params={"kmeans": {"k": 6}}, seed=3),
                            run_leakage=False)
    path = tmp_path / "cfg.json"
    save_config(config, path)
    assert load_config(path) == config
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 1


@pytest.mark.parametrize("data", [
    {"geometry": {"image_widht": 10}},              # typo in field
    {"unknown_section": {}},
    {"validation": {"near_duplicate_iou": 2}},       # out of range
    {"algorithms": {"seed": -1}},
    {"run_leakage": "yes"},
    {"geometry": [1, 2]},
])
def test_config_rejects_invalid(data: dict) -> None:
    with pytest.raises(SearchingtihError) as exc:
        AnalysisConfig.from_dict(data)
    assert exc.value.code == "invalid_option"


def test_load_config_unreadable(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(SearchingtihError) as exc:
        load_config(bad)
    assert exc.value.code == "config_unreadable"


def test_stage_labels_localized() -> None:
    for lang in ("tr", "en"):
        catalog = load_catalog(lang)
        assert all(f"stage.{stage}" in catalog for stage in STAGES)
