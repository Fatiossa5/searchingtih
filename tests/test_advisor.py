"""Tests for the recommendation engine and the model/parameter suggestion."""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from searchingtih.core import SearchingtihError
from searchingtih.core.advisor import advise, load_rules
from searchingtih.core.advisor.recommendation import CATEGORIES, rule
from searchingtih.core.advisor.rules_dataset import balance_target
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.options import AdvisorOptions, GeometryOptions
from searchingtih.core.pipeline import run_analysis
from searchingtih.i18n import Translator, load_catalog
from tests.fixtures.synthetic import DatasetSpec, box_line, random_split

ALGOS = AlgorithmSelection(enabled=("kmeans", "isolation_forest", "lof", "pca", "gmm"))


def _problem_dataset(make_dataset: Callable[..., Path]) -> Path:
    """A dataset with one instance of most problems the advisor knows about."""
    rng = random.Random(5)
    train = random_split(300, 4, rng, class_weights=[20, 6, 2, 1])
    valid = random_split(40, 4, rng, class_weights=[20, 6, 2, 0.01])
    train["dup"] = [box_line(0, 0.5, 0.5, 0.2, 0.2)] * 2
    train["bad"] = ["0 1.5 0.5 0.1 0.1", "1 0.2 0.2 0.1"]
    train["conflict"] = [box_line(0, 0.4, 0.4, 0.2, 0.2), box_line(1, 0.4, 0.4, 0.2, 0.2)]
    valid["leak"] = train["img_000001"]
    valid["only_in_valid"] = [box_line(4, 0.5, 0.5, 0.1, 0.1)]
    return make_dataset(DatasetSpec(["person", "car", "dog", "bike", "ghost"], {"train": train, "valid": valid}))


@pytest.fixture
def analysed(make_dataset: Callable[..., Path]):
    return run_analysis(_problem_dataset(make_dataset), AnalysisConfig(algorithms=ALGOS))


def _codes(result) -> set[str]:
    return {r.code for r in result.recommendations}


def test_expected_recommendations_present(analysed) -> None:
    codes = _codes(analysed)
    for expected in ("fix_corrupt_labels", "remove_leakage_exact", "add_class_samples", "remove_duplicate_boxes",
                     "review_conflicting_labels", "class_missing_in_train", "low_eval_support",
                     "add_background_images"):
        assert expected in codes, expected


def test_recommendations_sorted_errors_first(analysed) -> None:
    ranks = [r.severity.rank for r in analysed.recommendations]
    assert ranks == sorted(ranks, reverse=True)
    assert all(r.category in CATEGORIES for r in analysed.recommendations)


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_every_recommendation_has_message_and_reason(analysed, lang: str) -> None:
    """Message and reason exist and format with the recommendation's params, leaving no placeholders."""
    catalog = load_catalog(lang)
    t = Translator(lang)
    for rec in analysed.recommendations:
        for key in (rec.message_key, rec.reason_key):
            assert key in catalog, key
            text = t.t(key, **rec.params)
            assert "{" not in text, (key, text)
    for reason in analysed.model_advice.reasons:
        text = t.t(f"model.reason.{reason.code}", **reason.params)
        assert "{" not in text and not text.startswith("model.reason."), reason


def test_balance_targets() -> None:
    counts = pd.Series({0: 1000, 1: 300, 2: 100, 3: 50})
    assert balance_target(counts, "median", 3.0) == 200.0
    assert balance_target(counts, "half_max", 3.0) == 500.0
    assert balance_target(counts, "ratio", 4.0) == 250.0


def test_balance_method_changes_targets(make_dataset: Callable[..., Path]) -> None:
    """The chosen balancing target is used for 'add N labels'."""
    root = _problem_dataset(make_dataset)
    median = run_analysis(root, AnalysisConfig(algorithms=AlgorithmSelection(enabled=())))
    half = run_analysis(root, AnalysisConfig(algorithms=AlgorithmSelection(enabled=()),
                                             advisor=AdvisorOptions(balancing_target="half_max")))
    adds = lambda res: {r.params["class_name"]: r.params["add"] for r in res.recommendations if r.code == "add_class_samples"}
    assert set(adds(median)) <= set(adds(half))
    assert all(adds(half)[name] > adds(median)[name] for name in adds(median))


def test_model_advice_with_and_without_vram(make_dataset: Callable[..., Path]) -> None:
    root = _problem_dataset(make_dataset)
    no_vram = run_analysis(root, AnalysisConfig(algorithms=AlgorithmSelection(enabled=())))
    assert no_vram.model_advice.batch is None and no_vram.model_advice.batch_range == (8, 32)
    assert any(r.code == "batch_range_auto" for r in no_vram.model_advice.reasons)
    vram = run_analysis(root, AnalysisConfig(algorithms=AlgorithmSelection(enabled=()),
                                             advisor=AdvisorOptions(gpu_vram_gb=8)))
    batch = vram.model_advice.batch
    assert batch is not None and batch >= 1 and (batch & (batch - 1)) == 0  # power of two
    assert vram.model_advice.model.startswith("yolo11") and vram.model_advice.model.endswith(".pt")


def test_small_images_cap_imgsz(make_dataset: Callable[..., Path]) -> None:
    """With known 320×240 images, imgsz is not inflated above the image size."""
    root = _problem_dataset(make_dataset)
    result = run_analysis(root, AnalysisConfig(algorithms=AlgorithmSelection(enabled=()),
                                               geometry=GeometryOptions(image_width=320, image_height=240)))
    assert result.model_advice.imgsz == 320


def test_model_family_option(make_dataset: Callable[..., Path]) -> None:
    result = run_analysis(_problem_dataset(make_dataset),
                          AnalysisConfig(algorithms=AlgorithmSelection(enabled=()),
                                         advisor=AdvisorOptions(model_family="yolov8")))
    assert result.model_advice.model.startswith("yolov8")


@pytest.mark.parametrize("kwargs", [{"balancing_target": "mean"}, {"target_ratio": 1.0},
                                    {"gpu_vram_gb": 0}, {"model_family": "yolo99"}])
def test_advisor_options_validated(kwargs: dict) -> None:
    with pytest.raises(SearchingtihError):
        AdvisorOptions(**kwargs)


def test_rules_file_validation(tmp_path: Path) -> None:
    assert "model" in load_rules()
    broken = tmp_path / "rules.yaml"
    broken.write_text("balance: {warn_ratio: 3}\n", encoding="utf-8")
    with pytest.raises(SearchingtihError) as exc:
        load_rules(broken)
    assert exc.value.code == "rules_invalid"


def test_failing_rule_does_not_stop_others(analysed) -> None:
    """A rule raising an exception yields 'rule_failed' and the other rules still run."""
    @rule("test_broken_rule")
    def broken(ctx):  # pragma: no cover - executed through advise()
        raise RuntimeError("boom")

    try:
        advice = advise(analysed, AdvisorOptions())
        codes = {r.code for r in advice.recommendations}
        assert "rule_failed" in codes and "fix_corrupt_labels" in codes
    finally:
        from searchingtih.core.advisor import recommendation
        recommendation._RULES.pop("test_broken_rule", None)


def test_clean_dataset_has_no_errors(make_dataset: Callable[..., Path]) -> None:
    """A balanced, clean dataset produces no ERROR recommendations."""
    rng = random.Random(1)
    spec = DatasetSpec(["a", "b"], {"train": random_split(200, 2, rng, empty_ratio=0.05),
                                    "valid": random_split(60, 2, rng, empty_ratio=0.05)})
    result = run_analysis(make_dataset(spec), AnalysisConfig(algorithms=AlgorithmSelection(enabled=())))
    assert not [r for r in result.recommendations if r.severity.value == "error"]


def test_translator_translates_key_params() -> None:
    assert "alt yarısında" in Translator("tr").t("rec.diversify_positions", class_name="car",
                                                 half_key="half.bottom", percent=80.0, count=50)
