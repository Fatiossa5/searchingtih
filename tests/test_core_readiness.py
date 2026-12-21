"""Tests for the readiness score and the "since last analysis" diff."""

from __future__ import annotations

import copy
import dataclasses
import math
import random
from pathlib import Path

import pytest

from searchingtih.core import SearchingtihError
from searchingtih.core.advisor import Recommendation, load_rules
from searchingtih.core.advisor.diff import CLASS_DIFF_SCHEMA, diff_results, recommendation_key
from searchingtih.core.advisor.readiness import LEVELS, compute_readiness
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.distribution import SplitTest
from searchingtih.core.issues import Severity
from searchingtih.core.pipeline import run_analysis
from tests.fixtures.synthetic import DatasetSpec, box_line, build_dataset, random_split

NO_ALGOS = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))


def _analyse(root: Path):
    return run_analysis(root, NO_ALGOS)


@pytest.fixture(scope="module")
def clean(tmp_path_factory: pytest.TempPathFactory):
    """Balanced, valid, leak-free dataset with enough images."""
    rng = random.Random(11)
    spec = DatasetSpec(["cat", "dog", "bird"], {"train": random_split(600, 3, rng, empty_ratio=0.05),
                                                "valid": random_split(150, 3, rng, empty_ratio=0.05)})
    return _analyse(build_dataset(tmp_path_factory.mktemp("clean") / "ds", spec))


@pytest.fixture(scope="module")
def problem(tmp_path_factory: pytest.TempPathFactory):
    """Small dataset with invalid boxes, dropped files, leakage and strong imbalance."""
    rng = random.Random(3)
    train = random_split(80, 3, rng, class_weights=[60, 4, 1])
    valid = random_split(20, 3, rng, class_weights=[60, 4, 1])
    for k in range(10):
        train[f"bad{k}"] = ["0 1.5 0.5 0.1 0.1", box_line(0, 0.5, 0.5, 0.1, 0.1)]
    for k in range(8):
        valid[f"leak{k}"] = train[f"img_{k:06d}"]
    spec = DatasetSpec(["cat", "dog", "bird"], {"train": train, "valid": valid})
    return _analyse(build_dataset(tmp_path_factory.mktemp("problem") / "ds", spec))


def _rules(**changes) -> dict:
    """Packaged rules with ``readiness`` entries replaced."""
    rules = copy.deepcopy(load_rules())
    rules["readiness"].update(changes)
    return rules


def _keys(readiness) -> set[str]:
    return {f.key for f in readiness.factors}


# --------------------------------------------------------------------------- readiness


def test_clean_dataset_is_ready(clean) -> None:
    readiness = compute_readiness(clean)
    assert readiness.score >= 95.0, readiness.factors
    assert readiness.level == "ready"
    assert all(f.penalty < 5.0 for f in readiness.factors)


def test_problem_dataset_scores_low_and_factors_explain_the_gap(problem) -> None:
    readiness = compute_readiness(problem)
    assert readiness.score < 40.0
    assert readiness.level == "not_ready"
    assert {"readiness.invalid_boxes", "readiness.dropped_files", "readiness.leakage",
            "readiness.imbalance", "readiness.few_images"} <= _keys(readiness)
    assert readiness.score == pytest.approx(max(0.0, 100.0 - sum(f.penalty for f in readiness.factors)))
    penalties = [f.penalty for f in readiness.factors]
    assert penalties == sorted(penalties, reverse=True) and all(p > 0 for p in penalties)


def test_factor_params_carry_raw_values(problem) -> None:
    factors = {f.key: f for f in compute_readiness(problem).factors}
    rules = load_rules()["readiness"]
    leak = factors["readiness.leakage"].params
    assert leak["count"] == 8 and leak["percent"] == pytest.approx(100.0 * 8 / leak["total"])
    invalid = factors["readiness.invalid_boxes"].params
    assert invalid["count"] == 10
    assert factors["readiness.invalid_boxes"].penalty == pytest.approx(
        min(rules["invalid_boxes"]["cap"], rules["invalid_boxes"]["per_pct"] * invalid["percent"]))
    imbalance = factors["readiness.imbalance"]
    expected = rules["imbalance"]["per_doubling"] * math.log2(imbalance.params["ratio"] / rules["imbalance"]["start_ratio"])
    assert imbalance.penalty == pytest.approx(min(rules["imbalance"]["cap"], expected))
    assert imbalance.params["max_class"] == "cat"


def test_separately_scored_codes_are_not_counted_twice(problem) -> None:
    skipped = set(load_rules()["readiness"]["scored_separately"])
    errors = {f.key: f for f in compute_readiness(problem).factors}.get("readiness.errors")
    expected = sum(1 for r in problem.recommendations if r.severity is Severity.ERROR and r.code not in skipped)
    assert (errors.params["count"] if errors else 0) == expected


def test_score_is_clamped(problem, clean) -> None:
    harsh = _rules(invalid_boxes={"per_pct": 1000.0, "cap": 1000.0}, dropped_files={"per_pct": 1000.0, "cap": 1000.0})
    readiness = compute_readiness(problem, harsh)
    assert readiness.score == 0.0 and readiness.level == "not_ready"
    assert sum(f.penalty for f in readiness.factors) > 100.0
    assert 0.0 <= compute_readiness(clean).score <= 100.0


def test_levels_follow_thresholds(clean) -> None:
    score = compute_readiness(clean).score
    assert compute_readiness(clean, _rules(levels={"ready": score + 1, "almost": score, "needs_work": 0})).level == "almost"
    assert compute_readiness(clean, _rules(levels={"ready": 101, "almost": 101, "needs_work": score})).level == "needs_work"
    assert compute_readiness(clean, _rules(levels={"ready": 101, "almost": 101, "needs_work": 101})).level == "not_ready"
    assert set(LEVELS) == {"ready", "almost", "needs_work", "not_ready"}


def test_errors_cap_the_level(problem) -> None:
    lenient = _rules(levels={"ready": 0, "almost": 0, "needs_work": 0})
    assert any(r.severity is Severity.ERROR for r in problem.recommendations)
    assert compute_readiness(problem, lenient).level == "almost"
    assert compute_readiness(problem, {**lenient, "readiness": {**lenient["readiness"],
                                                                 "max_level_with_errors": "ready"}}).level == "ready"


def test_weights_come_from_rules(clean, problem) -> None:
    rules = _rules(few_images={"min_images": 1_000_000, "cap": 30.0})
    factor = {f.key: f for f in compute_readiness(clean, rules).factors}["readiness.few_images"]
    images = factor.params["count"]
    assert factor.penalty == pytest.approx(30.0 * (1 - images / 1_000_000))
    no_errors = _rules(errors={"per_item": 0.0, "cap": 45.0})
    assert "readiness.errors" not in _keys(compute_readiness(problem, no_errors))
    no_leak = _rules(leakage={"per_pct": 0.0, "cap": 25.0})
    assert "readiness.leakage" not in _keys(compute_readiness(problem, no_leak))


def test_missing_rules_section_raises(clean) -> None:
    rules = copy.deepcopy(load_rules())
    del rules["readiness"]
    with pytest.raises(SearchingtihError) as info:
        compute_readiness(clean, rules)
    assert info.value.code == "rules_invalid"


def test_deterministic(problem) -> None:
    assert compute_readiness(problem) == compute_readiness(problem)


def test_split_shift_and_missing_valid(clean, tmp_path: Path) -> None:
    shift = SplitTest("valid", 50.0, 1e-6, 2, 0.3, 0.4, 0.0, True, "large")
    shifted = dataclasses.replace(clean, distribution=dataclasses.replace(clean.distribution,
                                                                          split_tests={"valid": shift}))
    factor = {f.key: f for f in compute_readiness(shifted).factors}["readiness.split_shift"]
    assert factor.penalty == load_rules()["readiness"]["split_shift"]["large"]
    assert factor.params["splits"] == ["valid"] and factor.params["level_key"] == "shift.large"

    rng = random.Random(1)
    root = build_dataset(tmp_path / "only_train", DatasetSpec(["a"], {"train": random_split(30, 1, rng)}))
    factors = {f.key: f for f in compute_readiness(_analyse(root)).factors}
    assert factors["readiness.missing_valid"].penalty == load_rules()["readiness"]["missing_valid"]


def test_no_labels_scores_zero(tmp_path: Path) -> None:
    root = build_dataset(tmp_path / "empty", DatasetSpec(["a"], {"train": {"x": [], "y": []}, "valid": {"z": []}}))
    readiness = compute_readiness(_analyse(root))
    assert readiness.score == 0.0 and readiness.level == "not_ready"
    assert [f.key for f in readiness.factors] == ["readiness.no_labels"]


# --------------------------------------------------------------------------- diff


def _pos(i: int, j: int = 0) -> tuple[float, float]:
    """Unique, non-overlapping box centre for file ``i``, box ``j``."""
    return 0.1 + 0.4 * j + 0.003 * (i % 100), 0.1 + 0.008 * (i // 100) + 0.0001 * i


def _box(cls: int, i: int, j: int = 0) -> str:
    return box_line(cls, *_pos(i, j), 0.05, 0.05)


def _old_new(tmp_path: Path):
    # old: cat=0, dog=1, bird=2; new: dog=0, cat=1, fox=2 (ids shift, bird removed, fox added)
    old_train = {f"p{k}": [_box(0, k), _box(1, k, 1)] for k in range(30)}
    old_train |= {f"b{k}": [_box(2, 100 + k)] for k in range(10)}
    old_train["bad"] = ["0 1.5 0.5 0.1 0.1"]
    old_valid = {f"v{k}": [_box(0, 200 + k), _box(1, 200 + k, 1)] for k in range(10)}
    new_train = {f"p{k}": [_box(1, k), _box(0, k, 1)] for k in range(30)}
    new_train |= {f"c{k}": [_box(1, 300 + k)] for k in range(5)}
    new_train |= {f"f{k}": [_box(2, 400 + k)] for k in range(10)}
    new_train["dup"] = [_box(0, 500)] * 2
    new_valid = {f"v{k}": [_box(1, 200 + k), _box(0, 200 + k, 1)] for k in range(10)}
    old = _analyse(build_dataset(tmp_path / "old", DatasetSpec(["cat", "dog", "bird"],
                                                               {"train": old_train, "valid": old_valid})))
    new = _analyse(build_dataset(tmp_path / "new", DatasetSpec(["Dog", "cat", "fox"],
                                                               {"train": new_train, "valid": new_valid})))
    return old, new


def test_diff_counts_and_classes(tmp_path: Path) -> None:
    old, new = _old_new(tmp_path)
    diff = diff_results(old, new)
    assert (diff.label_files.old, diff.label_files.new, diff.label_files.delta) == (51, 56, 5)
    assert (diff.boxes.old, diff.boxes.new) == (90, 97)
    assert diff.classes.delta == 0
    assert (diff.bad_lines.old, diff.bad_lines.new) == (1, 0)

    counts = diff.class_counts
    assert list(counts.columns) == list(CLASS_DIFF_SCHEMA) and counts.index.name == "class_id"
    assert counts.loc[0, ["n_old", "n_new", "delta"]].tolist() == [40, 42, 2]       # Dog matched to dog by name
    assert counts.loc[0, "delta_pct"] == pytest.approx(5.0)
    assert counts.loc[1, ["n_old", "n_new", "delta"]].tolist() == [40, 45, 5]
    assert counts.loc[2, "class_name"] == "fox" and counts.loc[2, "n_old"] == 0 and math.isnan(counts.loc[2, "delta_pct"])
    removed = diff.removed_classes
    assert removed.index.tolist() == [2] and removed.loc[2, "class_name"] == "bird"
    assert removed.loc[2, ["n_old", "n_new", "delta"]].tolist() == [10, 0, -10]
    assert removed.loc[2, "delta_pct"] == pytest.approx(-100.0)


def test_diff_recommendations_and_readiness(tmp_path: Path) -> None:
    old, new = _old_new(tmp_path)
    diff = diff_results(old, new)
    assert "fix_corrupt_labels" in {r.code for r in diff.resolved}
    assert "remove_duplicate_boxes" in {r.code for r in diff.added}
    added_keys = {recommendation_key(r) for r in diff.added}
    assert not added_keys & {recommendation_key(r) for r in old.recommendations}
    assert diff.readiness_old == compute_readiness(old) and diff.readiness_new == compute_readiness(new)
    assert diff.score.delta == pytest.approx(diff.readiness_new.score - diff.readiness_old.score)


def test_same_result_has_no_changes(clean) -> None:
    diff = diff_results(clean, clean)
    assert diff.added == () and diff.resolved == () and diff.score.delta == 0
    assert (diff.class_counts["delta"] == 0).all() and diff.removed_classes.empty
    assert list(diff.removed_classes.columns) == list(CLASS_DIFF_SCHEMA)


def test_recommendation_key_ignores_counts() -> None:
    a = Recommendation("low_eval_support", "splits", Severity.WARNING, {"class_name": "cat", "split": "valid", "count": 3})
    b = Recommendation("low_eval_support", "splits", Severity.WARNING, {"class_name": "cat", "split": "valid", "count": 9})
    c = Recommendation("low_eval_support", "splits", Severity.WARNING, {"class_name": "dog", "split": "valid", "count": 3})
    assert recommendation_key(a) == recommendation_key(b) != recommendation_key(c)
