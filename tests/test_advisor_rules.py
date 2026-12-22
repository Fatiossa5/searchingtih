"""Per-rule tests of the recommendation engine and the model/parameter suggestion.

Each advisor rule gets at least one positive and one negative case built from a tiny synthetic
dataset whose expected numbers can be computed by hand. Rule thresholds are varied with
``advise(result, options, rules=<modified copy of load_rules()>)``. Algorithms are disabled unless a
rule needs their output; algorithm outputs are otherwise injected as hand-made ``AlgorithmResult``s.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from searchingtih.core.advisor import advise, load_rules
from searchingtih.core.algorithms import AlgorithmResult
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.issues import Severity
from searchingtih.core.options import AdvisorOptions, GeometryOptions, LoadOptions
from searchingtih.core.pipeline import run_analysis
from tests.fixtures.synthetic import DatasetSpec, box_line

NO_ALGOS = AlgorithmSelection(enabled=())
MakeDataset = Callable[..., Path]


# --------------------------------------------------------------------------- helpers


def xy(i: int) -> tuple[float, float]:
    """Distinct, image-wide spread center for index ``i`` (unique at 2 decimals for i < 6561)."""
    a, b = i % 81, i // 81
    return round(0.1 + 0.01 * a, 6), round(0.1 + 0.01 * ((b + 7 * a) % 81), 6)


def ub(i: int, cls: int = 0, size: float = 0.08) -> str:
    """A unique 'medium' box (0.08 → 51 px at 640) for index ``i``."""
    x, y = xy(i)
    return box_line(cls, x, y, size, size)


def files_of(n: int, start: int = 0, cls: int | Callable[[int], int] = 0, prefix: str = "f",
             boxes: int = 1) -> dict[str, list[str]]:
    """``n`` label files with ``boxes`` medium boxes each; ``cls`` is a class id or ``f(file_index)``.

    Box j of a file is shifted 0.2·j in x, so boxes of one file never overlap.
    """
    class_of = cls if callable(cls) else (lambda _k: cls)
    return {f"{prefix}{k:04d}": [box_line(class_of(k), *_spread(start + k, j), 0.08, 0.08) for j in range(boxes)]
            for k in range(n)}


def _spread(idx: int, j: int) -> tuple[float, float]:
    """Center of box ``j`` of the file with content index ``idx`` (x wraps inside [0.1, 0.9))."""
    x, y = xy(idx)
    return round(0.1 + ((x - 0.1) + 0.2 * j) % 0.8, 6), y


def analyse(make_dataset: MakeDataset, classes: list[str], splits: dict[str, dict[str, list[str]]],
            name: str = "ds", spec_kwargs: dict[str, Any] | None = None, **config: Any):
    """Build the dataset and run the full analysis with algorithms disabled (unless given)."""
    config.setdefault("algorithms", NO_ALGOS)
    root = make_dataset(DatasetSpec(classes, splits, **(spec_kwargs or {})), name)
    return run_analysis(root, AnalysisConfig(**config))


def rules_with(*changes: tuple[tuple[str, ...], Any]) -> dict[str, Any]:
    """Deep copy of the packaged rules with ``(path, value)`` changes applied."""
    rules = copy.deepcopy(load_rules())
    for path, value in changes:
        node = rules
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return rules


def recs(source, code: str) -> list:
    """Recommendations with ``code`` from an ``AnalysisResult`` or ``AdviceResult``."""
    return [r for r in source.recommendations if r.code == code]


def codes(source) -> set[str]:
    return {r.code for r in source.recommendations}


def reason_codes(model_advice) -> list[str]:
    return [r.code for r in model_advice.reasons]


def reason(model_advice, code: str):
    found = [r for r in model_advice.reasons if r.code == code]
    assert len(found) == 1, (code, reason_codes(model_advice))
    return found[0]


def with_algorithms(result, *algorithms: AlgorithmResult):
    """The result with hand-made algorithm outputs (the advisor only reads them)."""
    return dataclasses.replace(result, algorithms=tuple(algorithms))


def with_train_files(result, n: int):
    """The result with the train file count replaced (drives model size / epochs / augmentation)."""
    summary = result.distribution.split_summary.copy()
    summary.loc["train", "files"] = n
    distribution = dataclasses.replace(result.distribution, split_summary=summary)
    return dataclasses.replace(result, distribution=distribution)


def simple_splits(n_train: int = 20, n_valid: int = 5) -> dict[str, dict[str, list[str]]]:
    """Two classes alternating, one medium box per file, distinct content everywhere."""
    return {"train": files_of(n_train, 0, cls=lambda k: k % 2, prefix="t"),
            "valid": files_of(n_valid, 3000, cls=lambda k: k % 2, prefix="v")}


@pytest.fixture
def plain(make_dataset: MakeDataset):
    """A small clean two-class dataset (medium boxes, no background, no leakage)."""
    return analyse(make_dataset, ["a", "b"], simple_splits())


# --------------------------------------------------------------------------- dropped_images


def test_dropped_images_counts_corrupt_files(make_dataset: MakeDataset) -> None:
    """A center outside [0, 1] and a 4-value line both drop their image: 2 of 4 files → 50 %, ERROR."""
    train = files_of(2, prefix="ok")
    train["center_out"] = ["0 1.5 0.5 0.1 0.1"]
    train["four_values"] = [ub(500), "0 0.5 0.5 0.1"]
    result = analyse(make_dataset, ["a"], {"train": train})
    [rec] = recs(result, "fix_corrupt_labels")
    assert rec.severity is Severity.ERROR and rec.category == "data_quality"
    assert rec.params["count"] == 2 and rec.params["percent"] == pytest.approx(50.0)
    assert rec.params["bad_lines"] == result.validation.n_bad_lines >= 1
    assert set(rec.files) == {"train/labels/center_out.txt", "train/labels/four_values.txt"} and rec.n_files == 2


def test_dropped_images_absent_for_valid_but_border_crossing_box(make_dataset: MakeDataset) -> None:
    """A box crossing the border is not rejected by the trainer → no corrupt-label advice."""
    train = files_of(3)
    train["edge"] = [box_line(0, 0.95, 0.5, 0.2, 0.2)]
    result = analyse(make_dataset, ["a"], {"train": train})
    assert not recs(result, "fix_corrupt_labels")


def test_dropped_images_file_list_truncated(make_dataset: MakeDataset) -> None:
    """max_listed_files limits ``files`` while ``n_files`` keeps the total."""
    train = {f"bad{i}": ["0 1.5 0.5 0.1 0.1"] for i in range(5)}
    train.update(files_of(5))
    result = analyse(make_dataset, ["a"], {"train": train})
    advice = advise(result, rules=rules_with((("data_quality", "max_listed_files"), 2)))
    [rec] = recs(advice, "fix_corrupt_labels")
    assert len(rec.files) == 2 and rec.n_files == 5 and rec.params["count"] == 5


# --------------------------------------------------------------------------- box_findings


@pytest.fixture
def box_problems(make_dataset: MakeDataset):
    """One file per box-level problem: exact duplicate, near duplicate, conflict, border overshoot."""
    train = files_of(4, prefix="ok")
    train["dup"] = [box_line(0, 0.5, 0.5, 0.2, 0.2)] * 2
    train["near"] = [box_line(0, 0.5, 0.5, 0.2, 0.2), box_line(0, 0.501, 0.5, 0.2, 0.2)]  # IoU ≈ 0.99
    train["conflict"] = [box_line(0, 0.3, 0.3, 0.2, 0.2), box_line(1, 0.3, 0.3, 0.2, 0.2)]
    train["edge"] = [box_line(0, 0.95, 0.5, 0.2, 0.2)]  # right edge at 1.05
    return analyse(make_dataset, ["a", "b"], {"train": train})


@pytest.mark.parametrize("code, file, severity", [
    ("remove_duplicate_boxes", "train/labels/dup.txt", Severity.WARNING),
    ("review_near_duplicate_boxes", "train/labels/near.txt", Severity.WARNING),
    ("review_conflicting_labels", "train/labels/conflict.txt", Severity.WARNING),
    ("fix_boxes_outside_image", "train/labels/edge.txt", Severity.INFO),
])
def test_box_findings_each_subcode(box_problems, code: str, file: str, severity: Severity) -> None:
    """Every finding type yields its own recommendation with count 1 and the offending file."""
    [rec] = recs(box_problems, code)
    assert rec.severity is severity and rec.category == "data_quality"
    assert rec.params["count"] == 1 and rec.files == (file,) and rec.n_files == 1


def test_box_findings_absent_for_clean_boxes(plain) -> None:
    """Separated boxes inside the image produce none of the four box recommendations."""
    assert not codes(plain) & {"remove_duplicate_boxes", "review_near_duplicate_boxes",
                               "review_conflicting_labels", "fix_boxes_outside_image"}


def test_box_findings_overshoot_within_tolerance_ignored(make_dataset: MakeDataset) -> None:
    """An overshoot of 0.0005 (< edge_tolerance 1e-3) is not 'outside the image'."""
    train = files_of(2)
    train["edge"] = [box_line(0, 0.9005, 0.5, 0.2, 0.2)]  # right edge at 1.0005
    assert not recs(analyse(make_dataset, ["a"], {"train": train}), "fix_boxes_outside_image")


def test_box_findings_minimum_counts_from_rules(box_problems) -> None:
    """Raising min_duplicate_boxes / min_conflicting_boxes to 2 hides single findings."""
    advice = advise(box_problems, rules=rules_with((("data_quality", "min_duplicate_boxes"), 2),
                                                   (("data_quality", "min_conflicting_boxes"), 2)))
    found = codes(advice)
    assert not found & {"remove_duplicate_boxes", "review_near_duplicate_boxes", "review_conflicting_labels"}
    assert "fix_boxes_outside_image" in found


# --------------------------------------------------------------------------- unused_classes / orphan_labels


def test_unused_classes_listed(make_dataset: MakeDataset) -> None:
    """Classes without any valid box are named (class 'c' appears only in an invalid line)."""
    train = files_of(4, cls=lambda k: k % 2)
    train["bad_c"] = ["2 1.5 0.5 0.1 0.1"]
    result = analyse(make_dataset, ["a", "b", "c", "d"], {"train": train})
    [rec] = recs(result, "unused_classes")
    assert rec.severity is Severity.WARNING
    assert rec.params == {"count": 2, "classes": "c, d", "names": ["c", "d"]}


def test_unused_classes_absent_when_all_used(plain) -> None:
    assert not recs(plain, "unused_classes")


def test_orphan_labels_reported(make_dataset: MakeDataset) -> None:
    """A label file whose image is missing yields one orphan_labels recommendation."""
    root = make_dataset(DatasetSpec(["a"], {"train": files_of(3)}))
    (root / "train" / "images" / "f0001.jpg").unlink()
    result = run_analysis(root, AnalysisConfig(algorithms=NO_ALGOS))
    [rec] = recs(result, "orphan_labels")
    assert rec.severity is Severity.WARNING and rec.params["count"] == 1 and rec.n_files == 1
    assert rec.files[0].endswith("f0001.txt")


def test_orphan_labels_absent(make_dataset: MakeDataset) -> None:
    """No orphan advice when every label has an image, or when image names are not checked."""
    root = make_dataset(DatasetSpec(["a"], {"train": files_of(3)}))
    assert not recs(run_analysis(root, AnalysisConfig(algorithms=NO_ALGOS)), "orphan_labels")
    (root / "train" / "images" / "f0001.jpg").unlink()
    unchecked = run_analysis(root, AnalysisConfig(algorithms=NO_ALGOS,
                                                  load=LoadOptions(check_image_names=False)))
    assert not recs(unchecked, "orphan_labels")


# --------------------------------------------------------------------------- leakage


def _two_box(i: int) -> list[str]:
    return [box_line(0, *_spread(i, 0), 0.08, 0.08), box_line(0, *_spread(i, 1), 0.08, 0.08)]


def test_leakage_exact_high_confidence_is_error(make_dataset: MakeDataset) -> None:
    """A two-box train file copied into valid: exact leakage, high confidence → ERROR, 1 of 5 = 20 %."""
    splits = simple_splits()
    splits["train"]["leak"] = _two_box(900)
    splits["valid"]["leak_copy"] = _two_box(900)
    result = analyse(make_dataset, ["a", "b"], splits)
    [rec] = recs(result, "remove_leakage_exact")
    assert rec.severity is Severity.ERROR and rec.category == "leakage"
    assert rec.params["a"] == "train" and rec.params["b"] == "valid"
    assert rec.params["count"] == 1 and rec.params["high"] == 1
    assert rec.params["percent"] == pytest.approx(100.0 / 6)
    assert rec.files == ("valid/labels/leak_copy.txt",)


def test_leakage_exact_low_confidence_is_warning(make_dataset: MakeDataset) -> None:
    """A single-box copy may match by chance → exact leakage is only a WARNING."""
    splits = simple_splits()
    splits["valid"]["copy"] = splits["train"]["t0003"]
    [rec] = recs(analyse(make_dataset, ["a", "b"], splits), "remove_leakage_exact")
    assert rec.severity is Severity.WARNING and rec.params["high"] == 0


def test_leakage_coarse_reported_and_switchable(make_dataset: MakeDataset) -> None:
    """Coordinates differing by 1e-4 match only at the coarse level; report_coarse=false hides it."""
    splits = simple_splits()
    splits["train"]["orig"] = _two_box(900)
    (x0, y0), (x1, y1) = _spread(900, 0), _spread(900, 1)
    splits["valid"]["shifted"] = [box_line(0, x0 + 0.0001, y0, 0.08, 0.08), box_line(0, x1 + 0.0001, y1, 0.08, 0.08)]
    result = analyse(make_dataset, ["a", "b"], splits)
    assert not recs(result, "remove_leakage_exact")
    [rec] = recs(result, "review_leakage_coarse")
    assert rec.severity is Severity.WARNING and rec.params["count"] == 1
    assert rec.files == ("valid/labels/shifted.txt",)
    off = advise(result, rules=rules_with((("leakage", "report_coarse"), False)))
    assert not recs(off, "review_leakage_coarse")


def test_leakage_within_split_duplicates(make_dataset: MakeDataset) -> None:
    """Two identical train files → 1 duplicate in train (WARNING), no cross-split advice."""
    splits = simple_splits()
    splits["train"]["copy_a"] = _two_box(900)
    splits["train"]["copy_b"] = _two_box(900)
    result = analyse(make_dataset, ["a", "b"], splits)
    [rec] = recs(result, "remove_duplicate_images")
    assert rec.severity is Severity.WARNING and rec.params["split"] == "train" and rec.params["count"] == 1
    assert not codes(result) & {"remove_leakage_exact", "review_leakage_coarse"}


def test_leakage_absent_for_distinct_files_or_disabled_stage(make_dataset: MakeDataset) -> None:
    """Distinct content gives no leakage advice; with run_leakage=False the rule is silent too."""
    leak_codes = {"remove_leakage_exact", "review_leakage_coarse", "remove_duplicate_images"}
    assert not codes(analyse(make_dataset, ["a", "b"], simple_splits())) & leak_codes
    splits = simple_splits()
    splits["valid"]["copy"] = _two_box(0)
    splits["train"]["orig"] = _two_box(0)
    disabled = analyse(make_dataset, ["a", "b"], splits, name="ds2", run_leakage=False)
    assert disabled.leakage is None and not codes(disabled) & leak_codes


def test_leakage_file_list_belongs_to_its_split_pair(make_dataset: MakeDataset) -> None:
    """With three splits, the train→test advice lists only test files that duplicate *train* files.

    test/a copies a train file, test/b copies a valid file. Each pair has count 1, so each
    recommendation must list exactly one file (n_files == count).
    """
    splits = simple_splits()
    splits["train"]["src_t"] = _two_box(900)
    splits["valid"]["src_v"] = _two_box(950)
    splits["test"] = {"a": _two_box(900), "b": _two_box(950), "c": _two_box(990)}
    result = analyse(make_dataset, ["a", "b"], splits)
    by_pair = {(r.params["a"], r.params["b"]): r for r in recs(result, "remove_leakage_exact")}
    assert by_pair[("train", "test")].params["count"] == 1
    assert by_pair[("train", "test")].files == ("test/labels/a.txt",)
    assert by_pair[("train", "test")].n_files == 1
    assert by_pair[("valid", "test")].files == ("test/labels/b.txt",)


# --------------------------------------------------------------------------- split_classes


def test_split_classes_absent_in_train_and_missing_in_eval(make_dataset: MakeDataset) -> None:
    """Class c only in valid → ERROR 'missing in train'; class b only in train → WARNING 'missing in eval'."""
    train = files_of(20, cls=lambda k: k % 2, prefix="t")           # a, b
    valid = files_of(6, 3000, cls=lambda k: 0 if k % 2 else 2, prefix="v")  # a, c
    result = analyse(make_dataset, ["a", "b", "c"], {"train": train, "valid": valid})
    [absent] = recs(result, "class_missing_in_train")
    assert absent.severity is Severity.ERROR
    assert absent.params == {"class_name": "c", "split": "valid", "train_count": 0, "split_count": 3}
    [missing] = recs(result, "class_missing_in_eval")
    assert missing.severity is Severity.WARNING
    assert missing.params == {"class_name": "b", "split": "valid", "train_count": 10, "split_count": 0}
    # Neither of them also gets low-support advice; only class a (3 objects in valid) does.
    assert [r.params["class_name"] for r in recs(result, "low_eval_support")] == ["a"]


def _valid_support(n_files: int, boxes_per_file: int) -> dict[str, list[str]]:
    return files_of(n_files, 3000, cls=0, prefix="v", boxes=boxes_per_file)


@pytest.mark.parametrize("n_files, per_file, expected", [
    (10, 3, False),   # 30 objects, 10 images → enough
    (29, 1, True),    # 29 objects < 30
    (9, 4, True),     # 36 objects but 9 images < 10
])
def test_split_classes_low_eval_support_boundaries(make_dataset: MakeDataset, n_files: int, per_file: int,
                                                   expected: bool) -> None:
    """low_eval_support needs ≥ min_eval_objects (30) objects *and* ≥ min_eval_images (10) images."""
    splits = {"train": files_of(60, cls=0, prefix="t"), "valid": _valid_support(n_files, per_file)}
    found = recs(analyse(make_dataset, ["a"], splits), "low_eval_support")
    assert bool(found) is expected
    if expected:
        assert found[0].params["split_count"] == n_files * per_file and found[0].params["images"] == n_files


def test_split_classes_low_eval_support_threshold_from_rules(make_dataset: MakeDataset) -> None:
    """Lowering min_eval_objects/min_eval_images removes the advice for 29 objects in 29 images."""
    result = analyse(make_dataset, ["a"], {"train": files_of(60, prefix="t"), "valid": _valid_support(29, 1)})
    advice = advise(result, rules=rules_with((("splits", "min_eval_objects"), 29)))
    assert not recs(advice, "low_eval_support")


def test_split_classes_flagged_share(make_dataset: MakeDataset) -> None:
    """b is 10 % of train but 50 % of valid (ratio 5, +40 pp) → split_share_inconsistent (INFO)."""
    train = files_of(100, cls=lambda k: 1 if k < 10 else 0, prefix="t")
    valid = files_of(40, 3000, cls=lambda k: k % 2, prefix="v")
    result = analyse(make_dataset, ["a", "b"], {"train": train, "valid": valid})
    flagged = recs(result, "split_share_inconsistent")
    assert [r.params["class_name"] for r in flagged] == ["b"]
    assert flagged[0].severity is Severity.INFO
    assert flagged[0].params["train_pct"] == pytest.approx(10.0)
    assert flagged[0].params["split_pct"] == pytest.approx(50.0)


def test_split_classes_same_shares_not_flagged(make_dataset: MakeDataset) -> None:
    """Identical class shares in train and valid → no share or shift advice."""
    train = files_of(100, cls=lambda k: k % 2, prefix="t")
    valid = files_of(40, 3000, cls=lambda k: k % 2, prefix="v")
    result = analyse(make_dataset, ["a", "b"], {"train": train, "valid": valid})
    assert not codes(result) & {"split_share_inconsistent", "split_distribution_shift"}


# --------------------------------------------------------------------------- split_shift_and_ratio


def test_split_shift_reported_and_levels_from_rules(make_dataset: MakeDataset) -> None:
    """A 90/10 vs 50/50 class mix is a significant shift; an empty shift_report_levels hides it."""
    train = files_of(100, cls=lambda k: 1 if k < 10 else 0, prefix="t")
    valid = files_of(40, 3000, cls=lambda k: k % 2, prefix="v")
    result = analyse(make_dataset, ["a", "b"], {"train": train, "valid": valid})
    test = result.distribution.split_tests["valid"]
    [rec] = recs(result, "split_distribution_shift")
    assert rec.severity is Severity.WARNING and rec.params["split"] == "valid"
    assert rec.params["level_key"] == f"shift.{test.level}" and test.level in ("medium", "large")
    assert not recs(advise(result, rules=rules_with((("splits", "shift_report_levels"), []))),
                    "split_distribution_shift")


def test_missing_valid_split(make_dataset: MakeDataset) -> None:
    """Train without valid is an ERROR (also when only a test split exists); present valid → none."""
    only_train = analyse(make_dataset, ["a"], {"train": files_of(10)}, name="a")
    [rec] = recs(only_train, "missing_valid_split")
    assert rec.severity is Severity.ERROR
    with_test = analyse(make_dataset, ["a"], {"train": files_of(10), "test": files_of(3, 3000)}, name="b")
    assert recs(with_test, "missing_valid_split")
    with_valid = analyse(make_dataset, ["a"], {"train": files_of(10), "val": files_of(3, 3000)}, name="c")
    assert not recs(with_valid, "missing_valid_split")


@pytest.mark.parametrize("n_train, n_valid, expected", [
    (19, 1, False),   # 5.0 % – lower bound inclusive
    (20, 1, True),    # 4.76 %
    (6, 4, False),    # 40.0 % – upper bound inclusive
    (5, 5, True),     # 50 %
])
def test_adjust_split_ratio_bounds(make_dataset: MakeDataset, n_train: int, n_valid: int, expected: bool) -> None:
    """valid's share of all label files must lie within [valid_pct_min, valid_pct_max] = [5, 40]."""
    splits = {"train": files_of(n_train, prefix="t"), "valid": files_of(n_valid, 3000, prefix="v")}
    found = recs(analyse(make_dataset, ["a"], splits), "adjust_split_ratio")
    assert bool(found) is expected
    if expected:
        assert found[0].severity is Severity.WARNING
        assert found[0].params["valid_pct"] == pytest.approx(100.0 * n_valid / (n_train + n_valid))


# --------------------------------------------------------------------------- balance


def _balance_dataset(make_dataset: MakeDataset, n_a: int, n_b: int, name: str = "ds"):
    train = files_of(n_a, cls=0, prefix="a") | files_of(n_b, 1000, cls=1, prefix="b")
    return analyse(make_dataset, ["a", "b"], {"train": train}, name=name)


def test_balance_below_warn_ratio_gives_nothing(make_dataset: MakeDataset) -> None:
    """Ratio 5/2 = 2.5 < warn_ratio 3 → no add_class_samples."""
    assert not recs(_balance_dataset(make_dataset, 5, 2), "add_class_samples")


def test_balance_at_warn_ratio_is_warning(make_dataset: MakeDataset) -> None:
    """Ratio 6/2 = 3 (inclusive) → WARNING; median target (6+2)/2 = 4 → add 2 labels to b."""
    [rec] = recs(_balance_dataset(make_dataset, 6, 2), "add_class_samples")
    assert rec.severity is Severity.WARNING
    assert rec.params["class_name"] == "b" and rec.params["target"] == 4 and rec.params["add"] == 2
    assert rec.params["images"] == 2 and rec.params["ratio"] == pytest.approx(3.0)


@pytest.mark.parametrize("n_a, severity", [(9, Severity.WARNING), (10, Severity.WARNING), (50, Severity.WARNING)])
def test_balance_error_ratio(make_dataset: MakeDataset, n_a: int, severity: Severity) -> None:
    """Imbalance is advice, never a blocking error (long-tailed datasets are trainable)."""
    [rec] = recs(_balance_dataset(make_dataset, n_a, 1), "add_class_samples")
    assert rec.severity is severity


def test_balance_thresholds_from_rules(make_dataset: MakeDataset) -> None:
    """warn_ratio 4 silences ratio 3; the default warn_ratio 3 reports it."""
    result = _balance_dataset(make_dataset, 6, 2)
    assert not recs(advise(result, rules=rules_with((("balance", "warn_ratio"), 4.0))), "add_class_samples")
    assert recs(advise(result), "add_class_samples")


# --------------------------------------------------------------------------- small_objects


def _sized_train(n_small: int, n_medium: int, small: float = 0.03, n_tiny: int = 0) -> dict[str, list[str]]:
    files = {}
    for k in range(n_small):
        files[f"s{k:03d}"] = [box_line(0, *xy(k), small, small)]
    for k in range(n_medium):
        files[f"m{k:03d}"] = [ub(200 + k)]
    for k in range(n_tiny):
        files[f"x{k:03d}"] = [box_line(0, *xy(400 + k), 0.005, 0.05)]  # 3.2 px wide at 640
    return files


def test_many_small_objects_threshold(make_dataset: MakeDataset) -> None:
    """3 of 10 boxes small (19 px sides) = 30 % → many_small_objects; 2 of 10 → none."""
    hit = analyse(make_dataset, ["a"], {"train": _sized_train(3, 7)}, name="hit")
    [rec] = recs(hit, "many_small_objects")
    assert rec.severity is Severity.WARNING and rec.params["percent"] == pytest.approx(30.0)
    assert rec.params["train_width"] == 640 and rec.params["assumed"] is True
    miss = analyse(make_dataset, ["a"], {"train": _sized_train(2, 8)}, name="miss")
    assert not recs(miss, "many_small_objects")


def test_tiny_boxes_threshold(make_dataset: MakeDataset) -> None:
    """1 tiny of 50 = 2 % (inclusive) → tiny_boxes; 1 of 51 = 1.96 % → none."""
    hit = analyse(make_dataset, ["a"], {"train": _sized_train(0, 49, n_tiny=1)}, name="hit")
    [rec] = recs(hit, "tiny_boxes")
    assert rec.params["count"] == 1 and rec.params["percent"] == pytest.approx(2.0)
    assert not recs(hit, "many_small_objects")
    miss = analyse(make_dataset, ["a"], {"train": _sized_train(0, 50, n_tiny=1)}, name="miss")
    assert not recs(miss, "tiny_boxes")


def test_small_objects_depend_on_resolution(make_dataset: MakeDataset) -> None:
    """0.06-wide boxes are 38 px (medium) on a square image but 19×38 px on 640×1280 → small."""
    splits = {"train": {f"f{k}": [box_line(0, *xy(k), 0.06, 0.06)] for k in range(10)}}
    square = analyse(make_dataset, ["a"], splits, name="sq")
    assert not recs(square, "many_small_objects")
    tall = analyse(make_dataset, ["a"], splits, name="tall",
                   geometry=GeometryOptions(image_width=640, image_height=1280))
    [rec] = recs(tall, "many_small_objects")
    assert rec.params["train_width"] == 320 and rec.params["train_height"] == 640
    assert rec.params["assumed"] is False and rec.params["percent"] == pytest.approx(100.0)
    low_imgsz = analyse(make_dataset, ["a"], splits, name="imgsz", geometry=GeometryOptions(train_imgsz=320))
    assert recs(low_imgsz, "many_small_objects")


# --------------------------------------------------------------------------- position_bias


def _bottom_class(n: int) -> dict[str, list[str]]:
    """Class a: ``n`` boxes all in the bottom half (y = 0.8); class b spread over the image."""
    files = {f"bot{k:03d}": [box_line(0, round(0.1 + 0.03 * k, 6), 0.8, 0.05, 0.05)] for k in range(n)}
    files.update(files_of(30, 1000, cls=1, prefix="b"))
    return files


def test_position_bias_reported(make_dataset: MakeDataset) -> None:
    """20 boxes (= min_boxes_for_bias) all in the bottom half → diversify_positions for a only."""
    result = analyse(make_dataset, ["a", "b"], {"train": _bottom_class(20)})
    found = recs(result, "diversify_positions")
    assert [r.params["class_name"] for r in found] == ["a"]
    assert found[0].severity is Severity.INFO
    assert found[0].params["half_key"] == "half.bottom" and found[0].params["percent"] == pytest.approx(100.0)
    assert found[0].params["count"] == 20


def test_position_bias_absent(make_dataset: MakeDataset) -> None:
    """19 boxes are too few evidence; the rule switch position.enabled=false also silences it."""
    few = analyse(make_dataset, ["a", "b"], {"train": _bottom_class(19)}, name="few")
    assert not recs(few, "diversify_positions")
    enough = analyse(make_dataset, ["a", "b"], {"train": _bottom_class(20)}, name="enough")
    assert not recs(advise(enough, rules=rules_with((("position", "enabled"), False))), "diversify_positions")


# --------------------------------------------------------------------------- background


def _background_train(n_files: int, n_empty: int) -> dict[str, list[str]]:
    files = files_of(n_files - n_empty)
    files.update({f"bg{k:03d}": [] for k in range(n_empty)})
    return files


@pytest.mark.parametrize("n_empty, expected", [
    (0, "add_background_images"),         # 0 % < 1 %
    (1, None),                            # 1 % – inclusive
    (10, None),                           # 10 % – inclusive
    (11, "too_many_background_images"),   # 11 % > 10 %
])
def test_background_share_bounds(make_dataset: MakeDataset, n_empty: int, expected: str | None) -> None:
    """Background share of 100 train files is compared with [min_pct, max_pct] = [1, 10]."""
    result = analyse(make_dataset, ["a"], {"train": _background_train(100, n_empty)})
    found = codes(result) & {"add_background_images", "too_many_background_images"}
    assert found == ({expected} if expected else set())
    if expected:
        [rec] = recs(result, expected)
        assert rec.params["percent"] == pytest.approx(float(n_empty))
        assert rec.severity is (Severity.INFO if expected == "add_background_images" else Severity.WARNING)


# --------------------------------------------------------------------------- outlier_boxes


def _fake_outliers(algorithm: str, files: list[str], error: str | None = None) -> AlgorithmResult:
    table = pd.DataFrame({"split": ["train"] * len(files), "file": files})
    return AlgorithmResult(algorithm, {"contamination_pct": 1.0}, n_findings=len(files),
                           tables={"outliers": table}, error=error)


def test_outlier_boxes_not_run_gives_nothing(plain) -> None:
    """Without Isolation Forest / LOF results there is no review_outlier_boxes advice."""
    assert not plain.algorithms and not recs(plain, "review_outlier_boxes")


def test_outlier_boxes_failed_or_empty_gives_nothing(plain) -> None:
    """A failed run or an empty outlier table is not turned into advice."""
    fake = with_algorithms(plain, _fake_outliers("isolation_forest", ["x.txt"], error="not_enough_data"),
                           _fake_outliers("lof", []))
    assert not recs(advise(fake), "review_outlier_boxes")


def test_outlier_boxes_from_injected_results(plain) -> None:
    """IF and LOF give one merged review list: files flagged by both first, deduplicated, truncated."""
    fake = with_algorithms(plain, _fake_outliers("isolation_forest", ["a.txt", "a.txt", "b.txt", "c.txt"]),
                           _fake_outliers("lof", ["z.txt", "c.txt"]))
    advice = advise(fake, rules=rules_with((("outliers", "max_listed_files"), 2)))
    assert not recs(advice, "review_outlier_boxes")
    [rec] = recs(advice, "review_outlier_boxes_both")
    assert rec.severity is Severity.INFO and rec.params["both"] == 1
    assert rec.files == ("c.txt", "a.txt") and rec.n_files == 4 and rec.params["count"] == 4
    only_if = advise(with_algorithms(plain, _fake_outliers("isolation_forest", ["a.txt"])))
    [single] = recs(only_if, "review_outlier_boxes")
    assert single.params["algorithm_key"] == "algo.isolation_forest.name"


def test_outlier_boxes_real_isolation_forest(make_dataset: MakeDataset) -> None:
    """A real Isolation Forest run on 80 boxes yields a review list (too few boxes → no advice)."""
    train = files_of(79, cls=0)
    train["huge"] = [box_line(0, 0.5, 0.5, 0.95, 0.95)]
    algos = AlgorithmSelection(enabled=("isolation_forest",))
    result = analyse(make_dataset, ["a"], {"train": train}, name="big", algorithms=algos)
    [rec] = recs(result, "review_outlier_boxes")
    assert rec.n_files >= 1 and rec.params["contamination"] == pytest.approx(1.0)
    small = analyse(make_dataset, ["a"], {"train": files_of(10)}, name="small", algorithms=algos)
    assert not small.algorithms[0].ok and not recs(small, "review_outlier_boxes")


# --------------------------------------------------------------------------- out_of_distribution


def _fake_ood(algorithm: str, n: int, expected: float, tested: bool = True) -> AlgorithmResult:
    table = pd.DataFrame({"split": ["valid"] * n, "file": [f"valid/labels/o{i}.txt" for i in range(n)],
                          "distance": [1.0] * n, "threshold": [0.5] * n})
    return AlgorithmResult(algorithm, {}, n_findings=n, tables={"out_of_distribution": table},
                           summary={"ood_tested": int(tested), "ood_expected": expected if tested else 0.0})


@pytest.mark.parametrize("n, expected, reported", [
    (4, 2.0, False),   # 4 is not > 2 × 2
    (5, 2.0, True),    # 5 > 4 and ≥ min_count 3
    (2, 0.5, False),   # 2 > 1 but below min_count 3
    (3, 0.5, True),
])
def test_out_of_distribution_rule(plain, n: int, expected: float, reported: bool) -> None:
    """Reported only when n ≥ min_count and n > excess_factor × expected."""
    advice = advise(with_algorithms(plain, _fake_ood("pca", n, expected)))
    found = recs(advice, "eval_out_of_distribution")
    assert bool(found) is reported
    if reported:
        assert found[0].severity is Severity.WARNING
        assert found[0].params == {"count": n, "expected": expected, "algorithm_key": "algo.pca.name"}
        assert found[0].n_files == n


def test_out_of_distribution_excess_factor_from_rules(plain) -> None:
    """excess_factor 3 needs n > 6 for expected 2: n = 5 is then not reported."""
    advice = advise(with_algorithms(plain, _fake_ood("pca", 5, 2.0)),
                    rules=rules_with((("ood", "excess_factor"), 3.0)))
    assert not recs(advice, "eval_out_of_distribution")


def test_out_of_distribution_untested_or_missing(plain) -> None:
    """No embedding run, or a run where OOD was not tested, gives no advice; untested ones are skipped."""
    assert not recs(plain, "eval_out_of_distribution")
    untested = with_algorithms(plain, _fake_ood("pca", 10, 1.0, tested=False))
    assert not recs(advise(untested), "eval_out_of_distribution")
    skip_umap = with_algorithms(plain, _fake_ood("umap", 10, 1.0, tested=False), _fake_ood("pca", 10, 1.0))
    [rec] = recs(advise(skip_umap), "eval_out_of_distribution")
    assert rec.params["algorithm_key"] == "algo.pca.name"


# --------------------------------------------------------------------------- multi_scale_classes


def _fake_gmm(rows: list[tuple[int, int, float]]) -> AlgorithmResult:
    classes = pd.DataFrame(rows, columns=["class_id", "modes", "size_ratio_p90_p10"]).assign(n=100)
    return AlgorithmResult("gmm", {}, n_findings=int((classes["modes"] > 1).sum()),
                           tables={"classes": classes, "modes": pd.DataFrame()})


def test_multi_scale_classes(plain) -> None:
    """modes > 1 → multi_scale_class; one mode with p90/p10 ≥ 8 → broad_scale_class; 7.9 → nothing."""
    gmm = _fake_gmm([(0, 2, 20.0), (1, 1, 8.0)])
    advice = advise(with_algorithms(plain, gmm))
    [multi] = recs(advice, "multi_scale_class")
    assert multi.params == {"class_name": "a", "modes": 2} and multi.severity is Severity.INFO
    [broad] = recs(advice, "broad_scale_class")
    assert broad.params == {"class_name": "b", "ratio": 8.0}
    quiet = advise(with_algorithms(plain, _fake_gmm([(0, 1, 7.9), (1, 1, 1.5)])))
    assert not codes(quiet) & {"multi_scale_class", "broad_scale_class"}


def test_multi_scale_classes_requires_gmm(plain) -> None:
    """Without a GMM result (or with a failed one) the rule is silent; the ratio threshold is configurable."""
    assert not codes(plain) & {"multi_scale_class", "broad_scale_class"}
    failed = dataclasses.replace(_fake_gmm([(0, 2, 20.0)]), error="boom")
    assert not recs(advise(with_algorithms(plain, failed)), "multi_scale_class")
    stricter = advise(with_algorithms(plain, _fake_gmm([(1, 1, 8.0)])),
                      rules=rules_with((("size", "broad_scale_ratio"), 10.0)))
    assert not recs(stricter, "broad_scale_class")


# --------------------------------------------------------------------------- model advice


@pytest.mark.parametrize("n_images, size", [
    (1, "n"), (1500, "n"), (1501, "s"), (8000, "s"), (8001, "m"), (40000, "m"), (40001, "l"),
])
def test_model_size_by_images_bounds(plain, n_images: int, size: str) -> None:
    """size_by_images upper bounds are inclusive: 1500 → n, 1501 → s, 8001 → m, 40001 → l."""
    model = advise(with_train_files(plain, n_images)).model
    assert model.model == f"yolo11{size}.pt"
    assert reason(model, "size_by_images").params == {"images": n_images, "size": size}
    assert "size_step_up_small" not in reason_codes(model)


@pytest.fixture
def small_heavy(make_dataset: MakeDataset):
    """All boxes small (19 px) at the assumed 640×640."""
    return analyse(make_dataset, ["a"], {"train": _sized_train(10, 0), "valid": _sized_train(2, 0)})


def test_model_small_objects_step_up(small_heavy) -> None:
    """Many small objects move n → s; the rule switch turns it off; l never steps up to x."""
    model = small_heavy.model_advice
    assert model.model == "yolo11s.pt"
    assert reason(model, "size_step_up_small").params["size"] == "s"
    off = advise(small_heavy, rules=rules_with((("model", "small_objects_step_up"), False))).model
    assert off.model == "yolo11n.pt" and "size_step_up_small" not in reason_codes(off)
    large = advise(with_train_files(small_heavy, 40001)).model
    assert large.model == "yolo11l.pt" and "size_step_up_small" not in reason_codes(large)


@pytest.mark.parametrize("vram, size, capped", [
    (4.0, "s", True), (4.5, "m", True), (8.0, "m", True), (16.0, "l", False), (24.0, "l", False),
])
def test_model_size_capped_by_vram(plain, vram: float, size: str, capped: bool) -> None:
    """An 'l' choice (40001 images) is capped to the largest size the GPU memory allows."""
    model = advise(with_train_files(plain, 40001), AdvisorOptions(gpu_vram_gb=vram)).model
    assert model.model == f"yolo11{size}.pt"
    assert ("size_capped_by_vram" in reason_codes(model)) is capped
    if capped:
        assert reason(model, "size_capped_by_vram").params == {"vram": vram, "size": size}


def test_model_imgsz_small_images(make_dataset: MakeDataset) -> None:
    """Known 300×200 images → imgsz rounded up to the stride: 320; known 640×480 → default 640."""
    small = analyse(make_dataset, ["a"], simple_splits(), name="small",
                    geometry=GeometryOptions(image_width=300, image_height=200)).model_advice
    assert small.imgsz == 320 and small.imgsz_alternatives == ()
    assert reason(small, "imgsz_small_images").params == {"longest": 300, "imgsz": 320}
    big = analyse(make_dataset, ["a"], simple_splits(), name="big",
                  geometry=GeometryOptions(image_width=640, image_height=480)).model_advice
    assert big.imgsz == 640 and "imgsz_small_images" not in reason_codes(big)
    assert "imgsz_default" in reason_codes(big)


def test_model_imgsz_small_objects(make_dataset: MakeDataset, small_heavy) -> None:
    """Small objects suggest larger imgsz; known resolutions only allow sizes ≤ the longest side."""
    assumed = small_heavy.model_advice
    assert assumed.imgsz == 640 and assumed.imgsz_alternatives == (960, 1280)
    assert reason(assumed, "imgsz_small_objects").params["base"] == 640
    splits = {"train": _sized_train(10, 0), "valid": _sized_train(2, 0)}
    known = analyse(make_dataset, ["a"], splits, name="k1000",
                    geometry=GeometryOptions(image_width=1000, image_height=1000)).model_advice
    # Standard sizes below the native size, plus the native size itself (rounded to the stride).
    assert known.imgsz_alternatives == (960, 1024) and reason(known, "imgsz_small_objects").params["imgsz"] == 960
    capped = analyse(make_dataset, ["a"], splits, name="k900",
                     geometry=GeometryOptions(image_width=900, image_height=900)).model_advice
    assert capped.imgsz_alternatives == (928,) and "imgsz_default" not in reason_codes(capped)
    native = analyse(make_dataset, ["a"], splits, name="k660",
                     geometry=GeometryOptions(image_width=660, image_height=660)).model_advice
    assert native.imgsz_alternatives == (672,)


def test_model_imgsz_default_without_small_objects(plain) -> None:
    """Medium objects at the assumed resolution → imgsz 640 without alternatives."""
    model = plain.model_advice
    assert model.imgsz == 640 and model.imgsz_alternatives == ()
    assert "imgsz_small_objects" not in reason_codes(model)


def _crowded(n_boxes: int) -> dict[str, list[str]]:
    """One train file with ``n_boxes`` non-overlapping boxes on an 18×18 grid, plus 4 normal files."""
    step = 1 / 18
    lines = [box_line(0, round(step * (i % 18 + 0.5), 6), round(step * (i // 18 + 0.5), 6), 0.04, 0.04)
             for i in range(n_boxes)]
    return {"crowd": lines, **files_of(4, 1000, prefix="n")}


@pytest.mark.parametrize("n_boxes, max_det", [(300, None), (301, 400)])
def test_model_max_det_crowded(make_dataset: MakeDataset, n_boxes: int, max_det: int | None) -> None:
    """More than 300 boxes in one train image → max_det rounded up to the next hundred."""
    model = analyse(make_dataset, ["a"], {"train": _crowded(n_boxes)}).model_advice
    assert model.settings.get("max_det") == max_det
    assert ("max_det_crowded" in reason_codes(model)) is (max_det is not None)
    if max_det:
        assert reason(model, "max_det_crowded").params == {"max": 301, "max_det": 400}


def test_model_aug_position_bias(make_dataset: MakeDataset, plain) -> None:
    """A position-biased class adds translate=0.2; without bias translate is not set."""
    biased = analyse(make_dataset, ["a", "b"], {"train": _bottom_class(20)}, name="biased").model_advice
    assert biased.settings["translate"] == 0.2 and "aug_position_bias" in reason_codes(biased)
    assert "translate" not in plain.model_advice.settings
    assert "aug_position_bias" not in reason_codes(plain.model_advice)


def test_model_aug_few_images(plain) -> None:
    """Fewer than few_images train images → degrees/mixup; equal to the threshold → none."""
    few = plain.model_advice
    assert few.settings["degrees"] == 5.0 and few.settings["mixup"] == 0.1
    assert reason(few, "aug_few_images").params == {"images": 20}
    at_limit = advise(plain, rules=rules_with((("model", "few_images"), 20))).model
    assert "degrees" not in at_limit.settings and "aug_few_images" not in reason_codes(at_limit)
    many = advise(with_train_files(plain, 1000)).model
    assert "aug_few_images" not in reason_codes(many)


def test_model_imbalance_reason_follows_balance_rules(make_dataset: MakeDataset) -> None:
    """The 'imbalance_sampling' reason uses the same threshold as the balance rule (rules.yaml).

    With balance.warn_ratio raised to 4, a ratio of 3 triggers neither the balance advice nor the
    sampling reason (CLAUDE.md rule 5: thresholds live in rules.yaml).
    """
    result = _balance_dataset(make_dataset, 6, 2)
    assert "imbalance_sampling" in reason_codes(result.model_advice)
    advice = advise(result, rules=rules_with((("balance", "warn_ratio"), 4.0)))
    assert not recs(advice, "add_class_samples")
    assert "imbalance_sampling" not in reason_codes(advice.model)
