"""Tests for label-error hunting from model predictions (core/predictions.py)."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import pytest

from searchingtih.core.errors import SearchingtihError
from searchingtih.core.loader import load_dataset
from searchingtih.core.models import Dataset
from searchingtih.core.predictions import (
    FINDING_COLUMNS,
    KINDS,
    PREDICTION_FINDING_SCHEMA,
    PREDICTION_SUMMARY_SCHEMA,
    PredictionOptions,
    check_predictions,
)
from tests.fixtures.synthetic import DatasetSpec, box_line, build_dataset, random_split, write_raw


def pred_line(class_id: int, xc: float, yc: float, w: float, h: float, conf: float) -> str:
    """One Ultralytics ``save_txt save_conf`` line."""
    return f"{box_line(class_id, xc, yc, w, h)} {conf:.4f}"


def write_preds(folder: Path, files: dict[str, list[str]]) -> Path:
    """Write ``{relative stem: lines}`` as prediction ``.txt`` files under ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for stem, lines in files.items():
        write_raw(folder, f"{stem}.txt", "\n".join(lines) + ("\n" if lines else ""))
    return folder


def load(tmp_path: Path, splits: dict[str, dict[str, list[str]]], classes: list[str] | None = None) -> Dataset:
    spec = DatasetSpec(classes=classes or ["cat", "dog"], splits=splits)
    return load_dataset(build_dataset(tmp_path / "ds", spec))


def schema_ok(frame, schema) -> bool:
    return list(frame.columns) == list(schema) and all(str(frame[c].dtype) == str(t) for c, t in schema.items())


# --- every kind in one hand-built image -----------------------------------------------------

GT_A = [
    box_line(0, 0.2, 0.2, 0.1, 0.1),    # line 1: matched perfectly
    box_line(0, 0.6, 0.6, 0.2, 0.2),    # line 2: predicted as dog → wrong_class
    box_line(1, 0.3, 0.8, 0.2, 0.2),    # line 3: prediction shifted (IoU 1/3) → poor_location
    box_line(0, 0.85, 0.15, 0.1, 0.1),  # line 4: nothing predicted there → spurious_label
]
PRED_A = [
    pred_line(0, 0.2, 0.2, 0.1, 0.1, 0.95),
    pred_line(1, 0.6, 0.6, 0.2, 0.2, 0.80),
    pred_line(1, 0.4, 0.8, 0.2, 0.2, 0.90),
    pred_line(0, 0.85, 0.85, 0.1, 0.1, 0.70),   # no box there → missed_label
]


def test_each_kind_detected_exactly(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": GT_A}})
    result = check_predictions(dataset, write_preds(tmp_path / "preds", {"a": PRED_A}))
    findings = result.findings
    assert schema_ok(findings, PREDICTION_FINDING_SCHEMA)
    assert tuple(findings.columns) == FINDING_COLUMNS
    assert result.counts_by_kind() == dict.fromkeys(KINDS, 1)
    by_kind = {str(row.kind): row for row in findings.itertuples()}

    wrong = by_kind["wrong_class"]
    assert (wrong.line, wrong.class_id, wrong.pred_class_id) == (2, 0, 1)
    assert wrong.score == pytest.approx(0.8) and wrong.iou == pytest.approx(1.0)
    assert wrong.file == "train/labels/a.txt" and wrong.split == "train"

    poor = by_kind["poor_location"]
    assert (poor.line, poor.class_id, poor.pred_class_id) == (3, 1, 1)
    assert poor.iou == pytest.approx(1 / 3, abs=1e-4)
    assert poor.score == pytest.approx(0.9 * (1 - 1 / 3), abs=1e-4)
    assert (poor.x_center, poor.y_center) == pytest.approx((0.3, 0.8))   # the ground-truth box

    missed = by_kind["missed_label"]
    assert (missed.line, missed.class_id, missed.pred_class_id) == (-1, -1, 0)
    assert missed.score == pytest.approx(0.7)
    assert (missed.x_center, missed.y_center) == pytest.approx((0.85, 0.85))   # the predicted box

    spurious = by_kind["spurious_label"]
    assert (spurious.line, spurious.class_id, spurious.pred_class_id) == (4, 0, -1)
    assert np.isnan(spurious.confidence)
    assert spurious.score == pytest.approx(PredictionOptions().spurious_weight)

    assert list(findings["score"]) == sorted(findings["score"], reverse=True)
    assert (result.n_prediction_files, result.n_matched_files, result.n_predictions) == (1, 1, 4)
    assert result.unmatched_prediction_files == () and result.files_without_predictions == 0
    assert result.issues == []

    summary = result.summary
    assert schema_ok(summary, PREDICTION_SUMMARY_SCHEMA)
    assert {(str(k), c, n) for k, c, n in summary.itertuples(index=False)} == {
        ("missed_label", 0, 1), ("wrong_class", 0, 1), ("poor_location", 1, 1), ("spurious_label", 0, 1)}


def test_perfect_predictions_give_no_findings(tmp_path: Path) -> None:
    splits = {"train": random_split(30, 3, random.Random(1)), "valid": random_split(10, 3, random.Random(2))}
    dataset = load(tmp_path, splits, ["a", "b", "c"])
    preds = {stem: [f"{line} 0.9" for line in lines] for files in splits.values() for stem, lines in files.items()}
    # Stems repeat across splits (img_000000 in train and valid): mirror the split layout.
    mirrored = {f"{split}/{stem}": [f"{line} 0.9" for line in lines]
                for split, files in splits.items() for stem, lines in files.items()}
    assert len(preds) < len(mirrored)
    result = check_predictions(dataset, write_preds(tmp_path / "preds", mirrored))
    assert result.findings.empty and schema_ok(result.findings, PREDICTION_FINDING_SCHEMA)
    assert result.n_matched_files == 40 and result.issues == []


def test_low_confidence_predictions_are_ignored_but_count_as_evidence(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    preds = write_preds(tmp_path / "preds", {"a": [
        pred_line(1, 0.5, 0.5, 0.2, 0.2, 0.3),   # would be wrong_class if confident; also covers the box
        pred_line(0, 0.1, 0.1, 0.1, 0.1, 0.2),   # would be missed_label if confident
    ]})
    result = check_predictions(dataset, preds)
    assert result.findings.empty
    assert check_predictions(dataset, preds, PredictionOptions(min_confidence=0.25)).counts_by_kind()["wrong_class"] == 1


def test_duplicate_detection_on_confirmed_box_is_not_a_finding(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    preds = write_preds(tmp_path / "preds", {"a": [
        pred_line(0, 0.5, 0.5, 0.2, 0.2, 0.9),
        pred_line(1, 0.5, 0.5, 0.2, 0.2, 0.6),    # second class on the same, already matched object
        pred_line(0, 0.56, 0.5, 0.2, 0.2, 0.6),   # duplicate, poorer box of the right class
    ]})
    assert check_predictions(dataset, preds).findings.empty


def test_several_predictions_on_one_box_give_one_finding(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    preds = write_preds(tmp_path / "preds", {"a": [
        pred_line(1, 0.5, 0.5, 0.2, 0.2, 0.6), pred_line(1, 0.51, 0.5, 0.2, 0.2, 0.9)]})
    findings = check_predictions(dataset, preds).findings
    assert len(findings) == 1 and findings["confidence"].iloc[0] == pytest.approx(0.9)


def test_empty_label_file_with_confident_prediction_is_missed(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"bg": [], "b": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    preds = write_preds(tmp_path / "preds", {"bg": [pred_line(0, 0.5, 0.5, 0.2, 0.2, 0.8)]})
    result = check_predictions(dataset, preds)
    assert result.counts_by_kind()["missed_label"] == 1
    assert result.findings["file"].iloc[0] == "train/labels/bg.txt"
    assert result.files_without_predictions == 1   # b has a box but no prediction file → not spurious
    assert [i.code for i in result.issues] == ["predictions_files_without_predictions"]


def test_empty_prediction_file_does_not_make_boxes_spurious(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    result = check_predictions(dataset, write_preds(tmp_path / "preds", {"a": []}))
    assert result.findings.empty and result.n_matched_files == 1 and result.files_without_predictions == 0


def test_malformed_lines_are_reported_not_fatal(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    preds = write_preds(tmp_path / "preds", {"a": [
        pred_line(0, 0.5, 0.5, 0.2, 0.2, 0.9),
        "garbage",                        # line 2: first bad line
        "0 0.5 0.5",
        "0 0.5 0.5 0.1 0.1 1.5",          # confidence out of range
        "0 nan 0.5 0.1 0.1 0.9",
        "-1 0.5 0.5 0.1 0.1 0.9",
        "0.5 0.5 0.5 0.1 0.1 0.9",        # non-integral class
        "0 0.5 0.5 0 0.1 0.9",            # zero width
        box_line(0, 0.1, 0.1, 0.1, 0.1),  # five values: save_conf was off
    ]})
    result = check_predictions(dataset, preds)
    assert result.n_bad_lines == 7 and result.n_predictions == 1 and result.findings.empty
    bad = next(i for i in result.issues if i.code == "predictions_bad_lines")
    assert (bad.file, bad.line, bad.params) == ("a.txt", 2, {"count": 7})
    assert next(i for i in result.issues if i.code == "predictions_no_confidence").params == {"count": 1}


def test_unreadable_prediction_file_is_reported(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    folder = tmp_path / "preds"
    write_raw(folder, "a.txt", b"0 0.5\x00 0.5")
    result = check_predictions(dataset, folder)
    assert [i.code for i in result.issues] == ["binary_file", "predictions_files_without_predictions"]
    assert result.n_matched_files == 0
    big = PredictionOptions(max_file_bytes=4)
    write_raw(folder, "a.txt", pred_line(0, 0.5, 0.5, 0.2, 0.2, 0.9))
    assert check_predictions(dataset, folder, big).issues[0].code == "file_too_large"


def test_unmatched_prediction_files_are_listed(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    folder = write_preds(tmp_path / "preds", {"a": [pred_line(0, 0.5, 0.5, 0.2, 0.2, 0.9)],
                                              "zz": [], "sub/yy": []})
    write_raw(folder, "classes.txt", "cat\ndog\n")   # metadata next to predictions is not a prediction
    result = check_predictions(dataset, folder)
    assert result.unmatched_prediction_files == ("sub/yy.txt", "zz.txt")
    assert (result.n_prediction_files, result.n_matched_files) == (3, 1)
    issue = next(i for i in result.issues if i.code == "predictions_unmatched_files")
    assert issue.params == {"count": 2, "examples": "sub/yy.txt, zz.txt"}


SAME_STEM = {
    "train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]},
    "valid": {"a": [box_line(1, 0.3, 0.3, 0.2, 0.2)]},
}


def test_same_stem_in_two_splits_flat_is_ambiguous(tmp_path: Path) -> None:
    dataset = load(tmp_path, SAME_STEM)
    result = check_predictions(dataset, write_preds(tmp_path / "preds", {"a": [pred_line(0, 0.5, 0.5, 0.2, 0.2, 0.9)]}))
    assert result.n_matched_files == 0 and result.findings.empty
    issue = next(i for i in result.issues if i.code == "predictions_ambiguous_files")
    assert issue.params == {"count": 1, "examples": "a.txt"}


@pytest.mark.parametrize("train_dir, valid_dir", [("train", "valid"), ("labels/train", "labels/val"),
                                                  ("train/labels", "Validation/labels")])
def test_same_stem_in_two_splits_matched_by_mirrored_layout(tmp_path: Path, train_dir: str, valid_dir: str) -> None:
    dataset = load(tmp_path, SAME_STEM)
    folder = write_preds(tmp_path / "preds", {
        f"{train_dir}/a": [pred_line(0, 0.5, 0.5, 0.2, 0.2, 0.9)],                                 # correct
        f"{valid_dir}/a": [pred_line(1, 0.3, 0.3, 0.2, 0.2, 0.9), pred_line(0, 0.8, 0.8, 0.1, 0.1, 0.9)],
    })
    result = check_predictions(dataset, folder)
    assert result.n_matched_files == 2 and not result.issues
    assert len(result.findings) == 1
    row = result.findings.iloc[0]
    assert (row["kind"], row["split"], row["file"]) == ("missed_label", "valid", "valid/labels/a.txt")


def test_nested_label_keys_disambiguated_by_path(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"x/a": [box_line(0, 0.5, 0.5, 0.2, 0.2)],
                                        "y/a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    folder = write_preds(tmp_path / "preds", {"x/a": [pred_line(1, 0.5, 0.5, 0.2, 0.2, 0.9)]})
    result = check_predictions(dataset, folder)
    assert result.findings["file"].tolist() == ["train/labels/x/a.txt"]


def test_valid_mask_excludes_boxes(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2), box_line(0, 0.1, 0.1, 0.1, 0.1)]}})
    folder = write_preds(tmp_path / "preds", {"a": [pred_line(0, 0.5, 0.5, 0.2, 0.2, 0.9)]})
    assert check_predictions(dataset, folder).counts_by_kind()["spurious_label"] == 1
    mask = np.array([True, False])
    assert check_predictions(dataset, folder, valid_mask=mask).findings.empty
    with pytest.raises(SearchingtihError) as err:
        check_predictions(dataset, folder, valid_mask=np.array([True]))
    assert err.value.code == "invalid_option"


@pytest.mark.parametrize("kwargs", [
    {"min_confidence": -0.1}, {"min_confidence": 1.1}, {"min_confidence": float("nan")},
    {"match_iou": 0.0}, {"match_iou": 1.5}, {"match_iou": True},
    {"low_iou": 0.0}, {"low_iou": 0.6}, {"match_iou": 0.3, "low_iou": 0.4},
    {"spurious_weight": 0.0}, {"spurious_weight": 2.0},
    {"max_file_bytes": 0}, {"max_file_bytes": 1.5}, {"max_file_bytes": 2 << 30},
    {"max_dir_depth": -1}, {"max_dir_depth": 100}, {"read_workers": 0}, {"read_workers": 65},
])
def test_invalid_options_raise(kwargs: dict) -> None:
    with pytest.raises(SearchingtihError) as err:
        PredictionOptions(**kwargs)
    assert err.value.code == "invalid_option"


def test_valid_option_edges() -> None:
    PredictionOptions(min_confidence=0.0, match_iou=1.0, low_iou=1.0, spurious_weight=1.0)
    assert PredictionOptions().max_file_bytes == 5_000_000


def test_empty_predictions_dir(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    (tmp_path / "preds").mkdir()
    result = check_predictions(dataset, tmp_path / "preds")
    assert [i.code for i in result.issues] == ["predictions_no_files"]
    assert schema_ok(result.findings, PREDICTION_FINDING_SCHEMA) and result.findings.empty
    assert schema_ok(result.summary, PREDICTION_SUMMARY_SCHEMA) and result.summary.empty
    assert result.n_prediction_files == 0 and result.counts_by_kind() == dict.fromkeys(KINDS, 0)


def test_missing_or_file_predictions_path_raises(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    with pytest.raises(SearchingtihError) as err:
        check_predictions(dataset, tmp_path / "nope")
    assert err.value.code == "dataset_not_found"
    file = write_raw(tmp_path, "file.txt", "x")
    with pytest.raises(SearchingtihError) as err:
        check_predictions(dataset, file)
    assert err.value.code == "not_a_directory"


def test_cancellation(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    folder = write_preds(tmp_path / "preds", {"a": [pred_line(0, 0.5, 0.5, 0.2, 0.2, 0.9)]})
    with pytest.raises(SearchingtihError) as err:
        check_predictions(dataset, folder, should_cancel=lambda: True)
    assert err.value.code == "cancelled"


def test_symlinked_dir_outside_is_not_followed(tmp_path: Path) -> None:
    dataset = load(tmp_path, {"train": {"a": [box_line(0, 0.5, 0.5, 0.2, 0.2)]}})
    outside = write_preds(tmp_path / "outside", {"a": [pred_line(1, 0.1, 0.1, 0.1, 0.1, 0.9)]})
    folder = tmp_path / "preds"
    folder.mkdir()
    try:
        os.symlink(outside, folder / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not supported here")
    result = check_predictions(dataset, folder)
    assert result.n_prediction_files == 0 and result.findings.empty
    assert "link_outside_root" in [i.code for i in result.issues]


def test_large_random_dataset_is_fast(tmp_path: Path) -> None:
    rng = random.Random(7)
    splits = {"train": random_split(5000, 5, rng)}
    dataset = load_dataset(build_dataset(tmp_path / "ds", DatasetSpec(classes=list("abcde"), splits=splits,
                                                                      write_images=False)))
    preds: dict[str, list[str]] = {}
    for stem, lines in splits["train"].items():
        out = []
        for line in lines:
            c, x, y, w, h = line.split()
            roll = rng.random()
            if roll < 0.05:
                continue                                                         # → spurious
            cls = (int(c) + 1) % 5 if roll < 0.10 else int(c)                    # → wrong class
            out.append(pred_line(cls, float(x), float(y), float(w), float(h), rng.uniform(0.3, 1.0)))
        out.append(pred_line(0, rng.random(), rng.random(), 0.05, 0.05, rng.uniform(0.0, 1.0)))
        preds[stem] = out
    folder = write_preds(tmp_path / "preds", preds)
    # The first read of freshly written files is dominated by antivirus scanning (machine-dependent),
    # so only the second, warm run is timed.
    start = time.perf_counter()
    check_predictions(dataset, folder)
    cold = time.perf_counter() - start
    start = time.perf_counter()
    result = check_predictions(dataset, folder)
    elapsed = time.perf_counter() - start
    print(f"\n5k files, {dataset.num_boxes} boxes, {result.n_predictions} predictions: "
          f"cold {cold:.2f}s, warm {elapsed:.2f}s")
    assert result.n_matched_files == 5000
    counts = result.counts_by_kind()
    assert all(counts[kind] > 0 for kind in ("missed_label", "wrong_class", "spurious_label"))
    assert elapsed < 10.0, elapsed   # ~3 s alone; margin for a loaded machine


def test_chunked_matching_gives_identical_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import searchingtih.core.predictions as predictions

    rng = random.Random(3)
    splits = {"train": random_split(40, 3, rng, max_boxes=15)}
    dataset = load(tmp_path, splits, ["a", "b", "c"])
    preds = {stem: [pred_line(rng.randrange(3), rng.random(), rng.random(), rng.uniform(0.05, 0.4),
                              rng.uniform(0.05, 0.4), rng.random()) for _ in range(rng.randint(0, 12))]
             for stem in splits["train"]}
    folder = write_preds(tmp_path / "preds", preds)
    whole = check_predictions(dataset, folder)
    monkeypatch.setattr(predictions, "_MAX_PAIRS_PER_CHUNK", 7)
    chunked = check_predictions(dataset, folder)
    assert not whole.findings.empty
    assert whole.findings.equals(chunked.findings) and whole.summary.equals(chunked.summary)
