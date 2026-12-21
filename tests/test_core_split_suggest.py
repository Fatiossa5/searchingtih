"""Tests for searchingtih.core.split_suggest (leakage-safe, class-balanced split suggestion)."""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.models import (BOX_SCHEMA, FILE_SCHEMA, SPLIT_ORDER, ClassInfo, Dataset, SplitLayout,
                                      frame_from_columns)
from searchingtih.core.pipeline import AnalysisResult, run_analysis
from searchingtih.core.split_suggest import (ASSIGNMENT_SCHEMA, CLASS_DISTRIBUTION_SCHEMA, DATA_YAML_KEY,
                                             SPLIT_SIZE_SCHEMA, SplitOptions, suggest_split, write_split_lists)
from searchingtih.core.validation import validate_dataset
from tests.fixtures.synthetic import DatasetSpec, box_line

CLASSES = ["a", "b", "c"]
FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))


def _analyze(root: Path, config: AnalysisConfig = FAST) -> AnalysisResult:
    return run_analysis(root, config)


def _box(rng: random.Random, class_id: int) -> str:
    w, h = rng.uniform(0.05, 0.3), rng.uniform(0.05, 0.3)
    return box_line(class_id, rng.uniform(w / 2, 1 - w / 2), rng.uniform(h / 2, 1 - h / 2), w, h)


def _singletons(n: int, seed: int = 1, rare: int = 0, empty: int = 0) -> dict[str, dict[str, list[str]]]:
    """``n`` unique files spread over three splits; ``rare`` files hold class 2, ``empty`` are background."""
    rng = random.Random(seed)
    splits: dict[str, dict[str, list[str]]] = {"train": {}, "valid": {}, "test": {}}
    for i in range(n):
        if i < empty:
            lines: list[str] = []
        elif i < empty + rare:
            lines = [_box(rng, 2), _box(rng, 0)]
        else:
            lines = [_box(rng, rng.choice([0, 1])) for _ in range(rng.randint(1, 4))]
        splits[rng.choice(["train", "train", "valid", "test"])][f"f{i:05d}"] = lines
    return splits


def _split_of(suggestion, dataset, split: str, stem: str) -> str:
    files = dataset.files
    mask = (files["split"].astype(str) == split) & files["file"].astype(str).str.endswith(f"/{stem}.txt")
    file_id = int(files.loc[mask, "file_id"].iloc[0])
    return str(suggestion.assignment.set_index("file_id").loc[file_id, "suggested_split"])


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
            for p in sorted(root.rglob("*"))}


# ------------------------------------------------------------------------------------------ options

@pytest.mark.parametrize("kwargs", [
    {"train_frac": 0.0, "val_frac": 0.5, "test_frac": 0.5},
    {"train_frac": 0.9, "val_frac": 0.0, "test_frac": 0.1},
    {"train_frac": 0.8, "val_frac": 0.3, "test_frac": -0.1},
    {"train_frac": 0.8, "val_frac": 0.1, "test_frac": 0.2},       # sums to 1.1
    {"train_frac": 0.5, "val_frac": 0.1, "test_frac": 0.1},       # sums to 0.7
    {"train_frac": float("nan")},
    {"train_frac": True},
    {"seed": -1},
    {"seed": 1.5},
])
def test_invalid_options_raise(kwargs: dict) -> None:
    with pytest.raises(SearchingtihError) as info:
        SplitOptions(**kwargs)
    assert info.value.code == "invalid_option"


def test_valid_options() -> None:
    assert SplitOptions(0.7, 0.3, 0.0).fractions == {"train": 0.7, "valid": 0.3, "test": 0.0}
    SplitOptions(0.7, 0.2, 0.1, seed=5)   # float rounding: 0.7 + 0.2 + 0.1 != 1.0 exactly


# --------------------------------------------------------------------------------------- suggestion

def test_schemas_and_exact_sizes_for_singletons(make_dataset: Callable[..., Path]) -> None:
    result = _analyze(make_dataset(DatasetSpec(CLASSES, _singletons(200))))
    suggestion = suggest_split(result)
    assert dict(suggestion.assignment.dtypes) == {k: pd.api.types.pandas_dtype(v) if isinstance(v, str) else v
                                                  for k, v in ASSIGNMENT_SCHEMA.items()}
    assert list(suggestion.class_distribution.columns) == list(CLASS_DISTRIBUTION_SCHEMA)
    assert suggestion.class_distribution.index.name == "class_id"
    assert list(suggestion.split_sizes.columns) == list(SPLIT_SIZE_SCHEMA)
    assert len(suggestion.assignment) == 200
    # Single-file groups: largest-remainder targets are met exactly.
    assert suggestion.split_sizes["n_images"].to_dict() == {"train": 160, "valid": 20, "test": 20}
    assert suggestion.split_sizes["images_pct"].sum() == pytest.approx(100.0)
    assert suggestion.quality.n_cross_split_groups_suggested == 0
    moved = (suggestion.assignment["current_split"] != suggestion.assignment["suggested_split"]).sum()
    assert suggestion.n_moved == moved
    # Every object is accounted for, per class.
    dist = suggestion.class_distribution
    assert (dist[[f"n_{s}" for s in SPLIT_ORDER]].sum(axis=1) == dist["n_total"]).all()
    assert dist["n_total"].sum() == int(result.validation.valid_mask.sum())


def test_class_shares_close_to_targets(make_dataset: Callable[..., Path]) -> None:
    result = _analyze(make_dataset(DatasetSpec(CLASSES, _singletons(400, rare=30))))
    dist = suggest_split(result).class_distribution
    for class_id in (0, 1, 2):
        assert dist.loc[class_id, "train_pct"] == pytest.approx(80.0, abs=6.0)
        assert dist.loc[class_id, "valid_pct"] == pytest.approx(10.0, abs=6.0)


def test_balance_improves_on_skewed_split(make_dataset: Callable[..., Path]) -> None:
    rng = random.Random(3)
    splits = {"train": {f"t{i}": [_box(rng, 0), _box(rng, 1)] for i in range(80)},
              "valid": {f"v{i}": [_box(rng, 0)] for i in range(20)}}   # class 1 never in valid
    result = _analyze(make_dataset(DatasetSpec(CLASSES, splits)))
    suggestion = suggest_split(result, SplitOptions(0.8, 0.2, 0.0))
    assert suggestion.quality.max_share_diff_pp_suggested < suggestion.quality.max_share_diff_pp_current
    assert suggestion.class_distribution.loc[1, "n_valid"] > 0


def test_duplicate_groups_never_split(make_dataset: Callable[..., Path]) -> None:
    rng = random.Random(7)
    splits = _singletons(120, seed=7)
    near = []
    for i in range(10):                                             # exact copies train ↔ valid
        lines = [_box(rng, 0), _box(rng, 1)]
        splits["train"][f"dup{i}_a"] = lines
        splits["valid"][f"dup{i}_b"] = list(reversed(lines))
    for i in range(5):                                              # near copies train ↔ test
        splits["train"][f"near{i}_a"] = ["0 0.300000 0.800000 0.120000 0.120000", f"1 0.8{i}0000 0.3 0.12 0.12"]
        splits["test"][f"near{i}_b"] = ["0 0.300400 0.800300 0.120200 0.119800", f"1 0.8{i}0100 0.2998 0.1201 0.1203"]
        near.append(i)
    splits["valid"]["dup0_c"] = splits["train"]["dup0_a"]           # a group of three
    result = _analyze(make_dataset(DatasetSpec(CLASSES, splits)))
    assert set(result.leakage.groups["level"]) == {"exact", "coarse"}
    suggestion = suggest_split(result)
    assert suggestion.quality.n_cross_split_groups_current >= 15
    assert suggestion.quality.n_cross_split_groups_suggested == 0
    by_file = suggestion.assignment.set_index("file_id")["suggested_split"].astype(str)
    for _, group in result.leakage.groups.groupby(["level", "group_id"]):
        assert by_file.loc[group["file_id"]].nunique() == 1
    for i in range(10):
        assert _split_of(suggestion, result.dataset, "train", f"dup{i}_a") == \
            _split_of(suggestion, result.dataset, "valid", f"dup{i}_b")
    for i in near:
        assert _split_of(suggestion, result.dataset, "train", f"near{i}_a") == \
            _split_of(suggestion, result.dataset, "test", f"near{i}_b")
    assert any(issue.code == "split_linked_files" for issue in suggestion.issues)


def test_leakage_computed_when_not_run(make_dataset: Callable[..., Path]) -> None:
    rng = random.Random(2)
    splits = _singletons(60, seed=2)
    for i in range(8):
        lines = [_box(rng, 0), _box(rng, 1)]
        splits["train"][f"dup{i}_a"], splits["test"][f"dup{i}_b"] = lines, lines
    result = _analyze(make_dataset(DatasetSpec(CLASSES, splits)), FAST.replace(run_leakage=False))
    assert result.leakage is None
    suggestion = suggest_split(result)
    assert suggestion.quality.n_cross_split_groups_current >= 8
    for i in range(8):
        assert _split_of(suggestion, result.dataset, "train", f"dup{i}_a") == \
            _split_of(suggestion, result.dataset, "test", f"dup{i}_b")


def test_same_key_kept_together(make_dataset: Callable[..., Path]) -> None:
    rng = random.Random(4)
    splits = _singletons(80, seed=4)
    for i in range(6):   # same stem, different content in all three splits
        for split in ("train", "valid", "test"):
            splits[split][f"shared{i}"] = [_box(rng, i % 3)]
    result = _analyze(make_dataset(DatasetSpec(CLASSES, splits)))
    suggestion = suggest_split(result)
    for i in range(6):
        chosen = {_split_of(suggestion, result.dataset, s, f"shared{i}") for s in ("train", "valid", "test")}
        assert len(chosen) == 1
    assert suggestion.quality.n_cross_split_groups_current >= 6
    assert suggestion.quality.n_cross_split_groups_suggested == 0


def test_group_sizes_within_one_group(make_dataset: Callable[..., Path]) -> None:
    rng = random.Random(5)
    splits = _singletons(150, seed=5)
    for i in range(12):   # groups of 3 files
        lines = [_box(rng, 1), _box(rng, 0)]
        for split in ("train", "valid", "test"):
            splits[split][f"g{i}_{split}"] = lines
    result = _analyze(make_dataset(DatasetSpec(CLASSES, splits)))
    suggestion = suggest_split(result)
    n = len(result.dataset.files)
    sizes = suggestion.split_sizes["n_images"]
    for split, frac in SplitOptions().fractions.items():
        assert abs(sizes[split] - frac * n) <= 3


def test_rare_class_in_every_split(make_dataset: Callable[..., Path]) -> None:
    result = _analyze(make_dataset(DatasetSpec(CLASSES, _singletons(100, rare=3))))
    dist = suggest_split(result).class_distribution
    assert dist.loc[2, "n_total"] == 3
    assert (dist.loc[2, ["n_train", "n_valid", "n_test"]] == 1).all()


def test_deterministic_with_seed(make_dataset: Callable[..., Path]) -> None:
    result = _analyze(make_dataset(DatasetSpec(CLASSES, _singletons(150, rare=10, empty=20))))
    first = suggest_split(result, SplitOptions(seed=11)).assignment
    pd.testing.assert_frame_equal(first, suggest_split(result, SplitOptions(seed=11)).assignment)
    others = [suggest_split(result, SplitOptions(seed=s)).assignment["suggested_split"] for s in (1, 2, 3)]
    assert any(not other.equals(first["suggested_split"]) for other in others)


def test_background_spread_proportionally(make_dataset: Callable[..., Path]) -> None:
    result = _analyze(make_dataset(DatasetSpec(CLASSES, _singletons(200, empty=50))))
    assignment = suggest_split(result).assignment
    background = assignment[assignment["n_boxes"] == 0]["suggested_split"].astype(str).value_counts()
    assert len(assignment[assignment["n_boxes"] == 0]) == 50
    assert abs(background.get("train", 0) - 40) <= 1
    assert abs(background.get("valid", 0) - 5) <= 1
    assert abs(background.get("test", 0) - 5) <= 1


def test_test_frac_zero_gives_two_splits(make_dataset: Callable[..., Path], tmp_path: Path) -> None:
    result = _analyze(make_dataset(DatasetSpec(CLASSES, _singletons(50))))
    suggestion = suggest_split(result, SplitOptions(0.7, 0.3, 0.0))
    assert set(suggestion.assignment["suggested_split"].astype(str)) == {"train", "valid"}
    assert suggestion.split_sizes.loc["test", "n_images"] == 0
    written = write_split_lists(result, suggestion, tmp_path / "out")
    assert set(written) == {"train", "valid", DATA_YAML_KEY}
    data = yaml.safe_load(written[DATA_YAML_KEY].read_text(encoding="utf-8"))
    assert "test" not in data and data["val"] == "val.txt"


def test_only_background_images(make_dataset: Callable[..., Path]) -> None:
    splits = {"train": {f"e{i}": [] for i in range(10)}}
    suggestion = suggest_split(_analyze(make_dataset(DatasetSpec([], splits, class_source="none"))))
    assert suggestion.split_sizes["n_images"].to_dict() == {"train": 8, "valid": 1, "test": 1}
    assert suggestion.class_distribution.empty
    assert list(suggestion.class_distribution.columns) == list(CLASS_DISTRIBUTION_SCHEMA)
    assert np.isnan(suggestion.quality.max_share_diff_pp_suggested)


def test_empty_target_split_reported(make_dataset: Callable[..., Path]) -> None:
    rng = random.Random(6)
    splits = {"train": {"a": [_box(rng, 0)]}, "valid": {"a": [_box(rng, 1)]}}   # one group only
    suggestion = suggest_split(_analyze(make_dataset(DatasetSpec(CLASSES, splits))))
    codes = {(issue.code, issue.split) for issue in suggestion.issues}
    assert ("split_empty", "valid") in codes and ("split_empty", "test") in codes
    assert suggestion.quality.n_cross_split_groups_suggested == 0


def _memory_dataset(root: Path, n_files: int, n_classes: int, seed: int) -> Dataset:
    """A loaded-looking dataset built in memory (writing 5k files is slow on busy disks)."""
    rng = np.random.default_rng(seed)
    splits = np.where(rng.random(n_files) < 0.8, "train", "valid")
    n_boxes = rng.integers(0, 7, n_files)                       # ~14 % background
    keys = [f"img_{i:06d}" for i in range(n_files)]
    rels = [f"{s}/labels/{k}.txt" for s, k in zip(splits, keys)]
    files = frame_from_columns({"file_id": np.arange(n_files), "split": splits, "file": rels, "key": keys,
                                "n_boxes": n_boxes, "n_bad_lines": 0, "is_empty": n_boxes == 0,
                                "encoding": "utf-8"}, FILE_SCHEMA)
    file_id = np.repeat(np.arange(n_files), n_boxes)
    weights = 2.0 ** -np.arange(n_classes)
    size = rng.uniform(0.02, 0.3, (file_id.size, 2))
    boxes = frame_from_columns({
        "split": splits[file_id], "file_id": file_id, "file": np.array(rels, dtype=object)[file_id],
        "line": np.ones(file_id.size, dtype=int),
        "class_id": rng.choice(n_classes, file_id.size, p=weights / weights.sum()),
        "x_center": rng.uniform(0.3, 0.7, file_id.size), "y_center": rng.uniform(0.3, 0.7, file_id.size),
        "width": size[:, 0], "height": size[:, 1]}, BOX_SCHEMA)
    layouts = {s: SplitLayout(s, s, root / s / "labels", None) for s in ("train", "valid")}
    return Dataset(root=root, name="mem", classes=ClassInfo([f"c{i}" for i in range(n_classes)], "classes.txt"),
                   splits=layouts, boxes=boxes, files=files)


def test_performance_5k_files(tmp_path: Path) -> None:
    dataset = _memory_dataset(tmp_path, 5000, 20, seed=9)
    # Only the fields suggest_split reads; leakage=None → duplicate detection is part of the timing.
    result = SimpleNamespace(dataset=dataset, validation=validate_dataset(dataset), leakage=None,
                             config=AnalysisConfig())
    start = time.perf_counter()
    suggestion = suggest_split(result)
    elapsed = time.perf_counter() - start
    assert len(suggestion.assignment) == 5000
    assert suggestion.quality.n_cross_split_groups_suggested == 0
    assert elapsed < 5.0, elapsed


# ------------------------------------------------------------------------------------------- writer

def test_writer_refuses_output_inside_dataset(make_dataset: Callable[..., Path]) -> None:
    root = make_dataset(DatasetSpec(CLASSES, _singletons(20)))
    result = _analyze(root)
    suggestion = suggest_split(result)
    for target in (root, root / "splits", root / "train" / "images"):
        with pytest.raises(SearchingtihError) as info:
            write_split_lists(result, suggestion, target)
        assert info.value.code == "split_output_inside_dataset"
    assert not (root / "splits").exists()


def test_writer_writes_absolute_existing_paths(make_dataset: Callable[..., Path], tmp_path: Path) -> None:
    root = make_dataset(DatasetSpec(["cat", "dög: x", "#c"], _singletons(60)))
    result = _analyze(root)
    suggestion = suggest_split(result)
    before = _snapshot(root)
    out = tmp_path / "out" / "nested"
    issues: list = []
    written = write_split_lists(result, suggestion, out, issues=issues)
    assert _snapshot(root) == before
    assert issues == []
    assert written["train"] == Path(os.path.realpath(out)) / "train.txt"
    sizes = suggestion.split_sizes["n_images"]
    for split, name in (("train", "train.txt"), ("valid", "val.txt"), ("test", "test.txt")):
        lines = (out / name).read_text(encoding="utf-8").splitlines()
        assert len(lines) == sizes[split]
        for line in lines:
            path = Path(line)
            assert path.is_absolute() and path.is_file()
            assert Path(os.path.realpath(path)).is_relative_to(result.dataset.root)
    data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"] == ["cat", "dög: x", "#c"] and data["nc"] == 3
    assert (data["train"], data["val"], data["test"]) == ("train.txt", "val.txt", "test.txt")
    assert Path(data["path"]) == Path(os.path.realpath(out))
    # Each image listed once and in its suggested split.
    stems = {Path(line).stem: split for split, name in (("train", "train.txt"), ("valid", "val.txt"),
                                                         ("test", "test.txt"))
             for line in (out / name).read_text(encoding="utf-8").splitlines()}
    files = result.dataset.files.set_index("file_id")
    for row in suggestion.assignment.itertuples():
        assert stems[str(files.loc[row.file_id, "key"])] == row.suggested_split


def test_writer_refuses_overwrite(make_dataset: Callable[..., Path], tmp_path: Path) -> None:
    result = _analyze(make_dataset(DatasetSpec(CLASSES, _singletons(30))))
    suggestion = suggest_split(result)
    out = tmp_path / "out"
    out.mkdir()
    (out / "data.yaml").write_text("keep: me\n", encoding="utf-8")
    with pytest.raises(SearchingtihError) as info:
        write_split_lists(result, suggestion, out)
    assert info.value.code == "split_output_exists"
    assert (out / "data.yaml").read_text(encoding="utf-8") == "keep: me\n"
    assert not (out / "train.txt").exists()   # nothing written when refusing
    write_split_lists(result, suggestion, out, overwrite=True)
    assert yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))["nc"] == 3
    assert [p.name for p in out.iterdir() if p.name.endswith(".tmp")] == []


def test_writer_counts_missing_images(make_dataset: Callable[..., Path], tmp_path: Path) -> None:
    root = make_dataset(DatasetSpec(CLASSES, _singletons(40)))
    removed = sorted((root / "train" / "images").iterdir())[:4]
    for path in removed:
        path.unlink()
    result = _analyze(root)
    suggestion = suggest_split(result)
    issues: list = []
    write_split_lists(result, suggestion, tmp_path / "out", issues=issues)
    assert [(i.code, i.params["count"], i.params["total"]) for i in issues] == [("split_missing_images", 4, 40)]
    listed = sum(len((tmp_path / "out" / n).read_text(encoding="utf-8").splitlines())
                 for n in ("train.txt", "val.txt", "test.txt") if (tmp_path / "out" / n).exists())
    assert listed == 36


def test_writer_matches_other_extensions_and_nested(make_dataset: Callable[..., Path], tmp_path: Path) -> None:
    rng = random.Random(8)
    spec = DatasetSpec(CLASSES, {"train": {f"sub/x{i}": [_box(rng, 0)] for i in range(10)},
                                 "valid": {f"y{i}": [_box(rng, 1)] for i in range(5)}}, image_ext=".PNG")
    root = make_dataset(spec)
    result = _analyze(root)
    issues: list = []
    written = write_split_lists(result, suggest_split(result, SplitOptions(0.7, 0.3, 0.0)), tmp_path / "o",
                                issues=issues)
    assert issues == []
    lines = written["train"].read_text(encoding="utf-8").splitlines() + \
        written["valid"].read_text(encoding="utf-8").splitlines()
    assert len(lines) == 15 and all(Path(line).is_file() for line in lines)


def test_writer_requires_images_dir(make_dataset: Callable[..., Path], tmp_path: Path) -> None:
    spec = DatasetSpec(CLASSES, _singletons(20), write_images=False)
    result = _analyze(make_dataset(spec))
    with pytest.raises(SearchingtihError) as info:
        write_split_lists(result, suggest_split(result), tmp_path / "out")
    assert info.value.code == "split_no_images_dir"
    assert not (tmp_path / "out").exists()


def test_suggestion_does_not_modify_dataset(make_dataset: Callable[..., Path]) -> None:
    result = _analyze(make_dataset(DatasetSpec(CLASSES, _singletons(40, empty=5))))
    files, boxes = result.dataset.files.copy(), result.dataset.boxes.copy()
    mask = result.validation.valid_mask.copy()
    suggest_split(result)
    pd.testing.assert_frame_equal(files, result.dataset.files)
    pd.testing.assert_frame_equal(boxes, result.dataset.boxes)
    assert np.array_equal(mask, result.validation.valid_mask)
