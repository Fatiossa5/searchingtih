"""Tests for searchingtih.core.cache (pickle-free on-disk cache of analysis results)."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from searchingtih.core.cache import (CACHE_VERSION, INLINE_ARRAY_MAX, CacheFormatError, ResultCache, decode, encode,
                                     fingerprint)
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.models import BOX_SCHEMA, FILE_SCHEMA, empty_frame
from searchingtih.core.options import GeometryOptions
from searchingtih.core.pipeline import AnalysisResult, run_analysis
from tests.fixtures.synthetic import DatasetSpec, build_dataset, random_split

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
ALGORITHMS = AnalysisConfig(algorithms=AlgorithmSelection(
    enabled=("kmeans", "isolation_forest", "lof", "pca", "gmm", "density", "tsne")))


# ------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------

def assert_same(a: Any, b: Any, path: str = "obj") -> None:
    """Deep, type-strict equality for everything a result can contain."""
    assert type(a) is type(b), (path, type(a), type(b))
    if dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            assert_same(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
    elif isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=True, check_index_type=True, check_column_type=True)
        assert type(a.index) is type(b.index) and type(a.columns) is type(b.columns), path
    elif isinstance(a, pd.Series):
        pd.testing.assert_series_equal(a, b, check_exact=True, check_index_type=True)
        assert type(a.index) is type(b.index), path
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape, path
        if a.dtype.kind == "O":
            assert all(_scalar_equal(x, y) for x, y in zip(a.ravel(), b.ravel())), path
        else:
            assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), path
    elif isinstance(a, dict):
        assert list(a) == list(b), path
        for key in a:
            assert_same(a[key], b[key], f"{path}[{key!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{path}[{i}]")
    else:
        assert _scalar_equal(a, b), (path, a, b)


def _scalar_equal(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return type(a) is type(b) and a == b


def roundtrip(obj: Any) -> Any:
    """Encode, pass the tree through strict JSON, decode."""
    tree, arrays = encode(obj)
    text = json.dumps(tree, allow_nan=False)
    return decode(json.loads(text), arrays)


def make_root(tmp_path: Path, name: str = "ds", seed: int = 1, n_train: int = 40) -> Path:
    """Small YOLO dataset with cross-split leakage (one file copied into valid and test)."""
    rng = random.Random(seed)
    train = random_split(n_train, 3, rng, empty_ratio=0.1)
    valid = random_split(12, 3, rng)
    test = random_split(8, 3, rng)
    valid["leak"] = train["img_000001"] or ["0 0.5 0.5 0.2 0.2"]
    test["leak2"] = valid["leak"]
    return build_dataset(tmp_path / name, DatasetSpec(["cat", "dog", "bird"],
                                                      {"train": train, "valid": valid, "test": test}))


def label_file(root: Path) -> Path:
    return root / "train" / "labels" / "img_000002.txt"


def entry_files(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir()) if directory.exists() else []


@pytest.fixture(scope="module")
def full_result(tmp_path_factory: pytest.TempPathFactory) -> AnalysisResult:
    root = make_root(tmp_path_factory.mktemp("full"))
    result = run_analysis(root, ALGORITHMS)
    assert result.leakage is not None and len(result.leakage.groups)
    assert {a.algorithm for a in result.algorithms if a.ok} >= {"kmeans", "isolation_forest", "lof", "pca"}
    return result


# ------------------------------------------------------------------------------------------------
# encode / decode
# ------------------------------------------------------------------------------------------------

def test_full_analysis_result_roundtrips(full_result: AnalysisResult) -> None:
    back = roundtrip(full_result)
    assert_same(full_result, back)
    assert back.issues and back.n_errors == full_result.n_errors


def test_encode_tree_is_plain_json(full_result: AnalysisResult) -> None:
    tree, arrays = encode(full_result)
    json.dumps(tree, allow_nan=False)            # raises on NaN/inf or non-JSON types
    assert arrays and all(isinstance(v, np.ndarray) and v.dtype.kind != "O" for v in arrays.values())
    assert set(arrays) == {f"a{i}" for i in range(len(arrays))}


def _str_dtype() -> pd.StringDtype | None:
    try:
        return pd.StringDtype("python", na_value=np.nan)
    except TypeError:       # pandas < 2.3
        return None


@pytest.mark.parametrize("n_rows", [3, INLINE_ARRAY_MAX * 4])
def test_special_dtypes_roundtrip(n_rows: int) -> None:
    rng = np.random.default_rng(0)
    words = np.array(["a", "b", "ç", "long name"], dtype=object)
    picks = rng.integers(0, len(words), n_rows)
    columns: dict[Any, Any] = {
        "category": pd.Categorical(words[picks], categories=["a", "b", "ç", "long name", "unused"]),
        "ordered": pd.Categorical(["train", "valid", "test"] * n_rows, categories=["train", "valid", "test"],
                                  ordered=True)[:n_rows],
        "string": pd.array(list(words[picks]), dtype="string"),
        "Int32": pd.array(rng.integers(-5, 5, n_rows), dtype="Int32"),
        "int32": rng.integers(0, 100, n_rows).astype("int32"),
        "int64": rng.integers(-(2 ** 62), 2 ** 62, n_rows),
        "uint8": rng.integers(0, 255, n_rows).astype("uint8"),
        "float64": rng.normal(size=n_rows),
        "float32": rng.normal(size=n_rows).astype("float32"),
        "bool": rng.random(n_rows) > 0.5,
        "object_str": pd.Series(list(words[picks]), dtype=object),
        "object_mixed": pd.Series(([1, 2.5, "x", None, True, math.nan] * n_rows)[:n_rows], dtype=object),
        7: rng.integers(0, 3, n_rows),
    }
    str_dtype = _str_dtype()
    if str_dtype is not None:
        columns["str"] = pd.array(list(words[picks]), dtype=str_dtype)
    frame = pd.DataFrame({name: pd.Series(values) for name, values in columns.items()})
    # Missing values everywhere they can occur.
    frame.loc[0, "category"] = np.nan
    frame.loc[1, "string"] = pd.NA
    frame.loc[2, "Int32"] = pd.NA
    frame.loc[0, "float64"] = math.nan
    frame.loc[1, "float64"] = math.inf
    frame.loc[2, "float64"] = -math.inf
    if str_dtype is not None:
        frame.loc[0, "str"] = np.nan
    frame.index = pd.MultiIndex.from_arrays(
        [np.arange(n_rows, dtype="int64"), pd.array([f"m{i % 4}" for i in range(n_rows)], dtype="string")],
        names=["class_id", "metric"])
    back = roundtrip(frame)
    assert_same(frame, back)
    assert back["string"].isna().iloc[1] and back["Int32"].isna().iloc[2] and back["category"].isna().iloc[0]


@pytest.mark.parametrize("index", [
    pd.RangeIndex(2, 14, 3, name="r"),
    pd.Index([5, 1, 9, 2], dtype="int64", name="class_id"),
    pd.Index(["x", "y", "z", "w"], name="split"),
    pd.Index(["x", "y", None, "w"], dtype=object),
    pd.CategoricalIndex(["a", "b", "a", "c"], name="cat"),
])
def test_series_with_any_index_roundtrips(index: pd.Index) -> None:
    series = pd.Series(np.arange(len(index), dtype="float64"), index=index, name=("tuple", 1))
    assert_same(series, roundtrip(series))


def test_object_series_with_numpy_scalars_decodes_to_python_values() -> None:
    series = pd.Series([1, np.float64(2.5), "left", np.bool_(True), np.int64(3)], dtype=object,
                       index=pd.Index(["n", "mean", "dominant", "biased", "count"]))
    back = roundtrip(series)
    assert back.dtype == object and back.tolist() == [1, 2.5, "left", True, 3]
    assert [type(v) for v in back] == [int, float, str, bool, int]


@pytest.mark.parametrize("frame", [
    empty_frame(BOX_SCHEMA),
    empty_frame(FILE_SCHEMA),
    pd.DataFrame(index=pd.Index([1, 2, 3], name="class_id")),
    pd.DataFrame({0: [], 1: []}, dtype="int64"),
])
def test_empty_frames_keep_schema(frame: pd.DataFrame) -> None:
    back = roundtrip(frame)
    assert_same(frame, back)
    assert list(back.dtypes.astype(str)) == list(frame.dtypes.astype(str))


def test_scalars_containers_and_keys_roundtrip() -> None:
    value = {
        "nan": math.nan, "inf": math.inf, "-inf": -math.inf, "neg_zero": -0.0, "big": 2 ** 70,
        "np": [np.float64(1.5), np.int32(4), np.bool_(False)],
        "tuple": (1, (2, 3)), "list": [1, [2, 3]], "frozenset": frozenset({1, 2}), "set": {"a"},
        "path": Path("some") / "file.txt", "severity": Severity.WARNING,
        "int_keys": {0: np.arange(3), 12: np.zeros((2, 2))},
        "tuple_keys": {("train", "valid"): {1, 2}},
        "__dunder__": "plain dict with a reserved-looking key",
        "issue": Issue("leakage_exact", Severity.ERROR, "train", "a.txt", 3, {"percent": math.nan}),
        "arrays": [np.array([True, False]), np.arange(INLINE_ARRAY_MAX * 3, dtype="int16").reshape(3, -1),
                   np.array([1.0, math.nan, math.inf], dtype="float32"), np.array([], dtype="float64"),
                   np.array(["a", None, 3], dtype=object), np.array([1 + 2j, 3j])],
    }
    back = roundtrip({"wrapper": value})["wrapper"]
    np_list = back.pop("np")
    assert [type(v) for v in np_list] == [float, int, bool] and np_list == [1.5, 4, False]
    del value["np"]
    assert_same(value, back)
    assert math.copysign(1.0, back["neg_zero"]) == -1.0


def test_dataclass_outside_allowlist_is_rejected() -> None:
    @dataclasses.dataclass
    class Foreign:
        x: int = 1

    with pytest.raises(CacheFormatError):
        encode(Foreign())
    with pytest.raises(CacheFormatError):
        encode(object())


def test_unknown_dataclass_tag_is_rejected() -> None:
    tree = {"root": {"__dc__": "os.system", "fields": {"command": "echo"}}}
    with pytest.raises(CacheFormatError):
        decode(tree, {})


def test_dataclass_with_wrong_fields_is_rejected() -> None:
    tree, arrays = encode(GeometryOptions())
    tree["root"]["fields"]["extra"] = 1
    with pytest.raises(CacheFormatError):
        decode(tree, arrays)


# ------------------------------------------------------------------------------------------------
# fingerprint
# ------------------------------------------------------------------------------------------------

def test_fingerprint_is_deterministic(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    assert fingerprint(root, FAST) == fingerprint(root, FAST)
    assert len(fingerprint(root, FAST)) == 64


def test_fingerprint_changes_with_label_size(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    before = fingerprint(root, FAST)
    with label_file(root).open("a", encoding="utf-8") as handle:
        handle.write("1 0.5 0.5 0.1 0.1\n")
    assert fingerprint(root, FAST) != before


def test_fingerprint_changes_with_label_mtime(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    before = fingerprint(root, FAST)
    stat = label_file(root).stat()
    os.utime(label_file(root), ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    assert fingerprint(root, FAST) != before


def test_fingerprint_changes_with_config(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    other = FAST.replace(geometry=GeometryOptions(train_imgsz=1280))
    assert fingerprint(root, FAST) != fingerprint(root, other)


def test_fingerprint_changes_when_a_file_or_folder_is_added(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    before = fingerprint(root, FAST)
    (root / "train" / "labels" / "new.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    after_file = fingerprint(root, FAST)
    assert after_file != before
    (root / "valid" / "extra").mkdir()
    assert fingerprint(root, FAST) != after_file


def test_fingerprint_ignores_image_content_but_not_image_names(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    image = root / "train" / "images" / "img_000002.jpg"
    before = fingerprint(root, FAST)
    image.write_bytes(b"\xff\xd8 not really a jpeg, but bigger now")
    os.utime(image, ns=(0, 0))
    assert fingerprint(root, FAST) == before
    image.rename(image.with_name("renamed.JPG"))
    assert fingerprint(root, FAST) != before


def _symlink(target: Path, link: Path, directory: bool = False) -> None:
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")


def test_fingerprint_does_not_follow_links_out_of_root(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("x", encoding="utf-8")
    _symlink(secret, root / "train" / "labels" / "link.txt")
    _symlink(outside, root / "linked_dir", directory=True)
    before = fingerprint(root, FAST)
    secret.write_text("much longer content now", encoding="utf-8")
    (outside / "new.txt").write_text("y", encoding="utf-8")
    assert fingerprint(root, FAST) == before


def test_fingerprint_does_not_follow_windows_junctions(tmp_path: Path) -> None:
    winapi = pytest.importorskip("_winapi") if os.name == "nt" else pytest.skip("Windows only")
    if not hasattr(winapi, "CreateJunction"):
        pytest.skip("CreateJunction unavailable")
    root = make_root(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    winapi.CreateJunction(str(outside), str(root / "junction"))
    before = fingerprint(root, FAST)
    (outside / "new.txt").write_text("y", encoding="utf-8")
    assert fingerprint(root, FAST) == before


# ------------------------------------------------------------------------------------------------
# ResultCache
# ------------------------------------------------------------------------------------------------

def test_store_then_load_hits(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    cache = ResultCache(tmp_path / "cache")
    result = run_analysis(root, FAST)
    assert cache.load(root, FAST) is None
    cache.store(result)
    hit = cache.load(root, FAST)
    assert hit is not None
    assert_same(result, hit)
    names = entry_files(tmp_path / "cache")
    assert len(names) == 2 and sum(n.endswith(".json") for n in names) == 1
    assert not any(str(root.name) in n for n in names)     # file names never derive from user text


def test_load_misses_after_label_edit_and_latest_still_works(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    cache = ResultCache(tmp_path / "cache")
    result = run_analysis(root, FAST)
    cache.store(result)
    with label_file(root).open("a", encoding="utf-8") as handle:
        handle.write("2 0.4 0.4 0.1 0.1\n")
    assert cache.load(root, FAST) is None
    latest = cache.load_latest(root)
    assert latest is not None and latest.dataset.num_boxes == result.dataset.num_boxes
    assert len(entry_files(tmp_path / "cache")) == 2      # a stale entry is kept, not deleted


def test_load_misses_with_other_config(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    cache = ResultCache(tmp_path / "cache")
    cache.store(run_analysis(root, FAST))
    assert cache.load(root, FAST.replace(run_leakage=False)) is None


def test_store_uses_fingerprint_taken_before_analysis(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    cache = ResultCache(tmp_path / "cache")
    before = fingerprint(root, FAST)
    result = run_analysis(root, FAST)
    label_file(root).write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")   # edited during the analysis
    cache.store(result, fingerprint_value=before)
    assert cache.load(root, FAST) is None


def test_store_replaces_previous_entry_of_same_root(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    cache = ResultCache(tmp_path / "cache")
    cache.store(run_analysis(root, FAST))
    label_file(root).write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")
    second = run_analysis(root, FAST)
    cache.store(second)
    assert len(entry_files(tmp_path / "cache")) == 2
    hit = cache.load(root, FAST)
    assert hit is not None and hit.dataset.num_boxes == second.dataset.num_boxes


def _stored(tmp_path: Path) -> tuple[Path, ResultCache, Path]:
    root = make_root(tmp_path)
    cache = ResultCache(tmp_path / "cache")
    cache.store(run_analysis(root, FAST))
    json_path = next((tmp_path / "cache").glob("*.json"))
    return root, cache, json_path


def _edit_header(json_path: Path, change) -> None:
    header = json.loads(json_path.read_text(encoding="utf-8"))
    change(header)
    json_path.write_text(json.dumps(header), encoding="utf-8")


def test_corrupt_json_is_a_miss_and_removed(tmp_path: Path) -> None:
    root, cache, json_path = _stored(tmp_path)
    json_path.write_text('{"cache_version": 1, "tree": [', encoding="utf-8")
    assert cache.load(root, FAST) is None
    assert entry_files(tmp_path / "cache") == []


def test_corrupt_npz_is_a_miss_and_removed(tmp_path: Path) -> None:
    root, cache, _ = _stored(tmp_path)
    npz = next((tmp_path / "cache").glob("*.npz"))
    npz.write_bytes(b"PK\x03\x04 truncated zip")
    assert cache.load(root, FAST) is None
    assert entry_files(tmp_path / "cache") == []


def test_npz_needing_pickle_is_a_miss(tmp_path: Path) -> None:
    root, cache, _ = _stored(tmp_path)
    npz = next((tmp_path / "cache").glob("*.npz"))
    with np.load(npz) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["a0"] = np.array([{"evil": 1}], dtype=object)
    with npz.open("wb") as handle:
        np.savez(handle, **arrays)       # object arrays are pickled on save
    assert cache.load_latest(root) is None
    assert entry_files(tmp_path / "cache") == []


def test_unknown_dataclass_tag_in_file_is_a_miss_and_removed(tmp_path: Path) -> None:
    root, cache, json_path = _stored(tmp_path)
    _edit_header(json_path, lambda h: h["root"].__setitem__("__dc__", "subprocess.Popen"))
    assert cache.load(root, FAST) is None
    assert entry_files(tmp_path / "cache") == []


def test_wrong_version_is_a_miss_and_removed(tmp_path: Path) -> None:
    root, cache, json_path = _stored(tmp_path)
    _edit_header(json_path, lambda h: h.__setitem__("cache_version", CACHE_VERSION + 1))
    assert cache.load_latest(root) is None
    assert entry_files(tmp_path / "cache") == []


def test_arrays_name_outside_cache_is_rejected(tmp_path: Path) -> None:
    root, cache, json_path = _stored(tmp_path)
    _edit_header(json_path, lambda h: h.__setitem__("arrays", "../../elsewhere.npz"))
    assert cache.load_latest(root) is None
    assert not list((tmp_path / "cache").glob("*.json"))


def test_eviction_keeps_most_recent_entries(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path / "cache", max_entries=2)
    roots = [make_root(tmp_path, name=f"ds{i}", seed=i, n_train=8) for i in range(3)]
    for age, root in enumerate(roots, start=1):
        before = set((tmp_path / "cache").glob("*.json"))
        cache.store(run_analysis(root, FAST))
        for path in set((tmp_path / "cache").glob("*.json")) - before:   # unambiguous order
            os.utime(path, ns=(age * 10 ** 9, age * 10 ** 9))
    names = entry_files(tmp_path / "cache")
    assert sum(n.endswith(".json") for n in names) == 2 and len(names) == 4
    assert cache.load_latest(roots[0]) is None
    assert cache.load_latest(roots[1]) is not None and cache.load_latest(roots[2]) is not None


def test_remove_and_clear(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path / "cache")
    roots = [make_root(tmp_path, name=f"ds{i}", seed=i, n_train=8) for i in range(2)]
    for root in roots:
        cache.store(run_analysis(root, FAST))
    cache.remove(roots[0])
    assert cache.load_latest(roots[0]) is None and cache.load_latest(roots[1]) is not None
    cache.clear()
    assert entry_files(tmp_path / "cache") == []
    cache.clear()          # idempotent, also on an empty or missing folder
    ResultCache(tmp_path / "missing").clear()


def test_store_never_raises(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    root = make_root(tmp_path)
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file in the way", encoding="utf-8")
    ResultCache(blocker).store(run_analysis(root, FAST))
    assert "storing" in caplog.text
    assert ResultCache(blocker).load(root, FAST) is None


def test_load_of_missing_root_is_a_miss(tmp_path: Path) -> None:
    assert ResultCache(tmp_path / "cache").load(tmp_path / "nope", FAST) is None


def test_load_unchanged_uses_the_stored_settings(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    cache = ResultCache(tmp_path / "cache")
    assert cache.load_unchanged(root) is None
    stored_config = FAST.replace(run_leakage=False, geometry=GeometryOptions(train_imgsz=1280))
    result = run_analysis(root, stored_config)
    cache.store(result)
    hit = cache.load_unchanged(root)              # whatever the caller's current settings are
    assert hit is not None and hit.config == stored_config
    assert_same(result, hit)
    assert cache.load(root, FAST) is None          # load still compares against the given settings


def test_load_unchanged_misses_after_change_without_decoding(tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    import searchingtih.core.cache as cache_module
    root = make_root(tmp_path)
    cache = ResultCache(tmp_path / "cache")
    cache.store(run_analysis(root, FAST))
    (root / "train" / "labels" / "added.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    calls: list[int] = []
    real_decode = cache_module.decode
    monkeypatch.setattr(cache_module, "decode", lambda *a: calls.append(1) or real_decode(*a))
    assert cache.load_unchanged(root) is None
    assert calls == []                             # fingerprint checked from the header first
    assert len(entry_files(tmp_path / "cache")) == 2
    assert cache.load_latest(root) is not None and calls == [1]


def test_load_unchanged_with_corrupt_config_is_a_miss_and_removed(tmp_path: Path) -> None:
    root, cache, json_path = _stored(tmp_path)
    _edit_header(json_path, lambda h: h.__setitem__("config", {"geometry": {"train_imgsz": "huge"}}))
    assert cache.load_unchanged(root) is None
    assert entry_files(tmp_path / "cache") == []
