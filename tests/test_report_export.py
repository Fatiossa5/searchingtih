"""Tests for the JSON / CSV exports."""

from __future__ import annotations

import dataclasses
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from searchingtih.core import SearchingtihError
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.pipeline import run_analysis
from searchingtih.i18n import Translator
from searchingtih.report.export import export_rows, write_csv, write_json
from tests.fixtures.synthetic import DatasetSpec, box_line, build_dataset, random_split

ALGOS = AnalysisConfig(algorithms=AlgorithmSelection(enabled=("kmeans", "isolation_forest", "pca", "gmm")))
CLASSES = ["kedi_ğüşıöç", "=SUM(1)", "köpek"]
BOM = b"\xef\xbb\xbf"


def _strict(text: str):
    def reject(constant: str):
        raise ValueError(f"non-strict JSON constant {constant}")
    return json.loads(text, parse_constant=reject)


@pytest.fixture(scope="module")
def analysed(tmp_path_factory: pytest.TempPathFactory):
    rng = random.Random(7)
    train = random_split(120, 3, rng, class_weights=[10, 3, 1])
    valid = random_split(30, 3, rng, class_weights=[10, 3, 1])
    train["bad"] = ["0 1.5 0.5 0.1 0.1"]
    train["dup"] = [box_line(0, 0.5, 0.5, 0.2, 0.2)] * 2
    valid["leak"] = train["img_000002"]
    root = build_dataset(tmp_path_factory.mktemp("export") / "ds", DatasetSpec(CLASSES, {"train": train, "valid": valid}))
    return run_analysis(root, ALGOS)


@pytest.fixture
def out(tmp_path: Path) -> Path:
    path = tmp_path / "out"
    path.mkdir()
    return path


# --------------------------------------------------------------------------- JSON


@pytest.mark.parametrize("language", ["tr", "en"])
def test_json_is_strict_and_complete(analysed, out: Path, language: str) -> None:
    path = write_json(analysed, out / "summary.json", language)
    data = _strict(path.read_text(encoding="utf-8"))
    for key in ("schema_version", "tool_version", "created_at", "dataset", "classes", "summary", "splits",
                "class_distribution", "validation", "recommendations", "model_advice", "readiness", "leakage",
                "size_buckets", "algorithms"):
        assert key in data, key
    assert data["language"] == language
    assert data["dataset"]["name"] == "ds" and data["dataset"]["format"] == "yolo"
    assert [c["name"] for c in data["classes"]] == CLASSES
    assert data["validation"]["counts_by_code"]["coord_out_of_range"] == 1
    assert data["leakage"]["n_cross_split_files"] == 2
    assert 0 <= data["readiness"]["score"] <= 100 and data["readiness"]["factors"]

    t = Translator(language)
    assert len(data["recommendations"]) == len(analysed.recommendations)
    for rec, exported in zip(analysed.recommendations, data["recommendations"]):
        assert exported["code"] == rec.code
        assert exported["severity"] == rec.severity.value
        assert exported["message"] == t.t(rec.message_key, **rec.params) and "{" not in exported["message"]
        assert exported["reason"] == t.t(rec.reason_key, **rec.params)
    algorithms = {a["algorithm"]: a for a in data["algorithms"]}
    assert set(algorithms) == {"kmeans", "isolation_forest", "pca", "gmm"}
    assert algorithms["kmeans"]["tables"]["anchors"] and "width_px" in algorithms["kmeans"]["tables"]["anchors"][0]


def test_json_texts_differ_by_language(analysed, out: Path) -> None:
    tr = _strict(write_json(analysed, out / "tr.json", "tr").read_text(encoding="utf-8"))
    en = _strict(write_json(analysed, out / "en.json", "en").read_text(encoding="utf-8"))
    assert [r["message"] for r in tr["recommendations"]] != [r["message"] for r in en["recommendations"]]
    assert [r["code"] for r in tr["recommendations"]] == [r["code"] for r in en["recommendations"]]


def test_json_converts_nan_inf_and_numpy(analysed, out: Path) -> None:
    first = analysed.algorithms[0]
    odd = dataclasses.replace(first, summary={"nan": float("nan"), "inf": np.inf, "np_int": np.int64(3),
                                              "np_float": np.float32(0.5), "flag": np.bool_(True)},
                              tables={"t": pd.DataFrame({"a": [1.0, np.nan], "b": pd.array([1, None], dtype="Int64")})})
    result = dataclasses.replace(analysed, algorithms=(odd, *analysed.algorithms[1:]))
    data = _strict(write_json(result, out / "odd.json").read_text(encoding="utf-8"))
    summary = data["algorithms"][0]["summary"]
    assert summary == {"flag": True, "inf": None, "nan": None, "np_float": 0.5, "np_int": 3}
    assert data["algorithms"][0]["tables"]["t"] == [{"a": 1.0, "b": 1}, {"a": None, "b": None}]


def test_json_is_deterministic(analysed, out: Path) -> None:
    a = write_json(analysed, out / "a.json").read_bytes()
    b = write_json(analysed, out / "b.json").read_bytes()
    assert a == b
    keys = list(_strict(a.decode("utf-8")))
    assert keys == sorted(keys)


# --------------------------------------------------------------------------- CSV


def test_csv_tables_written_with_bom(analysed, out: Path) -> None:
    paths = write_csv(analysed, out / "csv")
    names = {p.name for p in paths}
    for expected in ("findings.csv", "class_distribution.csv", "split_summary.csv", "recommendations.csv",
                     "leakage_groups.csv", "size_buckets.csv", "algo_kmeans_anchors.csv",
                     "algo_isolation_forest_outliers.csv", "algo_gmm_classes.csv", "algo_pca_points.csv"):
        assert expected in names, expected
    for path in paths:
        assert path.read_bytes().startswith(BOM), path.name
        pd.read_csv(path, encoding="utf-8-sig")
    assert not list((out / "csv").glob("*.tmp"))


def test_csv_contents(analysed, out: Path) -> None:
    write_csv(analysed, out)
    findings = pd.read_csv(out / "findings.csv", encoding="utf-8-sig")
    bad = findings[findings["code"] == "coord_out_of_range"]
    assert bad["file"].tolist() == ["train/labels/bad.txt"] and bad["class_name"].tolist() == [CLASSES[0]]
    classes = pd.read_csv(out / "class_distribution.csv", encoding="utf-8-sig")
    assert classes["class_name"].tolist() == [CLASSES[0], "'=SUM(1)", CLASSES[2]]   # formula neutralized
    assert classes["n_objects_all"].tolist() == analysed.distribution.class_boxes["all"].tolist()
    recs = pd.read_csv(out / "recommendations.csv", encoding="utf-8-sig")
    assert recs["code"].tolist() == [r.code for r in analysed.recommendations]
    json.loads(recs["params"].iloc[0])
    sizes = pd.read_csv(out / "size_buckets.csv", encoding="utf-8-sig")
    assert set(sizes["scale"]) == {"original", "train"}


# --------------------------------------------------------------------------- safety and export_rows


def test_refuses_paths_inside_dataset_root(analysed, tmp_path: Path) -> None:
    root = Path(analysed.dataset.root)
    with pytest.raises(SearchingtihError) as info:
        write_json(analysed, root / "summary.json")
    assert info.value.code == "unsafe_output_path"
    with pytest.raises(SearchingtihError):
        write_csv(analysed, root / "exports")
    assert not (root / "exports").exists() and not (root / "summary.json").exists()
    other = tmp_path / "other_ds"
    other.mkdir()
    with pytest.raises(SearchingtihError):
        write_json(analysed, other / "x.json", dataset_roots=[other])
    with pytest.raises(SearchingtihError):
        export_rows(pd.DataFrame({"file": ["a"]}), other / "rows.csv", dataset_roots=[other])


def test_export_rows_txt_and_csv(out: Path) -> None:
    rows = pd.DataFrame({"file": ["train/labels/a.txt", "train/labels/b.txt", "train/labels/a.txt"],
                         "line": [1, 2, 3]})
    txt = export_rows(rows, out / "files.txt")
    assert txt.read_text(encoding="utf-8") == "train/labels/a.txt\ntrain/labels/b.txt\n"
    csv = export_rows(rows, out / "rows.csv")
    assert csv.read_bytes().startswith(BOM)
    assert pd.read_csv(csv, encoding="utf-8-sig").equals(rows)
    table = export_rows(pd.DataFrame({"code": ["x"], "n": [2]}), out / "table.txt")
    assert table.read_text(encoding="utf-8").splitlines() == ["code\tn", "x\t2"]


def test_csv_directory_that_is_a_file_is_refused(analysed, out: Path) -> None:
    target = out / "not_a_dir"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(SearchingtihError) as info:
        write_csv(analysed, target)
    assert info.value.code == "output_not_writable"
