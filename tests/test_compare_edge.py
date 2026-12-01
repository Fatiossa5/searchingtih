"""Edge cases of the multi-dataset comparison (engine + report)."""

from __future__ import annotations

import math
import random

import pytest

from searchingtih.core.compare import DIVERGENCE_SCHEMA, DatasetSummary, compare
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.options import CompareOptions, GeometryOptions
from searchingtih.core.pipeline import run_analysis
from searchingtih.i18n.translator import Translator, load_catalog
from searchingtih.report import charts
from searchingtih.report import compare_render
from searchingtih.report.compare_render import render_compare_html
from tests.fixtures.synthetic import DatasetSpec, box_line, random_split

CONFIG = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))


def _labels(counts: dict[int, int]) -> dict[str, list[str]]:
    """One label file per object: exactly ``counts[class_id]`` valid boxes per class."""
    files: dict[str, list[str]] = {}
    for class_id, n in counts.items():
        for i in range(n):
            files[f"c{class_id}_{i:04d}"] = [box_line(class_id, 0.5, 0.5, 0.2, 0.2)]
    return files


@pytest.fixture
def summary(make_dataset):
    """Build one summary from exact per-class counts; every call uses a distinct dataset folder."""
    counter = iter(range(1000))

    def build(classes: list[str], counts: dict[int, int] | None = None, key: str | None = None,
              config: AnalysisConfig = CONFIG, files: dict[str, list[str]] | None = None,
              class_source: str = "classes_txt") -> DatasetSummary:
        name = f"set{next(counter)}"
        spec = DatasetSpec(classes, {"train": files if files is not None else _labels(counts or {})},
                           class_source=class_source)
        return DatasetSummary.from_result(run_analysis(make_dataset(spec, name), config), key=key or name)
    return build


# --- JS distance with known distributions -------------------------------------------------------

def test_js_identical_proportions_is_zero(summary) -> None:
    """Same proportions (1:3) with different totals → JS distance 0, level 'none'."""
    result = compare([summary(["a", "b"], {0: 1, 1: 3}), summary(["a", "b"], {0: 4, 1: 12})])
    row = result.divergence.iloc[0]
    assert row["js_distance"] == pytest.approx(0.0, abs=1e-9)
    assert row["level"] == "none" and row["n_shared_classes"] == 2


def test_js_half_vs_point_mass(summary) -> None:
    """P=(.5,.5), Q=(1,0): JS² = H(.75,.25) − (1+0)/2 = 0.311278 → JS ≈ 0.557921 (base 2)."""
    result = compare([summary(["a", "b"], {0: 2, 1: 2}), summary(["a", "b"], {0: 3})])
    h_m = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    expected = math.sqrt(h_m - 0.5)
    row = result.divergence.iloc[0]
    assert row["js_distance"] == pytest.approx(expected, rel=1e-6)
    assert row["level"] == "large" and row["n_shared_classes"] == 1


def test_js_disjoint_class_sets_is_one(summary) -> None:
    """Completely disjoint class sets: 4 rows, JS = 1, no shared class, both sides report missing classes."""
    result = compare([summary(["a", "b"], {0: 2, 1: 3}), summary(["c", "d"], {0: 1, 1: 1})])
    assert len(result.class_map) == 4
    row = result.divergence.iloc[0]
    assert row["js_distance"] == pytest.approx(1.0)
    assert row["n_shared_classes"] == 0 and row["level"] == "large"
    missing = [i for i in result.issues if i.code == "compare_class_missing"]
    assert sorted(i.params["count"] for i in missing) == [2, 2]
    assert "compare_id_mismatch" not in {i.code for i in result.issues}
    assert result.class_share.sum(axis=0).round(9).tolist() == [100.0, 100.0]


def test_js_levels_follow_custom_thresholds(summary) -> None:
    """Level bands use CompareOptions thresholds (JS ≈ 0.558 is 'small' with js_medium=0.6)."""
    sets = [summary(["a", "b"], {0: 2, 1: 2}), summary(["a", "b"], {0: 3})]
    result = compare(sets, CompareOptions(js_small=0.1, js_medium=0.6, js_large=0.9))
    assert result.divergence.iloc[0]["level"] == "small"


# --- empty set ----------------------------------------------------------------------------------

def test_all_empty_labels_set(summary) -> None:
    """A set whose labels are all empty: zero objects/shares, no divergence row, schema kept."""
    empty = summary(["a", "b"], files={"x": [], "y": []})
    result = compare([empty, summary(["a", "b"], {0: 2, 1: 2})])
    assert empty.overview["n_boxes"] == 0 and empty.overview["background_pct"] == 100.0
    assert result.class_objects[empty.key].tolist() == [0, 0]
    assert result.class_share[empty.key].tolist() == [0.0, 0.0]
    assert result.divergence.empty
    assert dict(result.divergence.dtypes.astype(str)) == DIVERGENCE_SCHEMA
    assert "<svg" in render_compare_html(result, "en")


def test_two_empty_sets(summary) -> None:
    """Two empty sets compare without error and without divergence rows."""
    result = compare([summary(["a"], files={"x": []}), summary(["a"], files={"y": []})])
    assert result.divergence.empty and result.class_objects.sum().sum() == 0
    render_compare_html(result, "tr")


# --- inferred names -----------------------------------------------------------------------------

def test_inferred_names_match_by_id_only(summary) -> None:
    """Sets without a class file get '#<id>' keys, match 'inferred', and a warning each."""
    a = summary(["a", "b"], {0: 1, 1: 1}, class_source="none")
    b = summary(["a", "b"], {0: 2, 1: 2}, class_source="none")
    named = summary(["a", "b"], {0: 1, 1: 1})
    result = compare([a, b, named])
    assert a.inferred_names and not named.inferred_names
    inferred = result.class_map[result.class_map["match"] == "inferred"]
    assert list(inferred.index) == ["#0", "#1"]
    assert inferred[a.key].tolist() == [0, 1] and inferred[b.key].tolist() == [0, 1]
    assert inferred[named.key].isna().all()             # never matched to a named class
    warned = {i.params["dataset"] for i in result.issues if i.code == "compare_inferred_names"}
    assert warned == {a.key, b.key}


def test_named_class_hash_id_not_merged_with_inferred(summary) -> None:
    """A real class literally named '#0' must not be merged with inferred class 0 of another set."""
    inferred = summary(["x"], {0: 1}, class_source="none")
    named = summary(["#0"], {0: 5})
    result = compare([inferred, named])
    assert len(result.class_map) == 2, "named '#0' collided with inferred placeholder key"


# --- aliases and normalization ------------------------------------------------------------------

def test_alias_chain_resolved(summary) -> None:
    """Alias chain a→b→c: classes 'a', 'b' and 'c' from three sets end up in one row."""
    result = compare([summary(["a"], {0: 1}), summary(["b"], {0: 1}), summary(["c"], {0: 1})],
                     CompareOptions(aliases={"a": "b", "b": "c"}))
    assert len(result.class_map) == 1


def test_alias_normalized_on_both_sides(summary) -> None:
    """Alias keys/values are normalized: ' Pedestrian ' → 'PERSON' matches 'person'; match = 'alias'."""
    result = compare([summary(["person"], {0: 1}), summary(["pedestrian"], {0: 1})],
                     CompareOptions(aliases={" Pedestrian ": "PERSON"}))
    assert len(result.class_map) == 1
    assert result.class_map["match"].iloc[0] == "alias"
    assert "compare_class_missing" not in {i.code for i in result.issues}


def test_two_classes_same_normalized_name_in_one_set(summary) -> None:
    """'Car' and 'car' in one set normalize to one key: no objects may be lost from the totals."""
    s = summary(["Car", "car"], {0: 2, 1: 3})
    result = compare([s, summary(["car"], {0: 1})])
    assert int(result.class_objects[s.key].sum()) == 5


def test_alias_conflict_with_existing_class_in_same_set(summary) -> None:
    """Set has both 'pedestrian' and 'person' with alias pedestrian→person: totals must stay 3+4."""
    s = summary(["pedestrian", "person"], {0: 3, 1: 4})
    result = compare([s, summary(["person"], {0: 1})], CompareOptions(aliases={"pedestrian": "person"}))
    assert int(result.class_objects[s.key].sum()) == 7


# --- many datasets / key collisions -------------------------------------------------------------

def test_more_than_max_datasets(summary) -> None:
    """MAX_DATASETS+1 sets: all pairs in divergence, report renders (chart limited, no crash)."""
    n = charts.MAX_DATASETS + 1
    sets = [summary(["a", "b"], {0: i + 1, 1: 2}) for i in range(n)]
    result = compare(sets)
    assert len(result.datasets) == n and len(result.divergence) == n * (n - 1) // 2
    for lang in ("tr", "en"):
        assert render_compare_html(result, lang).count("<svg") >= 2


def test_duplicate_keys_suffixed(summary) -> None:
    """Three sets with the same key become 'd', 'd (2)', 'd (3)'."""
    sets = [summary(["a"], {0: 1}, key="d") for _ in range(3)]
    assert [d.key for d in compare(sets).datasets] == ["d", "d (2)", "d (3)"]


def test_duplicate_keys_never_collide_with_existing_suffix(summary) -> None:
    """Keys ['d', 'd (2)', 'd'] must stay unique after suffixing."""
    sets = [summary(["a"], {0: 1}, key=k) for k in ("d", "d (2)", "d")]
    keys = [d.key for d in compare(sets).datasets]
    assert len(set(keys)) == 3


# --- resolution ---------------------------------------------------------------------------------

def _config(w: int | None, h: int | None) -> AnalysisConfig:
    return AnalysisConfig(algorithms=AlgorithmSelection(enabled=()), geometry=GeometryOptions(image_width=w, image_height=h))


def test_resolution_differs_reported(summary) -> None:
    """Two explicit, different resolutions → one 'compare_resolution_differs' with count 2."""
    result = compare([summary(["a"], {0: 1}, config=_config(1920, 1080)), summary(["a"], {0: 1}, config=_config(640, 480))])
    issues = [i for i in result.issues if i.code == "compare_resolution_differs"]
    assert len(issues) == 1 and issues[0].params["count"] == 2
    assert result.overview["image_width"].tolist() == [1920, 640]


def test_assumed_resolution_not_counted(summary) -> None:
    """An assumed (default) resolution is ignored; it is marked with '*' in the report."""
    result = compare([summary(["a"], {0: 1}, config=_config(1920, 1080)), summary(["a"], {0: 1})])
    assert "compare_resolution_differs" not in {i.code for i in result.issues}
    assert "640×640*" in render_compare_html(result, "en")


# --- translations -------------------------------------------------------------------------------

@pytest.mark.parametrize("lang", ["tr", "en"])
def test_report_all_keys_translated(summary, monkeypatch, lang: str) -> None:
    """Every key the report requests (all match types, issue types, shift levels) exists in tr and en."""
    used: set[str] = set()

    class Recording(Translator):
        def t(self, key: str, **params) -> str:
            used.add(key)
            return super().t(key, **params)

    monkeypatch.setattr(compare_render, "Translator", Recording)
    rng = random.Random(5)
    sets = [summary(["person", "car"], {0: 10, 1: 10}, config=_config(1920, 1080)),
            summary(["car", "pedestrian", "bus"], {0: 1, 1: 30, 2: 2}, config=_config(640, 480)),
            summary(["a", "b"], files=random_split(20, 2, rng), class_source="none"),
            summary(["person", "car"], {0: 11, 1: 10})]
    result = compare(sets, CompareOptions(aliases={"pedestrian": "person"}))
    codes = {i.code for i in result.issues}
    assert codes == {"compare_inferred_names", "compare_class_missing", "compare_id_mismatch",
                     "compare_resolution_differs"}
    assert set(result.class_map["match"]) == {"name", "alias", "inferred"}
    html = render_compare_html(result, lang)
    for key in sorted(used):
        assert key in load_catalog("tr") and key in load_catalog("en"), key
    assert "compare." not in html and "issue.compare" not in html


@pytest.mark.parametrize("name", ["match", "class", "dataset"])
def test_reserved_dataset_keys(summary, name) -> None:
    """Dataset folders named like table columns must not break the comparison or its report."""
    result = compare([summary(["a"], {0: 1}, key=name), summary(["a"], {0: 2}, key="other")])
    assert name not in [d.key for d in result.datasets]
    render_compare_html(result, "en")
