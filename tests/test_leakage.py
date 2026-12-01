"""Tests for searchingtih.core.leakage (label-content leakage / duplicate detection).

Expected values are derived by hand from the tiny datasets defined in this module.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from searchingtih.core.errors import SearchingtihError
from searchingtih.core.issues import Severity
from searchingtih.core.leakage import LEVELS, LeakageResult, analyze_leakage, file_signatures
from searchingtih.core.loader import load_dataset
from searchingtih.core.models import SPLIT_ORDER
from searchingtih.core.options import LeakageOptions
from searchingtih.i18n import Translator
from tests.fixtures.synthetic import DatasetSpec

CLASSES = ["a", "b", "c"]

# Boxes (written with 6 decimals, as exported labels usually are).
A = "0 0.100000 0.100000 0.050000 0.050000"
B_ = "1 0.300000 0.300000 0.100000 0.100000"
C = "2 0.600000 0.600000 0.200000 0.200000"
D = "0 0.700000 0.200000 0.100000 0.100000"
E = "1 0.200000 0.700000 0.100000 0.100000"
F = "0 0.300000 0.800000 0.120000 0.120000"
G = "1 0.800000 0.300000 0.120000 0.120000"
F2 = "0 0.300400 0.800300 0.120200 0.119800"  # same as F after rounding to 2 decimals
G2 = "1 0.800100 0.299800 0.120100 0.120300"  # same as G after rounding to 2 decimals
F3 = "0 0.299700 0.800200 0.119900 0.120100"  # same as F after rounding to 2 decimals
H = "2 0.450000 0.450000 0.300000 0.300000"
I = "2 0.550000 0.350000 0.250000 0.150000"

# Main hand-computed dataset.
#   train: t1=[A,B] shared=[C] t3=[D,E] t4=[D,E] t5=[] t6=[F,G]        -> 5 non-empty
#   valid: v1=[B,A] v2=[C] v3=[F2,G2] v4=[] v5=[H]                     -> 4 non-empty
#   test:  s1=[A,B] shared=[I] s3=[F3,G]                               -> 3 non-empty
# exact groups : {t1,v1,s1} cross/high, {train/shared,v2} cross/low, {t3,t4} train-only/high
# coarse groups: the same plus {t6,v3,s3} (cross/high, not exact)
MAIN = {
    "train": {"t1": [A, B_], "shared": [C], "t3": [D, E], "t4": [D, E], "t5": [], "t6": [F, G]},
    "valid": {"v1": [B_, A], "v2": [C], "v3": [F2, G2], "v4": [], "v5": [H]},
    "test": {"s1": [A, B_], "shared": [I], "s3": [F3, G]},
}


def _load(make_dataset: Callable[..., Path], splits: dict[str, dict[str, list[str]]],
          classes: list[str] | None = None, name: str = "ds"):
    return load_dataset(make_dataset(DatasetSpec(CLASSES if classes is None else classes, splits), name))


def _analyze(make_dataset: Callable[..., Path], splits: dict[str, dict[str, list[str]]],
             options: LeakageOptions | None = None, name: str = "ds") -> tuple[object, LeakageResult]:
    dataset = _load(make_dataset, splits, name=name)
    return dataset, analyze_leakage(dataset, options)


def _fid(dataset, split: str, stem: str) -> int:
    files = dataset.files
    mask = (files["split"].astype(str) == split) & (files["file"].astype(str).str.endswith(f"/{stem}.txt"))
    assert mask.sum() == 1, (split, stem)
    return int(files.loc[mask, "file_id"].iloc[0])


def _sig(make_dataset, files: dict[str, list[str]], decimals: int = 6) -> tuple[object, pd.Series]:
    dataset = _load(make_dataset, {"train": files})
    return dataset, file_signatures(dataset, decimals)


@pytest.fixture
def main(make_dataset: Callable[..., Path]) -> tuple[object, LeakageResult]:
    return _analyze(make_dataset, MAIN)


# ---------------------------------------------------------------------------- file_signatures

def test_signature_ignores_line_order(make_dataset) -> None:
    """Same boxes in a different line order produce the same signature."""
    ds, sig = _sig(make_dataset, {"x": [A, B_, C], "y": [C, A, B_]})
    assert sig[_fid(ds, "train", "x")] == sig[_fid(ds, "train", "y")]


def test_signature_keeps_multiplicity(make_dataset) -> None:
    """Two copies of a box differ from one copy (multiset, not set); [A,A,B] differs from [A,B,B]."""
    ds, sig = _sig(make_dataset, {"one": [A], "two": [A, A], "aab": [A, A, B_], "abb": [A, B_, B_]})
    assert sig[_fid(ds, "train", "one")] != sig[_fid(ds, "train", "two")]
    assert sig[_fid(ds, "train", "aab")] != sig[_fid(ds, "train", "abb")]
    assert sig[_fid(ds, "train", "two")].startswith("2:")
    assert sig[_fid(ds, "train", "one")].startswith("1:")


def test_signature_rounding_at_exact_decimals(make_dataset) -> None:
    """With 6 decimals, a difference below the 6th decimal is ignored; a 5th-decimal difference is not."""
    ds, sig = _sig(make_dataset, {
        "base": ["0 0.5 0.5 0.1 0.1"],
        "tiny": ["0 0.5000001 0.5 0.1 0.1"],     # differs at the 7th decimal
        "fifth": ["0 0.50001 0.5 0.1 0.1"],      # differs at the 5th decimal
    })
    base = sig[_fid(ds, "train", "base")]
    assert sig[_fid(ds, "train", "tiny")] == base
    assert sig[_fid(ds, "train", "fifth")] != base


def test_signature_coarse_rounding(make_dataset) -> None:
    """With 2 decimals, F/F2 match but a 2nd-decimal difference does not."""
    ds, sig = _sig(make_dataset, {"f": [F], "f2": [F2], "far": ["0 0.320000 0.800000 0.120000 0.120000"]}, 2)
    assert sig[_fid(ds, "train", "f")] == sig[_fid(ds, "train", "f2")]
    assert sig[_fid(ds, "train", "f")] != sig[_fid(ds, "train", "far")]


def test_signature_depends_on_class(make_dataset) -> None:
    """Same coordinates but a different class id give different signatures."""
    ds, sig = _sig(make_dataset, {"c0": ["0 0.5 0.5 0.1 0.1"], "c1": ["1 0.5 0.5 0.1 0.1"]})
    assert sig[_fid(ds, "train", "c0")] != sig[_fid(ds, "train", "c1")]


def test_signature_excludes_empty_files(make_dataset) -> None:
    """Empty label files have no signature; index is file_id of non-empty files only."""
    ds, sig = _sig(make_dataset, {"x": [A], "e1": [], "e2": []})
    assert list(sig.index) == [_fid(ds, "train", "x")]
    assert sig.index.name == "file_id"
    assert sig.name == "signature"


def test_signature_no_boxes_returns_empty_series(make_dataset) -> None:
    """A dataset without any box yields an empty string Series."""
    _, sig = _sig(make_dataset, {"e1": [], "e2": []})
    assert isinstance(sig, pd.Series)
    assert sig.empty
    assert sig.name == "signature"


def test_signature_includes_invalid_boxes(make_dataset) -> None:
    """Invalid boxes (unknown class, out-of-range coordinates) still take part in the signature."""
    bad = "9 1.5 0.5 0.1 0.1"
    ds, result = _analyze(make_dataset, {"train": {"x": [bad]}, "valid": {"y": [bad]}})
    exact = result.pairs[(result.pairs["level"] == "exact") & (result.pairs["a"] == "train")]
    assert exact["files"].tolist() == [1]


# ---------------------------------------------------------------------------- groups

def test_groups_columns_and_levels(main) -> None:
    """groups has the documented columns and only the levels in LEVELS."""
    _, result = main
    assert list(result.groups.columns) == ["level", "group_id", "cross_split", "split", "file_id", "file",
                                           "n_boxes", "high_confidence"]
    assert set(result.groups["level"]) == set(LEVELS) == {"exact", "coarse"}


def test_groups_exact_membership(main) -> None:
    """Exact groups: {t1,v1,s1}, {train/shared,v2}, {t3,t4}; flags cross_split / high_confidence."""
    ds, result = main
    g = result.groups[result.groups["level"] == "exact"]
    assert len(g) == 7
    members = {frozenset(gr["file_id"]) for _, gr in g.groupby("group_id")}
    f = lambda s, n: _fid(ds, s, n)  # noqa: E731
    assert members == {
        frozenset({f("train", "t1"), f("valid", "v1"), f("test", "s1")}),
        frozenset({f("train", "shared"), f("valid", "v2")}),
        frozenset({f("train", "t3"), f("train", "t4")}),
    }
    by_id = g.set_index("file_id")
    assert bool(by_id.loc[f("train", "t1"), "cross_split"]) is True
    assert bool(by_id.loc[f("train", "t1"), "high_confidence"]) is True
    assert bool(by_id.loc[f("valid", "v2"), "cross_split"]) is True
    assert bool(by_id.loc[f("valid", "v2"), "high_confidence"]) is False  # 1 box < 2
    assert bool(by_id.loc[f("train", "t3"), "cross_split"]) is False
    assert bool(by_id.loc[f("train", "t3"), "high_confidence"]) is True
    assert int(by_id.loc[f("train", "t3"), "n_boxes"]) == 2
    assert by_id.loc[f("valid", "v1"), "split"] == "valid"
    assert str(by_id.loc[f("valid", "v1"), "file"]).endswith("v1.txt")


def test_groups_coarse_omits_exact_members(main) -> None:
    """Coarse rows only contain files not already in an exact group: t6, v3, s3 (one group, cross split)."""
    ds, result = main
    g = result.groups[result.groups["level"] == "coarse"]
    expected = {_fid(ds, "train", "t6"), _fid(ds, "valid", "v3"), _fid(ds, "test", "s3")}
    assert set(g["file_id"]) == expected
    assert g["group_id"].nunique() == 1
    assert g["cross_split"].all()
    assert g["high_confidence"].all()
    exact_ids = set(result.groups.loc[result.groups["level"] == "exact", "file_id"])
    assert not exact_ids & set(g["file_id"])


@pytest.mark.parametrize(("min_boxes", "expected_high"), [(1, 7), (2, 5), (3, 0)])
def test_groups_high_confidence_threshold(make_dataset, min_boxes: int, expected_high: int) -> None:
    """high_confidence is n_boxes >= min_boxes_high_confidence (exact rows: five 2-box files, two 1-box)."""
    _, result = _analyze(make_dataset, MAIN, LeakageOptions(min_boxes_high_confidence=min_boxes))
    g = result.groups[result.groups["level"] == "exact"]
    assert int(g["high_confidence"].sum()) == expected_high


def test_groups_empty_files_never_grouped(make_dataset) -> None:
    """Empty label files in several splits never form a group."""
    _, result = _analyze(make_dataset, {"train": {"x": [A], "e": []}, "valid": {"y": [B_], "f": []}})
    assert result.groups.empty


# ---------------------------------------------------------------------------- pairs

def test_pairs_exact_rows(main) -> None:
    """Exact: train→valid 2 (v1,v2; 1 high, 2/4 = 50%), train→test 1, valid→test 1."""
    _, result = main
    p = result.pairs[result.pairs["level"] == "exact"].set_index(["a", "b"])
    assert list(p.index) == [("train", "valid"), ("train", "test"), ("valid", "test")]
    assert p.loc[("train", "valid"), "files"] == 2
    assert p.loc[("train", "valid"), "high_confidence"] == 1
    assert p.loc[("train", "valid"), "b_pct"] == pytest.approx(50.0)
    assert p.loc[("train", "test"), "files"] == 1
    assert p.loc[("train", "test"), "high_confidence"] == 1
    assert p.loc[("train", "test"), "b_pct"] == pytest.approx(100 / 3)
    assert p.loc[("valid", "test"), "files"] == 1
    assert p.loc[("valid", "test"), "b_pct"] == pytest.approx(100 / 3)


def test_pairs_coarse_excludes_exact(main) -> None:
    """Coarse rows count only non-exact matches: train→valid v3 (1/4), train→test s3, valid→test s3."""
    _, result = main
    p = result.pairs[result.pairs["level"] == "coarse"].set_index(["a", "b"])
    assert list(p.index) == [("train", "valid"), ("train", "test"), ("valid", "test")]
    assert p["files"].tolist() == [1, 1, 1]
    assert p["high_confidence"].tolist() == [1, 1, 1]
    assert p.loc[("train", "valid"), "b_pct"] == pytest.approx(25.0)
    assert p.loc[("train", "test"), "b_pct"] == pytest.approx(100 / 3)


def test_pairs_columns_and_row_count(main) -> None:
    """pairs: 3 split pairs x 2 levels = 6 rows with the documented columns."""
    _, result = main
    assert list(result.pairs.columns) == ["level", "a", "b", "files", "high_confidence", "b_pct"]
    assert len(result.pairs) == 6
    assert result.pairs["level"].tolist() == ["exact"] * 3 + ["coarse"] * 3


def test_pairs_pct_denominator_is_nonempty_files(make_dataset) -> None:
    """b_pct uses b's non-empty files: 1 match / (2 non-empty of 5 files) = 50%."""
    _, result = _analyze(make_dataset, {
        "train": {"t": [A]},
        "valid": {"v1": [A], "v2": [B_], "e1": [], "e2": [], "e3": []},
    })
    row = result.pairs[(result.pairs["level"] == "exact")].iloc[0]
    assert (row["a"], row["b"], row["files"]) == ("train", "valid", 1)
    assert row["b_pct"] == pytest.approx(50.0)


def test_pairs_zero_when_no_leakage(make_dataset) -> None:
    """Distinct contents give zero counts in every pair row."""
    _, result = _analyze(make_dataset, {"train": {"t": [A]}, "valid": {"v": [B_]}, "test": {"s": [C]}})
    assert len(result.pairs) == 6
    assert (result.pairs["files"] == 0).all()
    assert (result.pairs["b_pct"] == 0).all()


def test_pairs_val_alias_maps_to_valid(make_dataset) -> None:
    """A 'val' folder is reported under the canonical split name 'valid'."""
    _, result = _analyze(make_dataset, {"train": {"t": [A, B_]}, "val": {"v": [A, B_]}})
    row = result.pairs[result.pairs["level"] == "exact"].iloc[0]
    assert (row["a"], row["b"], row["files"], row["high_confidence"]) == ("train", "valid", 1, 1)


# ---------------------------------------------------------------------------- within_split

def test_within_split_main(main) -> None:
    """Main set: train has one extra copy (t4 of t3) = 1/5 = 20%; valid/test none, both levels."""
    _, result = main
    w = result.within_split
    assert list(w.columns) == ["level", "split", "duplicates", "duplicates_pct"]
    assert len(w) == 6
    for level in LEVELS:
        rows = w[w["level"] == level].set_index("split")
        assert list(rows.index) == ["train", "valid", "test"]
        assert rows["duplicates"].tolist() == [1, 0, 0]
        assert rows.loc["train", "duplicates_pct"] == pytest.approx(20.0)


def test_within_split_k_copies_count_k_minus_one(make_dataset) -> None:
    """Three identical files in a split -> 2 duplicates (plus a separate pair -> 1 more)."""
    _, result = _analyze(make_dataset, {"train": {"a1": [A], "a2": [A], "a3": [A], "b1": [B_], "b2": [B_],
                                                  "c": [C]}})
    row = result.within_split[(result.within_split["level"] == "exact")].iloc[0]
    assert row["duplicates"] == 3
    assert row["duplicates_pct"] == pytest.approx(50.0)


def test_within_split_coarse_includes_exact_copies(make_dataset) -> None:
    """f1,f2 exact copies + f3 near copy: exact = 1, coarse = 2 (coarse group contains exact members)."""
    ds, result = _analyze(make_dataset, {"train": {"f1": [F], "f2": [F], "f3": [F2], "x": [H]}})
    w = result.within_split.set_index("level")
    assert w.loc["exact", "duplicates"] == 1
    assert w.loc["coarse", "duplicates"] == 2
    assert w.loc["coarse", "duplicates_pct"] == pytest.approx(50.0)
    # The coarse group is kept whole (f3 plus its exact partners f1, f2) so the link is traceable.
    coarse_ids = set(result.groups.loc[result.groups["level"] == "coarse", "file_id"])
    assert coarse_ids == {_fid(ds, "train", "f1"), _fid(ds, "train", "f2"), _fid(ds, "train", "f3")}


# ---------------------------------------------------------------------------- name_matches

def test_name_matches_main(main) -> None:
    """'shared' exists in train and test -> one row with splits 'train, test'."""
    _, result = main
    nm = result.name_matches
    assert list(nm.columns) == ["key", "splits"]
    assert nm["key"].str.endswith("shared").tolist() == [True]
    assert nm["splits"].tolist() == ["train, test"]


def test_name_matches_split_order(make_dataset) -> None:
    """Splits are listed in SPLIT_ORDER regardless of content."""
    _, result = _analyze(make_dataset, {"test": {"k": [A]}, "valid": {"k": [B_]}, "train": {"k": [C]}})
    assert result.name_matches["splits"].tolist() == [", ".join(SPLIT_ORDER)]


def test_name_matches_disabled(make_dataset) -> None:
    """check_names=False -> empty name_matches and no same_name issue."""
    _, result = _analyze(make_dataset, MAIN, LeakageOptions(check_names=False))
    assert result.name_matches.empty
    assert list(result.name_matches.columns) == ["key", "splits"]
    assert "same_name_across_splits" not in {i.code for i in result.issues}


# ---------------------------------------------------------------------------- issues

def test_issues_main(main) -> None:
    """3 leakage_exact (ERROR), 3 leakage_coarse (WARNING), 1 duplicate_label_files, 1 same_name."""
    _, result = main
    by_code: dict[str, list] = {}
    for issue in result.issues:
        by_code.setdefault(issue.code, []).append(issue)
    assert {k: len(v) for k, v in by_code.items()} == {
        "leakage_exact": 3, "leakage_coarse": 3, "duplicate_label_files": 1, "same_name_across_splits": 1}
    assert all(i.severity is Severity.ERROR for i in by_code["leakage_exact"])
    assert all(i.severity is Severity.WARNING for i in by_code["leakage_coarse"])
    tv = next(i for i in by_code["leakage_exact"] if i.params["a"] == "train" and i.params["b"] == "valid")
    assert tv.split == "valid"
    assert tv.params == {"a": "train", "b": "valid", "count": 2, "high": 1, "percent": 50.0, "decimals": 2}
    tt = next(i for i in by_code["leakage_exact"] if i.params["b"] == "test" and i.params["a"] == "train")
    assert tt.params["percent"] == pytest.approx(100 / 3)
    coarse_tv = next(i for i in by_code["leakage_coarse"] if i.params["b"] == "valid")
    assert coarse_tv.params == {"a": "train", "b": "valid", "count": 1, "high": 1, "percent": 25.0, "decimals": 2}
    dup = by_code["duplicate_label_files"][0]
    assert dup.severity is Severity.WARNING
    assert dup.split == "train"
    assert dup.params == {"count": 1, "percent": 20.0}
    same = by_code["same_name_across_splits"][0]
    assert same.severity is Severity.WARNING
    assert same.split is None
    assert same.params == {"count": 1}


def test_duplicate_issue_only_for_exact_copies(make_dataset) -> None:
    """Only coarse within-split copies -> no duplicate_label_files issue."""
    _, result = _analyze(make_dataset, {"train": {"f1": [F], "f3": [F2]}})
    assert result.within_split.set_index("level").loc["coarse", "duplicates"] == 1
    assert "duplicate_label_files" not in {i.code for i in result.issues}


@pytest.mark.parametrize("language", ["tr", "en"])
def test_issue_messages_format(main, language: str) -> None:
    """Every issue key exists and formats with its params (no leftover placeholders)."""
    _, result = main
    translator = Translator(language)
    for issue in result.issues:
        assert translator.has(issue.message_key), issue.message_key
        text = translator.t(issue.message_key, **issue.params)
        assert "{" not in text and "}" not in text, text
        assert str(issue.params["count"]) in text


# ---------------------------------------------------------------------------- options

def test_options_defaults() -> None:
    """Defaults: 6 / 2 decimals, 2 boxes for high confidence, name check on."""
    o = LeakageOptions()
    assert (o.exact_decimals, o.coarse_decimals, o.min_boxes_high_confidence, o.check_names) == (6, 2, 2, True)


@pytest.mark.parametrize("kwargs", [
    {"coarse_decimals": 6},                      # == exact
    {"coarse_decimals": 7},                      # > exact
    {"exact_decimals": 3, "coarse_decimals": 3},
    {"exact_decimals": 0, "coarse_decimals": 0},
    {"exact_decimals": 11},
    {"exact_decimals": 6.0},
    {"exact_decimals": True},
    {"coarse_decimals": -1},
    {"coarse_decimals": 1.5},
    {"min_boxes_high_confidence": 0},
    {"min_boxes_high_confidence": False},
    {"check_names": "yes"},
    {"check_names": 1},
])
def test_options_invalid(kwargs) -> None:
    """Out-of-range / wrong-type values raise invalid_option."""
    with pytest.raises(SearchingtihError) as info:
        LeakageOptions(**kwargs)
    assert info.value.code == "invalid_option"


@pytest.mark.parametrize("kwargs", [
    {"exact_decimals": 1, "coarse_decimals": 0},
    {"exact_decimals": 10, "coarse_decimals": 9},
    {"min_boxes_high_confidence": 1},
    {"check_names": False},
])
def test_options_valid_bounds(kwargs) -> None:
    """Boundary values are accepted."""
    LeakageOptions(**kwargs)


def test_custom_decimals_change_matching(make_dataset) -> None:
    """With exact_decimals=3, a 5th-decimal difference becomes an exact match."""
    files = {"train": {"x": ["0 0.5 0.5 0.1 0.1"]}, "valid": {"y": ["0 0.50001 0.5 0.1 0.1"]}}
    _, default = _analyze(make_dataset, files, name="d1")
    _, loose = _analyze(make_dataset, files, LeakageOptions(exact_decimals=3, coarse_decimals=1), name="d2")
    get = lambda r, lv: int(r.pairs.loc[r.pairs["level"] == lv, "files"].iloc[0])  # noqa: E731
    assert (get(default, "exact"), get(default, "coarse")) == (0, 1)
    assert (get(loose, "exact"), get(loose, "coarse")) == (1, 0)


# ---------------------------------------------------------------------------- edge cases

def test_single_split(make_dataset) -> None:
    """One split: no pair rows, within-split copies still found, only duplicate issue."""
    _, result = _analyze(make_dataset, {"train": {"x": [A, B_], "y": [B_, A], "z": [C]}})
    assert result.pairs.empty
    assert list(result.pairs.columns) == ["level", "a", "b", "files", "high_confidence", "b_pct"]
    w = result.within_split.set_index("level")
    assert w.loc["exact", "duplicates"] == 1
    assert [i.code for i in result.issues] == ["duplicate_label_files"]


def test_all_files_empty(make_dataset) -> None:
    """Only empty label files: no groups, zero pair/within counts, no issues, no crash."""
    _, result = _analyze(make_dataset, {"train": {"a": [], "b": []}, "valid": {"c": []}})
    assert result.groups.empty
    assert list(result.groups.columns) == ["level", "group_id", "cross_split", "split", "file_id", "file",
                                           "n_boxes", "high_confidence"]
    assert len(result.pairs) == 2
    assert (result.pairs["files"] == 0).all()
    assert (result.pairs["b_pct"] == 0).all()
    assert (result.within_split["duplicates"] == 0).all()
    assert result.issues == []


def test_no_leakage_no_issues(make_dataset) -> None:
    """Distinct contents and distinct names -> no groups and no issues."""
    _, result = _analyze(make_dataset, {"train": {"t1": [A], "t2": [B_, C]}, "valid": {"v": [D]},
                                        "test": {"s": [E, F]}})
    assert result.groups.empty
    assert result.name_matches.empty
    assert result.issues == []


def test_dataset_not_modified(make_dataset) -> None:
    """analyze_leakage does not mutate dataset.files / dataset.boxes."""
    dataset = _load(make_dataset, MAIN)
    files_before, boxes_before = dataset.files.copy(), dataset.boxes.copy()
    analyze_leakage(dataset)
    pd.testing.assert_frame_equal(dataset.files, files_before)
    pd.testing.assert_frame_equal(dataset.boxes, boxes_before)


def test_coarse_second_grid_catches_cell_border_copies(make_dataset) -> None:
    """0.1249 and 0.1251 straddle the 2-decimal rounding border (0.12 vs 0.13) but share the floor cell."""
    a = ["0 0.1249 0.5 0.1 0.1", "1 0.7 0.7 0.1 0.1"]
    b = ["0 0.1251 0.5 0.1 0.1", "1 0.7 0.7 0.1 0.1"]
    _, result = _analyze(make_dataset, {"train": {"a": a}, "valid": {"b": b}})
    coarse = result.pairs.set_index(["level", "a", "b"]).loc[("coarse", "train", "valid")]
    assert coarse["files"] == 1


def test_low_confidence_exact_leakage_is_warning(make_dataset) -> None:
    """Exact leakage made only of single-box (low-confidence) matches is a warning, not an error."""
    full = ["0 0.5 0.5 1 1"]
    _, result = _analyze(make_dataset, {"train": {"a": full}, "valid": {"b": full}})
    issue = next(i for i in result.issues if i.code == "leakage_exact")
    assert issue.severity.value == "warning" and issue.params["high"] == 0


def test_pct_denominator_excludes_files_without_boxes(make_dataset) -> None:
    """A file with only malformed lines has no signature and is not in the percentage base."""
    two = ["0 0.2 0.2 0.1 0.1", "1 0.6 0.6 0.1 0.1"]
    _, result = _analyze(make_dataset, {"train": {"a": two}, "valid": {"b": two, "bad": ["oops"]}})
    row = result.pairs.set_index(["level", "a", "b"]).loc[("exact", "train", "valid")]
    assert row["b_pct"] == pytest.approx(100.0)


def test_absurd_coordinates_do_not_overflow(make_dataset) -> None:
    """Huge finite coordinates are clipped before quantization (no int64 overflow warnings)."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _analyze(make_dataset, {"train": {"a": ["0 1e300 0.5 0.1 0.1", "0 0.5 0.5 0.1 0.1"]}})
