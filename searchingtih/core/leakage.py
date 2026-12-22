"""Leakage and duplicate detection from label *content* (images are never compared).

Two label files with the same set of boxes very likely describe the same image. Such files
in different splits are probable **leakage** (evaluation on training images inflates metrics);
in the same split they are probable **duplicate images**.

Signature: every parsed box ``(class_id, x, y, w, h)`` is quantized (``exact_decimals`` or
``coarse_decimals``), hashed to 64 bits, and the hashes of one file are **summed** (mod 2⁶⁴)
together with the box count. The sum is independent of line order and keeps multiplicity, so
the signature identifies the multiset of boxes; collisions are astronomically unlikely
(≈ n²/2⁶⁴). Files without boxes are excluded (all background images would trivially match).
Matches of files with few boxes are marked low-confidence.

Levels:

* **exact** — files with the same signature at ``exact_decimals`` (rounding).
* **coarse** — files linked by the same signature on *either* of two grids at
  ``coarse_decimals``: rounding and flooring (offset by half a cell). A single grid misses copies
  whose values straddle a cell border; the second grid catches most of them. Linked files form
  connected components; a component that is exactly one exact group adds nothing and is omitted
  from :attr:`LeakageResult.groups`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from searchingtih.core.issues import Issue, Severity
from searchingtih.core.models import COORD_COLUMNS, SPLIT_ORDER, Dataset, empty_frame, percent
from searchingtih.core.options import LeakageOptions

LEVELS: tuple[str, ...] = ("exact", "coarse")
_COORDS = list(COORD_COLUMNS)
#: Schemas of the result tables (``*_pct`` are 0–100 percentages).
PAIR_SCHEMA: dict[str, object] = {"level": "string", "a": "string", "b": "string", "files": "int64",
                                  "high_confidence": "int64", "b_pct": "float64"}
WITHIN_SCHEMA: dict[str, object] = {"level": "string", "split": "string", "duplicates": "int64",
                                    "duplicates_pct": "float64"}
NAME_SCHEMA: dict[str, object] = {"key": "string", "splits": "string"}
_COORD_CLIP = 1_000.0


@dataclass(frozen=True)
class LeakageResult:
    """Outcome of :func:`analyze_leakage`.

    Attributes:
        groups: One row per file that belongs to a duplicate group: ``level``, ``group_id``
            (unique per level), ``cross_split`` (group spans several splits), ``split``,
            ``file_id``, ``file``, ``n_boxes``, ``high_confidence``. Coarse groups that consist
            of exactly one exact group are omitted; other coarse groups are kept whole.
        pairs: Per split pair (``a``, ``b``) and level: number of files in ``b`` whose content
            also occurs in ``a`` (``files``), how many of them are high-confidence, and the share
            of ``b``'s files with boxes. Coarse rows count only matches that are not exact. A file
            present in three splits is counted once per split pair.
        within_split: Per split and level: files that duplicate another file of the same split
            (every copy beyond the first), and the share of the split's files with boxes.
            Coarse rows include exact copies (a coarse group contains its exact members).
        name_matches: File keys (relative path without extension) present in several splits.
        issues: Summary issues for reports.
    """

    groups: pd.DataFrame
    pairs: pd.DataFrame
    within_split: pd.DataFrame
    name_matches: pd.DataFrame
    issues: list[Issue] = field(default_factory=list)


def file_signatures(dataset: Dataset, decimals: int, mode: str = "round") -> pd.Series:
    """Order-independent content signature per label file with at least one box.

    Args:
        dataset: Loaded dataset.
        decimals: Quantization of coordinates before hashing.
        mode: ``"round"`` or ``"floor"`` (grid shifted by half a cell).

    Returns:
        Series indexed by ``file_id`` with ``"<n_boxes>:<sum_hash>"`` strings.
    """
    boxes = dataset.boxes
    if boxes.empty:
        return pd.Series(dtype="string", name="signature", index=pd.Index([], dtype="int32", name="file_id"))
    rounded = pd.DataFrame({"class_id": boxes["class_id"].to_numpy()})
    scale = 10.0 ** decimals
    quantize = np.floor if mode == "floor" else np.round
    for column in _COORDS:
        # Clip first: absurd (invalid) values must not overflow int64.
        values = np.clip(boxes[column].to_numpy(), -_COORD_CLIP, _COORD_CLIP)
        rounded[column] = quantize(values * scale).astype(np.int64)
    row_hash = pd.util.hash_pandas_object(rounded, index=False).to_numpy(dtype=np.uint64)
    file_ids = boxes["file_id"].to_numpy()
    order = np.argsort(file_ids, kind="stable")
    sorted_ids = file_ids[order]
    uniq, starts, counts = np.unique(sorted_ids, return_index=True, return_counts=True)
    with np.errstate(over="ignore"):
        sums = np.add.reduceat(row_hash[order], starts, dtype=np.uint64)  # wraps mod 2**64
    signature = [f"{n}:{s}" for n, s in zip(counts.tolist(), sums.tolist())]
    return pd.Series(signature, index=pd.Index(uniq, name="file_id"), dtype="string", name="signature")


def _coarse_keys(dataset: Dataset, decimals: int) -> pd.Series:
    """Connected components of files linked by a round- or floor-grid signature."""
    by_round = file_signatures(dataset, decimals, "round")
    by_floor = file_signatures(dataset, decimals, "floor")
    if by_round.empty:
        return by_round
    n_files = len(by_round)
    round_codes = pd.factorize(by_round)[0]
    floor_codes = pd.factorize(by_floor.reindex(by_round.index))[0]
    n_round = round_codes.max() + 1
    nodes = n_files + n_round + floor_codes.max() + 1
    rows = np.concatenate([np.arange(n_files), np.arange(n_files)])
    cols = np.concatenate([n_files + round_codes, n_files + n_round + floor_codes])
    from scipy import sparse  # noqa: PLC0415 - loaded on first use, see core/preload.py
    from scipy.sparse.csgraph import connected_components  # noqa: PLC0415 - loaded on first use, see core/preload.py

    graph = sparse.coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(nodes, nodes))
    _, labels = connected_components(graph, directed=False)
    return pd.Series(labels[:n_files].astype(str), index=by_round.index, dtype="string", name="signature")


def _groups(dataset: Dataset, signatures: pd.Series, level: str, min_boxes: int) -> pd.DataFrame:
    """Files sharing a key (signature or component) with at least one other file."""
    files = dataset.files.set_index("file_id")
    frame = pd.DataFrame({"signature": signatures})
    frame["split"] = files.loc[frame.index, "split"].astype(str).to_numpy()
    frame["file"] = files.loc[frame.index, "file"].astype(str).to_numpy()
    frame["n_boxes"] = files.loc[frame.index, "n_boxes"].to_numpy()
    sizes = frame.groupby("signature")["split"].transform("size")
    frame = frame[sizes > 1].copy()
    if frame.empty:
        empty = frame.assign(level=level, group_id=0, cross_split=False, high_confidence=False).reset_index()
        return empty.astype({"split": "string", "file": "string", "level": "string"})
    frame["group_id"] = frame.groupby("signature", sort=True).ngroup()
    frame["cross_split"] = frame.groupby("signature")["split"].transform("nunique") > 1
    frame["high_confidence"] = frame["n_boxes"] >= min_boxes
    frame["level"] = level
    return frame.reset_index()


def _new_coarse_groups(coarse: pd.DataFrame, exact: pd.DataFrame) -> pd.DataFrame:
    """Coarse groups that are not just a repetition of a single exact group (whole groups kept)."""
    if coarse.empty:
        return coarse
    exact_of = coarse["file_id"].map(dict(zip(exact["file_id"], exact["group_id"])))
    same_exact = exact_of.groupby(coarse["group_id"]).agg(lambda g: g.notna().all() and g.nunique() == 1)
    redundant = same_exact[same_exact].index
    return coarse[~coarse["group_id"].isin(redundant)]


def _pair_table(groups: pd.DataFrame, nonempty: pd.Series, splits: list[str]) -> pd.DataFrame:
    """Files of split ``b`` whose signature also occurs in split ``a`` (``a`` before ``b``).

    Coarse counts exclude files already counted as exact matches for the same split pair, so
    the two levels add up instead of overlapping.
    """
    rows = []
    exact_hits: dict[tuple[str, str], set[int]] = {}
    for level in LEVELS:
        level_groups = groups[groups["level"] == level]
        by_split = {s: level_groups[level_groups["split"] == s] for s in splits}
        for i, a in enumerate(splits):
            signatures_a = set(by_split[a]["signature"])
            for b in splits[i + 1:]:
                hit = by_split[b][by_split[b]["signature"].isin(signatures_a)]
                if level == "exact":
                    exact_hits[(a, b)] = set(hit["file_id"].tolist())
                else:
                    hit = hit[~hit["file_id"].isin(exact_hits.get((a, b), set()))]
                total = int(nonempty.get(b, 0))
                rows.append({"level": level, "a": a, "b": b, "files": len(hit),
                             "high_confidence": int(hit["high_confidence"].sum()),
                             "b_pct": percent(len(hit), total)})
    return pd.DataFrame(rows, columns=list(PAIR_SCHEMA)).astype(PAIR_SCHEMA) if rows else empty_frame(PAIR_SCHEMA)


def _within_table(groups: pd.DataFrame, nonempty: pd.Series, splits: list[str]) -> pd.DataFrame:
    """Extra copies inside each split (a group of k files in one split contributes k - 1)."""
    rows = []
    for level in LEVELS:
        level_groups = groups[groups["level"] == level]
        for split in splits:
            in_split = level_groups[level_groups["split"] == split]
            per_signature = in_split.groupby("signature").size()
            extra = int((per_signature[per_signature > 1] - 1).sum())
            total = int(nonempty.get(split, 0))
            rows.append({"level": level, "split": split, "duplicates": extra,
                         "duplicates_pct": percent(extra, total)})
    return pd.DataFrame(rows, columns=list(WITHIN_SCHEMA)).astype(WITHIN_SCHEMA) if rows else empty_frame(WITHIN_SCHEMA)


def _name_matches(dataset: Dataset) -> pd.DataFrame:
    """Keys (relative path without extension) present in more than one split."""
    files = dataset.files[["key", "split"]].astype({"split": str})
    splits_per_key = files.groupby("key")["split"].agg(lambda s: sorted(set(s), key=SPLIT_ORDER.index))
    multi = splits_per_key[splits_per_key.map(len) > 1]
    return pd.DataFrame({"key": multi.index.astype(str), "splits": [", ".join(v) for v in multi]}).astype(NAME_SCHEMA)


def _issues(pairs: pd.DataFrame, within: pd.DataFrame, names: pd.DataFrame, coarse_decimals: int) -> list[Issue]:
    """Summary issues: exact cross-split leakage is an error, coarse matches and copies are warnings."""
    issues: list[Issue] = []
    for row in pairs[pairs["files"] > 0].itertuples():
        code = "leakage_exact" if row.level == "exact" else "leakage_coarse"
        # Exact leakage is an error only when at least one match is high-confidence.
        severity = Severity.ERROR if row.level == "exact" and row.high_confidence > 0 else Severity.WARNING
        issues.append(Issue(code, severity, split=row.b,
                            params={"a": row.a, "b": row.b, "count": row.files, "high": row.high_confidence,
                                    "percent": row.b_pct, "decimals": coarse_decimals}))
    for row in within[(within["duplicates"] > 0) & (within["level"] == "exact")].itertuples():
        issues.append(Issue("duplicate_label_files", Severity.WARNING, split=row.split,
                            params={"count": row.duplicates, "percent": row.duplicates_pct}))
    if not names.empty:
        issues.append(Issue("same_name_across_splits", Severity.WARNING, params={"count": len(names)}))
    return issues


def analyze_leakage(dataset: Dataset, options: LeakageOptions | None = None) -> LeakageResult:
    """Find identical (and near-identical) label files across and within splits.

    All parsed boxes are used (validity does not matter: a broken copy is still a copy).

    Args:
        dataset: Loaded dataset (not modified).
        options: Rounding and confidence settings; defaults if omitted.

    Returns:
        Duplicate groups, per-split-pair leakage counts, within-split duplicates and name matches.
    """
    options = options or LeakageOptions()
    splits = list(dataset.splits)
    exact = _groups(dataset, file_signatures(dataset, options.exact_decimals), "exact",
                    options.min_boxes_high_confidence)
    coarse = _groups(dataset, _coarse_keys(dataset, options.coarse_decimals), "coarse",
                     options.min_boxes_high_confidence)
    with_boxes = dataset.files[dataset.files["n_boxes"] > 0]
    nonempty = with_boxes.groupby(with_boxes["split"].astype(str)).size()
    groups = pd.concat([exact, coarse], ignore_index=True)
    pairs = _pair_table(groups, nonempty, splits)
    within = _within_table(groups, nonempty, splits)
    groups = pd.concat([exact, _new_coarse_groups(coarse, exact)], ignore_index=True)
    names = _name_matches(dataset) if options.check_names else empty_frame(NAME_SCHEMA)
    columns = ["level", "group_id", "cross_split", "split", "file_id", "file", "n_boxes", "high_confidence"]
    return LeakageResult(groups=groups.reindex(columns=columns), pairs=pairs, within_split=within,
                         name_matches=names, issues=_issues(pairs, within, names, options.coarse_decimals))
