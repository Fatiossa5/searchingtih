"""Compare several analysed datasets.

Datasets are reduced to light :class:`DatasetSummary` objects first (no boxes kept), so many can be
compared cheaply. Classes are matched by **name**, never by id: dataset A may use 0 = person while
B uses 0 = car. Names are normalized (Unicode NFKC, case, surrounding spaces, ``_``/``-``/space
runs) and user aliases map synonyms (``pedestrian → person``). Inferred placeholder names
(``class_0`` when no class file exists) are not matched by name and are reported.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

import pandas as pd

from searchingtih.core.class_names import INFERRED_SOURCE
from searchingtih.core.distribution import TOTAL
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.models import TRAIN, empty_frame, percent
from searchingtih.core.options import CompareOptions
from searchingtih.core.stats import homogeneity, shift_level

OVERVIEW_COLUMNS: tuple[str, ...] = ("n_images", "n_boxes", "n_classes", "background_pct",
                                     "boxes_per_image", "small_pct", "bad_lines", "image_width", "image_height")
DIVERGENCE_SCHEMA: dict[str, object] = {"a": "string", "b": "string", "js_distance": "float64",
                                        "cramers_v": "float64", "p_value": "float64", "level": "string",
                                        "n_shared_classes": "int64"}
#: At most this many names are listed in one comparison issue.
MAX_LISTED = 8


def normalize_name(name: str) -> str:
    """Comparison key of a class name: NFKC, case-folded, separators unified, trimmed."""
    text = unicodedata.normalize("NFKC", str(name)).casefold().strip()
    return re.sub(r"[\s_\-]+", " ", text)


@dataclass(frozen=True)
class DatasetSummary:
    """Everything the comparison needs from one :class:`~searchingtih.core.pipeline.AnalysisResult`.

    Attributes:
        key: Unique display label (dataset folder name, suffixed on collision).
        root: Dataset folder.
        class_names: Names indexed by class id.
        inferred_names: ``True`` if names were generated from ids (no class file).
        objects: Valid objects per class id (all splits).
        images: Images containing each class id (all splits).
        overview: Values for :data:`OVERVIEW_COLUMNS`.
        size_pct: Small/medium/large/tiny percentages at the training scale.
        resolution_assumed: ``True`` if the default resolution was assumed.
    """

    key: str
    root: str
    class_names: tuple[str, ...]
    inferred_names: bool
    objects: pd.Series
    images: pd.Series
    overview: dict[str, float]
    size_pct: dict[str, float]
    resolution_assumed: bool

    @classmethod
    def from_result(cls, result, key: str | None = None) -> DatasetSummary:
        """Summarize an ``AnalysisResult`` (no reference to the boxes is kept)."""
        dist, geometry = result.distribution, result.geometry
        summary = dist.split_summary
        files = int(summary["files"].sum())
        buckets = geometry.overall["train_size_buckets"]
        per_image = dist.boxes_per_image
        mean = float(per_image.at[TRAIN, "mean"]) if TRAIN in per_image.index else float("nan")
        overview = {
            "n_images": files, "n_boxes": int(summary["boxes"].sum()), "n_classes": result.dataset.num_classes,
            "background_pct": percent(int(summary["background_files"].sum()), files),
            "boxes_per_image": mean, "small_pct": float(buckets["small_pct"]) if buckets["n"] else 0.0,
            "bad_lines": result.validation.n_bad_lines,
            "image_width": geometry.image_width, "image_height": geometry.image_height,
        }
        size_pct = {k: float(buckets[f"{k}_pct"]) if buckets["n"] else 0.0 for k in ("small", "medium", "large", "tiny")}
        return cls(key or result.dataset.name, str(result.dataset.root), tuple(result.dataset.class_names),
                   result.dataset.classes.source == INFERRED_SOURCE, dist.class_boxes[TOTAL].copy(),
                   dist.class_images[TOTAL].copy(), overview, size_pct, geometry.resolution_assumed)


@dataclass(frozen=True)
class ComparisonResult:
    """Outcome of :func:`compare`.

    Attributes:
        datasets: The compared summaries (keys are unique).
        class_map: Index = canonical class name; one column per dataset key with its class id
            (``<NA>`` if absent); ``match`` = ``name`` | ``alias`` | ``inferred``.
        overview: Index = dataset key, columns :data:`OVERVIEW_COLUMNS`.
        class_objects: Index = canonical name, columns = keys: objects per class.
        class_share: Same in percent of each dataset's objects (columns sum to 100).
        divergence: Pairwise class-distribution comparison, schema :data:`DIVERGENCE_SCHEMA`.
        size_pct: Index = key, columns small/medium/large/tiny (percent, training scale).
        issues: ``compare_*`` findings (missing classes, id mismatches, resolution differences…).
    """

    datasets: tuple[DatasetSummary, ...]
    class_map: pd.DataFrame
    overview: pd.DataFrame
    class_objects: pd.DataFrame
    class_share: pd.DataFrame
    divergence: pd.DataFrame
    size_pct: pd.DataFrame
    issues: list[Issue] = field(default_factory=list)


def _unique_keys(summaries: Sequence[DatasetSummary]) -> list[DatasetSummary]:
    """Suffix repeated keys (``d``, ``d (2)``, …) without ever colliding with an existing key."""
    used: set[str] = set()
    result = []
    for summary in summaries:
        key, n = summary.key, 1
        while key in used:
            n += 1
            key = f"{summary.key} ({n})"
        used.add(key)
        if key != summary.key:
            summary = DatasetSummary(key, *[getattr(summary, f) for f in
                                     ("root", "class_names", "inferred_names", "objects", "images", "overview",
                                      "size_pct", "resolution_assumed")])
        result.append(summary)
    return result


def _resolve_aliases(aliases: dict[str, str]) -> dict[str, str]:
    """Follow alias chains (a→b, b→c ⇒ a→c).

    Raises:
        SearchingtihError: ``invalid_alias`` for a cycle (a→b, b→a).
    """
    resolved = {}
    for start in aliases:
        seen, target = {start}, aliases[start]
        while target in aliases and target != start:
            if target in seen:
                raise SearchingtihError("invalid_alias", value=f"{start}={aliases[start]}")
            seen.add(target)
            target = aliases[target]
        if target == start:
            raise SearchingtihError("invalid_alias", value=f"{start}={aliases[start]}")
        resolved[start] = target
    return resolved


#: Canonical keys are (kind, value) tuples so inferred ids never collide with real names like "#0".
_Key = tuple[str, object]


def _canonical(summary: DatasetSummary, class_id: int, aliases: dict[str, str]) -> tuple[_Key, str]:
    """Canonical key and match type of one class."""
    if summary.inferred_names:
        return ("inferred", class_id), "inferred"
    norm = normalize_name(summary.class_names[class_id])
    return (("name", aliases[norm]), "alias") if norm in aliases else (("name", norm), "name")


def _class_map(summaries: list[DatasetSummary], aliases: dict[str, str],
               targets: dict[str, str]) -> tuple[pd.DataFrame, dict[tuple[str, str], list[int]]]:
    """Canonical-name table and the class ids of each (dataset, row) cell.

    The table shows the first id of a cell; when one dataset has several classes that map to the
    same row (``Car``/``car``, or an alias onto an existing class) all of them are counted.
    """
    rows: dict[_Key, dict[str, object]] = {}
    members: dict[tuple[_Key, str], list[int]] = {}
    display: dict[_Key, str] = {}
    for summary in summaries:
        for class_id, name in enumerate(summary.class_names):
            key, match = _canonical(summary, class_id, aliases)
            row = rows.setdefault(key, {"match": match})
            if match != "name":
                row["match"] = match
            row.setdefault(summary.key, class_id)
            members.setdefault((key, summary.key), []).append(class_id)
            if match == "inferred":
                display.setdefault(key, f"#{class_id}")
            elif match == "alias":
                display[key] = targets.get(key[1], name)     # the user's spelling of the target
            else:
                display.setdefault(key, name)
    # Display names must be unique row labels.
    labels: dict[_Key, str] = {}
    used: set[str] = set()
    for key in rows:
        label, n = display[key], 1
        while label in used:
            n += 1
            label = f"{display[key]} ({n})"
        used.add(label)
        labels[key] = label
    table = pd.DataFrame.from_dict({labels[k]: v for k, v in rows.items()}, orient="index")
    for summary in summaries:
        if summary.key not in table.columns:
            table[summary.key] = pd.NA
        table[summary.key] = table[summary.key].astype("Int64")
    table.index.name = "class"
    cells = {(labels[key], dataset): ids for (key, dataset), ids in members.items()}
    return table[[s.key for s in summaries] + ["match"]], cells


def _per_class(summaries: list[DatasetSummary], class_map: pd.DataFrame,
               cells: dict[tuple[str, str], list[int]]) -> pd.DataFrame:
    """Objects per canonical class (rows) and dataset (columns); 0 where the class is absent."""
    table = pd.DataFrame(0, index=class_map.index, columns=[s.key for s in summaries], dtype="int64")
    for summary in summaries:
        for name in class_map.index:
            ids = cells.get((name, summary.key), [])
            table.at[name, summary.key] = int(sum(int(summary.objects.get(i, 0)) for i in ids))
    return table


def _issues(summaries: list[DatasetSummary], class_map: pd.DataFrame,
            cells: dict[tuple[str, str], list[int]]) -> list[Issue]:
    issues: list[Issue] = []
    for summary in summaries:
        merged = [name for (name, dataset), ids in cells.items() if dataset == summary.key and len(ids) > 1]
        if merged:
            issues.append(Issue("compare_merged_classes", Severity.WARNING,
                                params={"dataset": summary.key, "count": len(merged),
                                        "classes": ", ".join(merged[:MAX_LISTED])}))
    keys = [s.key for s in summaries]
    for summary in summaries:
        if summary.inferred_names:
            issues.append(Issue("compare_inferred_names", Severity.WARNING, params={"dataset": summary.key}))
        missing = [name for name, cid in class_map[summary.key].items() if pd.isna(cid)]
        if missing:
            issues.append(Issue("compare_class_missing", Severity.WARNING,
                                params={"dataset": summary.key, "count": len(missing),
                                        "classes": ", ".join(missing[:MAX_LISTED]) + (" …" if len(missing) > MAX_LISTED else "")}))
    shifted = []
    for name, row in class_map.iterrows():   # same class under different ids
        ids = {int(row[k]) for k in keys if pd.notna(row[k])}
        if len(ids) > 1:
            shifted.append(name)
    if shifted:
        issues.append(Issue("compare_id_mismatch", Severity.WARNING,
                            params={"count": len(shifted), "classes": ", ".join(shifted[:MAX_LISTED])}))
    sizes = {(s.overview["image_width"], s.overview["image_height"]) for s in summaries if not s.resolution_assumed}
    if len(sizes) > 1:
        issues.append(Issue("compare_resolution_differs", Severity.INFO, params={"count": len(sizes)}))
    return issues


def _divergence(objects: pd.DataFrame, options: CompareOptions) -> pd.DataFrame:
    rows = []
    for a, b in combinations(objects.columns, 2):
        shared = int(((objects[a] > 0) & (objects[b] > 0)).sum())
        test = homogeneity(objects[a].to_numpy(), objects[b].to_numpy())
        if test is None:
            continue
        level = shift_level(test.js_distance, options.js_small, options.js_medium, options.js_large)
        rows.append({"a": a, "b": b, "js_distance": test.js_distance, "cramers_v": test.cramers_v,
                     "p_value": test.p_value, "level": level, "n_shared_classes": shared})
    return pd.DataFrame(rows).astype(DIVERGENCE_SCHEMA) if rows else empty_frame(DIVERGENCE_SCHEMA)


def compare(summaries: Sequence[DatasetSummary], options: CompareOptions | None = None) -> ComparisonResult:
    """Compare two or more dataset summaries.

    Raises:
        SearchingtihError: ``compare_need_two`` with fewer than two datasets.
    """
    options = options or CompareOptions()
    if len(summaries) < 2:
        raise SearchingtihError("compare_need_two")
    datasets = _unique_keys(summaries)
    aliases = _resolve_aliases({normalize_name(k): normalize_name(v) for k, v in options.aliases.items()})
    targets = {normalize_name(v): str(v).strip() for v in options.aliases.values()}
    class_map, cells = _class_map(datasets, aliases, targets)
    objects = _per_class(datasets, class_map, cells)
    totals = objects.sum(axis=0).replace(0, 1)
    share = objects.div(totals, axis=1) * 100.0
    overview = pd.DataFrame([s.overview for s in datasets], index=pd.Index([s.key for s in datasets], name="dataset"))
    size_pct = pd.DataFrame([s.size_pct for s in datasets], index=overview.index)
    return ComparisonResult(tuple(datasets), class_map, overview[list(OVERVIEW_COLUMNS)], objects, share,
                            _divergence(objects, options), size_pct, _issues(datasets, class_map, cells))
