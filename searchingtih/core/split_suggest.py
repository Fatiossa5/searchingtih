"""Leakage-safe, class-balanced train/val/test split suggestion (label files only).

Every label file (≈ image) gets a suggested split such that:

1. **No leakage:** files that are linked — members of one duplicate group of
   :func:`~searchingtih.core.leakage.analyze_leakage` (every level: exact and coarse) or files
   sharing the same key (relative path without extension) — form one *group* (connected
   components over all links) and a group is always assigned as a whole.
2. **Sizes:** each split receives its target fraction of the images; integer targets come from
   largest-remainder rounding, so with single-file groups the sizes are exact and in general off
   by less than one group.
3. **Class balance:** iterative stratification (Sechidis et al., 2011) adapted to groups. Classes
   are processed rarest first (fewest valid objects still unassigned); each unassigned group that
   contains the class goes to the split with the largest *relative* remaining demand for that
   class (remaining ÷ desired object count), ties by the remaining room in images, then by split
   order. Relative instead of absolute demand puts a class with at least as many groups as there
   are splits into every split (absolute demand would send a three-object class entirely to
   train at 80/10/10). Only splits with room for the whole group are considered while any exist.
   Large groups go first within a class; equal sizes are ordered by a permutation drawn from
   ``seed``, so results are deterministic for a seed.
4. **Background:** groups without valid objects are assigned last, each to the split with the
   most room left; the foreground phase reserves room for them in proportion to the fractions,
   so they are spread proportionally.

Only valid boxes (``validation.valid_mask``) count for balancing. The dataset is never modified;
:func:`write_split_lists` writes image list files and a ``data.yaml`` into a folder that must lie
outside the dataset. Image paths are found by directory listing (names only) — images are never
opened.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import yaml

from searchingtih.core.discovery import IMAGE_EXTENSIONS, walk_files
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.fileio import write_atomic
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.leakage import analyze_leakage
from searchingtih.core.models import SPLIT_DTYPE, SPLIT_ORDER, TRAIN, Dataset, empty_frame, percent
from searchingtih.core.options import _check_float, _check_int

if TYPE_CHECKING:
    from scipy import sparse

    from searchingtih.core.pipeline import AnalysisResult

#: Allowed deviation of ``train_frac + val_frac + test_frac`` from 1.
FRACTION_TOLERANCE = 1e-6
#: List file written per split (Ultralytics accepts ``.txt`` lists of image paths).
LIST_FILE_NAMES: dict[str, str] = {"train": "train.txt", "valid": "val.txt", "test": "test.txt"}
#: ``data.yaml`` key per split.
YAML_SPLIT_KEYS: dict[str, str] = {"train": "train", "valid": "val", "test": "test"}
DATA_YAML_NAME = "data.yaml"
#: Key of the ``data.yaml`` path in the mapping returned by :func:`write_split_lists`.
DATA_YAML_KEY = "data"

#: One row per label file, in ``file_id`` order. ``n_boxes`` counts valid boxes (used for balancing).
ASSIGNMENT_SCHEMA: dict[str, object] = {
    "file_id": "int32",
    "current_split": SPLIT_DTYPE,
    "suggested_split": SPLIT_DTYPE,
    "group_id": "int64",
    "n_boxes": "int32",
}
#: Per class (index ``class_id``): valid objects per suggested split and each split's share of
#: the class's objects (0–100).
CLASS_DISTRIBUTION_SCHEMA: dict[str, object] = {
    **{f"n_{split}": "int64" for split in SPLIT_ORDER},
    "n_total": "int64",
    **{f"{split}_pct": "float64" for split in SPLIT_ORDER},
}
#: Per split (index: every name of :data:`SPLIT_ORDER`): suggested images, their share and the target share.
SPLIT_SIZE_SCHEMA: dict[str, object] = {"n_images": "int64", "images_pct": "float64", "target_pct": "float64"}


@dataclass(frozen=True)
class SplitOptions:
    """Target fractions and seed of :func:`suggest_split`.

    Attributes:
        train_frac: Share of images for training, in ``(0, 1]``.
        val_frac: Share for validation, in ``(0, 1]``.
        test_frac: Share for testing, in ``[0, 1]``; ``0`` → only train/val.
        seed: Seed for the order of equally sized groups.
    """

    train_frac: float = 0.8
    val_frac: float = 0.1
    test_frac: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        _check_float(self, "train_frac", 0.0, 1.0, min_inclusive=False)
        _check_float(self, "val_frac", 0.0, 1.0, min_inclusive=False)
        _check_float(self, "test_frac", 0.0, 1.0)
        _check_int(self, "seed", 0, 2**32 - 1)
        total = self.train_frac + self.val_frac + self.test_frac
        if abs(total - 1.0) > FRACTION_TOLERANCE:
            raise SearchingtihError("invalid_option", name="train_frac + val_frac + test_frac", value=repr(total))

    @property
    def fractions(self) -> dict[str, float]:
        """Target fraction per canonical split name, in :data:`SPLIT_ORDER`."""
        return dict(zip(SPLIT_ORDER, (float(self.train_frac), float(self.val_frac), float(self.test_frac))))


@dataclass(frozen=True)
class SplitQuality:
    """Current versus suggested split.

    Attributes:
        max_share_diff_pp_current: Largest absolute difference, in percentage points, between a
            class's share of the objects in an evaluation split and its share in train (current
            splits). ``nan`` if train or every evaluation split has no valid objects.
        max_share_diff_pp_suggested: The same for the suggested splits.
        n_cross_split_groups_current: Linked groups (two or more files) spread over several splits now.
        n_cross_split_groups_suggested: …after the suggestion (always ``0``).
    """

    max_share_diff_pp_current: float
    max_share_diff_pp_suggested: float
    n_cross_split_groups_current: int
    n_cross_split_groups_suggested: int


@dataclass(frozen=True)
class SplitSuggestion:
    """Outcome of :func:`suggest_split`.

    Attributes:
        assignment: One row per label file, schema :data:`ASSIGNMENT_SCHEMA`.
        class_distribution: Per class, schema :data:`CLASS_DISTRIBUTION_SCHEMA`.
        split_sizes: Per split, schema :data:`SPLIT_SIZE_SCHEMA`.
        quality: Balance and leakage metrics, current versus suggested.
        n_moved: Files whose suggested split differs from the current one.
        options: Settings used.
        issues: Findings (empty target splits, linked files kept together).
    """

    assignment: pd.DataFrame
    class_distribution: pd.DataFrame
    split_sizes: pd.DataFrame
    quality: SplitQuality
    n_moved: int
    options: SplitOptions
    issues: list[Issue] = field(default_factory=list)


def _class_matrix(dataset: Dataset, valid_mask: np.ndarray) -> sparse.csr_matrix:
    """Valid objects per (file, class) as a sparse ``n_files × n_classes`` int64 matrix."""
    boxes = dataset.boxes.loc[np.asarray(valid_mask, dtype=bool)]
    class_ids = boxes["class_id"].to_numpy(dtype=np.int64)
    file_ids = boxes["file_id"].to_numpy(dtype=np.int64)
    keep = class_ids >= 0
    class_ids, file_ids = class_ids[keep], file_ids[keep]
    n_classes = max(dataset.num_classes, int(class_ids.max()) + 1 if class_ids.size else 0)
    data = np.ones(class_ids.size, dtype=np.int64)
    from scipy import sparse  # noqa: PLC0415 - loaded on first use, see core/preload.py

    matrix = sparse.coo_matrix((data, (file_ids, class_ids)), shape=(len(dataset.files), n_classes))
    return matrix.tocsr()   # duplicates are summed


def _link_groups(files: pd.DataFrame, duplicate_groups: pd.DataFrame) -> np.ndarray:
    """Group id per file: connected components of duplicate-group and same-key links.

    Group ids are numbered in order of the first file of each group (deterministic).
    """
    n_files = len(files)
    if n_files == 0:
        return np.zeros(0, dtype=np.int64)
    dup_file = duplicate_groups["file_id"].to_numpy(dtype=np.int64)
    dup_code = pd.factorize(pd.MultiIndex.from_arrays(
        [duplicate_groups["level"].astype(str), duplicate_groups["group_id"]]))[0] if len(dup_file) else dup_file
    n_dup = int(dup_code.max()) + 1 if len(dup_code) else 0
    key_code = pd.factorize(files["key"].astype(str))[0]
    rows = np.concatenate([dup_file, np.arange(n_files)])
    cols = np.concatenate([n_files + dup_code, n_files + n_dup + key_code])
    nodes = n_files + n_dup + int(key_code.max()) + 1
    from scipy import sparse  # noqa: PLC0415 - loaded on first use, see core/preload.py
    from scipy.sparse.csgraph import connected_components  # noqa: PLC0415 - loaded on first use, see core/preload.py

    graph = sparse.coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(nodes, nodes))
    _, labels = connected_components(graph, directed=False)
    return pd.factorize(labels[:n_files])[0].astype(np.int64)


def _apportion(fractions: np.ndarray, total: int) -> np.ndarray:
    """Integer shares of ``total`` proportional to ``fractions`` (largest remainder, sums to ``total``)."""
    exact = fractions / fractions.sum() * total
    base = np.floor(exact).astype(np.int64)
    order = np.argsort(-(exact - base), kind="stable")
    base[order[:total - int(base.sum())]] += 1
    return base


def _pick(room: np.ndarray, size: int, preference: list[float] | None = None) -> int:
    """Split index for a group of ``size`` images.

    Only splits with room for the whole group are eligible (else those with any room, else all).
    Highest ``preference`` wins, then most room, then the earlier split.
    """
    n = len(room)
    eligible = ([s for s in range(n) if room[s] >= size] or [s for s in range(n) if room[s] > 0]
                or list(range(n)))
    if preference is None:
        return max(eligible, key=lambda s: (room[s], -s))
    return max(eligible, key=lambda s: (preference[s], room[s], -s))


def _assign_groups(group_counts: sparse.csr_matrix, sizes: np.ndarray, fractions: np.ndarray,
                   seed: int) -> np.ndarray:
    """Split index per group (see module docstring for the algorithm).

    Args:
        group_counts: Valid objects per (group, class).
        sizes: Images per group.
        fractions: Target fraction per used split (all > 0).
        seed: Seed of the order among equally sized groups.

    Returns:
        Index into ``fractions`` per group.
    """
    n_groups = len(sizes)
    assigned = np.full(n_groups, -1, dtype=np.int64)
    if n_groups == 0:
        return assigned
    rank = np.random.default_rng(seed).permutation(n_groups)
    priority = np.empty(n_groups, dtype=np.int64)
    priority[np.lexsort((rank, -sizes))] = np.arange(n_groups)   # big groups first, seeded among equals

    background = np.diff(group_counts.indptr) == 0
    targets = _apportion(fractions, int(sizes.sum()))
    foreground_room = targets - _apportion(fractions, int(sizes[background].sum()))
    class_totals = np.asarray(group_counts.sum(axis=0)).ravel().astype(np.int64)
    desired = np.outer(fractions, class_totals).astype(np.float64)
    demand = desired.copy()
    remaining = class_totals.copy()
    by_class = group_counts.tocsc()
    indptr, indices, data = group_counts.indptr, group_counts.indices, group_counts.data
    n_splits = len(fractions)

    while (remaining > 0).any():
        rarest = int(np.argmin(np.where(remaining > 0, remaining, np.iinfo(np.int64).max)))
        candidates = by_class.indices[by_class.indptr[rarest]:by_class.indptr[rarest + 1]]
        candidates = candidates[assigned[candidates] < 0]
        for group in candidates[np.argsort(priority[candidates], kind="stable")]:
            preference = [demand[s, rarest] / desired[s, rarest] for s in range(n_splits)]
            split = _pick(foreground_room, int(sizes[group]), preference)
            assigned[group] = split
            cols, vals = indices[indptr[group]:indptr[group + 1]], data[indptr[group]:indptr[group + 1]]
            demand[split, cols] -= vals
            remaining[cols] -= vals
            foreground_room[split] -= sizes[group]

    room = targets - np.bincount(assigned[assigned >= 0], weights=sizes[assigned >= 0],
                                 minlength=n_splits).astype(np.int64)
    for group in np.flatnonzero(background)[np.argsort(priority[background], kind="stable")]:
        split = _pick(room, int(sizes[group]))
        assigned[group] = split
        room[split] -= sizes[group]
    return assigned


def _split_class_counts(counts: sparse.csr_matrix, split_of_file: np.ndarray) -> dict[str, np.ndarray]:
    """Valid objects per class for each canonical split."""
    result = {}
    for split in SPLIT_ORDER:
        rows = np.flatnonzero(split_of_file == split)
        result[split] = np.asarray(counts[rows].sum(axis=0)).ravel().astype(np.int64)
    return result


def _max_share_diff(per_split: dict[str, np.ndarray]) -> float:
    """Largest |class share in an evaluation split − class share in train| in percentage points."""
    train = per_split[TRAIN]
    if train.sum() == 0:
        return float("nan")
    train_share = 100.0 * train / train.sum()
    diffs = [np.abs(100.0 * c / c.sum() - train_share).max()
             for split, c in per_split.items() if split != TRAIN and c.sum() > 0]
    return float(max(diffs)) if diffs else float("nan")


def _cross_split_groups(group_of: np.ndarray, split_of_file: np.ndarray) -> int:
    """Groups of two or more files whose files lie in more than one split."""
    if group_of.size == 0:
        return 0
    frame = pd.DataFrame({"group": group_of, "split": split_of_file})
    per_group = frame.groupby("group")["split"].agg(["size", "nunique"])
    return int(((per_group["size"] > 1) & (per_group["nunique"] > 1)).sum())


def _class_distribution(per_split: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per-class table of suggested object counts and split shares."""
    n_classes = len(per_split[TRAIN])
    if n_classes == 0:
        return empty_frame(CLASS_DISTRIBUTION_SCHEMA).rename_axis("class_id")
    total = sum(per_split.values())
    columns: dict[str, object] = {f"n_{s}": per_split[s] for s in SPLIT_ORDER}
    columns["n_total"] = total
    for split in SPLIT_ORDER:
        columns[f"{split}_pct"] = [percent(int(a), int(b)) for a, b in zip(per_split[split], total)]
    frame = pd.DataFrame(columns, index=pd.Index(np.arange(n_classes, dtype=np.int64), name="class_id"))
    return frame.astype(CLASS_DISTRIBUTION_SCHEMA)


def suggest_split(result: AnalysisResult, options: SplitOptions | None = None) -> SplitSuggestion:
    """Suggest a leakage-free, class-balanced train/val/test assignment of every label file.

    Args:
        result: A finished analysis (its dataset is not modified). If leakage detection did not
            run, duplicate groups are computed here with ``result.config.leakage``.
        options: Target fractions and seed; defaults (80/10/10, seed 0) if omitted.

    Returns:
        The suggested assignment, distributions, sizes and quality metrics.
    """
    from scipy import sparse  # noqa: PLC0415 - loaded on first use, see core/preload.py

    options = options or SplitOptions()
    dataset = result.dataset
    files = dataset.files
    leakage = result.leakage if result.leakage is not None else analyze_leakage(dataset, result.config.leakage)
    counts = _class_matrix(dataset, result.validation.valid_mask)
    group_of = _link_groups(files, leakage.groups)

    used = [(split, frac) for split, frac in options.fractions.items() if frac > 0]
    names = np.array([split for split, _ in used], dtype=object)
    n_groups = int(group_of.max()) + 1 if group_of.size else 0
    membership = sparse.csr_matrix((np.ones(group_of.size, dtype=np.int64), (group_of, np.arange(group_of.size))),
                                   shape=(n_groups, group_of.size))
    group_counts = (membership @ counts).tocsr()
    group_counts.eliminate_zeros()
    sizes = np.bincount(group_of, minlength=n_groups).astype(np.int64)
    group_split = _assign_groups(group_counts, sizes, np.array([f for _, f in used]), options.seed)

    current = files["split"].astype(str).to_numpy(dtype=object)
    suggested = names[group_split[group_of]] if group_of.size else np.array([], dtype=object)
    n_boxes = np.asarray(counts.sum(axis=1)).ravel()
    assignment = pd.DataFrame({
        "file_id": files["file_id"].to_numpy(),
        "current_split": current,
        "suggested_split": suggested,
        "group_id": group_of,
        "n_boxes": n_boxes,
    }).astype(ASSIGNMENT_SCHEMA) if group_of.size else empty_frame(ASSIGNMENT_SCHEMA)

    current_counts = _split_class_counts(counts, current)
    suggested_counts = _split_class_counts(counts, suggested)
    n_images = {split: int((suggested == split).sum()) for split in SPLIT_ORDER}
    split_sizes = pd.DataFrame(
        {"n_images": [n_images[s] for s in SPLIT_ORDER],
         "images_pct": [percent(n_images[s], len(files)) for s in SPLIT_ORDER],
         "target_pct": [100.0 * options.fractions[s] for s in SPLIT_ORDER]},
        index=pd.Index(list(SPLIT_ORDER), name="split")).astype(SPLIT_SIZE_SCHEMA)
    quality = SplitQuality(
        max_share_diff_pp_current=_max_share_diff(current_counts),
        max_share_diff_pp_suggested=_max_share_diff(suggested_counts),
        n_cross_split_groups_current=_cross_split_groups(group_of, current),
        n_cross_split_groups_suggested=_cross_split_groups(group_of, suggested),
    )

    issues: list[Issue] = []
    linked = sizes[sizes > 1]
    if linked.size:
        issues.append(Issue("split_linked_files", Severity.INFO,
                            params={"groups": int(linked.size), "count": int(linked.sum())}))
    for split, _ in used:
        if len(files) and n_images[split] == 0:
            issues.append(Issue("split_empty", Severity.WARNING, split=split, params={"split": split}))
    return SplitSuggestion(assignment=assignment, class_distribution=_class_distribution(suggested_counts),
                           split_sizes=split_sizes, quality=quality,
                           n_moved=int((current != suggested).sum()) if group_of.size else 0,
                           options=options, issues=issues)


# ------------------------------------------------------------------------------------------ writer

def _fold(key: str) -> str:
    """Case-fold keys on case-insensitive file systems (Windows), as the loader does."""
    return key.casefold() if os.name == "nt" else key


def _is_inside(path: Path, root: Path) -> bool:
    """``True`` if the real ``path`` equals ``root`` or lies below it (case-insensitive on Windows)."""
    real, base = os.path.normcase(os.path.realpath(path)), os.path.normcase(os.path.realpath(root))
    try:
        return os.path.commonpath([real, base]) == base
    except ValueError:   # different drives
        return False


def _listable(path: Path) -> bool:
    """A path can go on its own line of a UTF-8 list file (no line breaks, encodable)."""
    text = str(path)
    if "\n" in text or "\r" in text:
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:   # undecodable Linux name (surrogate escapes)
        return False
    return True


def _image_paths(dataset: Dataset, max_depth: int) -> list[Path | None]:
    """Image path per ``file_id``, found by listing each split's images folder (names only).

    Matching mirrors the loader: by key (relative path without extension), else by bare file name
    when exactly one image has it. Paths that cannot be written as one list line are skipped.

    Raises:
        SearchingtihError: ``split_no_images_dir`` if no split holding label files has an images folder.
    """
    files = dataset.files
    found: list[Path | None] = [None] * len(files)
    with_images = [layout for layout in dataset.splits.values() if layout.images_dir is not None]
    if len(files) and not any((files["split"] == layout.name).any() for layout in with_images):
        raise SearchingtihError("split_no_images_dir", path=str(dataset.root))
    for layout in with_images:
        by_key: dict[str, Path] = {}
        by_name: dict[str, list[Path]] = {}
        for path in walk_files(layout.images_dir, dataset.root, IMAGE_EXTENSIONS, [], max_depth):
            key = path.relative_to(layout.images_dir).with_suffix("").as_posix()
            by_key.setdefault(_fold(key), path)             # sorted listing: first name wins
            by_name.setdefault(_fold(key.rsplit("/", 1)[-1]), []).append(path)
        in_split = files[files["split"] == layout.name]
        for file_id, key in zip(in_split["file_id"].tolist(), in_split["key"].astype(str).tolist()):
            path = by_key.get(_fold(key))
            if path is None:
                candidates = by_name.get(_fold(key.rsplit("/", 1)[-1]), [])
                path = candidates[0] if len(candidates) == 1 else None
            found[file_id] = path if path is not None and _listable(path) else None
    return found


def check_split_output(root: Path, out_dir: Path, *, overwrite: bool = False) -> None:
    """Refuse an output folder :func:`write_split_lists` cannot use, before the dataset is analysed.

    Raises:
        SearchingtihError: ``split_output_inside_dataset`` or ``split_output_exists`` (with ``path``).
    """
    out = Path(os.path.realpath(out_dir.expanduser()))
    if _is_inside(out, root):
        raise SearchingtihError("split_output_inside_dataset", path=str(out))
    data_yaml = out / DATA_YAML_NAME            # the one file that is always written
    if not overwrite and os.path.lexists(data_yaml):
        raise SearchingtihError("split_output_exists", path=str(data_yaml))


def write_split_lists(result: AnalysisResult, suggestion: SplitSuggestion, out_dir: str | Path, *,
                      overwrite: bool = False, issues: list[Issue] | None = None) -> dict[str, Path]:
    """Write ``train.txt`` / ``val.txt`` / ``test.txt`` (absolute image paths) and a ``data.yaml``.

    Only non-empty lists are written; ``data.yaml`` (``path``, list file per split, ``nc``,
    ``names``) references exactly those. Each file is written atomically. The dataset folder is
    never touched.

    Args:
        result: The analysis the suggestion was made for.
        suggestion: Output of :func:`suggest_split` for ``result``.
        out_dir: Output folder outside the dataset (created if missing).
        overwrite: Replace existing output files instead of refusing.
        issues: If given, receives ``split_missing_images`` when some images were not found.

    Returns:
        Written paths keyed by split name (``train``/``valid``/``test``) and :data:`DATA_YAML_KEY`.

    Raises:
        SearchingtihError: ``split_output_inside_dataset``, ``split_no_images_dir``,
            ``split_output_exists`` (with ``path``) or ``write_failed`` (with ``path``).
    """
    dataset = result.dataset
    out = Path(os.path.realpath(Path(out_dir).expanduser()))
    if _is_inside(out, dataset.root):
        raise SearchingtihError("split_output_inside_dataset", path=str(out))
    images = _image_paths(dataset, result.config.load.max_dir_depth)

    lines: dict[str, list[str]] = {split: [] for split in SPLIT_ORDER}
    missing = 0
    assignment = suggestion.assignment
    for file_id, split in zip(assignment["file_id"].tolist(), assignment["suggested_split"].astype(str).tolist()):
        path = images[file_id]
        if path is None:
            missing += 1
        else:
            lines[split].append(str(path))
    targets = {split: out / LIST_FILE_NAMES[split] for split in SPLIT_ORDER if lines[split]}
    targets[DATA_YAML_KEY] = out / DATA_YAML_NAME
    if not overwrite:
        existing = [path for path in targets.values() if os.path.lexists(path)]
        if existing:
            raise SearchingtihError("split_output_exists", path=str(existing[0]))

    data_yaml: dict[str, object] = {"path": str(out)}
    data_yaml.update({YAML_SPLIT_KEYS[split]: LIST_FILE_NAMES[split] for split in SPLIT_ORDER if lines[split]})
    data_yaml["nc"] = dataset.num_classes
    data_yaml["names"] = list(dataset.class_names)
    try:
        out.mkdir(parents=True, exist_ok=True)
        for split in SPLIT_ORDER:
            if lines[split]:
                write_atomic(targets[split], "\n".join(lines[split]) + "\n")
        write_atomic(targets[DATA_YAML_KEY], yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False))
    except OSError as exc:
        raise SearchingtihError("write_failed", path=str(exc.filename or out)) from exc
    if missing and issues is not None:
        issues.append(Issue("split_missing_images", Severity.WARNING,
                            params={"count": missing, "total": len(assignment)}))
    return targets
