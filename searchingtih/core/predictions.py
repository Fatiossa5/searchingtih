"""Label-error hunting from saved model predictions (images are never opened).

Users run their trained detector with Ultralytics ``save_txt=True save_conf=True`` and get one
``.txt`` per image with lines ``class x_center y_center width height confidence`` (normalized,
same stem as the label file). Comparing these predictions with the ground-truth boxes of
:attr:`Dataset.boxes` points at likely annotation mistakes (the idea of Cleanlab ObjectLab /
FiftyOne "mistakenness", computed purely from label files):

* ``missed_label`` — a confident prediction that matches no ground-truth box: an object the
  annotator probably forgot.
* ``wrong_class`` — a confident prediction overlaps a ground-truth box (IoU ≥ ``match_iou``) of
  another class, and neither the prediction nor any other confident prediction of the box's own
  class matches that box: the box probably has the wrong class.
* ``poor_location`` — a confident prediction overlaps a same-class box only weakly
  (``low_iou`` ≤ IoU < ``match_iou``) and no confident same-class prediction matches the box
  well: the box is probably drawn badly.
* ``spurious_label`` — a ground-truth box that no prediction (any class, any confidence)
  overlaps with IoU ≥ ``low_iou``, in a file that has predictions: possibly an extra or wrong
  box. Absence of evidence is weak evidence, so these scores are damped by ``spurious_weight``.

Label files without a prediction file are counted separately and never reported as spurious:
Ultralytics writes no file for an image without detections, so a missing file cannot be told
apart from an image that was not predicted at all.

Scores (0–1, higher = more likely a mistake): ``missed_label`` and ``wrong_class`` use the
prediction confidence, ``poor_location`` uses ``confidence · (1 − IoU)``, ``spurious_label``
uses ``(1 − best IoU) · spurious_weight``.

Matching is done per file (pairs of predictions and ground-truth boxes of the same image only),
fully vectorized and chunked, so cost grows with Σ predictions·boxes per file, never globally.
"""

from __future__ import annotations

import math
import os
from contextlib import closing
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from searchingtih.core.boxmath import paired_iou
from searchingtih.core.discovery import (
    LABEL_EXTENSIONS,
    NON_LABEL_FILES,
    SPLIT_ALIASES,
    rel_posix,
    walk_files,
)
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.models import COORD_COLUMNS, SPLIT_DTYPE, Dataset, empty_frame
from searchingtih.core.options import LoadOptions, _check_float, _check_int
from searchingtih.core.progress import CancelCheck, check_cancel
from searchingtih.core.textio import DecodedText, read_text_or_issue

#: Finding kinds in display order.
KINDS: tuple[str, ...] = ("missed_label", "wrong_class", "poor_location", "spurious_label")
KIND_DTYPE = pd.CategoricalDtype(categories=list(KINDS), ordered=True)

#: Schema of :attr:`PredictionCheckResult.findings` (one row per suspected label mistake).
#: ``line``/``class_id`` refer to the ground-truth box (``-1`` for ``missed_label``),
#: ``pred_class_id``/``confidence`` to the prediction (``-1``/NaN for ``spurious_label``).
#: Coordinates are those of the box to look at: the prediction for ``missed_label``, otherwise
#: the ground-truth box.
PREDICTION_FINDING_SCHEMA: dict[str, object] = {
    "kind": KIND_DTYPE,
    "split": SPLIT_DTYPE,
    "file": "string",
    "line": "int32",
    "class_id": "int64",
    "pred_class_id": "int64",
    "confidence": "float64",
    "iou": "float64",
    "score": "float64",
    "x_center": "float64",
    "y_center": "float64",
    "width": "float64",
    "height": "float64",
}
FINDING_COLUMNS: tuple[str, ...] = tuple(PREDICTION_FINDING_SCHEMA)

#: Schema of :attr:`PredictionCheckResult.summary`: findings per kind and class. ``class_id`` is
#: the ground-truth class, or the predicted class for ``missed_label``.
PREDICTION_SUMMARY_SCHEMA: dict[str, object] = {"kind": KIND_DTYPE, "class_id": "int64", "n": "int64"}

#: Values per prediction line (``class x y w h confidence``) and without confidence.
VALUES_WITH_CONFIDENCE = 6
VALUES_WITHOUT_CONFIDENCE = 5
#: Upper bound of prediction × box pairs evaluated at once (memory stays flat; performance only).
_MAX_PAIRS_PER_CHUNK = 2_000_000
#: Files read ahead by the reader threads at most (bounds memory; performance only).
_READ_WINDOW = 512
#: Number of example file names placed in summary issues.
_MAX_EXAMPLES = 5
_COORDS = list(COORD_COLUMNS)
#: Split folder aliases → canonical split, for prediction folders that mirror the split layout.
_ALIAS_TO_SPLIT: dict[str, str] = {alias: split for split, aliases in SPLIT_ALIASES.items() for alias in aliases}


@dataclass(frozen=True)
class PredictionOptions:
    """Settings of :func:`check_predictions`.

    Attributes:
        min_confidence: Predictions below this confidence never produce ``missed_label``,
            ``wrong_class`` or ``poor_location`` findings (they still count as evidence against
            ``spurious_label``). Range ``[0, 1]``.
        match_iou: IoU from which a prediction and a ground-truth box describe the same object.
            Range ``(0, 1]``.
        low_iou: Lower IoU bound of a *poor location* match, and the overlap a prediction needs
            to count as evidence for a ground-truth box. Range ``(0, match_iou]``.
        spurious_weight: ``spurious_label`` scores are ``(1 − best IoU) · spurious_weight``, so
            these weaker findings sort below confident ones. Range ``(0, 1]``.
        max_file_bytes: Prediction files larger than this are skipped and reported (same idea and
            default as :attr:`LoadOptions.max_label_file_bytes`).
        max_dir_depth: Maximum folder nesting below the predictions folder.
        read_workers: Threads used to read prediction files (I/O bound, like
            :attr:`LoadOptions.read_workers`).
        max_class_id: Lines with a larger class id are malformed (:attr:`LoadOptions.max_class_id`).
    """

    min_confidence: float = 0.5
    match_iou: float = 0.5
    low_iou: float = 0.1
    spurious_weight: float = 0.5
    max_file_bytes: int = LoadOptions.max_label_file_bytes
    max_dir_depth: int = LoadOptions.max_dir_depth
    read_workers: int = LoadOptions.read_workers
    max_class_id: int = LoadOptions.max_class_id

    def __post_init__(self) -> None:
        _check_float(self, "min_confidence", 0.0, 1.0)
        _check_float(self, "match_iou", 0.0, 1.0, min_inclusive=False)
        _check_float(self, "low_iou", 0.0, float(self.match_iou), min_inclusive=False)
        _check_float(self, "spurious_weight", 0.0, 1.0, min_inclusive=False)
        _check_int(self, "max_file_bytes", 1, 1 << 30)
        _check_int(self, "max_dir_depth", 0, 64)
        _check_int(self, "read_workers", 1, 64)
        _check_int(self, "max_class_id", 1, 1_000_000)


@dataclass(frozen=True)
class PredictionCheckResult:
    """Outcome of :func:`check_predictions`.

    Attributes:
        findings: Suspected label mistakes, schema :data:`PREDICTION_FINDING_SCHEMA`, sorted by
            ``score`` (descending).
        summary: Findings per kind and class, schema :data:`PREDICTION_SUMMARY_SCHEMA`.
        n_prediction_files: Prediction ``.txt`` files found.
        n_matched_files: Prediction files assigned to a label file and read successfully.
        unmatched_prediction_files: Prediction files (relative to the predictions folder) whose
            name matches no label file.
        files_without_predictions: Label files with ground-truth boxes but no prediction file.
        n_predictions: Parsed prediction lines in matched files (any confidence).
        n_bad_lines: Prediction lines that could not be parsed.
        issues: Summary findings (missing / unreadable / unmatched / ambiguous files, bad lines).
            File paths in these issues are relative to the predictions folder.
    """

    findings: pd.DataFrame
    summary: pd.DataFrame
    n_prediction_files: int
    n_matched_files: int
    unmatched_prediction_files: tuple[str, ...]
    files_without_predictions: int
    n_predictions: int = 0
    n_bad_lines: int = 0
    issues: list[Issue] = field(default_factory=list)

    def counts_by_kind(self) -> dict[str, int]:
        """Number of findings per kind (every kind present, zero included)."""
        counts = self.findings["kind"].value_counts()
        return {kind: int(counts.get(kind, 0)) for kind in KINDS}


@dataclass
class _Predictions:
    """Parsed predictions of all matched files, stored column-wise."""

    file_ids: list[int] = field(default_factory=list)
    class_ids: list[int] = field(default_factory=list)
    coords: list[tuple[float, float, float, float]] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    n_bad_lines: int = 0
    n_no_confidence: int = 0
    first_bad: tuple[str, int] | None = None   # (prediction file, line) of the first bad line


def _resolve_dir(path: Path) -> Path:
    """Resolve the predictions folder (errors reuse the dataset-folder error keys)."""
    text = str(path).strip().strip("\"'").strip()
    if not text:
        raise SearchingtihError("dataset_not_found", path=str(path))
    folder = Path(text).expanduser()
    if not folder.exists():
        raise SearchingtihError("dataset_not_found", path=str(folder))
    if not folder.is_dir():
        raise SearchingtihError("not_a_directory", path=str(folder))
    try:
        return folder.resolve(strict=True)
    except OSError as exc:
        raise SearchingtihError("permission_denied", path=str(folder)) from exc


def _normalize(key: str) -> str:
    """Case-fold keys on case-insensitive file systems (Windows), like the loader does."""
    return key.casefold() if os.name == "nt" else key


def _parse_line(text: str, max_class_id: int) -> tuple[int, tuple[float, float, float, float], float] | int | None:
    """Parse one prediction line.

    Returns:
        ``(class_id, (x, y, w, h), confidence)``; :data:`VALUES_WITHOUT_CONFIDENCE` for an
        otherwise valid line without confidence (``save_conf`` was off); ``None`` if malformed.
    """
    tokens = text.split()
    if len(tokens) not in (VALUES_WITH_CONFIDENCE, VALUES_WITHOUT_CONFIDENCE):
        return None
    try:
        number = float(tokens[0])
        values = [float(token) for token in tokens[1:]]
    except ValueError:
        return None
    if not (number.is_integer() and 0 <= number <= max_class_id):   # inf/nan are not integers
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    x, y, w, h = values[:4]
    if w <= 0 or h <= 0:
        return None
    if len(values) == VALUES_WITHOUT_CONFIDENCE - 1:
        return VALUES_WITHOUT_CONFIDENCE
    confidence = values[4]
    if not 0.0 <= confidence <= 1.0:
        return None
    return int(number), (x, y, w, h), confidence


def _parse_file(text: str, file_id: int, rel: str, sink: _Predictions, max_class_id: int) -> None:
    """Append the predictions of one file to ``sink``; count malformed lines."""
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        parsed = _parse_line(stripped, max_class_id)
        if parsed is None:
            sink.n_bad_lines += 1
            if sink.first_bad is None:
                sink.first_bad = (rel, line_no)
            continue
        if isinstance(parsed, int):
            sink.n_no_confidence += 1
            continue
        class_id, coords, confidence = parsed
        sink.file_ids.append(file_id)
        sink.class_ids.append(class_id)
        sink.coords.append(coords)
        sink.confidences.append(confidence)


def _read_all(paths: list[Path], rels: list[str], max_bytes: int, workers: int
              ) -> Iterator[DecodedText | Issue]:
    """Read files with a bounded thread pool, yielding results in input order.

    Reading is I/O bound and slow on first access (antivirus scanning), so threads help; at most
    :data:`_READ_WINDOW` files are in flight.
    """
    def read(index: int) -> DecodedText | Issue:
        return read_text_or_issue(paths[index], max_bytes, None, rels[index])

    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="searchingtih-predictions")
    try:
        for begin in range(0, len(paths), _READ_WINDOW):
            yield from executor.map(read, range(begin, min(begin + _READ_WINDOW, len(paths))))
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _split_hint(parts: list[str]) -> str | None:
    """Canonical split named by a folder of a prediction path (``train/…``, ``labels/val/…``)."""
    for part in parts:
        split = _ALIAS_TO_SPLIT.get(part.lower())
        if split is not None:
            return split
    return None


def _assign_files(dataset: Dataset, pred_keys: list[str]
                  ) -> tuple[dict[int, int], list[int], list[int]]:
    """Map prediction files to label files.

    Matching is by file stem; when a stem occurs in several label files (e.g. the same name in
    two splits), the prediction path must end with the label key and/or name the split in a
    folder (``preds/valid/a.txt``) to pick exactly one. A label file receives at most one
    prediction file (the first in sorted order).

    Args:
        dataset: Loaded dataset.
        pred_keys: Prediction paths relative to the predictions folder, without extension.

    Returns:
        ``(pred_index → dataset file_id, unmatched pred indices, ambiguous pred indices)``.
    """
    files = dataset.files
    by_stem: dict[str, list[tuple[int, list[str], str]]] = {}
    for file_id, key, split in zip(files["file_id"].to_numpy(), files["key"].astype(str), files["split"].astype(str)):
        parts = _normalize(key).split("/")
        by_stem.setdefault(parts[-1], []).append((int(file_id), parts, split))
    assigned: dict[int, int] = {}
    taken: set[int] = set()
    unmatched: list[int] = []
    ambiguous: list[int] = []
    for index, pred_key in enumerate(pred_keys):
        parts = _normalize(pred_key).split("/")
        candidates = by_stem.get(parts[-1], [])
        if not candidates:
            unmatched.append(index)
            continue
        if len(candidates) > 1:
            suffix = [c for c in candidates if len(c[1]) <= len(parts) and parts[-len(c[1]):] == c[1]]
            candidates = suffix or candidates
            hint = _split_hint(parts[:-1])
            if hint is not None and len(candidates) > 1:
                candidates = [c for c in candidates if c[2] == hint] or candidates
        if len(candidates) != 1 or candidates[0][0] in taken:
            ambiguous.append(index)
            continue
        assigned[index] = candidates[0][0]
        taken.add(candidates[0][0])
    return assigned, unmatched, ambiguous


def _segment_max(values: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximum and position of the first maximum of consecutive non-empty segments."""
    starts = np.cumsum(lengths) - lengths
    best = np.maximum.reduceat(values, starts)
    hits = np.flatnonzero(values == np.repeat(best, lengths))
    segment = np.repeat(np.arange(lengths.size), lengths)[hits]
    _, first = np.unique(segment, return_index=True)   # every segment reaches its own maximum
    return best, hits[first]


@dataclass
class _Matching:
    """Per-prediction and per-box matching statistics."""

    best_any: np.ndarray          # best IoU with any box (0 when the file has no boxes)
    best_any_gt: np.ndarray       # position of that box in the box arrays, -1 if none
    best_same: np.ndarray         # best IoU with a same-class box, -1 if none
    best_same_gt: np.ndarray
    gt_best: np.ndarray           # best IoU of each box with any prediction
    gt_confirmed: np.ndarray      # box matched (≥ match_iou) by a confident same-class prediction


def _match(pred_file: np.ndarray, pred_cls: np.ndarray, pred_xywh: np.ndarray, confident: np.ndarray,
           gt_file: np.ndarray, gt_cls: np.ndarray, gt_xywh: np.ndarray, match_iou: float,
           should_cancel: CancelCheck | None) -> _Matching:
    """Compare every prediction with every box of its own file (inputs sorted by file id)."""
    n_pred, n_gt = pred_file.size, gt_file.size
    result = _Matching(np.zeros(n_pred), np.full(n_pred, -1, dtype=np.int64), np.full(n_pred, -1.0),
                       np.full(n_pred, -1, dtype=np.int64), np.zeros(n_gt), np.zeros(n_gt, dtype=bool))
    if n_pred == 0 or n_gt == 0:
        return result
    gt_start = np.searchsorted(gt_file, pred_file, side="left")
    gt_count = np.searchsorted(gt_file, pred_file, side="right") - gt_start
    with_boxes = np.flatnonzero(gt_count > 0)
    cumulative = np.cumsum(gt_count[with_boxes])
    begin = 0
    while begin < with_boxes.size:
        check_cancel(should_cancel)
        offset = cumulative[begin - 1] if begin else 0
        end = max(begin + 1, int(np.searchsorted(cumulative, offset + _MAX_PAIRS_PER_CHUNK, side="right")))
        preds = with_boxes[begin:end]
        lengths = gt_count[preds]
        p_idx = np.repeat(preds, lengths)
        within = np.arange(p_idx.size) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        g_idx = np.repeat(gt_start[preds], lengths) + within
        iou = paired_iou(pred_xywh[p_idx], gt_xywh[g_idx])
        same = pred_cls[p_idx] == gt_cls[g_idx]
        best, arg = _segment_max(iou, lengths)
        result.best_any[preds], result.best_any_gt[preds] = best, g_idx[arg]
        best, arg = _segment_max(np.where(same, iou, -1.0), lengths)
        result.best_same[preds] = best
        result.best_same_gt[preds] = np.where(best >= 0, g_idx[arg], -1)
        np.maximum.at(result.gt_best, g_idx, iou)
        result.gt_confirmed[g_idx[same & (iou >= match_iou) & confident[p_idx]]] = True
        begin = end
    return result


def _frame(kind: str, rows: dict[str, np.ndarray]) -> pd.DataFrame:
    """Finding rows of one kind (``rows`` holds every schema column except ``kind``)."""
    frame = pd.DataFrame({"kind": kind, **rows})
    return frame[list(FINDING_COLUMNS)].astype(PREDICTION_FINDING_SCHEMA)


def _findings(dataset: Dataset, gt_rows: np.ndarray, preds: dict[str, np.ndarray], m: _Matching,
              pred_files_with_lines: np.ndarray, options: PredictionOptions) -> pd.DataFrame:
    """Classify predictions and boxes into findings (see module docstring)."""
    boxes = dataset.boxes
    files = dataset.files
    gt_split = boxes["split"].to_numpy()[gt_rows]
    gt_file = boxes["file"].to_numpy()[gt_rows].astype(str)
    gt_line = boxes["line"].to_numpy()[gt_rows]
    gt_cls = boxes["class_id"].to_numpy()[gt_rows]
    gt_xywh = boxes[_COORDS].to_numpy(dtype=np.float64)[gt_rows]
    conf = preds["confidence"]
    confident = conf >= options.min_confidence
    frames: list[pd.DataFrame] = []

    def gt_finding(kind: str, sel: np.ndarray, gt: np.ndarray, iou: np.ndarray, score: np.ndarray,
                   pred_cls: np.ndarray, confidence: np.ndarray) -> None:
        if not sel.size:
            return
        frame = _frame(kind, {
            "split": gt_split[gt], "file": gt_file[gt], "line": gt_line[gt], "class_id": gt_cls[gt],
            "pred_class_id": pred_cls, "confidence": confidence, "iou": iou, "score": score,
            **{name: gt_xywh[gt, i] for i, name in enumerate(_COORDS)}})
        frame["_gt"] = gt
        # Several predictions on one box: keep the strongest evidence once.
        frame = frame.sort_values("score", ascending=False, kind="stable").drop_duplicates("_gt")
        frames.append(frame.drop(columns="_gt"))

    ok = m.best_same >= options.match_iou
    weak = confident & ~ok & (m.best_any < options.match_iou)
    # A box already matched by a confident prediction of its own class is fine; other predictions
    # on it are duplicate detections, not evidence of a wrong class or a bad box.
    wrong = confident & ~ok & (m.best_any >= options.match_iou)
    wrong[wrong] = ~m.gt_confirmed[m.best_any_gt[wrong]]
    poor = weak & (m.best_same >= options.low_iou)
    poor[poor] = ~m.gt_confirmed[m.best_same_gt[poor]]
    missed = weak & (m.best_same < options.low_iou)

    sel = np.flatnonzero(wrong)
    gt_finding("wrong_class", sel, m.best_any_gt[sel], m.best_any[sel], conf[sel],
               preds["class_id"][sel], conf[sel])
    sel = np.flatnonzero(poor)
    gt_finding("poor_location", sel, m.best_same_gt[sel], m.best_same[sel],
               conf[sel] * (1.0 - m.best_same[sel]), preds["class_id"][sel], conf[sel])

    sel = np.flatnonzero(missed)
    if sel.size:
        file_ids = preds["file_id"][sel]
        frames.append(_frame("missed_label", {
            "split": files["split"].to_numpy()[file_ids], "file": files["file"].astype(str).to_numpy()[file_ids],
            "line": np.full(sel.size, -1), "class_id": np.full(sel.size, -1),
            "pred_class_id": preds["class_id"][sel], "confidence": conf[sel], "iou": m.best_any[sel],
            "score": conf[sel], **{name: preds["xywh"][sel, i] for i, name in enumerate(_COORDS)}}))

    gt_file_ids = boxes["file_id"].to_numpy()[gt_rows]
    sel = np.flatnonzero(np.isin(gt_file_ids, pred_files_with_lines) & (m.gt_best < options.low_iou))
    gt_finding("spurious_label", sel, sel, m.gt_best[sel], (1.0 - m.gt_best[sel]) * options.spurious_weight,
               np.full(sel.size, -1), np.full(sel.size, np.nan))

    if not frames:
        return empty_frame(PREDICTION_FINDING_SCHEMA)
    findings = pd.concat(frames, ignore_index=True).astype(PREDICTION_FINDING_SCHEMA)
    findings = findings.sort_values(["score", "kind", "file", "line"], ascending=[False, True, True, True],
                                    kind="stable")
    return findings.reset_index(drop=True)


def _summary(findings: pd.DataFrame) -> pd.DataFrame:
    """Findings per kind and class (ground-truth class, predicted class for missed labels)."""
    if findings.empty:
        return empty_frame(PREDICTION_SUMMARY_SCHEMA)
    class_id = findings["class_id"].where(findings["class_id"] >= 0, findings["pred_class_id"])
    summary = (pd.DataFrame({"kind": findings["kind"], "class_id": class_id})
               .groupby(["kind", "class_id"], observed=True).size().rename("n").reset_index())
    return summary.astype(PREDICTION_SUMMARY_SCHEMA).sort_values(["kind", "class_id"]).reset_index(drop=True)


def _list_issue(code: str, paths: list[str]) -> Issue:
    """Summary issue naming how many prediction files are affected plus a few examples."""
    return Issue(code, Severity.WARNING, params={"count": len(paths), "examples": ", ".join(paths[:_MAX_EXAMPLES])})


def check_predictions(dataset: Dataset, predictions_dir: Path, options: PredictionOptions | None = None, *,
                      valid_mask: np.ndarray | None = None,
                      should_cancel: CancelCheck | None = None) -> PredictionCheckResult:
    """Find likely label mistakes by comparing saved model predictions with the labels.

    Args:
        dataset: Loaded dataset (any supported format; only ``boxes`` and ``files`` are used).
        predictions_dir: Folder with one prediction ``.txt`` per image (searched recursively;
            symbolic links and junctions are never followed).
        options: Thresholds; defaults to :class:`PredictionOptions`.
        valid_mask: Boolean array aligned with ``dataset.boxes`` (e.g.
            ``ValidationResult.valid_mask``); boxes marked ``False`` are ignored. ``None`` uses
            every box.
        should_cancel: Optional callable; when it returns ``True`` the check stops with
            ``SearchingtihError("cancelled")``.

    Returns:
        Findings, per-kind summary, file matching statistics and issues.

    Raises:
        SearchingtihError: ``dataset_not_found`` / ``not_a_directory`` / ``permission_denied``
            for an unusable predictions folder, ``invalid_option`` for a ``valid_mask`` of the
            wrong shape, ``cancelled`` on cancellation.
    """
    options = options or PredictionOptions()
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask)
        if valid_mask.dtype != bool or valid_mask.shape != (len(dataset.boxes),):
            raise SearchingtihError("invalid_option", name="valid_mask", value=repr(valid_mask.shape))
    folder = _resolve_dir(Path(predictions_dir))
    issues: list[Issue] = []
    paths = [p for p in walk_files(folder, folder, LABEL_EXTENSIONS, issues, options.max_dir_depth)
             if p.name.lower() not in NON_LABEL_FILES]
    rels = [rel_posix(p, folder) for p in paths]
    if not paths:
        issues.append(Issue("predictions_no_files", Severity.WARNING))
    assigned, unmatched, ambiguous = _assign_files(dataset, [rel[: -len(p.suffix)] for rel, p in zip(rels, paths)])

    sink = _Predictions()
    matched_files: list[int] = []
    to_read = list(assigned)
    check_cancel(should_cancel)
    with closing(_read_all([paths[i] for i in to_read], [rels[i] for i in to_read], options.max_file_bytes,
                           options.read_workers)) as reads:
        for index, decoded in zip(to_read, reads):
            check_cancel(should_cancel)
            if isinstance(decoded, Issue):
                issues.append(decoded)
                continue
            _parse_file(decoded.text, assigned[index], rels[index], sink, options.max_class_id)
            matched_files.append(assigned[index])

    if sink.n_bad_lines:
        bad_file, bad_line = sink.first_bad or ("", 0)
        issues.append(Issue("predictions_bad_lines", Severity.WARNING, file=bad_file, line=bad_line,
                            params={"count": sink.n_bad_lines}))
    if sink.n_no_confidence:
        issues.append(Issue("predictions_no_confidence", Severity.WARNING, params={"count": sink.n_no_confidence}))
    unmatched_paths = sorted(rels[i] for i in unmatched)
    if unmatched_paths:
        issues.append(_list_issue("predictions_unmatched_files", unmatched_paths))
    if ambiguous:
        issues.append(_list_issue("predictions_ambiguous_files", sorted(rels[i] for i in ambiguous)))

    # Ground truth of matched files, both sides sorted by file id for per-file pairing.
    boxes = dataset.boxes
    box_file = boxes["file_id"].to_numpy().astype(np.int64)
    usable = valid_mask if valid_mask is not None else np.ones(len(boxes), dtype=bool)
    matched = np.array(sorted(matched_files), dtype=np.int64)
    gt_rows = np.flatnonzero(usable & np.isin(box_file, matched))
    gt_rows = gt_rows[np.argsort(box_file[gt_rows], kind="stable")]
    preds = {
        "file_id": np.asarray(sink.file_ids, dtype=np.int64),
        "class_id": np.asarray(sink.class_ids, dtype=np.int64),
        "xywh": np.asarray(sink.coords, dtype=np.float64).reshape(-1, 4),
        "confidence": np.asarray(sink.confidences, dtype=np.float64),
    }
    order = np.argsort(preds["file_id"], kind="stable")
    preds = {name: values[order] for name, values in preds.items()}
    matching = _match(preds["file_id"], preds["class_id"], preds["xywh"], preds["confidence"] >= options.min_confidence,
                      box_file[gt_rows], boxes["class_id"].to_numpy()[gt_rows],
                      boxes[_COORDS].to_numpy(dtype=np.float64)[gt_rows], options.match_iou, should_cancel)
    findings = _findings(dataset, gt_rows, preds, matching, np.unique(preds["file_id"]), options)

    labelled = np.unique(box_file[usable])
    without = int(np.setdiff1d(labelled, matched, assume_unique=True).size)
    if without and paths:
        issues.append(Issue("predictions_files_without_predictions", Severity.INFO, params={"count": without}))
    return PredictionCheckResult(
        findings=findings, summary=_summary(findings), n_prediction_files=len(paths),
        n_matched_files=len(matched_files), unmatched_prediction_files=tuple(unmatched_paths),
        files_without_predictions=without, n_predictions=int(preds["file_id"].size),
        n_bad_lines=sink.n_bad_lines, issues=issues)
