"""Machine-readable exports of an analysis: one JSON summary and CSV tables.

* JSON is strict (``NaN``/``inf`` become ``null``, numpy values become plain numbers) with sorted keys,
  so the same result always gives the same file.
* CSV files are UTF-8 with BOM (``utf-8-sig``) so Excel shows Turkish names correctly. Text cells
  starting with ``= + - @`` (or a tab / carriage return) get a leading ``'`` so a crafted file name
  cannot run as a spreadsheet formula.
* Nothing is ever written inside a dataset folder (:func:`~searchingtih.report.render.check_output_path`),
  and every file is written atomically (temporary file + replace).
"""

from __future__ import annotations

import enum
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from searchingtih.core.advisor.readiness import compute_readiness
from searchingtih.core.discovery import display_text
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.fileio import write_atomic
from searchingtih.core.pipeline import AnalysisResult
from searchingtih.i18n import Translator
from searchingtih.report.render import check_output_path

#: Version of the JSON layout (bump on incompatible changes).
JSON_SCHEMA_VERSION = 1
#: Fixed CSV line ending (RFC 4180), identical on every OS.
CSV_LINE_END = "\r\n"
_BOM = "\ufeff"
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_]+")
#: Column order of ``findings.csv``.
FINDINGS_COLUMNS: tuple[str, ...] = ("code", "severity", "split", "file", "line", "related_line", "class_id",
                                     "class_name", "value")
#: Column order of ``recommendations.csv``.
#: Longest text in one CSV cell.
MAX_CELL_CHARS = 32_000
RECOMMENDATION_COLUMNS: tuple[str, ...] = ("code", "category", "severity", "params", "n_files", "files")


# ----------------------------------------------------------------------------- value conversion


def jsonable(value: Any) -> Any:
    """Convert ``value`` recursively into plain JSON types (non-finite numbers and NA → ``None``)."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        return value
    if isinstance(value, enum.Enum):
        return jsonable(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, pd.DataFrame):
        return records(value)
    if isinstance(value, (list, tuple, set, frozenset, np.ndarray, pd.Series)):
        items = sorted(value, key=str) if isinstance(value, (set, frozenset)) else list(value)
        return [jsonable(v) for v in items]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows of ``frame`` as JSON-ready dicts; a named index becomes a column."""
    if frame.index.name is not None or isinstance(frame.index, pd.MultiIndex):
        frame = frame.reset_index()
    columns = [str(c) for c in frame.columns]
    return [dict(zip(columns, (jsonable(v) for v in row))) for row in frame.itertuples(index=False, name=None)]


def _safe_cell(value: Any) -> Any:
    if isinstance(value, str) and value.startswith(_FORMULA_START):
        return "'" + value
    return value


def _has_line_break(text: str) -> bool:
    return "\n" in text or "\r" in text


def _neutralized(frame: pd.DataFrame) -> pd.DataFrame:
    """A copy of ``frame`` whose formula-like text cells and column names cannot run in a spreadsheet."""
    frame = frame.copy()
    for column in frame.columns:
        if not (pd.api.types.is_numeric_dtype(frame[column]) or pd.api.types.is_bool_dtype(frame[column])):
            frame[column] = frame[column].astype(object).map(_safe_cell)
    frame.columns = [_safe_cell(str(c)) for c in frame.columns]
    return frame


def _csv_text(frame: pd.DataFrame) -> str:
    """CSV text of ``frame`` with formula-like text cells neutralized."""
    return _neutralized(frame).to_csv(index=False, lineterminator=CSV_LINE_END)


def _write_csv_file(frame: pd.DataFrame, path: Path) -> Path:
    write_atomic(path, _BOM + _csv_text(frame))
    return path


def _roots(result: AnalysisResult, dataset_roots: Sequence[Path]) -> list[Path]:
    """The analysed dataset's root plus any extra protected roots."""
    return [Path(result.dataset.root), *(Path(r) for r in dataset_roots)]


def _class_name(result: AnalysisResult, class_id: Any) -> str | None:
    names = result.dataset.class_names
    if class_id is None or class_id is pd.NA:
        return None
    index = int(class_id)
    return names[index] if 0 <= index < len(names) else None


# ----------------------------------------------------------------------------- JSON


def _json_summary(result: AnalysisResult, language: str) -> dict[str, Any]:
    tr = Translator(language)
    dataset, validation, distribution = result.dataset, result.validation, result.distribution
    readiness = compute_readiness(result)
    summary = distribution.split_summary
    leakage = None
    if result.leakage is not None:
        cross = result.leakage.groups[result.leakage.groups["cross_split"]]
        leakage = {"pairs": records(result.leakage.pairs), "within_split": records(result.leakage.within_split),
                   "n_cross_split_groups": int(cross[["level", "group_id"]].drop_duplicates().shape[0]),
                   "n_cross_split_files": int(cross["file_id"].nunique()),
                   "n_name_matches": len(result.leakage.name_matches)}
    advice = result.model_advice
    return {
        "schema_version": JSON_SCHEMA_VERSION,
        "tool_version": result.tool_version,
        "created_at": result.created_at,
        "language": tr.language,
        "dataset": {"name": dataset.name, "root": display_text(str(dataset.root)), "format": dataset.format,
                    "class_source": dataset.classes.source},
        "classes": [{"class_id": i, "name": name} for i, name in enumerate(dataset.class_names)],
        "summary": {"n_images": dataset.num_images, "n_label_files": dataset.num_label_files, "n_objects": int(validation.valid_mask.sum()),
                    "n_classes": dataset.num_classes, "n_bad_lines": validation.n_bad_lines,
                    "n_dropped_files": len(validation.dropped_file_ids),
                    "n_background_files": int(summary["background_files"].sum()),
                    "n_recommendations": len(result.recommendations)},
        "splits": records(summary),
        "class_distribution": records(_class_distribution(result)),
        "validation": {"counts_by_code": validation.counts_by_code(), "n_findings": len(validation.findings),
                       "n_invalid_boxes": validation.n_invalid_boxes, "n_format_errors": validation.n_format_errors},
        "recommendations": [{
            "code": rec.code, "category": rec.category, "severity": rec.severity.value, "params": rec.params,
            "message": tr.t(rec.message_key, **rec.params), "tip": tr.t(rec.tip_key, **rec.params),
            "reason": tr.t(rec.reason_key, **rec.params),
            "files": rec.files, "n_files": rec.n_files} for rec in result.recommendations],
        "model_advice": None if advice is None else {
            "model": advice.model, "imgsz": advice.imgsz, "imgsz_alternatives": advice.imgsz_alternatives,
            "batch": advice.batch, "batch_range": advice.batch_range, "epochs": advice.epochs,
            "patience": advice.patience, "settings": advice.settings,
            "reasons": [{"code": r.code, "params": r.params, "text": tr.t(f"model.reason.{r.code}", **r.params)}
                        for r in advice.reasons]},
        "readiness": {"score": readiness.score, "level": readiness.level, "level_text": tr.t(readiness.level_key),
                      "factors": [{"key": f.key, "penalty": f.penalty, "params": f.params,
                                   "text": tr.t(f.key, **f.params)} for f in readiness.factors]},
        "leakage": leakage,
        "size_buckets": records(_size_buckets(result)),
        "algorithms": [{
            "algorithm": a.algorithm, "name": tr.t(f"algo.{a.algorithm}.name"), "ok": a.ok, "error": a.error,
            "error_params": a.error_params, "params": a.params, "n_findings": a.n_findings, "summary": a.summary,
            "sampled_from": a.sampled_from, "n_used": a.n_used, "duration_s": a.duration_s,
            "tables": {name: records(table) for name, table in a.tables.items()}} for a in result.algorithms],
    }


def write_json(result: AnalysisResult, path: Path, language: str = "tr",
               dataset_roots: Sequence[Path] = ()) -> Path:
    """Write a strict, deterministic JSON summary of ``result``.

    Args:
        result: The analysis.
        path: Target ``.json`` file.
        language: Language of the translated texts (recommendations, model reasons, readiness).
        dataset_roots: Further dataset folders to protect (the analysed one always is).

    Returns:
        The written path.

    Raises:
        SearchingtihError: ``unsafe_output_path`` inside a dataset folder; ``output_not_writable``.
    """
    path = Path(path)
    check_output_path(path, _roots(result, dataset_roots), must_be_writable=True)
    text = json.dumps(jsonable(_json_summary(result, language)), ensure_ascii=False, allow_nan=False,
                      sort_keys=True, indent=2)
    write_atomic(path, text + "\n")
    return path


# ----------------------------------------------------------------------------- CSV


def _findings(result: AnalysisResult) -> pd.DataFrame:
    """Box/pair findings plus file- and dataset-level issues, with class names."""
    findings = result.validation.findings
    frame = pd.DataFrame({
        "code": findings["code"].astype(str), "severity": findings["severity"].astype(str),
        "split": findings["split"].astype(object), "file": findings["file"].astype(object),
        "line": findings["line"].astype("Int64"), "related_line": findings["related_line"].astype("Int64"),
        "class_id": findings["class_id"].astype("Int64"), "value": findings["value"]})
    issues = pd.DataFrame([{"code": i.code, "severity": i.severity.value, "split": i.split, "file": i.file,
                            "line": i.line, "related_line": None, "class_id": None, "value": None}
                           for i in result.issues], columns=list(frame.columns))
    issues = issues.astype({"line": "Int64", "related_line": "Int64", "class_id": "Int64", "value": "float64"})
    frame = pd.concat([frame, issues], ignore_index=True) if len(issues) else frame
    frame["class_name"] = [_class_name(result, c) for c in frame["class_id"]]
    return frame[list(FINDINGS_COLUMNS)]


def _class_distribution(result: AnalysisResult) -> pd.DataFrame:
    """Objects and images per class and split (columns ``n_objects_<split>``, ``n_images_<split>``)."""
    distribution = result.distribution
    frame = pd.DataFrame(index=distribution.class_boxes.index.rename("class_id"))
    frame["class_name"] = [_class_name(result, c) for c in frame.index]
    for column in distribution.class_boxes.columns:
        frame[f"n_objects_{column}"] = distribution.class_boxes[column]
    for column in distribution.class_images.columns:
        frame[f"n_images_{column}"] = distribution.class_images[column]
    return frame.reset_index()


def _size_buckets(result: AnalysisResult) -> pd.DataFrame:
    """Size buckets per class at the original (``scale = original``) and training scale (``train``)."""
    parts = []
    for scale, table in (("original", result.geometry.size_buckets), ("train", result.geometry.train_size_buckets)):
        part = table.reset_index().rename(columns={"index": "class_id"})
        part.insert(0, "scale", scale)
        if "class_id" in part.columns:
            part.insert(2, "class_name", [_class_name(result, c) for c in part["class_id"]])
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _file_cell(files: Sequence[str]) -> str:
    """File names joined for one CSV cell, cut (with ``…``) before spreadsheets would (32 767 characters)."""
    text = "; ".join(files)
    return text if len(text) <= MAX_CELL_CHARS else text[:text.rindex("; ", 0, MAX_CELL_CHARS - 3)] + "; …"


def _recommendations(result: AnalysisResult) -> pd.DataFrame:
    rows = [{"code": r.code, "category": r.category, "severity": r.severity.value,
             "params": json.dumps(jsonable(r.params), ensure_ascii=False, sort_keys=True, allow_nan=False),
             "n_files": r.n_files, "files": _file_cell(r.files)} for r in result.recommendations]
    return pd.DataFrame(rows, columns=list(RECOMMENDATION_COLUMNS))


def write_csv(result: AnalysisResult, directory: Path, dataset_roots: Sequence[Path] = ()) -> list[Path]:
    """Write the main tables of ``result`` as CSV files into ``directory`` (created if missing).

    Files: ``findings.csv``, ``class_distribution.csv``, ``split_summary.csv``, ``recommendations.csv``,
    ``leakage_groups.csv`` (when leakage was analysed), ``size_buckets.csv`` and
    ``algo_<algorithm>_<table>.csv`` for every table of every successful algorithm.

    Args:
        result: The analysis.
        directory: Output folder.
        dataset_roots: Further dataset folders to protect (the analysed one always is).

    Returns:
        The written paths, in the order above.

    Raises:
        SearchingtihError: ``unsafe_output_path`` inside a dataset folder; ``output_not_writable`` if
            ``directory`` is a file.
    """
    directory = Path(directory)
    roots = _roots(result, dataset_roots)
    check_output_path(directory, roots)
    if directory.exists() and not directory.is_dir():
        raise SearchingtihError("output_not_writable", path=str(directory))
    directory.mkdir(parents=True, exist_ok=True)
    tables: list[tuple[str, pd.DataFrame]] = [
        ("findings", _findings(result)),
        ("class_distribution", _class_distribution(result)),
        ("split_summary", result.distribution.split_summary.reset_index()),
        ("recommendations", _recommendations(result)),
    ]
    if result.leakage is not None:
        tables.append(("leakage_groups", result.leakage.groups))
    tables.append(("size_buckets", _size_buckets(result)))
    for algorithm in result.algorithms:
        if algorithm.ok:
            for name, table in algorithm.tables.items():
                tables.append((f"algo_{_SAFE_NAME.sub('_', algorithm.algorithm)}_{_SAFE_NAME.sub('_', name)}",
                               table.reset_index() if table.index.name is not None else table))
    written = []
    for stem, frame in tables:
        path = directory / f"{stem}.csv"
        check_output_path(path, roots, must_be_writable=True)
        written.append(_write_csv_file(frame, path))
    return written


def export_rows(rows: pd.DataFrame, path: Path, dataset_roots: Sequence[Path] = ()) -> Path:
    """Write a (filtered) table: ``.txt`` with a ``file`` column → one distinct file path per line; else CSV.

    A ``.txt`` target without a ``file`` column gets the table as tab-separated text.

    Args:
        rows: Table to export.
        path: Target file (``.csv`` or ``.txt``; other suffixes are written as CSV).
        dataset_roots: Dataset folders the file must not be written into.

    Returns:
        The written path.

    Raises:
        SearchingtihError: ``unsafe_output_path`` inside a dataset folder; ``output_not_writable``.
    """
    path = Path(path)
    check_output_path(path, [Path(r) for r in dataset_roots], must_be_writable=True)
    if path.suffix.lower() == ".txt":
        if "file" in rows.columns:
            # A name with a line break (possible on Linux) would add a line of its own: left out.
            files = dict.fromkeys(str(f) for f in rows["file"] if pd.notna(f) and not _has_line_break(str(f)))
            write_atomic(path, "".join(f"{f}\n" for f in files))
        else:
            write_atomic(path, _neutralized(rows).to_csv(index=False, sep="\t", lineterminator="\n"))
        return path
    return _write_csv_file(rows, path)
