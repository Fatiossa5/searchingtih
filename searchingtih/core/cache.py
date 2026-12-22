"""On-disk cache of complete :class:`~searchingtih.core.pipeline.AnalysisResult` objects.

A previously analysed dataset can be shown instantly when nothing that influences the analysis
changed. Whether that is the case is decided by :func:`fingerprint`: a hash over the tool and
cache versions, the settings, and a listing of every file under the dataset root (size and
modification time for non-image files, only the *name* for images — image files are never
opened or even stat-ed).

Format (no pickle — unpickling is code execution):

* ``<key>.json`` — header plus the result as a tagged JSON tree (:func:`encode`).
* ``<key>.<token>.npz`` — the numeric arrays of the tree (``np.savez_compressed``), loaded with
  ``allow_pickle=False``. The random token is recorded in the JSON, so a JSON file always refers to
  the arrays written with it, even if a crash happens between the two writes.

``<key>`` is the SHA-256 of the normalized, resolved dataset root (never user text directly).
Dataclasses are rebuilt only through the explicit allowlist :data:`DATACLASS_TYPES`; anything
else in a cache file makes it a miss. The cache never raises into an analysis: read problems are
cache misses (corrupt entries are deleted), write problems are logged and ignored.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import logging
import math
import os
import re
import secrets
import tempfile
from collections.abc import Callable, Mapping
from enum import Enum
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from searchingtih import __version__
from searchingtih.core.advisor import ModelAdvice, Recommendation
from searchingtih.core.advisor.model_advice import Reason
from searchingtih.core.algorithms import AlgorithmResult
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.discovery import IMAGE_EXTENSIONS, is_link_like, is_within
from searchingtih.core.distribution import DistributionResult, ImbalanceStat, SplitTest
from searchingtih.core.geometry import GeometryResult, Histogram
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.leakage import LeakageResult
from searchingtih.core.models import ClassInfo, Dataset, SplitLayout
from searchingtih.core.options import (AdvisorOptions, AlgorithmLimits, DistributionOptions, GeometryOptions,
                                       LeakageOptions, LoadOptions, ValidationOptions)
from searchingtih.core.pipeline import AnalysisResult, StageTiming
from searchingtih.core.validation import ValidationResult

logger = logging.getLogger(__name__)

#: Version of the on-disk format; bump on any change. Entries of another version are misses.
CACHE_VERSION: int = 3
#: Default number of datasets kept; the least recently used entries beyond this are evicted.
MAX_CACHE_ENTRIES: int = 30
#: Numeric arrays with at most this many elements are stored inline in the JSON tree.
INLINE_ARRAY_MAX: int = 16
#: Array kinds that may be stored (bool, signed/unsigned int, float, complex — never object).
NUMERIC_KINDS: frozenset[str] = frozenset("biufc")
#: Array kinds that may be stored inline in JSON (exact as JSON numbers).
INLINE_KINDS: frozenset[str] = frozenset("biuf")

_JSON_SUFFIX = ".json"
_ARRAYS_SUFFIX = ".npz"
_KEY_PATTERN = re.compile(r"[0-9a-f]{64}")
_TOKEN_BYTES = 16

#: Dataclasses that may appear in a cache file, by ``module.qualname``. Decoding resolves tags
#: only through this table (never by importing arbitrary names).
DATACLASS_TYPES: dict[str, type] = {
    f"{cls.__module__}.{cls.__qualname__}": cls
    for cls in (AnalysisResult, StageTiming, AnalysisConfig, AlgorithmSelection, LoadOptions, ValidationOptions,
                DistributionOptions, GeometryOptions, LeakageOptions, AdvisorOptions, AlgorithmLimits, Dataset,
                ClassInfo, SplitLayout, Issue, ValidationResult, DistributionResult, ImbalanceStat, SplitTest,
                GeometryResult, Histogram, LeakageResult, AlgorithmResult, Recommendation, ModelAdvice, Reason)
}
#: Enums that may appear in a cache file, by ``module.qualname``.
ENUM_TYPES: dict[str, type[Enum]] = {f"{cls.__module__}.{cls.__qualname__}": cls for cls in (Severity,)}

# JSON tags (a tagged node is a JSON object whose first key is one of these).
_DC, _ENUM, _TUPLE, _SET, _FROZENSET, _MAP, _PATH, _FLOAT = (
    "__dc__", "__enum__", "__tuple__", "__set__", "__frozenset__", "__map__", "__path__", "__float__")
_ND, _SERIES, _FRAME = "__nd__", "__series__", "__frame__"
_TAGS = frozenset({_DC, _ENUM, _TUPLE, _SET, _FROZENSET, _MAP, _PATH, _FLOAT, _ND, _SERIES, _FRAME})
_NON_FINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}


class CacheFormatError(Exception):
    """A value cannot be encoded, or a cache file does not decode (internal; never reaches users)."""


# --------------------------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------------------------

class _Encoder:
    """Turns an object tree into a JSON-compatible tree plus a dict of arrays for the npz file."""

    def __init__(self) -> None:
        self.arrays: dict[str, np.ndarray] = {}

    def array(self, values: np.ndarray) -> dict[str, Any]:
        """Reference to a numeric array: inline when small, else an npz member."""
        values = np.asarray(values)
        if values.dtype.kind not in NUMERIC_KINDS:
            raise CacheFormatError(f"unsupported array dtype {values.dtype}")
        if values.size <= INLINE_ARRAY_MAX and values.dtype.kind in INLINE_KINDS:
            return {"dtype": values.dtype.str, "shape": list(values.shape),
                    "inline": [self.value(item) for item in values.ravel().tolist()]}
        key = f"a{len(self.arrays)}"
        self.arrays[key] = values
        return {"key": key}

    def value(self, obj: Any) -> Any:  # noqa: C901 - one flat type dispatch reads best
        """Encode any supported value."""
        if obj is None or isinstance(obj, bool):
            return obj
        if isinstance(obj, Enum):     # before str/int: Severity is a str enum
            name = f"{type(obj).__module__}.{type(obj).__qualname__}"
            if name not in ENUM_TYPES:
                raise CacheFormatError(f"enum {name} not allowed")
            return {_ENUM: name, "value": self.value(obj.value)}
        if isinstance(obj, int):
            return int(obj)
        if isinstance(obj, str):
            return str(obj)
        if isinstance(obj, float):      # also numpy.float64 (a float subclass)
            if math.isfinite(obj):
                return float(obj)
            return {_FLOAT: "nan" if math.isnan(obj) else ("inf" if obj > 0 else "-inf")}
        if isinstance(obj, np.generic):
            if isinstance(obj, (np.bool_, np.number)) and not isinstance(obj, np.complexfloating):
                return self.value(obj.item())
            raise CacheFormatError(f"unsupported numpy scalar {type(obj).__name__}")
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            name = f"{type(obj).__module__}.{type(obj).__qualname__}"
            if name not in DATACLASS_TYPES:
                raise CacheFormatError(f"dataclass {name} not allowed")
            return {_DC: name, "fields": {f.name: self.value(getattr(obj, f.name))
                                          for f in dataclasses.fields(obj)}}
        if isinstance(obj, Path):
            return {_PATH: str(obj)}
        if isinstance(obj, list):
            return [self.value(item) for item in obj]
        if isinstance(obj, tuple):
            return {_TUPLE: [self.value(item) for item in obj]}
        if isinstance(obj, frozenset):
            return {_FROZENSET: [self.value(item) for item in obj]}
        if isinstance(obj, set):
            return {_SET: [self.value(item) for item in obj]}
        if isinstance(obj, Mapping):
            if all(isinstance(k, str) and not isinstance(k, Enum) and not k.startswith("__") for k in obj):
                return {k: self.value(v) for k, v in obj.items()}
            return {_MAP: [[self.value(k), self.value(v)] for k, v in obj.items()]}
        if isinstance(obj, np.ndarray):
            if obj.dtype.kind == "O":
                return {_ND: {"object": [self.value(item) for item in obj.ravel().tolist()],
                              "shape": list(obj.shape)}}
            return {_ND: self.array(obj)}
        if isinstance(obj, pd.DataFrame):
            return {_FRAME: {"index": self.index(obj.index), "columns": self.index(obj.columns),
                             "data": [self.vector(obj.iloc[:, i]) for i in range(obj.shape[1])]}}
        if isinstance(obj, pd.Series):
            return {_SERIES: {"index": self.index(obj.index), "name": self.value(obj.name),
                              "data": self.vector(obj)}}
        raise CacheFormatError(f"unsupported type {type(obj).__name__}")

    def vector(self, data: pd.Series | pd.Index) -> dict[str, Any]:
        """Encode the values of a Series/Index column, keeping its dtype exactly."""
        dtype = data.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            return {"kind": "category", "codes": self.array(np.asarray(data.cat.codes if isinstance(data, pd.Series)
                                                                       else data.codes)),
                    "categories": self.index(dtype.categories), "ordered": bool(dtype.ordered)}
        if isinstance(dtype, pd.StringDtype):
            return {"kind": "string", "dtype": str(dtype), "storage": dtype.storage, **self._factorized(data)}
        if isinstance(data.array, (pd.arrays.IntegerArray, pd.arrays.FloatingArray, pd.arrays.BooleanArray)):
            mask = np.asarray(data.isna())
            values = data.to_numpy(dtype=dtype.numpy_dtype, na_value=dtype.numpy_dtype.type(0))
            return {"kind": "masked", "dtype": str(dtype), "values": self.array(values), "mask": self.array(mask)}
        if isinstance(dtype, np.dtype) and dtype.kind in NUMERIC_KINDS:
            return {"kind": "numpy", "values": self.array(data.to_numpy())}
        if isinstance(dtype, np.dtype) and dtype.kind == "O":
            values = data.to_numpy()
            if len(values) and all(type(item) is str for item in values):
                return {"kind": "object_str", **self._factorized(data)}
            return {"kind": "object", "values": [self.value(item) for item in values.tolist()]}
        raise CacheFormatError(f"unsupported column dtype {dtype}")

    def _factorized(self, data: pd.Series | pd.Index) -> dict[str, Any]:
        """Strings as integer codes (``-1`` = missing) plus the list of distinct values."""
        codes, uniques = pd.factorize(data, use_na_sentinel=True)
        return {"codes": self.array(np.asarray(codes)), "uniques": [str(u) for u in uniques]}

    def index(self, index: pd.Index) -> dict[str, Any]:
        """Encode an index (range, multi or plain) with names and dtype."""
        if isinstance(index, pd.RangeIndex):
            return {"kind": "range", "start": index.start, "stop": index.stop, "step": index.step,
                    "name": self.value(index.name)}
        if isinstance(index, pd.MultiIndex):
            return {"kind": "multi", "levels": [self.index(level) for level in index.levels],
                    "codes": [self.array(np.asarray(codes)) for codes in index.codes],
                    "names": [self.value(name) for name in index.names]}
        return {"kind": "plain", "values": self.vector(index), "name": self.value(index.name)}


def encode(obj: Any) -> tuple[dict, dict[str, np.ndarray]]:
    """Encode ``obj`` as a JSON-compatible tree plus numeric arrays.

    Args:
        obj: An :class:`AnalysisResult` or any value built from the supported types.

    Returns:
        ``(tree, arrays)``: ``tree`` holds ``{"root": <encoded obj>}`` and is valid for
        ``json.dumps(..., allow_nan=False)``; ``arrays`` maps ``a0, a1, …`` to numeric arrays.

    Raises:
        CacheFormatError: For values of unsupported types or dataclasses not in the allowlist.
    """
    encoder = _Encoder()
    return {"root": encoder.value(obj)}, encoder.arrays


# --------------------------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------------------------

class _Decoder:
    """Inverse of :class:`_Encoder`; every unexpected shape raises :class:`CacheFormatError`."""

    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        self.arrays = arrays

    def array(self, ref: Any) -> np.ndarray:
        """Resolve an array reference written by :meth:`_Encoder.array`."""
        if not isinstance(ref, dict):
            raise CacheFormatError("bad array reference")
        if "key" in ref:
            values = np.asarray(self.arrays[str(ref["key"])])
        else:
            dtype = np.dtype(str(ref["dtype"]))
            if dtype.kind not in INLINE_KINDS:
                raise CacheFormatError("bad inline dtype")
            values = np.array([self.value(item) for item in ref["inline"]], dtype=dtype).reshape(ref["shape"])
        if values.dtype.kind not in NUMERIC_KINDS:
            raise CacheFormatError("bad array dtype")
        return values

    def value(self, node: Any) -> Any:  # noqa: C901 - mirror of the encoder dispatch
        """Decode any node."""
        if node is None or isinstance(node, (bool, int, float, str)):
            return node
        if isinstance(node, list):
            return [self.value(item) for item in node]
        if not isinstance(node, dict):
            raise CacheFormatError("bad node")
        tag = next(iter(node), None)
        if tag not in _TAGS:
            return {k: self.value(v) for k, v in node.items()}
        body = node[tag]
        if tag == _DC:
            return self._dataclass(body, node["fields"])
        if tag == _ENUM:
            return ENUM_TYPES[body](self.value(node["value"]))
        if tag == _FLOAT:
            return _NON_FINITE[body]
        if tag == _PATH:
            return Path(str(body))
        if tag == _TUPLE:
            return tuple(self.value(item) for item in body)
        if tag == _FROZENSET:
            return frozenset(self.value(item) for item in body)
        if tag == _SET:
            return {self.value(item) for item in body}
        if tag == _MAP:
            return {self.value(k): self.value(v) for k, v in body}
        if tag == _ND:
            if "object" in body:
                values = np.empty(len(body["object"]), dtype=object)
                values[:] = [self.value(item) for item in body["object"]]
                return values.reshape(body["shape"])
            return self.array(body)
        if tag == _SERIES:
            index = self.index(body["index"])
            series = _series(self.vector(body["data"]))
            series.index = index
            series.name = self.value(body["name"])
            return series
        return self._frame(body)

    def _dataclass(self, name: Any, fields: Any) -> Any:
        cls = DATACLASS_TYPES.get(name) if isinstance(name, str) else None
        if cls is None or not isinstance(fields, dict):
            raise CacheFormatError("unknown dataclass")
        declared = {f.name: f for f in dataclasses.fields(cls)}
        if set(fields) != set(declared):
            raise CacheFormatError("dataclass fields differ")
        values = {field_name: self.value(value) for field_name, value in fields.items()}
        obj = cls(**{field_name: value for field_name, value in values.items() if declared[field_name].init})
        for field_name, value in values.items():
            if not declared[field_name].init:
                object.__setattr__(obj, field_name, value)
        return obj

    def _frame(self, body: dict[str, Any]) -> pd.DataFrame:
        index, columns = self.index(body["index"]), self.index(body["columns"])
        data = [_series(self.vector(column)) for column in body["data"]]
        if len(data) != len(columns):
            raise CacheFormatError("column count differs")
        frame = pd.DataFrame(dict(enumerate(data))) if data else pd.DataFrame(index=pd.RangeIndex(len(index)))
        frame.index = index
        frame.columns = columns
        return frame

    def vector(self, node: dict[str, Any]) -> Any:
        """Decode column values to a numpy array or pandas extension array."""
        kind = node["kind"]
        if kind == "numpy":
            return self.array(node["values"])
        if kind == "category":
            categories = self.index(node["categories"])
            dtype = pd.CategoricalDtype(categories, ordered=bool(node["ordered"]))
            return pd.Categorical.from_codes(self.array(node["codes"]), dtype=dtype)
        if kind == "string":
            return pd.array(self._unfactorize(node), dtype=_string_dtype(str(node["dtype"]), str(node["storage"])))
        if kind == "object_str":
            return self._unfactorize(node)
        if kind == "masked":
            values = pd.array(self.array(node["values"]), dtype=pd.api.types.pandas_dtype(str(node["dtype"])))
            values[self.array(node["mask"]).astype(bool)] = pd.NA
            return values
        if kind == "object":
            values = np.empty(len(node["values"]), dtype=object)
            values[:] = [self.value(item) for item in node["values"]]
            return values
        raise CacheFormatError("bad column kind")

    def _unfactorize(self, node: dict[str, Any]) -> np.ndarray:
        """Object array of strings, ``None`` where the code is ``-1``."""
        uniques = np.empty(len(node["uniques"]) + 1, dtype=object)
        uniques[:-1] = [str(item) for item in node["uniques"]]
        uniques[-1] = None
        codes = self.array(node["codes"]).astype(np.intp)
        if codes.size and (codes.min() < -1 or codes.max() >= len(uniques) - 1):
            raise CacheFormatError("bad string codes")
        return uniques[codes]    # code -1 picks the trailing None

    def index(self, node: dict[str, Any]) -> pd.Index:
        """Decode an index written by :meth:`_Encoder.index`."""
        kind = node["kind"]
        if kind == "range":
            return pd.RangeIndex(int(node["start"]), int(node["stop"]), int(node["step"]),
                                 name=self.value(node["name"]))
        if kind == "multi":
            return pd.MultiIndex(levels=[self.index(level) for level in node["levels"]],
                                 codes=[self.array(codes) for codes in node["codes"]],
                                 names=[self.value(name) for name in node["names"]], verify_integrity=True)
        if kind == "plain":
            values = self.vector(node["values"])
            dtype = values.dtype if isinstance(values, np.ndarray) else None
            return pd.Index(values, dtype=dtype, name=self.value(node["name"]), copy=False)
        raise CacheFormatError("bad index kind")


def _series(values: Any) -> pd.Series:
    """Series over ``values`` with their exact dtype (object arrays must not become strings)."""
    dtype = values.dtype if isinstance(values, np.ndarray) else None
    return pd.Series(values, dtype=dtype, copy=False)


def _string_dtype(name: str, storage: str) -> pd.StringDtype:
    """Rebuild a pandas string dtype: ``"string"`` (NA = ``pd.NA``) or ``"str"`` (NA = NaN)."""
    if name == "string":
        return pd.StringDtype(storage)
    try:
        return pd.StringDtype(storage, na_value=np.nan)     # pandas >= 2.3
    except TypeError:
        raise CacheFormatError("string dtype not supported by this pandas") from None


def decode(tree: dict, arrays: Mapping[str, np.ndarray]) -> Any:
    """Rebuild the object encoded by :func:`encode`.

    Args:
        tree: The ``tree`` returned by :func:`encode` (after a JSON round trip).
        arrays: Its ``arrays`` (e.g. an opened ``npz`` file).

    Returns:
        The decoded object.

    Raises:
        CacheFormatError: Unknown tags or dataclasses, missing arrays, malformed nodes. Other
            exceptions (``KeyError``, ``ValueError``, …) may come from malformed input as well.
    """
    if not isinstance(tree, dict) or "root" not in tree:
        raise CacheFormatError("bad tree")
    return _Decoder(arrays).value(tree["root"])


# --------------------------------------------------------------------------------------------
# Fingerprint
# --------------------------------------------------------------------------------------------

def _listing(root: Path) -> list[str]:
    """One line per directory and file under ``root`` (no links out of it, never stats images)."""
    lines: list[str] = []
    # (absolute folder, its path relative to root with a trailing "/"); plain strings, because
    # pathlib operations dominate the run time on large datasets.
    pending: list[tuple[str, str]] = [(str(root), "")]
    while pending:
        directory, prefix = pending.pop()
        try:
            with os.scandir(directory) as entries:
                found = list(entries)
        except OSError:
            lines.append(f"{prefix}\0unreadable")
            continue
        for entry in found:
            relative = prefix + entry.name
            try:
                if entry.is_dir(follow_symlinks=False):     # real folder or Windows junction
                    if not is_link_like(entry.path):
                        lines.append(f"{relative}/")
                        pending.append((entry.path, f"{relative}/"))
                    continue
                if entry.is_symlink() and (entry.is_dir() or not is_within(Path(entry.path), root)):
                    continue                                # folder links are never followed
                if os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS:
                    lines.append(relative)
                    continue
                stat = entry.stat()
                lines.append(f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}")
            except OSError:
                lines.append(f"{relative}\0unreadable")
    lines.sort()
    return lines


@functools.cache
def _rules_text() -> str:
    """The packaged recommendation rules: other thresholds give other results."""
    return resources.files("searchingtih.core.advisor").joinpath("rules.yaml").read_text(encoding="utf-8")


def fingerprint(root: Path, config: AnalysisConfig) -> str:
    """Hash of everything an analysis result depends on.

    Covers the tool version, :data:`CACHE_VERSION`, the packaged ``rules.yaml``, the settings and a walk of every file under
    ``root``: relative POSIX path plus size and modification time for non-image files; image files
    contribute only their relative name (they are never opened or stat-ed). Directory links are
    not followed and linked files that resolve outside ``root`` are skipped.

    Args:
        root: Dataset root folder.
        config: Analysis settings.

    Returns:
        A SHA-256 hex digest.
    """
    resolved = Path(os.path.realpath(root))
    digest = hashlib.sha256()
    header = [__version__, str(CACHE_VERSION), json.dumps(config.to_dict(), sort_keys=True), _rules_text()]
    for line in header + _listing(resolved):
        digest.update(line.encode("utf-8", "surrogatepass"))
        digest.update(b"\n")
    return digest.hexdigest()


# --------------------------------------------------------------------------------------------
# Cache directory
# --------------------------------------------------------------------------------------------

def _normalized_root(root: Path) -> str:
    """Resolved root path, case-normalized on case-insensitive file systems (Windows)."""
    return os.path.normcase(os.path.realpath(root))


class ResultCache:
    """A directory of cached analysis results, one entry per dataset root.

    Args:
        directory: Cache folder (created on first store).
        max_entries: Entries kept; the least recently used beyond this are evicted.
    """

    def __init__(self, directory: Path, max_entries: int = MAX_CACHE_ENTRIES) -> None:
        self.directory = Path(directory)
        self.max_entries = max_entries

    # -- public API ----------------------------------------------------------------------------

    def load(self, root: Path, config: AnalysisConfig) -> AnalysisResult | None:
        """Cached result for ``root`` if nothing relevant changed since it was stored, else ``None``."""
        try:
            current = fingerprint(root, config)
        except OSError:
            logger.warning("Cache: cannot fingerprint %s", root, exc_info=True)
            return None
        return self._read(self._key(root), expected_fingerprint=lambda header: current)

    def load_latest(self, root: Path) -> AnalysisResult | None:
        """The last stored result for ``root``, even if the dataset or settings changed since."""
        return self._read(self._key(root), expected_fingerprint=None)

    def load_unchanged(self, root: Path) -> AnalysisResult | None:
        """The last stored result for ``root`` if the dataset files did not change since.

        Unlike :meth:`load`, the settings of the stored result are used (not the caller's), so a
        result is returned even when the current settings differ. The fingerprint is checked from
        the entry header before the result itself is decoded.
        """
        def expected(header: dict[str, Any]) -> str:
            return fingerprint(root, AnalysisConfig.from_dict(header["config"]))
        return self._read(self._key(root), expected_fingerprint=expected)

    def store(self, result: AnalysisResult, *, fingerprint_value: str | None = None) -> None:
        """Save ``result`` (replacing the previous entry of its root), then evict old entries.

        Args:
            result: The analysis result.
            fingerprint_value: :func:`fingerprint` taken *before* the analysis ran. Recommended:
                otherwise the fingerprint is taken now, and a file edited during the analysis
                would make a stale result look current.

        Never raises: failures are logged (a cache must not break an analysis).
        """
        root = result.dataset.root
        key = self._key(root)
        try:
            value = fingerprint_value or fingerprint(root, result.config)
            tree, arrays = encode(result)
            self.directory.mkdir(parents=True, exist_ok=True)
            arrays_name = f"{key}.{secrets.token_hex(_TOKEN_BYTES)}{_ARRAYS_SUFFIX}"
            header = {"cache_version": CACHE_VERSION, "tool_version": __version__, "pandas": pd.__version__,
                      "dataset_root": _normalized_root(root), "fingerprint": value, "config": result.config.to_dict(), "arrays": arrays_name, **tree}
            text = json.dumps(header, allow_nan=False, separators=(",", ":"))
            self._write_atomic(self.directory / arrays_name, lambda handle: np.savez_compressed(handle, **arrays))
            self._write_atomic(self._json_path(key), lambda handle: handle.write(text.encode("utf-8")))
            self._remove_arrays(key, keep=arrays_name)
            self._evict()
        except Exception:     # noqa: BLE001 - by contract the cache never breaks an analysis
            logger.warning("Cache: storing the result of %s failed", root, exc_info=True)

    def clear(self) -> None:
        """Delete every cache entry."""
        for key in self._keys():
            self._remove_key(key)

    def remove(self, root: Path) -> None:
        """Delete the entry of ``root`` (if any)."""
        self._remove_key(self._key(root))

    # -- internals -----------------------------------------------------------------------------

    @staticmethod
    def _key(root: Path) -> str:
        return hashlib.sha256(_normalized_root(root).encode("utf-8", "surrogatepass")).hexdigest()

    def _json_path(self, key: str) -> Path:
        return self.directory / f"{key}{_JSON_SUFFIX}"

    def _read(self, key: str, expected_fingerprint: Callable[[dict[str, Any]], str] | None
              ) -> AnalysisResult | None:
        """Read the entry ``key``; ``expected_fingerprint(header)`` (if given) must match the stored one."""
        path = self._json_path(key)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError:
            logger.warning("Cache: cannot read %s", path, exc_info=True)
            return None
        try:
            result = self._decode_entry(key, raw, expected_fingerprint)
        except Exception:     # noqa: BLE001 - any undecodable entry is a miss, never an error
            logger.warning("Cache: discarding unusable entry %s", path, exc_info=True)
            result, unusable = None, True
        else:
            unusable = False
        if unusable:          # outside the handler: the traceback must not keep files open (Windows)
            self._remove_key(key)
            return None
        if result is not None:
            try:
                os.utime(path)    # mark as recently used (eviction is least-recently-used)
            except OSError:
                pass
        return result

    def _decode_entry(self, key: str, raw: bytes, expected_fingerprint: Callable[[dict[str, Any]], str] | None
                      ) -> AnalysisResult | None:
        """Decode one entry; ``None`` on a fingerprint mismatch, an exception if it is unusable."""
        header = json.loads(raw.decode("utf-8"))
        if not isinstance(header, dict) or header.get("cache_version") != CACHE_VERSION \
                or header.get("tool_version") != __version__ or header.get("pandas") != pd.__version__:
            raise CacheFormatError("other version")
        if expected_fingerprint is not None and header.get("fingerprint") != expected_fingerprint(header):
            return None
        arrays_name = header.get("arrays")
        if not isinstance(arrays_name, str) or not re.fullmatch(
                rf"{key}\.[0-9a-f]{{{2 * _TOKEN_BYTES}}}\{_ARRAYS_SUFFIX}", arrays_name):
            raise CacheFormatError("bad arrays name")
        with (self.directory / arrays_name).open("rb") as handle, np.load(handle, allow_pickle=False) as arrays:
            result = decode(header, arrays)
        if not isinstance(result, AnalysisResult):
            raise CacheFormatError("not an analysis result")
        # The entry must describe the dataset it is filed under: an edited file must not point the
        # application at another folder (e.g. a network share that would then be accessed).
        stored_root = header.get("dataset_root")
        if not isinstance(stored_root, str) or self._key(Path(stored_root)) != key \
                or _normalized_root(Path(result.dataset.root)) != stored_root:
            raise CacheFormatError("root mismatch")
        return result

    @staticmethod
    def _write_atomic(path: Path, write: Callable[[Any], Any]) -> None:
        """Write via a temporary file in the same folder, then ``os.replace`` (no partial files)."""
        handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(handle, "wb") as stream:
                write(stream)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _keys(self) -> list[str]:
        """Keys of all entries that have a JSON file."""
        try:
            names = os.listdir(self.directory)
        except OSError:
            return []
        return [name[:-len(_JSON_SUFFIX)] for name in names
                if name.endswith(_JSON_SUFFIX) and _KEY_PATTERN.fullmatch(name[:-len(_JSON_SUFFIX)])]

    def _remove_arrays(self, key: str, keep: str | None = None) -> None:
        try:
            names = os.listdir(self.directory)
        except OSError:
            return
        for name in names:
            if name.startswith(f"{key}.") and name.endswith(_ARRAYS_SUFFIX) and name != keep:
                _unlink(self.directory / name)

    def _remove_key(self, key: str) -> None:
        _unlink(self._json_path(key))
        self._remove_arrays(key)

    def _evict(self) -> None:
        """Remove the least recently used entries beyond :attr:`max_entries`."""
        keys = self._keys()
        if len(keys) <= self.max_entries:
            return
        ages: list[tuple[int, str]] = []
        for key in keys:
            try:
                ages.append((self._json_path(key).stat().st_mtime_ns, key))
            except OSError:
                continue
        ages.sort(reverse=True)
        for _, key in ages[self.max_entries:]:
            self._remove_key(key)


def _unlink(path: Path) -> None:
    """Delete a file; a missing file is fine, other failures are logged."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning("Cache: cannot delete %s", path, exc_info=True)
