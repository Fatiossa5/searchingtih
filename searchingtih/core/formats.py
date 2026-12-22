"""Readers for non-YOLO *detection* annotation formats.

Supported: Pascal VOC (``.xml``, one file per image), COCO (``.json``), CreateML (``.json``),
TensorFlow Object Detection CSV (``.csv``) and TFRecord (``.tfrecord`` + ``label_map.pbtxt``).

Every reader turns an annotation file into :class:`ImageRecord` objects that carry boxes as
normalized ``(x_center, y_center, width, height)`` plus a class *name* per box; the loader maps
names to class ids and fills the usual :class:`~searchingtih.core.models.Dataset` tables, so all
analyses work unchanged.

Only annotation files are read — image files are never opened. TFRecord files embed the encoded
image bytes; they are skipped over without being decoded.

Security: XML with a ``DOCTYPE``/``ENTITY`` declaration is rejected before parsing (no entity
expansion), JSON/CSV/TFRecord input is size-limited by the caller, and the protobuf reader checks
every length against the buffer.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from searchingtih.core.issues import Issue, Severity
from searchingtih.core.parser import MAX_EXCERPT_CHARS

#: Format identifiers (``Dataset.format``); display names come from i18n ``format.<id>``.
YOLO = "yolo"
VOC = "voc"
COCO = "coco"
CREATEML = "createml"
CSV = "csv"
TFRECORD = "tfrecord"

#: Annotation file extensions per file-based format, in detection priority after YOLO ``.txt``.
FORMAT_EXTENSIONS: dict[str, frozenset[str]] = {
    VOC: frozenset({".xml"}),
    COCO: frozenset({".json"}),          # COCO or CreateML, decided by content
    CSV: frozenset({".csv"}),
    TFRECORD: frozenset({".tfrecord", ".record"}),
}
#: Label map files that come with TFRecord exports (not annotation files themselves).
LABEL_MAP_SUFFIX = ".pbtxt"

_DOCTYPE = re.compile(r"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
#: Accepted header spellings of the TensorFlow object detection CSV columns.
_CSV_COLUMNS = ("filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax")


@dataclass
class ImageRecord:
    """Boxes of one image, ready for the loader.

    Attributes:
        key: Image path without extension, relative to the images folder (orphan/leakage matching).
        file: Display path relative to the dataset root.
        lines: 1-based object number of each valid box inside the image.
        names: Class name of each valid box.
        coords: Normalized ``(x_center, y_center, width, height)`` per valid box.
        n_bad: Objects of this image that could not be read.
        encoding: Text encoding of the source file (set by the loader).
    """

    key: str
    file: str
    lines: list[int] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    coords: list[tuple[float, float, float, float]] = field(default_factory=list)
    n_bad: int = 0
    encoding: str = ""

    @property
    def is_empty(self) -> bool:
        """``True`` for an image without any object (background)."""
        return not self.lines and not self.n_bad


@dataclass
class ReadResult:
    """Output of one annotation file.

    Attributes:
        records: One record per image.
        issues: Findings (file errors, invalid objects, …).
        categories: Class names declared by the file in id order (COCO), else empty.
        format: The detected format of the file (``COCO`` or ``CREATEML`` for JSON).
    """

    records: list[ImageRecord] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    format: str = ""


class _Bad:
    """Collects invalid-object issues of one annotation file, bounded like YOLO bad lines."""

    def __init__(self, split: str, file: str, max_issues: int, issues: list[Issue]) -> None:
        self.split, self.file, self.max_issues, self.issues = split, file, max_issues, issues
        self.count = 0

    def add(self, line: int | None, detail: object) -> None:
        self.count += 1
        if self.count <= self.max_issues:
            self.issues.append(Issue("bad_annotation", Severity.ERROR, split=self.split, file=self.file,
                                     line=line, params={"text": _excerpt(detail)}))

    def close(self) -> None:
        if self.count > self.max_issues:
            self.issues.append(Issue("too_many_bad_lines", Severity.ERROR, split=self.split, file=self.file,
                                     params={"count": self.count - self.max_issues}))


def _excerpt(value: object) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= MAX_EXCERPT_CHARS else text[:MAX_EXCERPT_CHARS] + "…"


def _number(value: object) -> float | None:
    """Finite float from a number or numeric string, else ``None``."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):     # OverflowError: an integer beyond the float range
        return None
    return number if math.isfinite(number) else None


def _clean(text: str) -> str:
    """Replace lone surrogates (invalid in UTF-8; they break chart rendering) with ``?``."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _name(value: object, max_chars: int) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    text = " ".join(_clean(str(value)).split())
    return text[:max_chars] if text else None


def _valid_size(width: float | None, height: float | None) -> bool:
    return width is not None and height is not None and width > 0 and height > 0


def _corners_to_yolo(xmin: float, ymin: float, xmax: float, ymax: float, width: float, height: float
                     ) -> tuple[float, float, float, float]:
    """Pixel corners → normalized center/size (out-of-range values are kept for validation)."""
    return ((xmin + xmax) / 2 / width, (ymin + ymax) / 2 / height, (xmax - xmin) / width, (ymax - ymin) / height)


def _image_path(file_name: str) -> str:
    """Image reference → clean relative POSIX path (no drive, ``.``/``..`` or leading ``/``)."""
    parts = _clean(file_name).replace("\\", "/").split("/")
    return "/".join(p for p in parts if p not in ("", ".", "..") and not p.endswith(":"))


def image_key(file_name: str) -> str:
    """Image reference → matching key (clean relative path without extension); ``""`` if nothing is left."""
    path = _image_path(file_name)
    suffix = PurePosixPath(path).suffix if path else ""
    return path[:-len(suffix)] if suffix else path


def _image_record(prefix: str, file_name: object) -> ImageRecord | None:
    """Record for an image reference, or ``None`` if the reference is not a usable path."""
    if not isinstance(file_name, str) or not image_key(file_name):
        return None
    path = _image_path(file_name)
    return ImageRecord(key=image_key(file_name), file=f"{prefix}/{path}" if prefix else path)


def _invalid(split: str, file: str, fmt: str, reason: object) -> Issue:
    return Issue("annotation_file_invalid", Severity.ERROR, split=split, file=file,
                 params={"format": fmt, "reason": _excerpt(str(reason))})


# --------------------------------------------------------------------------- Pascal VOC
def read_voc(text: str, split: str, file: str, key: str, max_chars: int, max_issues: int) -> ReadResult:
    """Read one Pascal VOC XML file (one image).

    Args:
        text: Decoded file content.
        split: Canonical split name.
        file: File path relative to the dataset root.
        key: Image key (XML path without extension relative to its folder).
        max_chars: Class names are truncated to this length.
        max_issues: Per-file limit for invalid-object issues.
    """
    result = ReadResult(format=VOC)
    if _DOCTYPE.search(text):
        result.issues.append(_invalid(split, file, "Pascal VOC", "DOCTYPE/ENTITY"))
        return result
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        result.issues.append(_invalid(split, file, "Pascal VOC", exc))
        return result
    record = ImageRecord(key=key, file=file)
    bad = _Bad(split, file, max_issues, result.issues)
    width = _number(root.findtext("size/width"))
    height = _number(root.findtext("size/height"))
    for number, obj in enumerate(root.iter("object"), start=1):
        name = _name(obj.findtext("name"), max_chars)
        corners = [_number(obj.findtext(f"bndbox/{tag}")) for tag in ("xmin", "ymin", "xmax", "ymax")]
        if name is None or None in corners or not _valid_size(width, height):
            record.n_bad += 1
            bad.add(number, {"name": obj.findtext("name"), "bndbox": corners, "size": [width, height]})
            continue
        record.lines.append(number)
        record.names.append(name)
        record.coords.append(_corners_to_yolo(*corners, width, height))  # type: ignore[arg-type]
    bad.close()
    result.records.append(record)
    return result


# --------------------------------------------------------------------------- COCO / CreateML (JSON)
def read_json(text: str, split: str, file: str, images_prefix: str, max_chars: int, max_issues: int,
              createml_size: tuple[int, int]) -> ReadResult:
    """Read a COCO or CreateML JSON file (many images).

    Args:
        text: Decoded file content.
        split: Canonical split name.
        file: File path relative to the dataset root.
        images_prefix: Folder (relative to the root) that image names in the file are relative to.
        max_chars: Class names are truncated to this length.
        max_issues: Per-file limit for invalid-object issues.
        createml_size: ``(width, height)`` assumed for CreateML, which stores no image size.
    """
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:   # ValueError: also numbers over 4300 digits
        result = ReadResult()
        result.issues.append(_invalid(split, file, "JSON", exc))
        return result
    if isinstance(data, dict) and isinstance(data.get("images"), list) and isinstance(data.get("annotations"), list):
        return _read_coco(data, split, file, images_prefix, max_chars, max_issues)
    if isinstance(data, list) and data and all(isinstance(i, dict) and "image" in i for i in data):
        return _read_createml(data, split, file, images_prefix, max_chars, max_issues, createml_size)
    result = ReadResult()
    result.issues.append(Issue("annotation_file_ignored", Severity.WARNING, split=split, file=file))
    return result


def _is_id(value: object) -> bool:
    """COCO ids must be hashable scalars (``int`` or ``str``)."""
    return isinstance(value, (int, str)) and not isinstance(value, bool)


def _coco_categories(data: dict[str, Any], max_chars: int) -> dict[int, str]:
    """``{category_id: name}``; Roboflow's unused super-category placeholder is dropped."""
    categories: dict[int, str] = {}
    supers: set[str] = set()
    raw = data.get("categories")
    for cat in raw if isinstance(raw, list) else []:
        if not isinstance(cat, dict):
            continue
        cid, name = cat.get("id"), _name(cat.get("name"), max_chars)
        if isinstance(cid, int) and not isinstance(cid, bool) and name is not None:
            categories.setdefault(cid, name)
            sup = cat.get("supercategory")
            if isinstance(sup, str) and sup not in ("none", name):
                supers.add(sup)
    used = {a.get("category_id") for a in data["annotations"] if isinstance(a, dict) and _is_id(a.get("category_id"))}
    return {cid: name for cid, name in categories.items() if cid in used or name not in supers}


def _read_coco(data: dict[str, Any], split: str, file: str, prefix: str, max_chars: int,
               max_issues: int) -> ReadResult:
    result = ReadResult(format=COCO)
    categories = _coco_categories(data, max_chars)
    result.categories = [categories[c] for c in sorted(categories)]
    bad = _Bad(split, file, max_issues, result.issues)
    images: dict[object, tuple[ImageRecord, float | None, float | None]] = {}
    for number, image in enumerate(data["images"], start=1):
        record = _image_record(prefix, image.get("file_name")) if isinstance(image, dict) else None
        if record is None or not _is_id(image.get("id")) or image["id"] in images:  # duplicate ids too
            bad.add(number, image)
            continue
        images[image["id"]] = (record, _number(image.get("width")), _number(image.get("height")))
    counters: dict[object, int] = {}
    for number, ann in enumerate(data["annotations"], start=1):
        entry = images.get(ann.get("image_id")) if isinstance(ann, dict) and _is_id(ann.get("image_id")) else None
        if entry is None:
            bad.add(number, ann)
            continue
        record, width, height = entry
        counters[ann["image_id"]] = position = counters.get(ann["image_id"], 0) + 1
        bbox = ann.get("bbox")
        values = [_number(v) for v in bbox] if isinstance(bbox, list) and len(bbox) == 4 else [None]
        category = ann.get("category_id")
        name = categories.get(category) if _is_id(category) else None
        if name is None or None in values or not _valid_size(width, height):
            record.n_bad += 1
            bad.add(number, ann)
            continue
        x, y, w, h = values  # type: ignore[misc]
        record.lines.append(position)
        record.names.append(name)
        record.coords.append(_corners_to_yolo(x, y, x + w, y + h, width, height))
    bad.close()
    result.records = [record for record, _, _ in images.values()]
    return result


def _read_createml(data: list[dict[str, Any]], split: str, file: str, prefix: str, max_chars: int,
                   max_issues: int, size: tuple[int, int]) -> ReadResult:
    result = ReadResult(format=CREATEML)
    bad = _Bad(split, file, max_issues, result.issues)
    width, height = size
    for number, item in enumerate(data, start=1):
        record = _image_record(prefix, item.get("image"))
        if record is None:
            bad.add(number, item)
            continue
        annotations = item.get("annotations") or []
        for position, ann in enumerate(annotations if isinstance(annotations, list) else [annotations], start=1):
            coords = ann.get("coordinates") if isinstance(ann, dict) else None
            label = _name(ann.get("label"), max_chars) if isinstance(ann, dict) else None
            values = [_number(coords.get(k)) for k in ("x", "y", "width", "height")] if isinstance(coords, dict) else [None]
            if label is None or None in values:
                record.n_bad += 1
                bad.add(number, ann)
                continue
            x, y, w, h = values  # type: ignore[misc]  (CreateML: pixel center + size)
            record.lines.append(position)
            record.names.append(label)
            record.coords.append((x / width, y / height, w / width, h / height))
        result.records.append(record)
    bad.close()
    result.issues.append(Issue("image_size_assumed", Severity.WARNING, split=split, file=file,
                               params={"width": width, "height": height}))
    return result


# --------------------------------------------------------------------------- CSV
def read_csv(text: str, split: str, file: str, images_prefix: str, max_chars: int, max_issues: int) -> ReadResult:
    """Read a TensorFlow object-detection CSV (``filename,width,height,class,xmin,ymin,xmax,ymax``).

    Rows with an empty class (and no box) mark background images.
    """
    result = ReadResult(format=CSV)
    try:
        _read_csv_rows(text, split, file, images_prefix, max_chars, max_issues, result)
    except csv.Error as exc:  # e.g. a field over csv.field_size_limit (an unclosed quote)
        result.records = []
        result.issues.append(_invalid(split, file, "CSV", exc))
    return result


def _read_csv_rows(text: str, split: str, file: str, images_prefix: str, max_chars: int, max_issues: int,
                   result: ReadResult) -> None:
    reader = csv.reader(io.StringIO(text))
    header = [h.strip().lower() for h in next(reader, [])]
    if not all(column in header for column in _CSV_COLUMNS):
        result.format = ""
        result.issues.append(Issue("annotation_file_ignored", Severity.WARNING, split=split, file=file))
        return
    index = {column: header.index(column) for column in _CSV_COLUMNS}
    bad = _Bad(split, file, max_issues, result.issues)
    records: dict[str, ImageRecord] = {}
    for line_no, row in enumerate(reader, start=2):
        if not any(cell.strip() for cell in row):
            continue
        cell = {c: (row[i].strip() if i < len(row) else "") for c, i in index.items()}
        record = _image_record(images_prefix, cell["filename"])
        if record is None:
            bad.add(line_no, ",".join(row))
            continue
        record = records.setdefault(record.key, record)
        if not cell["class"] and not any(cell[c] for c in ("xmin", "ymin", "xmax", "ymax")):
            continue  # background image row
        name = _name(cell["class"], max_chars)
        values = [_number(cell[c]) for c in ("width", "height", "xmin", "ymin", "xmax", "ymax")]
        if name is None or None in values or values[0] <= 0 or values[1] <= 0:  # type: ignore[operator]
            record.n_bad += 1
            bad.add(line_no, ",".join(row))
            continue
        width, height, xmin, ymin, xmax, ymax = values  # type: ignore[misc]
        record.lines.append(len(record.lines) + record.n_bad + 1)
        record.names.append(name)
        record.coords.append(_corners_to_yolo(xmin, ymin, xmax, ymax, width, height))
    bad.close()
    result.records = list(records.values())


# --------------------------------------------------------------------------- TFRecord
class _ProtoError(ValueError):
    """Malformed protobuf / TFRecord data."""


def _varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        if pos >= end or shift > 63:
            raise _ProtoError("truncated varint")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _fields(buf: memoryview, pos: int, end: int) -> Iterator[tuple[int, int, int | tuple[int, int]]]:
    """Yield ``(field, wire_type, value)``; length-delimited values are ``(start, end)`` slices."""
    while pos < end:
        tag, pos = _varint(buf, pos, end)
        number, wire = tag >> 3, tag & 7
        if wire == 0:
            value, pos = _varint(buf, pos, end)
            yield number, wire, value
        elif wire == 2:
            length, pos = _varint(buf, pos, end)
            if pos + length > end:
                raise _ProtoError("length out of range")
            yield number, wire, (pos, pos + length)
            pos += length
        elif wire == 5:
            if pos + 4 > end:
                raise _ProtoError("truncated fixed32")
            yield number, wire, (pos, pos + 4)
            pos += 4
        elif wire == 1:
            if pos + 8 > end:
                raise _ProtoError("truncated fixed64")
            yield number, wire, (pos, pos + 8)
            pos += 8
        else:
            raise _ProtoError(f"unsupported wire type {wire}")


#: Feature keys used from a TF object-detection ``tf.train.Example`` (image bytes are never read).
_TF_KEYS = frozenset({"image/filename", "image/width", "image/height", "image/object/bbox/xmin",
                      "image/object/bbox/xmax", "image/object/bbox/ymin", "image/object/bbox/ymax",
                      "image/object/class/text", "image/object/class/label"})


def _feature_values(buf: memoryview, start: int, end: int) -> list[object]:
    """Decode one ``Feature`` (bytes / float / int64 list)."""
    values: list[object] = []
    for kind, wire, span in _fields(buf, start, end):
        if wire != 2:
            continue
        s, e = span  # type: ignore[misc]
        for _, item_wire, item in _fields(buf, s, e):
            if kind == 1 and item_wire == 2:                       # BytesList
                a, b = item  # type: ignore[misc]
                values.append(bytes(buf[a:b]).decode("utf-8", errors="replace"))
            elif kind == 2 and item_wire == 2:                     # FloatList, packed
                a, b = item  # type: ignore[misc]
                values.extend(struct.unpack(f"<{(b - a) // 4}f", buf[a:a + (b - a) // 4 * 4]))
            elif kind == 2 and item_wire == 5:
                a, _b = item  # type: ignore[misc]
                values.append(struct.unpack("<f", buf[a:a + 4])[0])
            elif kind == 3 and item_wire == 2:                     # Int64List, packed
                a, b = item  # type: ignore[misc]
                while a < b:
                    number, a = _varint(buf, a, b)
                    values.append(number - (1 << 64) if number >> 63 else number)
            elif kind == 3 and item_wire == 0:
                values.append(item)
    return values


def _example_features(buf: memoryview, start: int, end: int) -> dict[str, list[object]]:
    features: dict[str, list[object]] = {}
    for number, wire, span in _fields(buf, start, end):           # Example.features = 1
        if number != 1 or wire != 2:
            continue
        s, e = span  # type: ignore[misc]
        for entry_no, entry_wire, entry in _fields(buf, s, e):    # Features.feature map entries
            if entry_no != 1 or entry_wire != 2:
                continue
            a, b = entry  # type: ignore[misc]
            key, value = None, None
            for f_no, f_wire, f_span in _fields(buf, a, b):
                if f_no == 1 and f_wire == 2:
                    k0, k1 = f_span  # type: ignore[misc]
                    key = bytes(buf[k0:k1]).decode("utf-8", errors="replace")
                elif f_no == 2 and f_wire == 2:
                    value = f_span
            if key in _TF_KEYS and value is not None:
                features[key] = _feature_values(buf, *value)  # type: ignore[misc]
    return features


def _tfrecords(data: bytes) -> Iterator[tuple[int, int]]:
    """Yield ``(start, end)`` of each record payload (length + CRC framing; CRCs are not verified)."""
    pos, size = 0, len(data)
    while pos < size:
        if pos + 12 > size:
            raise _ProtoError("truncated record header")
        (length,) = struct.unpack_from("<Q", data, pos)
        start = pos + 12
        if start + length + 4 > size:
            raise _ProtoError("record length out of range")
        yield start, start + length
        pos = start + length + 4


def parse_label_map(text: str, max_chars: int) -> dict[int, str]:
    """Parse a TF ``label_map.pbtxt`` → ``{id: name}`` (``display_name`` used when ``name`` is missing)."""
    names: dict[int, str] = {}
    for block in re.findall(r"item\s*\{([^{}]*)\}", text):  # [^{}] keeps the scan linear (no ReDoS)
        ident = re.search(r"\bid\s*:\s*(-?\d+)", block)
        name = re.search(r"\bname\s*:\s*['\"]([^'\"]*)['\"]", block) or \
            re.search(r"\bdisplay_name\s*:\s*['\"]([^'\"]*)['\"]", block)
        clean = _name(name.group(1), max_chars) if name else None
        if ident and clean:
            names.setdefault(int(ident.group(1)), clean)
    return names


def read_tfrecord(data: bytes, split: str, file: str, images_prefix: str, label_map: dict[int, str],
                  max_chars: int, max_issues: int) -> ReadResult:
    """Read a TF object-detection TFRecord file (normalized ``xmin/xmax/ymin/ymax`` per object)."""
    result = ReadResult(format=TFRECORD)
    bad = _Bad(split, file, max_issues, result.issues)
    view = memoryview(data)
    try:
        for number, (start, end) in enumerate(_tfrecords(data), start=1):
            feats = _example_features(view, start, end)
            names = feats.get("image/filename") or [""]
            record = (_image_record(images_prefix, str(names[0]))
                      or ImageRecord(key=f"record_{number}", file=f"{file}#{number}"))
            boxes = [feats.get(f"image/object/bbox/{k}", []) for k in ("xmin", "ymin", "xmax", "ymax")]
            texts, labels = feats.get("image/object/class/text", []), feats.get("image/object/class/label", [])
            for position in range(max(len(b) for b in boxes)):
                corners = [_number(b[position]) if position < len(b) else None for b in boxes]
                label = texts[position] if position < len(texts) and texts[position] else None
                if label is None and position < len(labels):
                    label = label_map.get(labels[position])  # type: ignore[arg-type]
                class_name = _name(label, max_chars)
                if class_name is None or None in corners:
                    record.n_bad += 1
                    bad.add(number, {"object": position + 1, "class": label, "bbox": corners})
                    continue
                xmin, ymin, xmax, ymax = corners  # type: ignore[misc]
                record.lines.append(position + 1)
                record.names.append(class_name)
                record.coords.append(_corners_to_yolo(xmin, ymin, xmax, ymax, 1.0, 1.0))
            result.records.append(record)
    except (_ProtoError, struct.error) as exc:
        result.issues.append(_invalid(split, file, "TFRecord", exc))
    bad.close()
    if label_map:
        result.categories = [label_map[i] for i in sorted(label_map)]
    return result
