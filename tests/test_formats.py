"""Tests for the non-YOLO detection formats (Pascal VOC, COCO, CreateML, CSV, TFRecord).

Every dataset is synthetic; image files are zero-byte placeholders (only their names are read).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from searchingtih.core import formats
from searchingtih.core.loader import LoadOptions, load_dataset
from searchingtih.core.pipeline import run_analysis


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _codes(dataset) -> list[str]:
    return [issue.code for issue in dataset.issues]


# ----------------------------------------------------------------------------- builders
def _voc_xml(objects: list[tuple[str, int, int, int, int]], width: int = 200, height: int = 100) -> str:
    body = "".join(f"<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax>"
                   f"<ymax>{d}</ymax></bndbox></object>" for n, a, b, c, d in objects)
    return (f'<?xml version="1.0" encoding="utf-8"?><annotation><filename>x.jpg</filename>'
            f"<size><width>{width}</width><height>{height}</height><depth>3</depth></size>{body}</annotation>")


def _coco(images: list[tuple[int, str]], annotations: list[tuple[int, int, list[float]]]) -> str:
    return json.dumps({
        "categories": [{"id": 0, "name": "vehicles", "supercategory": "none"},
                       {"id": 1, "name": "car", "supercategory": "vehicles"},
                       {"id": 2, "name": "bus", "supercategory": "vehicles"}],
        "images": [{"id": i, "file_name": name, "width": 200, "height": 100} for i, name in images],
        "annotations": [{"id": k, "image_id": i, "category_id": c, "bbox": box, "iscrowd": 0}
                        for k, (i, c, box) in enumerate(annotations)],
    })


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _len_field(number: int, payload: bytes) -> bytes:
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _feature(kind: str, values: list) -> bytes:
    if kind == "bytes":
        inner = b"".join(_len_field(1, v.encode()) for v in values)
        return _len_field(1, inner)
    if kind == "float":
        return _len_field(2, _len_field(1, struct.pack(f"<{len(values)}f", *values)))
    return _len_field(3, _len_field(1, b"".join(_varint(v) for v in values)))


def _example(features: dict[str, tuple[str, list]]) -> bytes:
    entries = b"".join(_len_field(1, _len_field(1, k.encode()) + _len_field(2, _feature(*v)))
                       for k, v in features.items())
    return _len_field(1, entries)


def _tfrecord(examples: list[bytes]) -> bytes:
    return b"".join(struct.pack("<Q", len(e)) + b"\0" * 4 + e + b"\0" * 4 for e in examples)


# ----------------------------------------------------------------------------- Pascal VOC
def test_voc_dataset_is_converted_to_normalized_boxes(tmp_path: Path) -> None:
    root = tmp_path / "voc"
    (root / "train").mkdir(parents=True)
    (root / "train" / "a.xml").write_text(_voc_xml([("dog", 0, 0, 100, 50), ("cat", 100, 50, 200, 100)]), "utf-8")
    (root / "train" / "b.xml").write_text(_voc_xml([]), "utf-8")
    (root / "valid").mkdir()
    (root / "valid" / "c.xml").write_text(_voc_xml([("dog", 50, 25, 150, 75)]), "utf-8")
    for name in ("train/a.jpg", "train/b.jpg", "valid/c.jpg"):
        _touch(root / name)

    ds = load_dataset(root)

    assert ds.format == formats.VOC
    assert ds.class_names == ["cat", "dog"]                        # alphabetical without a class file
    assert ds.num_label_files == 3 and ds.num_boxes == 3
    first = ds.boxes.iloc[0]
    assert (first["x_center"], first["y_center"], first["width"], first["height"]) == (0.25, 0.25, 0.5, 0.5)
    assert ds.files.set_index("key").loc["b", "is_empty"]          # background image
    assert "label_without_image" not in _codes(ds) and "image_without_label" not in _codes(ds)
    assert "no_class_file" not in _codes(ds)


def test_voc_rejects_doctype_and_reports_bad_objects(tmp_path: Path) -> None:
    root = tmp_path / "voc"
    (root / "train" / "annotations").mkdir(parents=True)
    evil = '<?xml version="1.0"?><!DOCTYPE a [<!ENTITY x "y">]><annotation>&x;</annotation>'
    (root / "train" / "annotations" / "evil.xml").write_text(evil, "utf-8")
    broken = _voc_xml([("dog", 0, 0, 10, 10)]).replace("<xmax>10</xmax>", "<xmax>abc</xmax>")
    (root / "train" / "annotations" / "bad.xml").write_text(broken, "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False))

    invalid = [i for i in ds.issues if i.code == "annotation_file_invalid"]
    assert len(invalid) == 1 and invalid[0].file == "train/annotations/evil.xml"
    assert any(i.code == "bad_annotation" and i.line == 1 for i in ds.issues)
    assert int(ds.files["n_bad_lines"].sum()) == 1


def test_classes_txt_fixes_the_class_order(tmp_path: Path) -> None:
    root = tmp_path / "voc"
    (root / "train").mkdir(parents=True)
    (root / "classes.txt").write_text("dog\ncat\n", "utf-8")
    (root / "train" / "a.xml").write_text(_voc_xml([("cat", 0, 0, 10, 10), ("bird", 0, 0, 5, 5)]), "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False))

    assert ds.class_names == ["dog", "cat", "bird"]               # file order first, unknown names after
    assert ds.boxes["class_id"].tolist() == [1, 2]


# ----------------------------------------------------------------------------- COCO
def test_coco_dataset_roboflow_layout(tmp_path: Path) -> None:
    root = tmp_path / "coco"
    for split in ("train", "valid"):
        (root / split).mkdir(parents=True)
    (root / "train" / "_annotations.coco.json").write_text(
        _coco([(1, "a.jpg"), (2, "b.jpg"), (3, "c.jpg")],
              [(1, 1, [0, 0, 100, 50]), (1, 2, [100, 50, 100, 50]), (2, 2, [50, 25, 100, 50]),
               (9, 1, [0, 0, 1, 1])]), "utf-8")                       # image 9 does not exist
    (root / "valid" / "_annotations.coco.json").write_text(_coco([(1, "d.jpg")], [(1, 1, [0, 0, 20, 10])]), "utf-8")
    for name in ("train/a.jpg", "train/b.jpg", "train/c.jpg", "valid/d.jpg"):
        _touch(root / name)

    ds = load_dataset(root)

    assert ds.format == formats.COCO
    assert ds.class_names == ["car", "bus"]                          # Roboflow placeholder category dropped
    assert ds.classes.source == "_annotations.coco.json"
    assert ds.num_label_files == 4 and ds.num_boxes == 4
    assert ds.files.set_index("key").loc["c", "is_empty"]
    assert set(ds.boxes["file"].astype(str)) >= {"train/a.jpg", "valid/d.jpg"}
    assert ds.boxes.iloc[0][["x_center", "y_center", "width", "height"]].tolist() == [0.25, 0.25, 0.5, 0.5]
    assert [i.code for i in ds.issues if i.severity.value == "error"] == ["bad_annotation"]
    assert "image_without_label" not in _codes(ds)


def test_non_detection_json_is_ignored_with_a_warning(tmp_path: Path) -> None:
    root = tmp_path / "other"
    (root / "train").mkdir(parents=True)
    (root / "train" / "meta.json").write_text('{"hello": 1}', "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False))

    assert "annotation_file_ignored" in _codes(ds) and ds.num_label_files == 0


def test_annotation_file_size_limit(tmp_path: Path) -> None:
    root = tmp_path / "coco"
    (root / "train").mkdir(parents=True)
    (root / "train" / "_annotations.coco.json").write_text(_coco([(1, "a.jpg")], []), "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False, max_annotation_file_bytes=10))

    assert "file_too_large" in _codes(ds)


# ----------------------------------------------------------------------------- CreateML
def test_createml_uses_the_configured_image_size(tmp_path: Path) -> None:
    root = tmp_path / "cml"
    (root / "train").mkdir(parents=True)
    data = [{"image": "a.jpg", "annotations": [{"label": "car", "coordinates": {"x": 50, "y": 50, "width": 20, "height": 10}}]},
            {"image": "b.jpg", "annotations": []}]
    (root / "train" / "_annotations.createml.json").write_text(json.dumps(data), "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False, createml_image_size=100))

    assert ds.format == formats.CREATEML
    assert ds.boxes.iloc[0][["x_center", "y_center", "width", "height"]].tolist() == [0.5, 0.5, 0.2, 0.1]
    assert ds.num_label_files == 2
    assumed = [i for i in ds.issues if i.code == "image_size_assumed"]
    assert assumed and assumed[0].params == {"width": 100, "height": 100}


# ----------------------------------------------------------------------------- CSV
def test_csv_dataset(tmp_path: Path) -> None:
    root = tmp_path / "csv"
    (root / "train").mkdir(parents=True)
    (root / "train" / "_annotations.csv").write_text(
        "filename,width,height,class,xmin,ymin,xmax,ymax\n"
        "a.jpg,200,100,car,0,0,100,50\n"
        "a.jpg,200,100,bus,100,50,200,100\n"
        "b.jpg,200,100,,,,,\n"
        "c.jpg,200,100,car,x,0,1,1\n", "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False))

    assert ds.format == formats.CSV
    assert ds.class_names == ["bus", "car"]
    assert ds.num_label_files == 3 and ds.num_boxes == 2
    bad = [i for i in ds.issues if i.code == "bad_annotation"]
    assert len(bad) == 1 and bad[0].line == 5 and bad[0].file == "train/_annotations.csv"


# ----------------------------------------------------------------------------- TFRecord
def test_tfrecord_dataset_with_label_map(tmp_path: Path) -> None:
    root = tmp_path / "tf"
    (root / "train").mkdir(parents=True)
    with_text = _example({"image/filename": ("bytes", ["a.jpg"]), "image/encoded": ("bytes", ["<jpeg bytes>"]),
                          "image/object/bbox/xmin": ("float", [0.0]), "image/object/bbox/xmax": ("float", [0.5]),
                          "image/object/bbox/ymin": ("float", [0.0]), "image/object/bbox/ymax": ("float", [0.5]),
                          "image/object/class/text": ("bytes", ["car"]), "image/object/class/label": ("int", [1])})
    by_label = _example({"image/filename": ("bytes", ["b.jpg"]),
                         "image/object/bbox/xmin": ("float", [0.25]), "image/object/bbox/xmax": ("float", [0.75]),
                         "image/object/bbox/ymin": ("float", [0.25]), "image/object/bbox/ymax": ("float", [0.75]),
                         "image/object/class/label": ("int", [2])})
    (root / "train" / "objects.tfrecord").write_bytes(_tfrecord([with_text, by_label]))
    (root / "train" / "objects_label_map.pbtxt").write_text(
        "item {\n  id: 1\n  name: 'car'\n}\nitem {\n  id: 2\n  name: \"bus\"\n}\n", "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False))

    assert ds.format == formats.TFRECORD
    assert ds.class_names == ["car", "bus"]
    assert ds.boxes["class_id"].tolist() == [0, 1]
    assert ds.boxes.iloc[1][["x_center", "y_center", "width", "height"]].tolist() == [0.5, 0.5, 0.5, 0.5]


def test_truncated_tfrecord_is_reported(tmp_path: Path) -> None:
    root = tmp_path / "tf"
    (root / "train").mkdir(parents=True)
    (root / "train" / "x.tfrecord").write_bytes(struct.pack("<Q", 10_000) + b"\0" * 20)

    ds = load_dataset(root, LoadOptions(check_image_names=False))

    assert "annotation_file_invalid" in _codes(ds)


# ----------------------------------------------------------------------------- precedence / pipeline
def test_yolo_labels_win_over_other_annotation_files(tmp_path: Path) -> None:
    root = tmp_path / "mixed"
    (root / "train" / "labels").mkdir(parents=True)
    (root / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n", "utf-8")
    (root / "train" / "labels" / "a.xml").write_text(_voc_xml([("dog", 0, 0, 10, 10)]), "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False))

    assert ds.format == formats.YOLO and ds.num_boxes == 1


@pytest.mark.parametrize("fmt", ["voc", "coco"])
def test_full_analysis_runs_on_converted_formats(tmp_path: Path, fmt: str) -> None:
    root = tmp_path / fmt
    for split, count in (("train", 12), ("valid", 4)):
        (root / split).mkdir(parents=True)
        if fmt == "voc":
            for i in range(count):
                (root / split / f"{split}_{i}.xml").write_text(
                    _voc_xml([("car", i, i, 50 + i, 40 + i), ("bus", 100, 20, 150 + i, 80)]), "utf-8")
        else:
            images = [(i + 1, f"{split}_{i}.jpg") for i in range(count)]
            anns = [(i + 1, 1 + i % 2, [i, i, 50.0, 40.0]) for i in range(count)]
            (root / split / "_annotations.coco.json").write_text(_coco(images, anns), "utf-8")

    result = run_analysis(root)

    assert result.dataset.format == fmt
    assert result.distribution.class_boxes.loc[:, "all"].sum() == result.dataset.num_boxes
    assert result.recommendations


# ----------------------------------------------------------------------------- hardening (security review)
@pytest.mark.parametrize("name", ["/", ".", "./", "//", "../.."])
def test_degenerate_image_names_are_bad_entries_not_crashes(tmp_path: Path, name: str) -> None:
    """Image names that reduce to an empty path are reported, never raise."""
    root = tmp_path / "coco"
    (root / "train").mkdir(parents=True)
    (root / "train" / "_annotations.coco.json").write_text(
        json.dumps({"images": [{"id": 1, "file_name": name, "width": 10, "height": 10}], "annotations": [],
                    "categories": []}), "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False))

    assert ds.num_label_files == 0 and "bad_annotation" in _codes(ds)


def test_display_paths_are_normalized(tmp_path: Path) -> None:
    """``..``, drive letters and backslashes never appear in displayed image paths."""
    root = tmp_path / "csv"
    (root / "train").mkdir(parents=True)
    (root / "train" / "_annotations.csv").write_text(
        "filename,width,height,class,xmin,ymin,xmax,ymax\n"
        "../../etc/passwd,10,10,a,0,0,5,5\nC:\\Windows\\x.jpg,10,10,a,0,0,5,5\n", "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False))

    assert sorted(ds.files["file"]) == ["train/Windows/x.jpg", "train/etc/passwd"]


def test_label_map_parsing_is_linear() -> None:
    """A pathological label map (no closing braces) is parsed quickly (no ReDoS)."""
    import time

    start = time.perf_counter()
    assert formats.parse_label_map("item{" * 200_000, 256) == {}
    assert time.perf_counter() - start < 2.0


def test_class_count_is_capped(tmp_path: Path) -> None:
    """Distinct class names beyond max_class_id + 1 are dropped and reported."""
    root = tmp_path / "csv"
    (root / "train").mkdir(parents=True)
    rows = "".join(f"a.jpg,10,10,c{i:03d},0,0,5,5\n" for i in range(5))
    (root / "train" / "_annotations.csv").write_text("filename,width,height,class,xmin,ymin,xmax,ymax\n" + rows, "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False, max_class_id=2))

    assert ds.class_names == ["c000", "c001", "c002"] and ds.num_boxes == 3
    assert "too_many_classes" in _codes(ds) and int(ds.files["n_bad_lines"].sum()) == 2


def test_lone_surrogates_in_names_are_replaced(tmp_path: Path) -> None:
    """Invalid UTF-16 surrogates in class names cannot break report rendering."""
    root = tmp_path / "coco"
    (root / "train").mkdir(parents=True)
    (root / "train" / "_annotations.coco.json").write_text(
        '{"images": [{"id": 1, "file_name": "a.jpg", "width": 10, "height": 10}],'
        ' "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5]}],'
        ' "categories": [{"id": 1, "name": "cat\\ud800"}]}', "utf-8")

    ds = load_dataset(root, LoadOptions(check_image_names=False))

    assert ds.class_names == ["cat?"]
