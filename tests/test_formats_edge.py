"""Edge cases of the non-YOLO detection formats not covered by ``test_formats.py``.

Layouts and split aliases, text encodings, malformed COCO/CreateML/CSV/TFRecord content, image
name matching, leakage and validation on converted boxes, and the full pipeline per format.
Every dataset is synthetic; image files are zero-byte placeholders (only their names are read).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from searchingtih.core import formats
from searchingtih.core.issues import Severity
from searchingtih.core.leakage import analyze_leakage
from searchingtih.core.loader import LoadOptions, load_dataset
from searchingtih.core.pipeline import run_analysis
from searchingtih.core.validation import validate_dataset
from tests.fixtures.synthetic import write_raw
from tests.test_formats import _example, _feature, _len_field, _tfrecord, _varint, _voc_xml

NO_IMAGES = LoadOptions(check_image_names=False)
COCO_FILE = "_annotations.coco.json"
CSV_HEADER = "filename,width,height,class,xmin,ymin,xmax,ymax\n"


def _touch(root: Path, *names: str) -> None:
    for name in names:
        write_raw(root, name, b"")


def _codes(issues) -> list[str]:
    return [issue.code for issue in issues]


def _coords(ds, row: int) -> list[float]:
    return ds.boxes.iloc[row][["x_center", "y_center", "width", "height"]].tolist()


def _coco_doc(images: list[dict], annotations: list[dict], categories: object = None) -> str:
    cats = [{"id": 1, "name": "car"}, {"id": 2, "name": "bus"}] if categories is None else categories
    return json.dumps({"categories": cats, "images": images, "annotations": annotations})


def _img(image_id: object, name: str, width: object = 200, height: object = 100) -> dict:
    return {"id": image_id, "file_name": name, "width": width, "height": height}


def _ann(image_id: object, bbox: object, category: object = 1, **extra: object) -> dict:
    return {"image_id": image_id, "category_id": category, "bbox": bbox, **extra}


def _tf_object_example(filename: str, boxes: list[tuple[float, float, float, float]],
                       labels: list[int] | None = None, texts: list[str] | None = None) -> bytes:
    """Packed TF example; ``boxes`` are normalized ``(xmin, ymin, xmax, ymax)``."""
    features: dict[str, tuple[str, list]] = {"image/filename": ("bytes", [filename])}
    for i, key in enumerate(("xmin", "ymin", "xmax", "ymax")):
        features[f"image/object/bbox/{key}"] = ("float", [b[i] for b in boxes])
    if labels is not None:
        features["image/object/class/label"] = ("int", labels)
    if texts is not None:
        features["image/object/class/text"] = ("bytes", texts)
    return _example(features)


def _unpacked(kind: str, values: list) -> bytes:
    """Feature with one protobuf field per value (non-packed FloatList / Int64List)."""
    if kind == "float":
        return _len_field(2, b"".join(_varint(1 << 3 | 5) + struct.pack("<f", v) for v in values))
    return _len_field(3, b"".join(_varint(1 << 3 | 0) + _varint(v) for v in values))


def _raw_example(features: dict[str, bytes]) -> bytes:
    entries = b"".join(_len_field(1, _len_field(1, k.encode()) + _len_field(2, v)) for k, v in features.items())
    return _len_field(1, entries)


# ============================================================================ layouts / split names
def test_voc_type_first_layout_with_val_alias(tmp_path: Path) -> None:
    """Ultralytics layout (labels/<split>, images/<split>) works for VOC XML; ``val`` maps to valid."""
    root = tmp_path / "voc"
    write_raw(root, "labels/train/a.xml", _voc_xml([("dog", 0, 0, 100, 50)]))
    write_raw(root, "labels/val/b.xml", _voc_xml([("cat", 0, 0, 10, 10)]))
    _touch(root, "images/train/a.jpg", "images/val/b.jpg")

    ds = load_dataset(root)

    assert ds.format == formats.VOC
    assert list(ds.splits) == ["train", "valid"]
    assert ds.files.set_index("key")["split"].astype(str).to_dict() == {"a": "train", "b": "valid"}
    assert _coords(ds, 0) == [0.25, 0.25, 0.5, 0.5]
    assert "image_without_label" not in _codes(ds.issues) and "label_without_image" not in _codes(ds.issues)


def test_voc_annotations_subfolder_matches_images_folder(tmp_path: Path) -> None:
    """``train/annotations/*.xml`` is the label folder; ``train/images`` is listed for orphans."""
    root = tmp_path / "voc"
    write_raw(root, "train/annotations/a.xml", _voc_xml([("dog", 0, 0, 10, 10)]))
    _touch(root, "train/images/a.jpg", "train/images/extra.png")

    ds = load_dataset(root)

    assert ds.files["file"].astype(str).tolist() == ["train/annotations/a.xml"]
    orphans = [i for i in ds.issues if i.code == "image_without_label"]
    assert [(i.split, i.params["image"]) for i in orphans] == [("train", "extra")]
    assert "label_without_image" not in _codes(ds.issues)


@pytest.mark.parametrize("alias", ["val", "validation", "Validation"])
def test_coco_validation_split_aliases(tmp_path: Path, alias: str) -> None:
    """``val`` / ``validation`` (any case) folders become the canonical ``valid`` split."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc([_img(1, "a.jpg")], [_ann(1, [0, 0, 20, 10])]))
    write_raw(root, f"{alias}/{COCO_FILE}", _coco_doc([_img(1, "b.jpg")], [_ann(1, [0, 0, 20, 10])]))

    ds = load_dataset(root, NO_IMAGES)

    assert ds.format == formats.COCO and list(ds.splits) == ["train", "valid"]
    valid = ds.files[ds.files["split"] == "valid"]
    assert valid["file"].astype(str).tolist() == [f"{alias}/b.jpg"]
    assert not [i for i in ds.issues if i.code == "missing_split" and i.split == "valid"]


def test_coco_val_and_validation_both_present_uses_val(tmp_path: Path) -> None:
    """Two folders for the same split: the first alias (``val``) is used and the clash is reported."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc([_img(1, "a.jpg")], []))
    write_raw(root, f"val/{COCO_FILE}", _coco_doc([_img(1, "v.jpg")], []))
    write_raw(root, f"validation/{COCO_FILE}", _coco_doc([_img(1, "w.jpg"), _img(2, "x.jpg")], []))

    ds = load_dataset(root, NO_IMAGES)

    clash = [i for i in ds.issues if i.code == "duplicate_split_alias"]
    assert len(clash) == 1 and clash[0].params == {"used": "val", "ignored": "validation"}
    assert ds.files.loc[ds.files["split"] == "valid", "key"].tolist() == ["v"]


def test_missing_test_split_is_only_info(tmp_path: Path) -> None:
    """A COCO set with train/valid only: the absent test split is an INFO note, not a warning."""
    root = tmp_path / "coco"
    for split in ("train", "valid"):
        write_raw(root, f"{split}/{COCO_FILE}", _coco_doc([_img(1, "a.jpg")], [_ann(1, [0, 0, 20, 10])]))

    ds = load_dataset(root, NO_IMAGES)

    missing = [i for i in ds.issues if i.code == "missing_split"]
    assert [(i.split, i.severity) for i in missing] == [("test", Severity.INFO)]
    assert not [i for i in ds.issues if i.severity is Severity.ERROR]


# ============================================================================ encodings
def test_voc_xml_with_utf8_bom(tmp_path: Path) -> None:
    """A UTF-8 BOM before ``<?xml`` is stripped; non-ASCII class names survive."""
    root = tmp_path / "voc"
    write_raw(root, "train/a.xml", b"\xef\xbb\xbf" + _voc_xml([("köpek", 0, 0, 10, 10)]).encode("utf-8"))

    ds = load_dataset(root, NO_IMAGES)

    assert ds.class_names == ["köpek"] and ds.num_boxes == 1
    assert ds.files["encoding"].tolist() == ["utf-8-sig"]
    assert "annotation_file_invalid" not in _codes(ds.issues)


def test_voc_xml_in_cp1254(tmp_path: Path) -> None:
    """A Windows-1254 XML (declared as such) with Turkish letters decodes via the cp1254 fallback."""
    root = tmp_path / "voc"
    xml = _voc_xml([("kuş", 0, 0, 10, 10), ("ışık", 0, 0, 5, 5)])
    xml = xml.replace('encoding="utf-8"', 'encoding="windows-1254"')
    write_raw(root, "train/a.xml", xml, encoding="cp1254")

    ds = load_dataset(root, NO_IMAGES)

    assert ds.class_names == ["kuş", "ışık"] and ds.num_boxes == 2   # alphabetical: k < U+0131
    assert ds.files["encoding"].tolist() == ["cp1254"]


def test_voc_xml_in_utf16_with_declaration(tmp_path: Path) -> None:
    """UTF-16 XML (BOM + ``encoding="UTF-16"`` declaration) is parsed, not rejected."""
    root = tmp_path / "voc"
    write_raw(root, "train/a.xml", _voc_xml([("dog", 0, 0, 100, 50)]).replace('"utf-8"', '"UTF-16"'),
              encoding="utf-16")

    ds = load_dataset(root, NO_IMAGES)

    assert "annotation_file_invalid" not in _codes(ds.issues)
    assert ds.num_boxes == 1 and _coords(ds, 0) == [0.25, 0.25, 0.5, 0.5]


def test_truncated_xml_is_reported_not_raised(tmp_path: Path) -> None:
    """Malformed XML yields one ``annotation_file_invalid`` error; other files still load."""
    root = tmp_path / "voc"
    write_raw(root, "train/a.xml", _voc_xml([("dog", 0, 0, 10, 10)])[:-20])
    write_raw(root, "train/b.xml", _voc_xml([("dog", 0, 0, 10, 10)]))

    ds = load_dataset(root, NO_IMAGES)

    invalid = [i for i in ds.issues if i.code == "annotation_file_invalid"]
    assert [i.file for i in invalid] == ["train/a.xml"]
    assert ds.files["key"].tolist() == ["b"]


def test_csv_with_utf8_bom(tmp_path: Path) -> None:
    """The BOM must not glue onto the first header (``\\ufefffilename``) and hide the CSV."""
    root = tmp_path / "csv"
    write_raw(root, "train/_annotations.csv", b"\xef\xbb\xbf" + (CSV_HEADER + "a.jpg,200,100,car,0,0,100,50\n").encode())

    ds = load_dataset(root, NO_IMAGES)

    assert ds.format == formats.CSV and ds.num_boxes == 1
    assert "annotation_file_ignored" not in _codes(ds.issues)
    assert ds.files["encoding"].tolist() == ["utf-8-sig"]


def test_csv_in_cp1254(tmp_path: Path) -> None:
    """A cp1254 CSV (Excel on Turkish Windows) keeps Turkish class names."""
    root = tmp_path / "csv"
    write_raw(root, "train/_annotations.csv", CSV_HEADER + "a.jpg,200,100,taşıt,0,0,100,50\n",
              encoding="cp1254")

    ds = load_dataset(root, NO_IMAGES)

    assert ds.class_names == ["taşıt"] and ds.files["encoding"].tolist() == ["cp1254"]


# ============================================================================ COCO / JSON
def test_empty_json_file_is_invalid(tmp_path: Path) -> None:
    """A zero-byte ``.json`` is an unreadable annotation file (error), not a crash."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", b"")

    ds = load_dataset(root, NO_IMAGES)

    invalid = [i for i in ds.issues if i.code == "annotation_file_invalid"]
    assert len(invalid) == 1 and invalid[0].params["format"] == "JSON" and invalid[0].split == "train"
    assert ds.num_label_files == 0 and ds.num_boxes == 0


def test_json_empty_list_is_ignored(tmp_path: Path) -> None:
    """``[]`` is neither COCO nor CreateML: skipped with a warning."""
    root = tmp_path / "json"
    write_raw(root, "train/a.json", "[]")

    ds = load_dataset(root, NO_IMAGES)

    ignored = [i for i in ds.issues if i.code == "annotation_file_ignored"]
    assert len(ignored) == 1 and ignored[0].severity is Severity.WARNING and ignored[0].file == "train/a.json"
    assert ds.num_label_files == 0


def test_coco_with_empty_images_list(tmp_path: Path) -> None:
    """Annotations pointing at no image are each a ``bad_annotation``; no file rows are created."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc([], [_ann(1, [0, 0, 1, 1]), _ann(2, [0, 0, 1, 1])]))

    ds = load_dataset(root, NO_IMAGES)

    bad = [i for i in ds.issues if i.code == "bad_annotation"]
    assert [i.line for i in bad] == [1, 2]
    assert ds.format == formats.COCO and ds.num_label_files == 0 and ds.class_names == ["car", "bus"]


def test_coco_duplicate_image_id_first_entry_wins(tmp_path: Path) -> None:
    """Two image entries with the same id: annotations attach to the first entry only."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}",
              _coco_doc([_img(1, "a.jpg"), _img(1, "b.jpg")], [_ann(1, [0, 0, 20, 10])]))

    ds = load_dataset(root, NO_IMAGES)

    assert ds.files["key"].tolist() == ["a"] and ds.files["n_boxes"].tolist() == [1]


def test_coco_duplicate_image_id_is_reported(tmp_path: Path) -> None:
    """The dropped duplicate-id image entry should leave a finding on the annotation file."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}",
              _coco_doc([_img(1, "a.jpg"), _img(1, "b.jpg")], [_ann(1, [0, 0, 20, 10])]))

    ds = load_dataset(root, NO_IMAGES)

    assert any(i.file == f"train/{COCO_FILE}" for i in ds.issues)


def test_coco_same_file_name_twice_is_a_within_split_duplicate(tmp_path: Path) -> None:
    """Two ids for one ``file_name`` with identical boxes → two rows, flagged as duplicate label files."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc(
        [_img(1, "a.jpg"), _img(2, "a.jpg")], [_ann(1, [0, 0, 20, 10]), _ann(2, [0, 0, 20, 10])]))

    ds = load_dataset(root, NO_IMAGES)
    leakage = analyze_leakage(ds)

    assert ds.files["key"].tolist() == ["a", "a"]
    dup = [i for i in leakage.issues if i.code == "duplicate_label_files"]
    assert len(dup) == 1 and dup[0].params["count"] == 1


def test_coco_invalid_bbox_and_category_variants(tmp_path: Path) -> None:
    """Missing / short / string / NaN / bool bbox and unknown / string category ids are bad annotations.

    Image 200x100. Accepted: numeric-string bbox ``["0","0","20","10"]`` → (0.05, 0.05, 0.1, 0.1).
    """
    anns = [
        {"image_id": 1, "category_id": 1},                    # 1 bbox missing
        _ann(1, [0, 0, 10]),                                  # 2 three values
        _ann(1, "0,0,10,10"),                                 # 3 bbox is a string
        _ann(1, ["0", "0", "20", "10"]),                      # 4 numeric strings → accepted
        _ann(1, [0, 0, float("nan"), 10]),                    # 5 NaN
        _ann(1, [0, 0, 10, 10], category=99),                 # 6 undefined category
        _ann(1, [0, 0, 10, 10], category="1"),                # 7 category id as string
        _ann(1, [True, 0, 10, 10]),                           # 8 bool coordinate
        _ann(1, [0, 0, float("inf"), 10]),                    # 9 inf
    ]
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc([_img(1, "a.jpg")], anns))

    ds = load_dataset(root, NO_IMAGES)

    bad = [i for i in ds.issues if i.code == "bad_annotation"]
    assert [i.line for i in bad] == [1, 2, 3, 5, 6, 7, 8, 9]
    assert ds.num_boxes == 1 and ds.boxes["line"].tolist() == [4]
    assert _coords(ds, 0) == pytest.approx([0.05, 0.05, 0.1, 0.1])
    assert ds.files["n_bad_lines"].tolist() == [8]


def test_coco_missing_image_size_makes_objects_bad(tmp_path: Path) -> None:
    """Without (or with zero) width/height the boxes cannot be normalized → bad annotations."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc(
        [_img(1, "a.jpg", width=None), _img(2, "b.jpg", height=0)],
        [_ann(1, [0, 0, 10, 10]), _ann(2, [0, 0, 10, 10])]))

    ds = load_dataset(root, NO_IMAGES)

    assert ds.num_boxes == 0 and ds.num_label_files == 2
    assert _codes(ds.issues).count("bad_annotation") == 2


def test_coco_negative_bbox_size_reaches_validation(tmp_path: Path) -> None:
    """A negative COCO width is kept (not dropped) so validation reports ``non_positive_size``."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc([_img(1, "a.jpg")], [_ann(1, [50, 10, -20, 10])]))

    ds = load_dataset(root, NO_IMAGES)
    result = validate_dataset(ds)

    assert ds.num_boxes == 1 and ds.boxes["width"].tolist() == [pytest.approx(-0.1)]
    assert result.findings["code"].astype(str).tolist() == ["non_positive_size"]


def test_coco_iscrowd_boxes_are_loaded_as_ordinary_boxes(tmp_path: Path) -> None:
    """Current behaviour: ``iscrowd`` is ignored, a crowd box counts like any other box."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc(
        [_img(1, "a.jpg")], [_ann(1, [0, 0, 200, 100], iscrowd=1), _ann(1, [0, 0, 20, 10], iscrowd=0)]))

    ds = load_dataset(root, NO_IMAGES)

    assert ds.num_boxes == 2 and _coords(ds, 0) == [0.5, 0.5, 1.0, 1.0]


@pytest.mark.parametrize("categories", [5, True])
def test_coco_non_list_categories_do_not_crash(tmp_path: Path, categories: object) -> None:
    """Malformed ``categories`` must become a finding, never an exception."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc([_img(1, "a.jpg")], [_ann(1, [0, 0, 10, 10])], categories))

    ds = load_dataset(root, NO_IMAGES)

    assert "bad_annotation" in _codes(ds.issues)


@pytest.mark.parametrize("categories", ["abc", {"1": "car"}])
def test_coco_iterable_non_list_categories_make_annotations_bad(tmp_path: Path, categories: object) -> None:
    """String / dict ``categories`` declare no class, so every annotation is a bad annotation."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc([_img(1, "a.jpg")], [_ann(1, [0, 0, 10, 10])], categories))

    ds = load_dataset(root, NO_IMAGES)

    assert _codes(ds.issues).count("bad_annotation") == 1 and ds.num_boxes == 0


# ============================================================================ CreateML
def _createml(root: Path, items: list) -> None:
    write_raw(root, "train/_annotations.createml.json", json.dumps(items))


def test_createml_annotations_variants(tmp_path: Path) -> None:
    """``annotations`` as a single dict is one box; missing / null means a background image."""
    root = tmp_path / "cml"
    box = {"label": "car", "coordinates": {"x": 50, "y": 50, "width": 20, "height": 10}}
    _createml(root, [{"image": "a.jpg", "annotations": box},
                     {"image": "b.jpg"},
                     {"image": "c.jpg", "annotations": None}])

    ds = load_dataset(root, LoadOptions(check_image_names=False, createml_image_size=100))

    assert ds.format == formats.CREATEML and ds.num_boxes == 1
    assert _coords(ds, 0) == [0.5, 0.5, 0.2, 0.1]
    assert ds.files.set_index("key")["is_empty"].to_dict() == {"a": False, "b": True, "c": True}
    assert "bad_annotation" not in _codes(ds.issues)


def test_createml_missing_label_or_coordinates_is_bad(tmp_path: Path) -> None:
    """An object without ``label`` or with non-dict / non-numeric coordinates is a bad annotation."""
    root = tmp_path / "cml"
    coords = {"x": 50, "y": 50, "width": 20, "height": 10}
    _createml(root, [{"image": "a.jpg", "annotations": [{"coordinates": coords},
                                                        {"label": "car", "coordinates": "50,50,20,10"},
                                                        {"label": "car", "coordinates": {**coords, "x": "abc"}},
                                                        {"label": "car", "coordinates": coords}]}])

    ds = load_dataset(root, LoadOptions(check_image_names=False, createml_image_size=100))

    assert ds.num_boxes == 1 and ds.boxes["line"].tolist() == [4]
    assert ds.files["n_bad_lines"].tolist() == [3]
    assert _codes(ds.issues).count("bad_annotation") == 3


# ============================================================================ CSV
def test_csv_header_case_spaces_and_column_order(tmp_path: Path) -> None:
    """Header names are case/space-insensitive and matched by name, not position."""
    root = tmp_path / "csv"
    write_raw(root, "train/_annotations.csv",
              " XMin ,YMIN, Class ,FileName,xmax,ymax , Width,HEIGHT\n"
              "100,50,bus,a.jpg,200,100,200,100\n")

    ds = load_dataset(root, NO_IMAGES)

    assert ds.class_names == ["bus"] and _coords(ds, 0) == [0.75, 0.75, 0.5, 0.5]
    assert ds.files["file"].astype(str).tolist() == ["train/a.jpg"]


def test_csv_missing_column_is_ignored_with_warning(tmp_path: Path) -> None:
    """Without the ``class`` column the CSV is skipped with a warning (not read as boxes)."""
    root = tmp_path / "csv"
    write_raw(root, "train/_annotations.csv", "filename,width,height,xmin,ymin,xmax,ymax\na.jpg,200,100,0,0,10,10\n")

    ds = load_dataset(root, NO_IMAGES)

    ignored = [i for i in ds.issues if i.code == "annotation_file_ignored"]
    assert len(ignored) == 1 and ignored[0].severity is Severity.WARNING
    assert ds.num_label_files == 0


def test_csv_invalid_values(tmp_path: Path) -> None:
    """Zero/negative image size, NaN/inf and missing filename are bad rows; line numbers count the header."""
    root = tmp_path / "csv"
    write_raw(root, "train/_annotations.csv", CSV_HEADER
              + "a.jpg,0,100,car,0,0,10,10\n"         # line 2: zero width
              + "a.jpg,200,-1,car,0,0,10,10\n"        # line 3: negative height
              + "a.jpg,200,100,car,nan,0,10,10\n"     # line 4: NaN
              + "a.jpg,200,100,car,0,0,inf,10\n"      # line 5: inf
              + ",200,100,car,0,0,10,10\n"            # line 6: no filename
              + "\n"                                  # line 7: blank, skipped
              + "a.jpg,200,100,car,0,0,20,10\n")      # line 8: ok

    ds = load_dataset(root, NO_IMAGES)

    bad = [i for i in ds.issues if i.code == "bad_annotation"]
    assert [i.line for i in bad] == [2, 3, 4, 5, 6]
    assert ds.num_boxes == 1 and ds.boxes["line"].tolist() == [5]
    assert _coords(ds, 0) == [0.05, 0.05, 0.1, 0.1]


def test_csv_subfolder_filenames_and_orphans(tmp_path: Path) -> None:
    """``sub/a.jpg`` matches ``train/sub/a.jpg``; a missing image and an unlabelled image are reported."""
    root = tmp_path / "csv"
    write_raw(root, "train/_annotations.csv", CSV_HEADER
              + "sub/a.jpg,200,100,car,0,0,10,10\n"
              + "ghost.jpg,200,100,car,0,0,10,10\n")
    _touch(root, "train/sub/a.jpg", "train/b.jpg")

    ds = load_dataset(root)

    assert sorted(ds.files["key"]) == ["ghost", "sub/a"]
    assert [i.file for i in ds.issues if i.code == "label_without_image"] == ["train/ghost.jpg"]
    assert [i.params["image"] for i in ds.issues if i.code == "image_without_label"] == ["b"]


def test_csv_oversized_field_does_not_crash(tmp_path: Path) -> None:
    """A single 200k-character cell must be reported, not crash the loader."""
    root = tmp_path / "csv"
    write_raw(root, "train/_annotations.csv", CSV_HEADER + "x" * 200_000 + ".jpg,200,100,car,0,0,10,10\n")

    ds = load_dataset(root, NO_IMAGES)

    assert "annotation_file_invalid" in _codes(ds.issues)


# ============================================================================ TFRecord
def test_tfrecord_labels_without_label_map_are_bad(tmp_path: Path) -> None:
    """Only integer labels and no ``.pbtxt``: class names are unknown → one bad annotation per object."""
    root = tmp_path / "tf"
    write_raw(root, "train/a.tfrecord",
              _tfrecord([_tf_object_example("a.jpg", [(0, 0, 0.5, 0.5), (0.5, 0.5, 1, 1)], labels=[1, 2])]))

    ds = load_dataset(root, NO_IMAGES)

    bad = [i for i in ds.issues if i.code == "bad_annotation"]
    assert len(bad) == 2 and ds.num_boxes == 0
    assert ds.files["n_bad_lines"].tolist() == [2] and ds.files["encoding"].tolist() == ["binary"]


def test_tfrecord_label_map_in_dataset_root(tmp_path: Path) -> None:
    """A ``label_map.pbtxt`` in the root (not next to the records) resolves integer labels in id order."""
    root = tmp_path / "tf"
    write_raw(root, "label_map.pbtxt", "item { id: 2 name: 'bus' }\nitem { id: 1 name: 'car' }\n")
    write_raw(root, "train/a.tfrecord",
              _tfrecord([_tf_object_example("a.jpg", [(0, 0, 0.5, 0.5), (0.5, 0.5, 1, 1)], labels=[2, 1])]))

    ds = load_dataset(root, NO_IMAGES)

    assert ds.class_names == ["car", "bus"] and ds.boxes["class_id"].tolist() == [1, 0]
    assert "bad_annotation" not in _codes(ds.issues)


def test_tfrecord_label_map_display_name(tmp_path: Path) -> None:
    """``display_name`` is used when ``name`` is absent; ``name`` wins when both exist."""
    root = tmp_path / "tf"
    write_raw(root, "train/label_map.pbtxt",
              "item {\n id: 1\n display_name: 'kedi'\n}\n"
              "item {\n id: 2\n name: 'n02084071'\n display_name: 'dog'\n}\n")
    write_raw(root, "train/a.tfrecord",
              _tfrecord([_tf_object_example("a.jpg", [(0, 0, 0.5, 0.5), (0, 0, 0.5, 0.5)], labels=[1, 2])]))

    ds = load_dataset(root, NO_IMAGES)

    assert ds.class_names == ["kedi", "n02084071"] and ds.boxes["class_id"].tolist() == [0, 1]


def test_tfrecord_non_packed_float_and_int64(tmp_path: Path) -> None:
    """Non-packed FloatList (fixed32 per value) and Int64List (varint per value) decode like packed ones.

    Boxes (xmin, ymin, xmax, ymax): (0, 0, .5, .5) → (.25, .25, .5, .5); (.5, 0, 1, .25) → (.75, .125, .5, .25).
    """
    root = tmp_path / "tf"
    write_raw(root, "train/label_map.pbtxt", "item { id: 1 name: 'car' }\nitem { id: 2 name: 'bus' }\n")
    example = _raw_example({
        "image/filename": _feature("bytes", ["a.jpg"]),
        "image/object/bbox/xmin": _unpacked("float", [0.0, 0.5]),
        "image/object/bbox/ymin": _unpacked("float", [0.0, 0.0]),
        "image/object/bbox/xmax": _unpacked("float", [0.5, 1.0]),
        "image/object/bbox/ymax": _unpacked("float", [0.5, 0.25]),
        "image/object/class/label": _unpacked("int", [1, 2]),
    })
    write_raw(root, "train/a.tfrecord", _tfrecord([example]))

    ds = load_dataset(root, NO_IMAGES)

    assert ds.boxes["class_id"].tolist() == [0, 1]
    assert _coords(ds, 0) == [0.25, 0.25, 0.5, 0.5] and _coords(ds, 1) == [0.75, 0.125, 0.5, 0.25]


def test_empty_tfrecord_file_loads_without_records(tmp_path: Path) -> None:
    """A zero-byte ``.tfrecord`` contributes no image and raises nothing."""
    root = tmp_path / "tf"
    write_raw(root, "train/a.tfrecord", b"")

    ds = load_dataset(root, NO_IMAGES)

    assert ds.format == formats.TFRECORD and ds.num_label_files == 0
    assert "annotation_file_invalid" not in _codes(ds.issues)


def test_tfrecord_mismatched_box_lists_mark_extra_object_bad(tmp_path: Path) -> None:
    """``xmin`` with two values but the other corners with one: object 2 is a bad annotation."""
    root = tmp_path / "tf"
    example = _example({"image/filename": ("bytes", ["a.jpg"]),
                        "image/object/bbox/xmin": ("float", [0.0, 0.5]), "image/object/bbox/xmax": ("float", [0.5]),
                        "image/object/bbox/ymin": ("float", [0.0]), "image/object/bbox/ymax": ("float", [0.5]),
                        "image/object/class/text": ("bytes", ["car", "car"])})
    write_raw(root, "train/a.tfrecord", _tfrecord([example]))

    ds = load_dataset(root, NO_IMAGES)

    assert ds.num_boxes == 1 and ds.files["n_bad_lines"].tolist() == [1]
    assert _codes(ds.issues).count("bad_annotation") == 1


def test_tfrecord_without_image_files_has_no_image_folder_warning(tmp_path: Path) -> None:
    """TFRecord embeds the encoded images, so absent image files are not a finding."""
    root = tmp_path / "tf"
    write_raw(root, "train/a.tfrecord", _tfrecord([_tf_object_example("a.jpg", [(0, 0, 0.5, 0.5)], texts=["car"])]))

    ds = load_dataset(root)

    assert "images_dir_empty" not in _codes(ds.issues)
    assert "label_without_image" not in _codes(ds.issues)


# ============================================================================ image name matching
def test_coco_orphans_both_directions(tmp_path: Path) -> None:
    """COCO image missing on disk → ``label_without_image``; disk image absent from JSON → ``image_without_label``."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}",
              _coco_doc([_img(1, "a.jpg"), _img(2, "ghost.jpg")], [_ann(1, [0, 0, 20, 10]), _ann(2, [0, 0, 20, 10])]))
    _touch(root, "train/a.jpg", "train/extra.jpg")

    ds = load_dataset(root)

    missing = [i for i in ds.issues if i.code == "label_without_image"]
    assert [(i.split, i.file, i.severity) for i in missing] == [("train", "train/ghost.jpg", Severity.WARNING)]
    unlabeled = [i for i in ds.issues if i.code == "image_without_label"]
    assert [(i.split, i.params["image"], i.severity) for i in unlabeled] == [("train", "extra", Severity.INFO)]


def test_coco_with_images_subfolder_matches(tmp_path: Path) -> None:
    """JSON in ``train/``, images in ``train/images/``: bare names in ``file_name`` still match."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc([_img(1, "a.jpg")], [_ann(1, [0, 0, 20, 10])]))
    _touch(root, "train/images/a.jpg")

    ds = load_dataset(root)

    assert "label_without_image" not in _codes(ds.issues) and "image_without_label" not in _codes(ds.issues)
    assert "images_dir_empty" not in _codes(ds.issues)


# ============================================================================ leakage
def test_coco_leakage_by_name_and_content(tmp_path: Path) -> None:
    """Same image name with the same box in train and valid → name match and exact cross-split leakage."""
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc(
        [_img(1, "same.jpg"), _img(2, "t.jpg")], [_ann(1, [10, 10, 40, 20]), _ann(2, [100, 50, 30, 30])]))
    write_raw(root, f"valid/{COCO_FILE}", _coco_doc(
        [_img(7, "same.jpg"), _img(8, "v.jpg")], [_ann(7, [10, 10, 40, 20]), _ann(8, [0, 0, 60, 60], category=2)]))

    ds = load_dataset(root, NO_IMAGES)
    result = analyze_leakage(ds)

    assert result.name_matches.to_dict("records") == [{"key": "same", "splits": "train, valid"}]
    exact = result.pairs[(result.pairs["level"] == "exact") & (result.pairs["files"] > 0)]
    assert exact[["a", "b", "files"]].to_dict("records") == [{"a": "train", "b": "valid", "files": 1}]
    assert exact["b_pct"].tolist() == [50.0]
    codes = _codes(result.issues)
    assert "leakage_exact" in codes and "same_name_across_splits" in codes


# ============================================================================ validation on converted boxes
def test_coco_out_of_image_and_zero_width_boxes(tmp_path: Path) -> None:
    """Image 200x100. [150,0,100,50] → center (1.0, .25), w .5 → box_exceeds_image;
    [10,10,0,20] → w 0 → non_positive_size; [300,0,20,20] → center x 1.55 → coord_out_of_range.
    """
    root = tmp_path / "coco"
    write_raw(root, f"train/{COCO_FILE}", _coco_doc(
        [_img(1, "a.jpg")], [_ann(1, [150, 0, 100, 50]), _ann(1, [10, 10, 0, 20]), _ann(1, [300, 0, 20, 20])]))

    ds = load_dataset(root, NO_IMAGES)
    result = validate_dataset(ds)

    found = result.findings[["code", "line"]].astype({"code": str}).values.tolist()
    assert found == [["box_exceeds_image", 1], ["non_positive_size", 2], ["coord_out_of_range", 3]]
    assert result.valid_mask.tolist() == [True, False, False]


def test_voc_out_of_image_and_zero_width_boxes(tmp_path: Path) -> None:
    """VOC 200x100. (150,0,250,50) → exceeds the right edge; (50,10,50,20) → zero width."""
    root = tmp_path / "voc"
    write_raw(root, "train/a.xml", _voc_xml([("dog", 150, 0, 250, 50), ("dog", 50, 10, 50, 20)]))

    ds = load_dataset(root, NO_IMAGES)
    result = validate_dataset(ds)

    assert _coords(ds, 0) == [1.0, 0.25, 0.5, 0.5]
    found = result.findings[["code", "line"]].astype({"code": str}).values.tolist()
    assert found == [["box_exceeds_image", 1], ["non_positive_size", 2]]
    assert result.n_invalid_boxes == 1


def test_voc_missing_or_negative_size_makes_objects_bad(tmp_path: Path) -> None:
    """VOC objects cannot be normalized without a positive ``<size>`` → bad annotations, file kept."""
    root = tmp_path / "voc"
    write_raw(root, "train/a.xml", _voc_xml([("dog", 0, 0, 10, 10)]).replace(
        "<size><width>200</width><height>100</height><depth>3</depth></size>", ""))
    write_raw(root, "train/b.xml", _voc_xml([("dog", 0, 0, 10, 10)], width=-5))

    ds = load_dataset(root, NO_IMAGES)

    assert ds.num_boxes == 0 and ds.files["n_bad_lines"].tolist() == [1, 1]
    assert _codes(ds.issues).count("bad_annotation") == 2


# ============================================================================ full pipeline per format
def _write_format(root: Path, fmt: str) -> None:
    """12 train + 4 valid images, two classes, in the given format."""
    for split, count in (("train", 12), ("valid", 4)):
        if fmt == "createml":
            items = [{"image": f"{split}_{i}.jpg", "annotations": [
                {"label": "car", "coordinates": {"x": 100 + i, "y": 100, "width": 60, "height": 40}},
                {"label": "bus", "coordinates": {"x": 300, "y": 300 + i, "width": 80, "height": 120}}]}
                for i in range(count)]
            write_raw(root, f"{split}/_annotations.createml.json", json.dumps(items))
        elif fmt == "csv":
            rows = "".join(f"{split}_{i}.jpg,200,100,car,{i},{i},{50 + i},{40 + i}\n"
                           f"{split}_{i}.jpg,200,100,bus,100,20,{150 + i},80\n" for i in range(count))
            write_raw(root, f"{split}/_annotations.csv", CSV_HEADER + rows)
        else:
            examples = [_tf_object_example(f"{split}_{i}.jpg",
                                           [(0.0, 0.0, 0.25 + i / 100, 0.5), (0.5, 0.25, 0.75, 0.5 + i / 100)],
                                           labels=[1, 2]) for i in range(count)]
            write_raw(root, f"{split}/data.tfrecord", _tfrecord(examples))
            write_raw(root, f"{split}/label_map.pbtxt", "item { id: 1 name: 'car' }\nitem { id: 2 name: 'bus' }\n")


@pytest.mark.parametrize("fmt", [formats.CREATEML, formats.CSV, formats.TFRECORD])
def test_full_analysis_runs_on_more_formats(tmp_path: Path, fmt: str) -> None:
    """``run_analysis`` (no GUI) finishes for CreateML, CSV and TFRecord and counts every box."""
    root = tmp_path / fmt
    _write_format(root, fmt)

    result = run_analysis(root)

    assert result.dataset.format == fmt
    assert result.dataset.num_label_files == 16 and result.dataset.num_boxes == 32
    assert sorted(result.dataset.class_names) == ["bus", "car"]
    assert result.distribution.class_boxes.loc[:, "all"].sum() == 32
    assert result.recommendations


def test_full_analysis_with_no_valid_box(tmp_path: Path) -> None:
    """A COCO set whose every annotation is invalid still runs through the whole pipeline."""
    root = tmp_path / "coco"
    for split in ("train", "valid"):
        write_raw(root, f"{split}/{COCO_FILE}",
                  _coco_doc([_img(1, "a.jpg"), _img(2, "b.jpg")], [_ann(1, None), _ann(2, [0, 0, 1, 1], category=9)]))

    result = run_analysis(root)

    assert result.dataset.num_boxes == 0 and result.dataset.num_label_files == 4
    assert result.validation.n_format_errors == 4
