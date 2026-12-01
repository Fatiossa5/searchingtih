"""Build small synthetic YOLO datasets on disk for tests and verification scripts.

Example::

    spec = DatasetSpec(
        classes=["cat", "dog"],
        splits={
            "train": {"a": ["0 0.5 0.5 0.2 0.2"], "b": []},   # b = empty (background) label
            "val": {"c": ["1 0.1 0.1 0.1 0.1"]},
        },
    )
    root = build_dataset(tmp_path / "ds", spec)

No real images are written: image files are zero-byte placeholders, because the tool
only ever looks at image *names*.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Layout = Literal["split_first", "type_first"]
ClassSource = Literal["classes_txt", "data_yaml", "both", "none"]


@dataclass
class DatasetSpec:
    """Declarative description of a synthetic dataset.

    Attributes:
        classes: Class names (index = class id).
        splits: ``{split_folder_name: {file_stem: [label lines]}}``. Folder names are used
            verbatim, so aliases such as ``val`` or ``Validation`` can be tested.
        layout: ``split_first`` (``train/labels``) or ``type_first`` (``labels/train``).
        class_source: Which class-name file(s) to write.
        yaml_names_as_dict: Write ``names`` in ``data.yaml`` as an ``{id: name}`` mapping.
        write_images: Create placeholder image files matching each label stem.
        extra_images: ``{split_folder_name: [stems]}`` images that have no label file.
        encoding: Encoding used for label and class files.
        image_ext: Extension of placeholder images.
    """

    classes: list[str]
    splits: dict[str, dict[str, list[str]]]
    layout: Layout = "split_first"
    class_source: ClassSource = "classes_txt"
    yaml_names_as_dict: bool = False
    write_images: bool = True
    extra_images: dict[str, list[str]] = field(default_factory=dict)
    encoding: str = "utf-8"
    image_ext: str = ".jpg"


def _dirs(root: Path, split: str, layout: Layout) -> tuple[Path, Path]:
    if layout == "split_first":
        return root / split / "labels", root / split / "images"
    return root / "labels" / split, root / "images" / split


def write_class_files(root: Path, spec: DatasetSpec) -> None:
    """Write ``classes.txt`` and/or ``data.yaml`` according to ``spec.class_source``."""
    if spec.class_source in ("classes_txt", "both"):
        (root / "classes.txt").write_text("\n".join(spec.classes) + "\n", encoding=spec.encoding)
    if spec.class_source in ("data_yaml", "both"):
        if spec.yaml_names_as_dict:
            names = "\n".join(f"  {i}: {name}" for i, name in enumerate(spec.classes))
            body = f"nc: {len(spec.classes)}\nnames:\n{names}\n"
        else:
            items = ", ".join(repr(name) for name in spec.classes)
            body = f"nc: {len(spec.classes)}\nnames: [{items}]\n"
        (root / "data.yaml").write_text("train: train/images\nval: valid/images\n" + body, encoding="utf-8")


def build_dataset(root: Path, spec: DatasetSpec) -> Path:
    """Materialize ``spec`` under ``root`` and return ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    write_class_files(root, spec)
    for split, files in spec.splits.items():
        labels_dir, images_dir = _dirs(root, split, spec.layout)
        labels_dir.mkdir(parents=True, exist_ok=True)
        if spec.write_images:
            images_dir.mkdir(parents=True, exist_ok=True)
        for stem, lines in files.items():
            label_path = labels_dir / f"{stem}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding=spec.encoding)
            if spec.write_images:
                image_path = images_dir / f"{stem}{spec.image_ext}"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.touch()
        for stem in spec.extra_images.get(split, []):
            images_dir.mkdir(parents=True, exist_ok=True)
            (images_dir / f"{stem}{spec.image_ext}").touch()
    return root


def box_line(class_id: int, xc: float, yc: float, w: float, h: float) -> str:
    """Format one YOLO label line."""
    return f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def random_split(n_files: int, n_classes: int, rng: random.Random, max_boxes: int = 10,
                 class_weights: list[float] | None = None, empty_ratio: float = 0.0) -> dict[str, list[str]]:
    """Generate ``n_files`` random, valid label files for one split.

    Args:
        n_files: Number of label files.
        n_classes: Number of classes.
        rng: Seeded random generator (keeps tests deterministic).
        max_boxes: Upper bound of boxes per file.
        class_weights: Relative class frequencies (to build imbalanced sets).
        empty_ratio: Fraction of files that are empty (background).
    """
    files: dict[str, list[str]] = {}
    for index in range(n_files):
        if rng.random() < empty_ratio:
            files[f"img_{index:06d}"] = []
            continue
        lines = []
        for _ in range(rng.randint(1, max_boxes)):
            class_id = rng.choices(range(n_classes), weights=class_weights)[0]
            w, h = rng.uniform(0.01, 0.5), rng.uniform(0.01, 0.5)
            xc, yc = rng.uniform(w / 2, 1 - w / 2), rng.uniform(h / 2, 1 - h / 2)
            lines.append(box_line(class_id, xc, yc, w, h))
        files[f"img_{index:06d}"] = lines
    return files


def write_raw(root: Path, relative: str, content: bytes | str, encoding: str = "utf-8") -> Path:
    """Write ``content`` verbatim (no newline translation) to ``root / relative``.

    Used for hand-crafted edge cases: BOMs, CRLF, NUL bytes, malformed YAML, …
    """
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content if isinstance(content, bytes) else content.encode(encoding)
    path.write_bytes(data)
    return path
