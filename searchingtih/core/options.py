"""User-tunable settings and safety limits (single source of truth for thresholds).

Every options class validates itself on construction and raises
``SearchingtihError("invalid_option", name=..., value=...)`` for wrong types or out-of-range
values, so settings coming from the GUI or a config file can never silently produce nonsense.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from searchingtih.core.errors import SearchingtihError

#: Hard upper bound for ``max_boxes_for_pairwise`` (n² pairs per file beyond this get too costly).
PAIRWISE_LIMIT_CAP = 5000

#: Default Jensen-Shannon distance bands (slight / moderate / strong difference of two class
#: distributions), shared by split comparison and dataset comparison.
JS_BANDS: tuple[float, float, float] = (0.05, 0.10, 0.20)


def _check_int(owner: Any, name: str, minimum: int, maximum: int | None = None) -> None:
    """Require ``owner.name`` to be an ``int`` (not bool) within ``[minimum, maximum]``."""
    value = getattr(owner, name)
    ok = isinstance(value, int) and not isinstance(value, bool) and value >= minimum
    if ok and maximum is not None:
        ok = value <= maximum
    if not ok:
        raise SearchingtihError("invalid_option", name=name, value=repr(value))


def _check_float(owner: Any, name: str, minimum: float, maximum: float | None = None,
                 min_inclusive: bool = True) -> None:
    """Require ``owner.name`` to be a finite real number within the given range."""
    value = getattr(owner, name)
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if ok:
        ok = value >= minimum if min_inclusive else value > minimum
    if ok and maximum is not None:
        ok = value <= maximum
    if not ok:
        raise SearchingtihError("invalid_option", name=name, value=repr(value))


@dataclass(frozen=True)
class LoadOptions:
    """Loader settings.

    Attributes:
        check_image_names: Compare label and image file *names* to find orphans.
        max_label_file_bytes: Label files larger than this are skipped and reported.
        max_annotation_file_bytes: Size limit for annotation files that hold many images
            (COCO/CreateML JSON, CSV, TFRecord); larger files are skipped and reported. Parsing
            needs roughly 10× the file size in memory, hence the 2 GB ceiling.
        createml_image_size: Square image size (pixels) assumed for CreateML JSON, which stores
            pixel boxes without the image size (images are never opened to measure them).
        max_metadata_bytes: Size limit for ``classes.txt`` / ``data.yaml``.
        max_class_id: Largest accepted class id; larger ids are format errors. Guards against
            absurd ids exhausting memory when class names must be inferred. For non-YOLO formats
            at most ``max_class_id + 1`` distinct class names are kept.
        max_class_name_chars: Class names are truncated to this length.
        max_issues_per_file: Per-line issues recorded per label file; the rest are summarized.
        max_dir_depth: Maximum folder nesting below a split folder.
        progress_every: Report progress every N parsed files.
        read_workers: Threads used to read label files (I/O bound; parsing stays sequential).
            Helps most on the first read of a folder (antivirus scanning, network drives).
    """

    check_image_names: bool = True
    max_label_file_bytes: int = 5_000_000
    max_annotation_file_bytes: int = 512_000_000
    createml_image_size: int = 640
    max_metadata_bytes: int = 1_000_000
    max_class_id: int = 100_000
    max_class_name_chars: int = 256
    max_issues_per_file: int = 50
    max_dir_depth: int = 16
    progress_every: int = 200
    read_workers: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.check_image_names, bool):
            raise SearchingtihError("invalid_option", name="check_image_names", value=repr(self.check_image_names))
        # Ceilings keep a settings file from switching the size/DoS guards off.
        for name, ceiling in (("max_label_file_bytes", 1 << 30), ("max_annotation_file_bytes", 2 << 30),
                              ("createml_image_size", 100_000), ("max_metadata_bytes", 50 << 20),
                              ("max_class_id", 1_000_000), ("max_class_name_chars", 4096),
                              ("progress_every", 1_000_000)):
            _check_int(self, name, 1, ceiling)
        _check_int(self, "max_issues_per_file", 0)
        _check_int(self, "max_dir_depth", 0, 64)
        _check_int(self, "read_workers", 1, 64)


@dataclass(frozen=True)
class ValidationOptions:
    """Label validation thresholds.

    Attributes:
        near_duplicate_iou: Same-class boxes in one file with IoU ≥ this are near-duplicates;
            different-class boxes at or above it are reported as conflicting labels. Range ``(0, 1]``.
        exact_tolerance: Boxes whose coordinates all differ by at most this (``<=``) are exact
            duplicates.
        edge_tolerance: Allowed overshoot beyond the image border before a box is reported as
            extending outside the image (absorbs rounding in exported labels).
        max_boxes_for_pairwise: Files with more *valid* boxes skip the pairwise duplicate check
            (reported as info) to keep run time bounded. Range ``[2, PAIRWISE_LIMIT_CAP]``.

    Note:
        Range checks use float64. Ultralytics converts labels to float32, so overshoots
        smaller than ~1e-7 (e.g. ``1.00000005``) are rejected here but accepted there.
    """

    near_duplicate_iou: float = 0.9
    exact_tolerance: float = 1e-6
    edge_tolerance: float = 1e-3
    max_boxes_for_pairwise: int = 1000

    def __post_init__(self) -> None:
        _check_float(self, "near_duplicate_iou", 0.0, 1.0, min_inclusive=False)
        _check_float(self, "exact_tolerance", 0.0, 1.0)
        _check_float(self, "edge_tolerance", 0.0, 1.0)
        _check_int(self, "max_boxes_for_pairwise", 2, PAIRWISE_LIMIT_CAP)


@dataclass(frozen=True)
class DistributionOptions:
    """Thresholds for split-consistency analysis.

    Attributes:
        consistency_ratio: A class is flagged when its share in an evaluation split differs from
            its train share by more than this factor (e.g. 2.0 → half or double). Must be > 1.
        min_share_diff_pp: …and the absolute difference is at least this many percentage points
            (suppresses noise for very rare classes).
        min_split_count: …and either the observed or the expected count in that split is at least
            this large (one object in a tiny split is not evidence of a shift).
        max_cooccurrence_classes: The co-occurrence matrix covers at most this many classes (the
            most frequent ones); keeps memory bounded for datasets with thousands of classes.
        shift_alpha: A split-level distribution shift needs p < this…
        js_small: …and a Jensen-Shannon distance of at least this (bands: small/medium/large).
        js_medium: Lower bound of a *medium* shift.
        js_large: Lower bound of a *large* shift.

    Note:
        Cramér's V is reported but not used for decisions: in a 2×k table it shrinks as the
        train:split size ratio grows, so real shifts look negligible in 80/10/10 datasets.
    """

    consistency_ratio: float = 2.0
    min_share_diff_pp: float = 1.0
    min_split_count: int = 5
    max_cooccurrence_classes: int = 500
    shift_alpha: float = 0.05
    js_small: float = JS_BANDS[0]
    js_medium: float = JS_BANDS[1]
    js_large: float = JS_BANDS[2]

    def __post_init__(self) -> None:
        _check_float(self, "consistency_ratio", 1.0, min_inclusive=False)
        _check_float(self, "min_share_diff_pp", 0.0, 100.0)
        _check_int(self, "min_split_count", 0)
        _check_int(self, "max_cooccurrence_classes", 1, 5000)
        _check_float(self, "shift_alpha", 0.0, 1.0, min_inclusive=False)
        _check_float(self, "js_small", 0.0, 1.0, min_inclusive=False)
        _check_float(self, "js_medium", float(self.js_small), 1.0)
        _check_float(self, "js_large", float(self.js_medium), 1.0)


@dataclass(frozen=True)
class GeometryOptions:
    """Position and size analysis settings.

    Attributes:
        image_width: Real image width in pixels, if known (``None`` → default is assumed).
        image_height: Real image height in pixels, if known.
        default_image_size: Square size assumed when the resolution is unknown (stated in reports).
        small_area_px: Objects with pixel area below this are *small* (COCO: 32²).
        medium_area_px: …below this *medium*, otherwise *large* (COCO: 96²).
        tiny_side_px: Boxes whose shorter side is below this many pixels are *tiny*
            (often annotation slips; hard for any detector).
        edge_margin: A box *touches* the border when an edge lies within this normalized distance.
        heatmap_bins: Grid size of the center heatmaps.
        position_bias_pct: A class is position-biased when at least this share of its boxes lies
            in one half (top/bottom/left/right) of the image.
        half_dead_zone: Centers within this normalized distance of the middle line count for
            neither half (centered objects must not look "bottom/right biased").
        train_imgsz: Training image size (Ultralytics ``imgsz``); images are scaled by
            ``train_imgsz / max(W, H)``, which changes object pixel sizes during training.
        min_boxes_for_bias: Classes with fewer valid boxes are never flagged as position-biased
            (too little evidence).
    """

    image_width: int | None = None
    image_height: int | None = None
    default_image_size: int = 640
    small_area_px: float = 32 * 32
    medium_area_px: float = 96 * 96
    tiny_side_px: float = 4.0
    edge_margin: float = 0.005
    heatmap_bins: int = 20
    position_bias_pct: float = 80.0
    min_boxes_for_bias: int = 20
    half_dead_zone: float = 0.02
    train_imgsz: int = 640

    def __post_init__(self) -> None:
        for name in ("image_width", "image_height"):
            if getattr(self, name) is not None:
                _check_int(self, name, 1, 100_000)
        if (self.image_width is None) != (self.image_height is None):
            raise SearchingtihError("invalid_option", name="image_width/image_height",
                                    value=repr((self.image_width, self.image_height)))
        _check_int(self, "default_image_size", 1, 100_000)
        _check_float(self, "small_area_px", 0.0, min_inclusive=False)
        _check_float(self, "medium_area_px", float(self.small_area_px), min_inclusive=False)  # small already valid
        _check_float(self, "tiny_side_px", 0.0)
        _check_float(self, "edge_margin", 0.0, 0.5)
        _check_int(self, "heatmap_bins", 2, 200)
        _check_float(self, "position_bias_pct", 50.0, 100.0, min_inclusive=False)
        _check_int(self, "min_boxes_for_bias", 1)
        _check_float(self, "half_dead_zone", 0.0, 0.25)
        _check_int(self, "train_imgsz", 32, 10_000)

    @property
    def train_resolution(self) -> tuple[float, float]:
        """Effective object scale during training: ``(W, H) · train_imgsz / max(W, H)``."""
        width, height, _ = self.resolution
        scale = self.train_imgsz / max(width, height)
        return width * scale, height * scale

    @property
    def resolution(self) -> tuple[int, int, bool]:
        """``(width, height, assumed)`` — ``assumed`` is ``True`` when the default was used."""
        if self.image_width is not None and self.image_height is not None:
            return self.image_width, self.image_height, False
        return self.default_image_size, self.default_image_size, True


@dataclass(frozen=True)
class LeakageOptions:
    """Duplicate / leakage detection settings.

    Attributes:
        exact_decimals: Coordinates are rounded to this many decimals for *exact* matches.
        coarse_decimals: …and to this many for *coarse* (probable) matches; must be smaller.
        min_boxes_high_confidence: Matches of files with fewer boxes are marked low-confidence
            (a single common box, e.g. a full-frame box, can match by coincidence).
        check_names: Also report identical file names (without extension) in different splits.
    """

    exact_decimals: int = 6
    coarse_decimals: int = 2
    min_boxes_high_confidence: int = 2
    check_names: bool = True

    def __post_init__(self) -> None:
        _check_int(self, "exact_decimals", 1, 10)
        _check_int(self, "coarse_decimals", 0, self.exact_decimals - 1)
        _check_int(self, "min_boxes_high_confidence", 1)
        if not isinstance(self.check_names, bool):
            raise SearchingtihError("invalid_option", name="check_names", value=repr(self.check_names))


@dataclass(frozen=True)
class AlgorithmLimits:
    """Sampling caps of the selectable algorithms.

    These are performance settings (lower them on slow machines), not analysis parameters;
    whenever a cap is hit, the result reports ``sampled_from`` so reports can say so.

    Attributes:
        kmeans_samples: Boxes used by IoU K-Means.
        density_samples: Box centers used by HDBSCAN/DBSCAN.
        isolation_forest_samples: Boxes used by Isolation Forest.
        per_class_samples: Boxes per class used by LOF.
        gmm_per_class_samples: Boxes per class used by Gaussian Mixture (2-D fits need few points).
        pca_samples: Images projected by PCA.
        tsne_samples: Images embedded by t-SNE (quadratic cost).
        umap_samples: Images embedded by UMAP.
        ood_train_samples: Training images used as reference for the out-of-distribution check.
        max_listed: Rows kept in per-item result tables (most notable first).
    """

    kmeans_samples: int = 100_000
    density_samples: int = 20_000
    isolation_forest_samples: int = 200_000
    per_class_samples: int = 20_000
    gmm_per_class_samples: int = 5_000
    pca_samples: int = 100_000
    tsne_samples: int = 3_000
    umap_samples: int = 20_000
    ood_train_samples: int = 20_000
    max_listed: int = 500

    def __post_init__(self) -> None:
        for name in ("kmeans_samples", "density_samples", "isolation_forest_samples", "per_class_samples",
                     "gmm_per_class_samples", "pca_samples", "tsne_samples", "umap_samples", "ood_train_samples"):
            _check_int(self, name, 100, 10_000_000)
        _check_int(self, "max_listed", 1, 1_000_000)


#: Balancing targets selectable in the settings (default: median).
BALANCING_TARGETS: tuple[str, ...] = ("median", "half_max", "ratio")
MODEL_FAMILIES: tuple[str, ...] = ("yolo11", "yolov8")


@dataclass(frozen=True)
class AdvisorOptions:
    """Recommendation settings chosen by the user.

    Attributes:
        balancing_target: How the "add N labels" target per class is computed:
            ``median`` (bring every class up to the median class count),
            ``half_max`` (up to 50 % of the largest class) or
            ``ratio`` (so that largest / smallest ≤ ``target_ratio``).
        target_ratio: Imbalance ratio aimed at by the ``ratio`` target.
        gpu_vram_gb: GPU memory in GB, if known (exact batch advice); ``None`` → batch range.
        model_family: Model family to recommend; ``None`` → the default from ``rules.yaml``.
    """

    balancing_target: str = "median"
    target_ratio: float = 3.0
    gpu_vram_gb: float | None = None
    model_family: str | None = None

    def __post_init__(self) -> None:
        if self.balancing_target not in BALANCING_TARGETS:
            raise SearchingtihError("invalid_option", name="balancing_target", value=repr(self.balancing_target))
        _check_float(self, "target_ratio", 1.0, 1000.0, min_inclusive=False)
        if self.gpu_vram_gb is not None:
            _check_float(self, "gpu_vram_gb", 0.0, 1024.0, min_inclusive=False)
        if self.model_family is not None and self.model_family not in MODEL_FAMILIES:
            raise SearchingtihError("invalid_option", name="model_family", value=repr(self.model_family))


@dataclass(frozen=True)
class CompareOptions:
    """Multi-dataset comparison settings.

    Attributes:
        aliases: Class name synonyms, e.g. ``{"pedestrian": "person"}`` (matched after normalization:
            case, surrounding spaces and ``_``/``-``/space differences are ignored).
        js_small: Jensen-Shannon distance from which two class distributions differ slightly…
        js_medium: …moderately…
        js_large: …strongly.
    """

    aliases: Mapping[str, str] = field(default_factory=dict)
    js_small: float = JS_BANDS[0]
    js_medium: float = JS_BANDS[1]
    js_large: float = JS_BANDS[2]

    def __post_init__(self) -> None:
        if not isinstance(self.aliases, Mapping) or not all(
                isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip() for k, v in self.aliases.items()):
            raise SearchingtihError("invalid_option", name="aliases", value=repr(self.aliases))
        _check_float(self, "js_small", 0.0, 1.0, min_inclusive=False)
        _check_float(self, "js_medium", float(self.js_small), 1.0)
        _check_float(self, "js_large", float(self.js_medium), 1.0)
