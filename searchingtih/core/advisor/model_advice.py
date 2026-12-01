"""Rule-based model and training-parameter suggestion (a starting point, never a guarantee).

Every decision is stored with a reason (i18n key ``model.reason.<code>`` plus params) so reports
can explain it. All thresholds come from the ``model`` section of ``rules.yaml``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from searchingtih.core.advisor.rules_dataset import mean_boxes_per_image
from searchingtih.core.models import TRAIN

MODEL_SIZES: tuple[str, ...] = ("n", "s", "m", "l", "x")
#: imgsz must be a multiple of the model stride.
STRIDE = 32


@dataclass(frozen=True)
class Reason:
    """Why a parameter was chosen: i18n key ``model.reason.<code>`` with params."""

    code: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelAdvice:
    """Suggested model and training settings.

    Attributes:
        model: Weights file name, e.g. ``yolo11s.pt``.
        imgsz: Training image size.
        imgsz_alternatives: Larger sizes worth trying (empty if not needed).
        batch: Batch size when GPU memory is known, else ``None``.
        batch_range: Suggested range when GPU memory is unknown.
        epochs: ``(min, max)`` epoch range.
        patience: Early-stopping patience.
        settings: Extra Ultralytics arguments that differ from defaults (name → value).
        reasons: One reason per decision, in display order.
    """

    model: str
    imgsz: int
    imgsz_alternatives: tuple[int, ...]
    batch: int | None
    batch_range: tuple[int, int] | None
    epochs: tuple[int, int]
    patience: int
    settings: Mapping[str, Any]
    reasons: tuple[Reason, ...]


def _pick(table: list[Mapping[str, Any]], key: str, value: float) -> Mapping[str, Any]:
    """First row whose upper bound ``key`` is ≥ value (tables are ascending)."""
    return next((row for row in table if value <= row[key]), table[-1])


def _choose_size(n_images: int, small_pct: float, rules: Mapping[str, Any], size_rules: Mapping[str, Any],
                 vram: float | None, reasons: list[Reason]) -> str:
    index = MODEL_SIZES.index(_pick(rules["size_by_images"], "max_images", n_images)["size"])
    reasons.append(Reason("size_by_images", {"images": n_images, "size": MODEL_SIZES[index]}))
    step_up_limit = MODEL_SIZES.index(rules["step_up_max_size"])
    if rules["small_objects_step_up"] and small_pct >= size_rules["small_pct_warn"] and index < step_up_limit:
        index += 1
        reasons.append(Reason("size_step_up_small", {"percent": small_pct, "size": MODEL_SIZES[index]}))
    if vram is not None:
        cap = MODEL_SIZES.index(_pick(rules["size_cap_by_vram"], "max_vram_gb", vram)["size"])
        if index > cap:
            index = cap
            reasons.append(Reason("size_capped_by_vram", {"vram": vram, "size": MODEL_SIZES[index]}))
    return MODEL_SIZES[index]


def _choose_imgsz(result, small_pct: float, tiny_pct: float, rules: Mapping[str, Any],
                  size_rules: Mapping[str, Any], reasons: list[Reason]) -> tuple[int, tuple[int, ...]]:
    geometry = result.geometry
    base = int(rules["base_imgsz"])
    longest = max(geometry.image_width, geometry.image_height)
    if not geometry.resolution_assumed and longest < base:
        imgsz = math.ceil(longest / STRIDE) * STRIDE
        reasons.append(Reason("imgsz_small_images", {"longest": longest, "imgsz": imgsz}))
        return imgsz, ()
    if small_pct >= size_rules["small_pct_warn"]:
        if geometry.resolution_assumed:
            larger = tuple(rules["large_imgsz"])
        else:
            # Never beyond the real image size; the native size itself is the best larger option.
            native = math.ceil(longest / STRIDE) * STRIDE
            larger = tuple(dict.fromkeys([s for s in rules["large_imgsz"] if s < native] + [min(native, max(rules["large_imgsz"]))]))
            larger = tuple(s for s in larger if s > base)
        if larger:
            reasons.append(Reason("imgsz_small_objects", {"percent": small_pct, "imgsz": larger[0], "base": base}))
            return base, larger
        reasons.append(Reason("imgsz_native_limit", {"percent": small_pct, "imgsz": base, "longest": longest}))
        return base, ()
    if tiny_pct >= size_rules["tiny_pct_warn"]:
        reasons.append(Reason("imgsz_tiny_review", {"percent": tiny_pct}))
        return base, ()
    reasons.append(Reason("imgsz_default", {"imgsz": base}))
    return base, ()


def _choose_batch(size: str, imgsz: int, vram: float | None, n_images: int, rules: Mapping[str, Any],
                  reasons: list[Reason]) -> tuple[int | None, tuple[int, int] | None]:
    if vram is None:
        low, high = rules["batch_range_without_vram"]
        reasons.append(Reason("batch_range_auto", {"low": low, "high": high}))
        return None, (int(low), int(high))
    estimate = vram * rules["batch_per_gb_at_640"][size] * (640 / imgsz) ** 2
    # Cap: very large batches leave too few optimizer steps per epoch on small datasets.
    estimate = min(estimate, rules["batch_max"], max(1.0, n_images / rules["min_steps_per_epoch"]))
    batch = 2 ** int(math.floor(math.log2(estimate))) if estimate >= 1 else 1
    reasons.append(Reason("batch_from_vram", {"vram": vram, "batch": batch, "size": size, "imgsz": imgsz}))
    return batch, None


def _settings(result, n_images: int, all_rules: Mapping[str, Any], reasons: list[Reason]) -> dict[str, Any]:
    """Non-default Ultralytics arguments with their reasons (values from ``rules.yaml``)."""
    rules = all_rules["model"]
    augment = rules["augment"]
    settings: dict[str, Any] = {}
    if bool(result.geometry.position["biased"].any()):
        settings.update(augment["position_bias"])
        reasons.append(Reason("aug_position_bias", {"translate": augment["position_bias"]["translate"]}))
    if n_images < rules["few_images"]:
        settings.update(augment["few_images"])
        reasons.append(Reason("aug_few_images", {"images": n_images}))
    stats = result.distribution.boxes_per_image
    if TRAIN in stats.index:
        peak = stats.at[TRAIN, "max"]
        if not math.isnan(peak) and peak > rules["default_max_det"]:
            settings["max_det"] = int(math.ceil(peak / 100.0) * 100)
            reasons.append(Reason("max_det_crowded", {"max": int(peak), "max_det": settings["max_det"]}))
    if mean_boxes_per_image(result) > rules["many_objects_per_image"]:
        reasons.append(Reason("crowded_scenes", {"mean": mean_boxes_per_image(result)}))
    imbalance = result.distribution.imbalance.get(TRAIN)
    if imbalance is not None and imbalance.ratio >= all_rules["balance"]["warn_ratio"]:
        reasons.append(Reason("imbalance_sampling", {"ratio": imbalance.ratio}))
    return settings


def suggest_model(result, rules: Mapping[str, Any], options) -> ModelAdvice:
    """Build model and training suggestions from an analysis result.

    Args:
        result: ``AnalysisResult``.
        rules: Validated ``rules.yaml`` contents.
        options: ``AdvisorOptions`` (GPU memory, model family).

    Returns:
        The suggestion with one reason per decision.
    """
    model_rules = rules["model"]
    size_rules = rules["size"]
    reasons: list[Reason] = [Reason("pretrained")]
    summary = result.distribution.split_summary
    n_images = int(summary.at[TRAIN, "files"]) if TRAIN in summary.index else 0
    buckets = result.geometry.overall["train_size_buckets"]
    small_pct = float(buckets["small_pct"]) if buckets["n"] else 0.0
    tiny_pct = float(buckets["tiny_pct"]) if buckets["n"] else 0.0
    vram = options.gpu_vram_gb
    size = _choose_size(n_images, small_pct, model_rules, size_rules, vram, reasons)
    imgsz, alternatives = _choose_imgsz(result, small_pct, tiny_pct, model_rules, size_rules, reasons)
    batch, batch_range = _choose_batch(size, imgsz, vram, n_images, model_rules, reasons)
    epochs_row = _pick(model_rules["epochs_by_images"], "max_images", n_images)
    reasons.append(Reason("epochs_by_images", {"images": n_images, "min": epochs_row["min"], "max": epochs_row["max"],
                                               "patience": model_rules["patience"]}))
    settings = _settings(result, n_images, rules, reasons)
    family = options.model_family or model_rules["family"]
    return ModelAdvice(model=f"{family}{size}.pt", imgsz=imgsz, imgsz_alternatives=alternatives, batch=batch,
                       batch_range=batch_range, epochs=(int(epochs_row["min"]), int(epochs_row["max"])),
                       patience=int(model_rules["patience"]), settings=settings, reasons=tuple(reasons))
