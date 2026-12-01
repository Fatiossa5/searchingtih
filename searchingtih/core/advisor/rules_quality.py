"""Rules about label correctness, leakage and split composition."""

from __future__ import annotations

import pandas as pd

from searchingtih.core.advisor.recommendation import AdvisorContext, Recommendation, rule, truncated
from searchingtih.core.issues import Severity
from searchingtih.core.models import TRAIN


def _files_of(result, file_ids) -> list[str]:
    files = result.dataset.files.set_index("file_id")["file"]
    return [str(files.loc[int(i)]) for i in file_ids]


def _finding_files(findings: pd.DataFrame, code: str) -> list[str]:
    """Distinct files of a finding code, most findings first."""
    subset = findings[findings["code"] == code]
    return subset["file"].astype(str).value_counts().index.tolist()


@rule("dropped_images")
def dropped_images(ctx: AdvisorContext) -> list[Recommendation]:
    """Images Ultralytics would skip because of a corrupt label line."""
    result = ctx.result
    ids = result.validation.dropped_file_ids
    if not len(ids):
        return []
    files, total = truncated(_files_of(result, ids), ctx.rules["data_quality"]["max_listed_files"])
    pct = 100.0 * total / max(1, result.dataset.num_label_files)
    return [Recommendation("fix_corrupt_labels", "data_quality", Severity.ERROR,
                           {"count": total, "percent": pct, "bad_lines": result.validation.n_bad_lines},
                           files, total)]


@rule("box_findings")
def box_findings(ctx: AdvisorContext) -> list[Recommendation]:
    """Duplicate and conflicting boxes, boxes crossing the border."""
    findings = ctx.result.validation.findings
    limits = ctx.rules["data_quality"]
    recs = []
    table = [
        ("duplicate_box", "remove_duplicate_boxes", Severity.WARNING, limits["min_duplicate_boxes"]),
        ("near_duplicate_box", "review_near_duplicate_boxes", Severity.WARNING, limits["min_duplicate_boxes"]),
        ("conflicting_class_box", "review_conflicting_labels", Severity.WARNING, limits["min_conflicting_boxes"]),
        ("box_exceeds_image", "fix_boxes_outside_image", Severity.INFO, 1),
    ]
    for finding_code, rec_code, severity, minimum in table:
        count = int((findings["code"] == finding_code).sum())
        if count >= minimum:
            files, total = truncated(_finding_files(findings, finding_code), limits["max_listed_files"])
            recs.append(Recommendation(rec_code, "data_quality", severity, {"count": count}, files, total))
    return recs


@rule("unused_classes")
def unused_classes(ctx: AdvisorContext) -> list[Recommendation]:
    names = [i.params["name"] for i in ctx.result.validation.issues if i.code == "unused_class"]
    if not names:
        return []
    return [Recommendation("unused_classes", "data_quality", Severity.WARNING,
                           {"count": len(names), "classes": ", ".join(names)})]


@rule("orphan_labels")
def orphan_labels(ctx: AdvisorContext) -> list[Recommendation]:
    files = [i.file for i in ctx.result.dataset.issues if i.code == "label_without_image" and i.file]
    if not files:
        return []
    shown, total = truncated(files, ctx.rules["data_quality"]["max_listed_files"])
    return [Recommendation("orphan_labels", "data_quality", Severity.WARNING, {"count": total}, shown, total)]


@rule("leakage")
def leakage(ctx: AdvisorContext) -> list[Recommendation]:
    """Cross-split copies (exact and, optionally, coarse) and within-split copies."""
    result = ctx.result
    if result.leakage is None:
        return []
    groups = result.leakage.groups
    limit = ctx.rules["data_quality"]["max_listed_files"]
    recs = []
    for row in result.leakage.pairs.itertuples():
        if row.files == 0 or (row.level == "coarse" and not ctx.rules["leakage"]["report_coarse"]):
            continue
        level = groups[groups["level"] == row.level]
        # Only groups that link this very pair: a member in split a and the listed files in split b.
        linked = set(level.loc[level["split"] == row.a, "group_id"])
        in_b = level[(level["split"] == row.b) & level["group_id"].isin(linked)]
        files, total = truncated(in_b["file"].astype(str).tolist(), limit)
        exact = row.level == "exact"
        severity = Severity.ERROR if exact and row.high_confidence > 0 else Severity.WARNING
        recs.append(Recommendation("remove_leakage_exact" if exact else "review_leakage_coarse", "leakage", severity,
                                   {"a": row.a, "b": row.b, "count": int(row.files),
                                    "high": int(row.high_confidence), "percent": float(row.b_pct)},
                                   files, max(total, int(row.files))))
    within = result.leakage.within_split
    for row in within[(within["level"] == "exact") & (within["duplicates"] > 0)].itertuples():
        recs.append(Recommendation("remove_duplicate_images", "leakage", Severity.WARNING,
                                   {"split": row.split, "count": int(row.duplicates),
                                    "percent": float(row.duplicates_pct)}))
    return recs


@rule("split_classes")
def split_classes(ctx: AdvisorContext) -> list[Recommendation]:
    """Classes missing in train / evaluation splits, weakly supported or unevenly distributed."""
    result = ctx.result
    names = result.dataset.class_names
    consistency = result.distribution.consistency
    rules = ctx.rules["splits"]
    images = result.distribution.class_images
    recs = []
    for row in consistency.itertuples():
        name = names[row.class_id] if row.class_id < len(names) else str(row.class_id)
        base = {"class_name": name, "split": row.split, "train_count": int(row.train_count),
                "split_count": int(row.split_count)}
        if row.absent_in_train:
            recs.append(Recommendation("class_missing_in_train", "splits", Severity.ERROR, base))
        elif row.missing:
            recs.append(Recommendation("class_missing_in_eval", "splits", Severity.WARNING, base))
        else:
            n_images = int(images.at[row.class_id, row.split]) if row.split in images.columns else 0
            if row.split_count < rules["min_eval_objects"] or n_images < rules["min_eval_images"]:
                recs.append(Recommendation("low_eval_support", "splits", Severity.WARNING,
                                           {**base, "images": n_images, "min_objects": rules["min_eval_objects"]}))
            if row.flagged:
                recs.append(Recommendation("split_share_inconsistent", "splits", Severity.INFO,
                                           {**base, "train_pct": float(row.train_pct),
                                            "split_pct": float(row.split_pct)}))
    return recs


@rule("split_shift_and_ratio")
def split_shift_and_ratio(ctx: AdvisorContext) -> list[Recommendation]:
    """Whole-split distribution shift and the size of the validation split."""
    result = ctx.result
    rules = ctx.rules["splits"]
    recs = []
    for test in result.distribution.split_tests.values():
        if test.significant and test.level in rules["shift_report_levels"]:
            recs.append(Recommendation("split_distribution_shift", "splits", Severity.WARNING,
                                       {"split": test.split, "level_key": f"shift.{test.level}", "js": test.js_distance,
                                        "p_value": test.p_value}))
    summary = result.distribution.split_summary
    if TRAIN in summary.index and "valid" not in summary.index:
        recs.append(Recommendation("missing_valid_split", "splits", Severity.ERROR, {}))
    elif "valid" in summary.index:
        valid_pct = float(summary.at["valid", "file_pct"])
        if not rules["valid_pct_min"] <= valid_pct <= rules["valid_pct_max"]:
            recs.append(Recommendation("adjust_split_ratio", "splits", Severity.WARNING,
                                       {"valid_pct": valid_pct, "min": rules["valid_pct_min"],
                                        "max": rules["valid_pct_max"]}))
    return recs
