"""Self-contained HTML report (works offline: inline CSS and SVG charts, no external resources)."""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape
from markupsafe import Markup

from searchingtih.core.advisor.readiness import compute_readiness, whole_points
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.fileio import write_atomic
from searchingtih.core.formats import YOLO
from searchingtih.core.issues import Issue
from searchingtih.core.models import TOTAL
from searchingtih.core.pipeline import AnalysisResult
from searchingtih.i18n import Translator
from searchingtih.report import charts
from searchingtih.report.commands import format_penalty
from searchingtih.report.digest import DigestEntry, digest, shared
from searchingtih.report.theme import VARIABLES, theme_css, use_variables

#: SVG settings applied only while serializing report charts (GUI charts are unaffected).
_SVG_RC = {"svg.fonttype": "none", "font.family": "sans-serif"}

#: Long tables are cut to this many rows (the rest is summarized as "and N more").
MAX_ROWS = 200
MAX_FILES_PER_REC = 20
MAX_CLASS_HEATMAPS = 6
#: Recommendations are advice, not alarms: neutral marks instead of the error/warning signs.
LEVEL_ICON = {"error": "◆", "warning": "◇", "info": "●"}


def chart_markup(build: Callable[..., Any], *args: Any, **kwargs: Any) -> Markup:
    """Draw a chart with ``build`` as inline SVG whose colors are the page's CSS variables."""
    return Markup(use_variables(svg_markup(build(*args, theme=VARIABLES, **kwargs))))


def svg_markup(fig) -> Markup:
    """Serialize a Figure as inline SVG (matplotlib escapes all text it writes)."""
    buffer = io.StringIO()
    import matplotlib  # noqa: PLC0415 - loaded with the first chart

    with matplotlib.rc_context(_SVG_RC):
        fig.savefig(buffer, format="svg", facecolor=fig.get_facecolor(),
                    metadata={"Creator": None, "Date": None, "Format": None, "Type": None})
    svg = buffer.getvalue()
    return Markup(svg[svg.find("<svg"):])


def friendly_time(stamp: str) -> str:
    """An ISO time in UTC as ``2026-01-31 14:05 UTC``."""
    return f"{stamp[:16].replace('T', ' ')} UTC"


def fmt_p(value: float) -> str | float:
    """p-values below 0.001 as ``"< 0.001"`` (never a misleading 0); others unchanged."""
    return "< 0.001" if isinstance(value, float) and value < 0.001 else value


def fmt_cell(value: Any, digits: int = 1) -> str:
    """Human-friendly number formatting for tables."""
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if isinstance(value, (bool, np.bool_)):
        return "✓" if value else ""
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}".replace(",", " ")
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if math.isinf(value):
            return "∞"
        if value != 0 and abs(value) < 1:
            return f"{value:.3g}"            # small values (coordinates, p, JS) keep 3 significant digits
        if value.is_integer() and abs(value) < 1e15:
            return f"{int(value):,}".replace(",", " ")
        return f"{value:,.{digits}f}".replace(",", " ")
    return str(value)


class _Builder:
    """Collects report sections from an :class:`AnalysisResult`."""

    def __init__(self, result: AnalysisResult, language: str) -> None:
        self.r = result
        self.tr = Translator(language)
        self.names = result.dataset.class_names
        self.splits = list(result.dataset.splits)

    def t(self, key: str, **params: Any) -> str:
        return self.tr.t(key, **params)

    def class_name(self, class_id: int) -> str:
        return self.names[class_id] if 0 <= class_id < len(self.names) else f"#{class_id}"

    def issue_text(self, issue: Issue) -> str:
        params = dict(issue.params)
        if issue.split:
            params.setdefault("split", self.t(f"split.{issue.split}"))
        return self.t(issue.message_key, **params)

    def table(self, frame: pd.DataFrame, columns: dict[str, str], limit: int = MAX_ROWS) -> dict[str, Any]:
        """Render-ready table: translated headers, formatted cells, truncation note."""
        shown = frame.head(limit)
        # Column-wise access keeps each column's dtype (iterrows would upcast ints to float).
        cells = [[fmt_cell(v) for v in shown[c].tolist()] for c in columns]
        rows = [list(row) for row in zip(*cells)] if cells else []
        return {"headers": [self.t(h) for h in columns.values()], "rows": rows,
                "more": max(0, len(frame) - limit)}

    # ----------------------------------------------------------------------------- sections
    def summary(self) -> dict[str, Any]:
        r = self.r
        readiness = compute_readiness(r)
        facts = [("images", r.dataset.num_images), ("labels", r.dataset.num_label_files),
                 ("objects", int(r.validation.valid_mask.sum())), ("classes", r.dataset.num_classes),
                 ("bad", r.validation.n_bad_lines)]
        return {
            "score": whole_points(readiness.score), "level": self.t(readiness.level_key), "level_name": readiness.level,
            "factors": [(format_penalty(f.penalty), self.t(f.key, **f.params)) for f in readiness.factors],
            "facts": [(fmt_cell(value), self.t(f"report.facts.{name}")) for name, value in facts],
            "splits": self.table(
                r.distribution.split_summary.reset_index().assign(
                    images=lambda d: [r.dataset.splits[s].n_images if s in r.dataset.splits else None for s in d["split"]],
                    split=lambda d: d["split"].map(lambda s: self.t(f"split.{s}"))),
                {"split": "report.col.split", "images": "report.col.image_files", "files": "report.col.label_files",
                 "background_files": "report.col.background",
                 "boxes": "report.col.objects", "file_pct": "report.col.label_files_pct", "box_pct": "report.col.objects_pct"}),
        }

    def assumptions(self) -> list[str]:
        r, g = self.r, self.r.geometry
        items = []
        if r.dataset.format != YOLO:
            items.append(self.t("report.assume.format", format=self.t(f"format.{r.dataset.format}")))
        if g.resolution_assumed:
            items.append(self.t("report.assume.resolution_default", width=g.image_width, height=g.image_height))
        else:
            items.append(self.t("report.assume.resolution_given", width=g.image_width, height=g.image_height))
        items.append(self.t("report.assume.train_scale", imgsz=r.config.geometry.train_imgsz,
                            width=round(g.train_width), height=round(g.train_height)))
        items.append(self.t("report.assume.balancing", method_key=f"balance.method.{r.config.advisor.balancing_target}"))
        items.append(self.t("report.assume.coco_bbox"))
        items.append(self.t("report.assume.labels_only"))
        return items

    def recommendations(self) -> list[dict[str, Any]]:
        """One condensed entry per kind of recommendation (see :mod:`searchingtih.report.digest`)."""
        return [self._entry(entry) for entry in digest(self.r.recommendations, self.t)]

    def _entry(self, entry: DigestEntry) -> dict[str, Any]:
        messages = [self.t(rec.message_key, **rec.params) for rec in entry.items]
        tips = [self.t(rec.tip_key, **rec.params) for rec in entry.items]
        reasons = [self.t(rec.reason_key, **rec.params) for rec in entry.items]
        tip, reason = shared(tips), shared(reasons)
        files = list(dict.fromkeys(name for rec in entry.items for name in rec.files))
        total = max(len(files), sum(rec.n_files for rec in entry.items))
        shown = files[:MAX_FILES_PER_REC]
        return {"code": entry.code, "severity": entry.severity, "icon": LEVEL_ICON[entry.severity],
                "severity_label": self.t(f"rec.level.{entry.severity}"), "title": entry.title, "action": entry.action,
                "chips": entry.chips, "more_chips": entry.more_chips,
                # A text that differs per item stands with its item, a common one only once below.
                "messages": [" ".join([message, *([] if tip else [tips[i]]), *([] if reason else [reasons[i]])])
                             for i, message in enumerate(messages)],
                "tip": tip, "reason": reason, "files": shown, "more_files": total - len(shown)}

    def model(self) -> dict[str, Any] | None:
        advice = self.r.model_advice
        if advice is None:
            return None
        rows = [(self.t("report.model.model"), advice.model), (self.t("report.model.imgsz"), str(advice.imgsz))]
        if advice.imgsz_alternatives:
            rows.append((self.t("report.model.imgsz_alt"), ", ".join(map(str, advice.imgsz_alternatives))))
        rows.append((self.t("report.model.batch"),
                     str(advice.batch) if advice.batch else f"{advice.batch_range[0]}–{advice.batch_range[1]} (batch=-1)"))
        rows.append((self.t("report.model.epochs"), f"{advice.epochs[0]}–{advice.epochs[1]}"))
        rows.append((self.t("report.model.patience"), str(advice.patience)))
        for name, value in advice.settings.items():
            rows.append((name, str(value)))
        command = (f"yolo detect train model={advice.model} data=data.yaml imgsz={advice.imgsz} "
                   f"batch={advice.batch if advice.batch else -1} epochs={advice.epochs[1]} patience={advice.patience}"
                   + "".join(f" {k}={v}" for k, v in advice.settings.items()))
        return {"rows": rows, "reasons": [self.t(f"model.reason.{r.code}", **r.params) for r in advice.reasons],
                "command": command, "disclaimer": self.t("model.disclaimer")}

    def distribution(self) -> dict[str, Any]:
        d = self.r.distribution
        boxes = d.class_boxes.copy()
        boxes.insert(0, "name", [self.class_name(i) for i in boxes.index])
        for split in [*self.splits, TOTAL]:
            boxes[f"img_{split}"] = d.class_images[split]
        imbalance = [{"split": self.t(f"split.{k}") if k != TOTAL else self.t("report.all"),
                      "text": self.t("report.imbalance", ratio=v.ratio, max_class=self.class_name(v.max_class_id),
                                     max_count=v.max_count, min_class=self.class_name(v.min_class_id), min_count=v.min_count)}
                     for k, v in d.imbalance.items() if v is not None]
        tests = pd.DataFrame([{"split": self.t(f"split.{s.split}"), "p": fmt_p(s.p_value), "js": s.js_distance,
                               "v": s.cramers_v, "level": self.t(f"report.shift.{s.level}"),
                               "low": 100 * s.low_expected_frac} for s in d.split_tests.values()])
        flagged = d.consistency[d.consistency["flagged"] | d.consistency["missing"] | d.consistency["absent_in_train"]].copy()
        flagged.insert(0, "name", [self.class_name(i) for i in flagged["class_id"]])
        flagged["split"] = flagged["split"].map(lambda s: self.t(f"split.{s}"))
        result = {
            "class_donut": chart_markup(charts.class_donut, d.class_boxes, self.names, self.splits, self.t),
            "class_chart": chart_markup(charts.class_distribution, d.class_boxes, self.names, self.splits, self.t),
            "class_table": self.table(boxes, {"name": "report.col.class",
                                              **{s: f"report.col.objects_in.{s}" for s in self.splits},
                                              "all": "report.col.objects_all",
                                              **{f"img_{s}": f"report.col.images_in.{s}" for s in self.splits},
                                              "img_all": "report.col.images_all"}),
            "imbalance": imbalance,
            "tests": self.table(tests, {"split": "report.col.split", "p": "report.col.p_value", "js": "report.col.js",
                                        "v": "report.col.cramers_v", "level": "report.col.shift",
                                        "low": "report.col.low_expected"}) if len(tests) else None,
            "consistency": self.table(flagged, {"name": "report.col.class", "split": "report.col.split",
                                                "train_pct": "report.col.train_pct", "split_pct": "report.col.split_pct",
                                                "missing": "report.col.missing", "absent_in_train": "report.col.absent",
                                                "flagged": "report.col.flagged"}) if len(flagged) else None,
            "per_image_chart": chart_markup(charts.boxes_per_image, d.boxes_per_image_hist, self.splits, self.t),
            "per_image_table": self.table(d.boxes_per_image.reset_index().assign(split=lambda x: x["split"].map(lambda s: self.t(f"split.{s}"))),
                                          {"split": "report.col.split", "mean": "report.col.mean", "median": "report.col.median",
                                           "p95": "report.col.p95", "max": "report.col.max"}),
        }
        if not d.cooccurrence.empty and len(d.cooccurrence) > 1:
            result["cooccurrence_chart"] = chart_markup(charts.cooccurrence, d.cooccurrence, self.names, self.t)
        return result

    def geometry(self) -> dict[str, Any]:
        g = self.r.geometry
        names_col = lambda frame: frame.assign(name=[self.class_name(i) for i in frame.index])
        top_classes = g.size_buckets.sort_values("n", ascending=False).index[:MAX_CLASS_HEATMAPS]
        heatmaps = [(self.class_name(int(c)), chart_markup(charts.center_heatmap, g.class_heatmaps[int(c)], self.t, size=2.4))
                    for c in top_classes if int(c) in g.class_heatmaps]
        width, height = g.histograms["width"], g.histograms["height"]
        stats = g.size_stats.reset_index()
        stats = stats[stats["metric"].isin(["width", "height"])].copy()
        stats["name"] = [self.class_name(int(c)) for c in stats["class_id"]]
        stats["metric"] = stats["metric"].map(lambda m: self.t(f"report.metric.{m}"))
        area = g.histograms["area_px"]
        aspect = g.histograms["aspect"]
        opts = self.r.config.geometry
        return {
            "heatmap": chart_markup(charts.center_heatmap, g.heatmap, self.t),
            "class_heatmaps": heatmaps,
            "width_chart": chart_markup(charts.linear_histogram, width.counts, width.edges, self.t("report.axis.width_norm"), self.t),
            "height_chart": chart_markup(charts.linear_histogram, height.counts, height.edges, self.t("report.axis.height_norm"), self.t),
            "size_stats": self.table(stats, {"name": "report.col.class", "metric": "report.col.metric",
                                             "count": "report.col.objects", "mean": "report.col.mean",
                                             "p5": "report.col.p5", "median": "report.col.median",
                                             "p95": "report.col.p95", "max": "report.col.max"}),
            "top_note": self.t("report.top_note", count=charts.MAX_BARS, total=len(g.train_size_buckets))
            if len(g.train_size_buckets) > charts.MAX_BARS else "",
            "area_chart": chart_markup(charts.log_histogram, area.counts, area.edges, self.t("report.axis.area_px"), self.t,
                                                    reference_lines=(opts.small_area_px, opts.medium_area_px)),
            "aspect_chart": chart_markup(charts.log_histogram, aspect.counts, aspect.edges, self.t("report.axis.aspect"), self.t,
                                                      reference_lines=(1.0,)),
            "sml_chart": chart_markup(charts.size_buckets, g.train_size_buckets, self.names, self.t) if len(g.train_size_buckets) else None,
            "sml_table": self.table(names_col(g.train_size_buckets), {
                "name": "report.col.class", "n": "report.col.objects", "small_pct": "report.size.small_pct",
                "medium_pct": "report.size.medium_pct", "large_pct": "report.size.large_pct", "tiny": "report.col.tiny"}),
            "edges_table": self.table(names_col(g.edges), {
                "name": "report.col.class", "n": "report.col.objects", "touching_pct": "report.col.touching_pct",
                "exceeding": "report.col.exceeding"}),
            "position_table": self.table(names_col(g.position).assign(
                half=lambda f: f["dominant_half"].map(lambda h: self.t(f"report.half.{h}") if isinstance(h, str) else "–")), {
                "name": "report.col.class", "top_pct": "report.col.top_pct", "bottom_pct": "report.col.bottom_pct",
                "left_pct": "report.col.left_pct", "right_pct": "report.col.right_pct",
                "center_pct": "report.col.center_pct", "half": "report.col.dominant", "biased": "report.col.biased"}),
        }

    def validation(self) -> dict[str, Any]:
        v = self.r.validation
        findings = v.findings.copy()
        findings["message"] = [self.t(f"issue.{c}", related_line=rl if rl is not pd.NA else "", value=val,
                                      class_id=cid) for c, rl, val, cid in
                               zip(findings["code"].astype(str), findings["related_line"], findings["value"], findings["class_id"])]
        findings["severity_label"] = findings["severity"].astype(str).map(lambda s: self.t(f"rec.level.{s}"))
        issues = pd.DataFrame([{"severity": self.t(f"rec.level.{i.severity.value}"),
                                "split": self.t(f"split.{i.split}") if i.split else "", "file": i.file or "",
                                "line": i.line or "", "message": self.issue_text(i)}
                               for i in sorted(self.r.issues, key=lambda i: -i.severity.rank)])
        return {
            "n_findings": len(findings), "n_issues": len(issues), "n_bad_lines": v.n_bad_lines,
            "findings": self.table(findings, {"severity_label": "report.col.severity", "file": "report.col.file",
                                              "line": "report.col.line", "message": "report.col.message"}),
            "issues": self.table(issues, {"severity": "report.col.severity", "split": "report.col.split",
                                          "file": "report.col.file", "line": "report.col.line",
                                          "message": "report.col.message"}) if len(issues) else None,
        }

    def _listed_files(self, code: str) -> int:
        """Files named by the recommendations of one kind (the same number as in the to-do list)."""
        return sum(rec.n_files for rec in self.r.recommendations if rec.code == code)

    def leakage(self) -> dict[str, Any]:
        leak = self.r.leakage
        if leak is None:
            return {"note": self.t("report.leakage_off")}
        if len(self.splits) < 2:
            return {"note": self.t("report.leakage_single")}
        pairs = leak.pairs.assign(level=lambda f: f["level"].map(lambda l: self.t(f"report.level.{l}")),
                                  a=lambda f: f["a"].map(lambda s: self.t(f"split.{s}")),
                                  b=lambda f: f["b"].map(lambda s: self.t(f"split.{s}")))
        groups = leak.groups[leak.groups["cross_split"]].sort_values(["level", "group_id", "split"], kind="stable").assign(
            level=lambda f: f["level"].map(lambda l: self.t(f"report.level.{l}")),
            split=lambda f: f["split"].map(lambda s: self.t(f"split.{s}")))
        return {
            "found": [self.t(key, count=count) for key, count in (
                ("report.leakage_found", self._listed_files("remove_leakage_exact")),
                ("report.leakage_similar", self._listed_files("review_leakage_coarse"))) if count],
            "pairs": self.table(pairs, {"level": "report.col.level", "a": "report.col.split_a", "b": "report.col.split_b",
                                        "files": "report.col.files", "high_confidence": "report.col.high_conf",
                                        "b_pct": "report.col.b_pct"}),
            "groups": self.table(groups, {"level": "report.col.level", "group_id": "report.col.group",
                                          "split": "report.col.split", "file": "report.col.file",
                                          "n_boxes": "report.col.objects", "high_confidence": "report.col.high_conf"}),
            "names": self.table(leak.name_matches, {"key": "report.col.file", "splits": "report.col.splits"})
            if len(leak.name_matches) else None,
        }

    def algorithms(self) -> dict[str, Any] | None:
        results = self.r.algorithms
        if not results:
            return None
        rows, labels, findings, durations, details = [], [], [], [], []
        for res in results:
            name = self.t(f"algo.{res.algorithm}.name")
            status = self.t(f"error.{res.error}", **res.error_params) if res.error else ""
            rows.append({"name": name, "findings": res.n_findings,
                         "finding": self.t(f"algo.{res.algorithm}.finding"), "duration": res.duration_s,
                         "sampled": self.t("report.sampled", used=res.n_used, total=res.sampled_from) if res.sampled_from else "",
                         "status": status})
            labels.append(name)
            findings.append(res.n_findings)
            durations.append(round(res.duration_s, 2))
            if res.ok:
                details.append(self._algorithm_detail(res, name))
        table = pd.DataFrame(rows)
        return {
            "table": self.table(table, {"name": "report.col.algorithm",
                                        "findings": "report.col.findings", "finding": "report.col.finding_meaning",
                                        "duration": "report.col.duration", "sampled": "report.col.sampled",
                                        "status": "report.col.status"}),
            "findings_chart": chart_markup(charts.algorithm_bars, labels, findings, self.t("report.axis.findings"), self.t),
            "duration_chart": chart_markup(charts.algorithm_bars, labels, durations, self.t("report.axis.seconds"), self.t),
            "details": details,
        }

    def _algorithm_detail(self, res, name: str) -> dict[str, Any]:
        """Per-algorithm tables (and a chart where useful), class ids replaced by names."""
        detail: dict[str, Any] = {"name": name, "tables": [], "chart": None}
        for table_name, frame in res.tables.items():
            frame = frame.copy()
            if "split" in frame.columns:
                frame["split"] = frame["split"].map(lambda s: self.t(f"split.{s}"))
            for column in ("class_id", "top_class", "dominant_class"):
                if column in frame.columns:
                    frame[column] = [self.class_name(int(c)) if int(c) >= 0 else "–" for c in frame[column]]
            columns = {c: f"report.algo_col.{c}" for c in frame.columns if c not in ("x", "y")}
            if table_name != "points":
                detail["tables"].append((self.t(f"report.algo_table.{table_name}"), self.table(frame, columns, 50)))
        if res.algorithm == "kmeans":
            detail["chart"] = chart_markup(charts.anchors_scatter, res.tables["anchors"], self.t)
        elif "points" in res.tables:
            detail["chart"] = chart_markup(charts.embedding_scatter, res.tables["points"], self.splits, self.t)
        detail["summary"] = [(self.t(f"report.algo_summary.{k}"),
                              self.t("report.yes" if v else "report.no") if k == "ood_tested" else fmt_cell(v, 3))
                             for k, v in res.summary.items()]
        return detail


def environment() -> Environment:
    """Jinja environment of the report templates (HTML autoescaping on)."""
    return Environment(loader=PackageLoader("searchingtih.report", "templates"),
                       autoescape=select_autoescape(["html", "j2"]), trim_blocks=True, lstrip_blocks=True)


def render_html(result: AnalysisResult, language: str = "tr") -> str:
    """Render the full report as one self-contained HTML string."""
    builder = _Builder(result, language)
    template = environment().get_template("report.html.j2")
    return template.render(
        t=builder.t, lang=builder.tr.language, dataset=result.dataset.name,
        created=friendly_time(result.created_at), version=result.tool_version,
        assumptions=builder.assumptions(), summary=builder.summary(),
        recommendations=builder.recommendations(), model=builder.model(),
        distribution=builder.distribution(), geometry=builder.geometry(),
        validation=builder.validation(), leakage=builder.leakage(), algorithms=builder.algorithms(),
        theme_css=Markup(theme_css()),
    )


def write_report(result: AnalysisResult, path: str | Path, language: str = "tr") -> Path:
    """Render and write the report as UTF-8; returns the written path."""
    path = Path(path)
    html = render_html(result, language)
    # Write to a temporary file next to the target, then replace: no half-written reports.
    write_atomic(path, html)
    return path


def check_output_path(out: Path, dataset_roots: Sequence[Path], protected_files: Sequence[Path] = (),
                      must_be_writable: bool = False) -> None:
    """Refuse output paths inside a dataset folder or onto protected files (never damage inputs).

    Raises:
        SearchingtihError: ``unsafe_output_path``; ``output_not_writable`` (with
            ``must_be_writable``) if the folder is missing or the target is a folder.
    """
    out = out.resolve()
    for root in dataset_roots:
        root = root.resolve()
        if out == root or root in out.parents:
            raise SearchingtihError("unsafe_output_path", path=str(out))
    if out in [p.resolve() for p in protected_files]:
        raise SearchingtihError("unsafe_output_path", path=str(out))
    if must_be_writable and (not out.parent.is_dir() or out.is_dir()):
        raise SearchingtihError("output_not_writable", path=str(out))
