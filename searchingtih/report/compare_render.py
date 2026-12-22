"""Self-contained HTML report for a multi-dataset comparison, and the shared comparison tables."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from markupsafe import Markup

from searchingtih import __version__
from searchingtih.core.compare import ComparisonResult
from searchingtih.i18n import Translator
from searchingtih.report import charts
from searchingtih.report.render import MAX_ROWS, chart_markup, environment, fmt_cell, fmt_p, friendly_time, write_atomic
from searchingtih.report.theme import theme_css

Translate = Callable[..., str]

#: Table name → {column: i18n key}; a value starting with "=" is shown verbatim (dataset keys).
OVERVIEW_COLUMNS = {"dataset": "compare.col.dataset", "n_image_files": "report.col.image_files",
                    "n_images": "report.col.label_files", "n_boxes": "report.col.objects",
                    "n_classes": "report.card.classes", "background_pct": "compare.col.background_pct",
                    "boxes_per_image": "compare.col.boxes_per_image", "small_pct": "report.size.small_pct",
                    "n_bad_lines": "report.card.bad_lines", "resolution": "compare.col.resolution"}
DIVERGENCE_COLUMNS = {"a": "compare.col.a", "b": "compare.col.b", "js_distance": "report.col.js",
                      "cramers_v": "report.col.cramers_v", "p_value": "report.col.p_value",
                      "level": "report.col.shift", "n_shared_classes": "compare.col.shared"}
SIZE_COLUMNS = {"dataset": "compare.col.dataset", "small_pct": "report.size.small_pct",
                "medium_pct": "report.size.medium_pct", "large_pct": "report.size.large_pct",
                "tiny_pct": "report.col.tiny"}


def comparison_tables(result: ComparisonResult, t: Translate) -> dict[str, tuple[list[str], pd.DataFrame]]:
    """Display tables shared by the HTML report and the GUI: name → (headers, frame with raw values).

    Text columns (match type, difference level, resolution) are already translated/assembled;
    numbers stay raw so each front end formats them itself.
    """
    keys = {k: f"={k}" for k in (d.key for d in result.datasets)}
    overview = result.overview.reset_index()
    overview["resolution"] = [f"{int(w)}×{int(h)}" + ("*" if d.resolution_assumed else "")
                              for w, h, d in zip(overview["image_width"], overview["image_height"], result.datasets)]
    class_map = result.class_map.reset_index()
    for summary in result.datasets:   # "3 · pedestrian": the id and the dataset's own spelling
        class_map[summary.key] = [cid if pd.isna(cid) else f"{int(cid)} · {summary.class_names[int(cid)]}"
                                  for cid in class_map[summary.key]]
    class_map["match"] = class_map["match"].map(lambda m: t(f"compare.match.{m}"))
    divergence = result.divergence.assign(level=lambda f: f["level"].map(lambda lv: t(f"report.shift.{lv}")),
                                          p_value=lambda f: [fmt_p(float(p)) for p in f["p_value"]])
    specs = {
        "overview": (overview, OVERVIEW_COLUMNS),
        "class_map": (class_map, {"class": "report.col.class", **keys, "match": "compare.col.match"}),
        "share": (result.class_share.reset_index(), {"class": "report.col.class", **keys}),
        "divergence": (divergence, DIVERGENCE_COLUMNS),
        "size": (result.size_pct.reset_index(), SIZE_COLUMNS),
    }
    return {name: ([h[1:] if h.startswith("=") else t(h) for h in columns.values()], frame[list(columns)])
            for name, (frame, columns) in specs.items()}


def _html_table(headers: list[str], frame: pd.DataFrame, limit: int = MAX_ROWS) -> dict[str, Any]:
    shown = frame.head(limit)
    cells = [[fmt_cell(v) for v in shown[c].tolist()] for c in shown.columns]
    return {"headers": headers, "rows": [list(r) for r in zip(*cells)] if cells else [],
            "more": max(0, len(frame) - limit)}


def render_compare_html(result: ComparisonResult, language: str = "tr") -> str:
    """Render the comparison as one offline HTML string."""
    tr = Translator(language)
    t = tr.t
    keys = [d.key for d in result.datasets]
    tables = {name: _html_table(*spec) for name, spec in comparison_tables(result, t).items()}
    return environment().get_template("compare.html.j2").render(
        t=t, lang=tr.language, theme_css=Markup(theme_css()), version=__version__,
        created=friendly_time(datetime.now(timezone.utc).isoformat()), **tables,
        share_chart=chart_markup(charts.dataset_class_share, result.class_share, t),
        divergence_chart=chart_markup(charts.divergence_matrix, result.divergence, keys, t) if len(keys) > 2 else None,
        issues=[t(i.message_key, **i.params) for i in result.issues],
        resolution_assumed=any(d.resolution_assumed for d in result.datasets),
    )


def write_compare_report(result: ComparisonResult, path: str | Path, language: str = "tr") -> Path:
    """Render and write atomically (temporary file + replace)."""
    path = Path(path)
    write_atomic(path, render_compare_html(result, language))
    return path
