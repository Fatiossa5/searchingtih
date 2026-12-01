"""Self-contained HTML report for a multi-dataset comparison."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape

from searchingtih import __version__
from searchingtih.core.compare import ComparisonResult
from searchingtih.i18n import Translator
from searchingtih.report import charts
from searchingtih.report.render import MAX_ROWS, _fmt, _svg, write_atomic
from searchingtih.report.theme import LIGHT


def _table(t, frame: pd.DataFrame, columns: dict[str, str], limit: int = MAX_ROWS) -> dict[str, Any]:
    """Render-ready table; header values starting with '=' are shown verbatim (dataset keys)."""
    shown = frame.head(limit)
    cells = [[_fmt(v) for v in shown[c].tolist()] for c in columns]
    headers = [h[1:] if h.startswith("=") else t(h) for h in columns.values()]
    return {"headers": headers, "rows": [list(r) for r in zip(*cells)] if cells else [],
            "more": max(0, len(frame) - limit)}


def render_compare_html(result: ComparisonResult, language: str = "tr") -> str:
    """Render the comparison as one offline HTML string."""
    tr = Translator(language)
    t = tr.t
    keys = [d.key for d in result.datasets]
    overview = result.overview.reset_index()
    overview["resolution"] = [f"{int(w)}×{int(h)}" + ("*" if d.resolution_assumed else "")
                              for w, h, d in zip(overview["image_width"], overview["image_height"], result.datasets)]
    class_map = result.class_map.reset_index()
    class_map["match"] = class_map["match"].map(lambda m: t(f"compare.match.{m}"))
    share = result.class_share.reset_index()
    divergence = result.divergence.assign(level=lambda f: f["level"].map(lambda lv: t(f"report.shift.{lv}")))
    size = result.size_pct.reset_index()
    env = Environment(loader=PackageLoader("searchingtih.report", "templates"),
                      autoescape=select_autoescape(["html", "j2"]), trim_blocks=True, lstrip_blocks=True)
    return env.get_template("compare.html.j2").render(
        t=t, lang=tr.language, theme=LIGHT, version=__version__,
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        overview=_table(t, overview, {"dataset": "compare.col.dataset", "n_images": "report.col.images",
                                      "n_boxes": "report.col.objects", "n_classes": "report.card.classes",
                                      "background_pct": "report.col.background",
                                      "boxes_per_image": "compare.col.boxes_per_image",
                                      "small_pct": "report.size.small_pct", "bad_lines": "report.card.bad_lines",
                                      "resolution": "compare.col.resolution"}),
        class_map=_table(t, class_map, {"class": "report.col.class", **{k: f"={k}" for k in keys},
                                        "match": "compare.col.match"}),
        share=_table(t, share, {"class": "report.col.class", **{k: f"={k}" for k in keys}}),
        share_chart=_svg(charts.dataset_class_share(result.class_share, t)),
        divergence=_table(t, divergence, {"a": "compare.col.a", "b": "compare.col.b", "js_distance": "report.col.js",
                                          "p_value": "report.col.p_value", "level": "report.col.shift",
                                          "n_shared_classes": "compare.col.shared"}),
        divergence_chart=_svg(charts.divergence_matrix(result.divergence, keys, t)) if len(keys) > 2 else None,
        size=_table(t, size, {"dataset": "compare.col.dataset", "small": "report.size.small_pct",
                              "medium": "report.size.medium_pct", "large": "report.size.large_pct",
                              "tiny": "report.col.tiny"}),
        issues=[t(i.message_key, **i.params) for i in result.issues],
    )


def write_compare_report(result: ComparisonResult, path: str | Path, language: str = "tr") -> Path:
    """Render and write atomically (temporary file + replace)."""
    path = Path(path)
    write_atomic(path, render_compare_html(result, language))
    return path
