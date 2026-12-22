"""Class detail dialog: everything the analysis knows about one class on one screen.

Opened from a class row (Basic analysis page): counts per split, box sizes, size groups, edge and
position statistics, where its objects sit (heatmap) and the validation findings of that class.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from searchingtih.core.models import TOTAL
from searchingtih.gui.pages.other_pages import MAX_TABLE_ROWS, _split_name
from searchingtih.gui.theme import UiPalette, chart_theme
from searchingtih.gui.widgets.common import ChartView, DataTable, panel, truncated_text
from searchingtih.report import charts

Translate = Callable[..., str]
#: Size statistics shown per class (normalized width / height, as in the HTML report).
SIZE_METRICS = ("width", "height")
#: Size-group columns of ``GeometryResult.size_buckets`` shown as shares.
BUCKET_COLUMNS = ("tiny_pct", "small_pct", "medium_pct", "large_pct")


def class_label(result, class_id: int) -> str:
    """'id · name' of a class."""
    names = result.dataset.class_names
    return f"{class_id} · {names[class_id]}" if 0 <= class_id < len(names) else str(class_id)


class ClassDetailDialog(QDialog):
    """Read-only summary of one class of an analysis result."""

    def __init__(self, result, class_id: int, t: Translate, palette: UiPalette, root: Path | None = None,
                 parent=None) -> None:
        super().__init__(parent)
        self.t = t
        self.setWindowTitle(t("gui.class_detail.title", name=class_label(result, class_id)))
        self.resize(1100, 760)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(12)
        heading = QLabel(class_label(result, class_id))
        heading.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        heading.setObjectName("settingsHeading")
        layout.addWidget(heading)
        grid = QGridLayout()
        grid.setSpacing(12)
        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(1, 3)              # the size table has twice the columns
        grid.addWidget(self._counts(result, class_id), 0, 0)
        grid.addWidget(self._sizes(result, class_id), 0, 1)
        grid.addWidget(self._heatmap(result, class_id, palette), 1, 0)
        grid.addWidget(self._places(result, class_id), 1, 1)
        body = QWidget()
        body.setObjectName("page")
        contents = QVBoxLayout(body)
        contents.setContentsMargins(0, 0, 0, 0)
        contents.setSpacing(12)
        contents.addLayout(grid)
        contents.addWidget(self._findings(result, class_id, root), 1)
        area = QScrollArea()                     # on a low screen the contents scroll, "Close" stays in view
        area.setWidgetResizable(True)
        area.setWidget(body)
        layout.addWidget(area, 1)
        footer = QHBoxLayout()
        footer.addStretch(1)
        close = QPushButton(t("gui.common.close"))
        close.setObjectName("primary")
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        layout.addLayout(footer)

    def _counts(self, result, class_id: int):
        t = self.t
        frame, inner, _ = panel(t("gui.class_detail.counts"))
        images, boxes = result.distribution.class_images, result.distribution.class_boxes
        table = DataTable()
        table.set_context(t)
        rows = []
        if class_id in boxes.index:
            for split in boxes.columns:
                name = t("gui.basic.total") if split == TOTAL else _split_name(t, split)
                rows.append([name, int(images.at[class_id, split]), int(boxes.at[class_id, split])])
        table.fill([t("report.col.split"), t("report.col.images"), t("report.col.objects")], rows)
        table.show_all_rows()
        inner.addWidget(table)
        return frame

    def _sizes(self, result, class_id: int):
        t = self.t
        frame, inner, _ = panel(t("gui.class_detail.sizes"))
        geometry = result.geometry
        table = DataTable()
        table.set_context(t)
        rows = []
        for metric in SIZE_METRICS:
            if (class_id, metric) in geometry.size_stats.index:
                row = geometry.size_stats.loc[(class_id, metric)]
                rows.append([t(f"report.metric.{metric}"), *(round(float(row[c]), 4) for c in
                                                              ("mean", "median", "p5", "p95", "max"))])
        table.fill([t("report.col.metric"), t("report.col.mean"), t("report.col.median"), t("report.col.p5"),
                    t("report.col.p95"), t("report.col.max")], rows)
        table.show_all_rows()
        inner.addWidget(table)
        if class_id in geometry.train_size_buckets.index:
            bucket = geometry.train_size_buckets.loc[class_id]
            inner.addWidget(QLabel(" · ".join(
                t("gui.class_detail.bucket", name=t(f"report.size.{c.removesuffix('_pct')}") if c != "tiny_pct"
                  else t("report.col.tiny"), percent=float(bucket[c])) for c in BUCKET_COLUMNS)))
        return frame

    def _heatmap(self, result, class_id: int, palette: UiPalette):
        frame, inner, _ = panel(self.t("gui.class_detail.heatmap"))
        chart = ChartView(self.t("report.none"))
        heatmap = result.geometry.class_heatmaps.get(class_id)
        if heatmap is not None:
            chart.set_figure(charts.center_heatmap(heatmap, self.t, chart_theme(palette), size=3.0))
        chart.setMinimumHeight(260)
        inner.addWidget(chart)
        return frame

    def _places(self, result, class_id: int):
        t = self.t
        frame, inner, _ = panel(t("gui.class_detail.position"))
        geometry = result.geometry
        lines = []
        if class_id in geometry.edges.index:
            edges = geometry.edges.loc[class_id]
            lines.append(t("gui.class_detail.edges", touching=float(edges["touching_pct"]),
                           exceeding=float(edges["exceeding_pct"])))
        if class_id in geometry.position.index:
            position = geometry.position.loc[class_id]
            lines.append(t("gui.class_detail.halves", top=float(position["top_pct"]),
                           bottom=float(position["bottom_pct"]), left=float(position["left_pct"]),
                           right=float(position["right_pct"])))
            if bool(position["biased"]):
                lines.append(t("gui.class_detail.biased", region=t(f"report.half.{position['dominant_half']}"),
                               percent=float(position["dominant_pct"])))
        label = QLabel("\n".join(lines) or t("report.none"))
        label.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        label.setWordWrap(True)
        inner.addWidget(label)
        inner.addStretch(1)
        return frame

    def _findings(self, result, class_id: int, root: Path | None):
        t = self.t
        frame, inner, _ = panel(t("gui.class_detail.findings"))
        findings = result.validation.findings
        findings = findings[findings["class_id"] == class_id]
        table = DataTable()
        table.set_context(t, lambda: root, file_column=2)
        table.setMinimumHeight(180)
        rows = [[t(f"severity.{r.severity}"), _split_name(t, str(r.split)), r.file, int(r.line), t(f"finding.{r.code}")]
                for r in findings.head(MAX_TABLE_ROWS).itertuples()]
        table.fill([t("report.col.severity"), t("report.col.split"), t("report.col.file"), t("report.col.line"),
                    t("report.col.message")], rows)
        inner.addWidget(table, 1)
        note = QLabel(truncated_text(t, len(rows), len(findings)) or
                      ("" if rows else t("gui.class_detail.no_findings")))
        note.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        note.setObjectName("muted")
        inner.addWidget(note)
        return frame
