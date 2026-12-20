"""'Results' page: everything an analysis produced, shown after 'Start analysis'.

Top: summary cards. Then the class distribution and the algorithm findings/duration charts,
the algorithm results table, and tabs with recommendations, model advice and the detail charts.
"""

from __future__ import annotations

import html
from collections.abc import Callable

from PySide6.QtWidgets import QHBoxLayout, QTabWidget, QTextBrowser, QVBoxLayout, QWidget

from searchingtih.gui.pages.other_pages import MAX_TABLE_ROWS, SEVERITY_ICON, _split_name
from searchingtih.gui.state import AppState
from searchingtih.gui.theme import UiPalette, chart_theme, resolve
from searchingtih.gui.widgets.animation import animate_tabs
from searchingtih.gui.widgets.common import ChartView, DataTable, DonutView, StatCard, panel
from searchingtih.report import charts

Translate = Callable[..., str]


def _number(value: int) -> str:
    return f"{value:,}".replace(",", " ")


class ResultsPage(QWidget):
    """Summary, class distribution, algorithm results, recommendations, model advice and detail charts."""

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        self.palette = resolve(state.theme)
        self.charts = chart_theme(self.palette)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)
        layout.addWidget(self._summary_panel())
        row = QHBoxLayout()
        row.setSpacing(14)
        row.addWidget(self._distribution_panel(), 3)
        row.addWidget(self._algorithm_panel(), 2)
        layout.addLayout(row)
        frame, inner, _ = panel(t("gui.dashboard.results"))
        self.results_table = DataTable()
        self.results_table.setMinimumHeight(170)
        inner.addWidget(self.results_table)
        layout.addWidget(frame)
        layout.addWidget(self._detail_tabs(), 1)
        state.current_changed.connect(self.refresh)
        self.refresh()

    # ------------------------------------------------------------------ panels
    def _summary_panel(self) -> QWidget:
        frame, layout, _ = panel(self.t("gui.dashboard.summary"))
        cards = QHBoxLayout()
        self.card_images, self.card_objects, self.card_classes, self.card_bad, self.card_recs = (
            StatCard() for _ in range(5))
        for card in (self.card_images, self.card_objects, self.card_classes, self.card_bad, self.card_recs):
            cards.addWidget(card)
        layout.addLayout(cards)
        return frame

    def _distribution_panel(self) -> QWidget:
        frame, layout, _ = panel(self.t("gui.dashboard.class_distribution"))
        self.class_tabs = QTabWidget()
        self.class_donut = DonutView(self.t("gui.dashboard.no_result"))
        self.class_chart = ChartView(self.t("gui.dashboard.no_result"))
        self.class_tabs.addTab(self.class_donut, self.t("gui.results.share_donut"))
        self.class_tabs.addTab(self.class_chart, self.t("gui.results.count_bars"))
        animate_tabs(self.class_tabs)
        layout.addWidget(self.class_tabs, 1)
        return frame

    def _algorithm_panel(self) -> QWidget:
        frame, layout, _ = panel(self.t("gui.dashboard.comparison"))
        self.findings_chart = ChartView(self.t("gui.dashboard.no_result"))
        self.duration_chart = ChartView("")
        layout.addWidget(self.findings_chart, 1)
        layout.addWidget(self.duration_chart, 1)
        return frame

    def _detail_tabs(self) -> QWidget:
        self.tabs = QTabWidget()
        self.tabs.setMinimumHeight(440)
        self.recommendations = QTextBrowser()
        self.model = QTextBrowser()
        self.heatmap, self.sizes, self.per_image = ChartView(), ChartView(), ChartView()
        charts_tab = QWidget()
        grid = QHBoxLayout(charts_tab)
        grid.addWidget(self.heatmap, 1)
        grid.addWidget(self.sizes, 2)
        self.leakage = DataTable()
        self.tabs.addTab(self.recommendations, self.t("report.section.recommendations"))
        self.tabs.addTab(self.model, self.t("report.section.model"))
        self.tabs.addTab(charts_tab, self.t("report.section.geometry"))
        self.tabs.addTab(self.per_image, self.t("report.per_image"))
        self.tabs.addTab(self.leakage, self.t("report.section.leakage"))
        animate_tabs(self.tabs)
        return self.tabs

    # ------------------------------------------------------------------ view
    def refresh(self) -> None:
        entry = self.state.current_entry()
        result = entry.result if entry else None
        if result is None:
            self._show_empty()
            return
        self._show_summary(result)
        self._show_algorithms(result)
        self._show_details(result)

    def _show_empty(self) -> None:
        t = self.t
        for card, key in ((self.card_images, "gui.card.images"), (self.card_objects, "gui.card.objects"),
                          (self.card_classes, "gui.card.classes"), (self.card_bad, "gui.card.bad_lines"),
                          (self.card_recs, "gui.card.recommendations")):
            card.set(t(key), "–")
        empty = f"<p style='color:{self.palette.muted}'>{html.escape(t('gui.dashboard.no_result'))}</p>"
        self.recommendations.setHtml(empty)
        self.model.setHtml(empty)
        for chart in (self.class_donut, self.class_chart, self.findings_chart, self.heatmap, self.sizes, self.per_image):
            chart.set_placeholder(t("gui.dashboard.no_result"))
        self.duration_chart.set_placeholder("")
        self.results_table.fill([], [])
        self.leakage.fill([], [])

    def _show_summary(self, result) -> None:
        t = self.t
        boxes = int(result.distribution.split_summary["boxes"].sum())
        self.card_images.set_count(t("gui.card.images"), result.dataset.num_label_files, _number)
        self.card_objects.set_count(t("gui.card.objects"), boxes, _number)
        self.card_classes.set_count(t("gui.card.classes"), result.dataset.num_classes)
        self.card_bad.set_count(t("gui.card.bad_lines"), result.validation.n_bad_lines, _number)
        self.card_recs.set_count(t("gui.card.recommendations"), len(result.recommendations))
        class_boxes, names, splits = result.distribution.class_boxes, result.dataset.class_names, list(result.dataset.splits)
        self.class_donut.set_donuts(
            lambda columns: charts.class_donut(class_boxes, names, splits, t, self.charts, columns), len(splits))
        self.class_chart.set_figure(charts.class_distribution(class_boxes, names, splits, t, self.charts))

    def _show_algorithms(self, result) -> None:
        t = self.t
        algos = result.algorithms
        names = [t(f"algo.{a.algorithm}.name") for a in algos]
        if algos:
            self.findings_chart.set_figure(charts.algorithm_bars(names, [a.n_findings for a in algos],
                                                                 t("report.axis.findings"), t, self.charts))
            self.duration_chart.set_figure(charts.algorithm_bars(names, [round(a.duration_s, 2) for a in algos],
                                                                 t("report.axis.seconds"), t, self.charts))
        else:
            self.findings_chart.set_placeholder(t("gui.dashboard.no_algorithms"))
            self.duration_chart.set_placeholder("")
        rows = [[t(f"algo.{a.algorithm}.name"), a.n_findings, t(f"algo.{a.algorithm}.finding"),
                 round(a.duration_s, 2),
                 t(f"error.{a.error}", **a.error_params) if a.error else t("gui.dashboard.ok")]
                for a in algos]
        self.results_table.fill([t("report.col.algorithm"), t("report.col.findings"),
                                 t("report.col.finding_meaning"), t("report.col.duration"),
                                 t("report.col.status")], rows)

    def _show_details(self, result) -> None:
        t = self.t
        self.recommendations.setHtml(self._recommendations_html(result))
        self.model.setHtml(model_advice_html(self.t, result, self.palette))
        self.heatmap.set_figure(charts.center_heatmap(result.geometry.heatmap, t, self.charts))
        if len(result.geometry.train_size_buckets):
            self.sizes.set_figure(charts.size_buckets(result.geometry.train_size_buckets,
                                                      result.dataset.class_names, t, self.charts))
        else:
            self.sizes.set_placeholder(t("report.none"))
        self.per_image.set_figure(charts.boxes_per_image(result.distribution.boxes_per_image_hist,
                                                         list(result.dataset.splits), t, self.charts))
        groups = result.leakage.groups if result.leakage is not None else None
        if groups is not None and len(groups):
            self.leakage.fill([t("report.col.level"), t("report.col.group"), t("report.col.split"),
                               t("report.col.file"), t("report.col.objects")],
                              [[t(f"report.level.{r.level}"), int(r.group_id), _split_name(t, r.split),
                                r.file, int(r.n_boxes)] for r in groups.head(MAX_TABLE_ROWS).itertuples()])
        else:
            self.leakage.fill([t("report.col.message")], [[t("report.none")]])

    def _recommendations_html(self, result) -> str:
        colors = {"error": "#ec6263", "warning": "#e0a326", "info": "#3b8eea"}
        muted = self.palette.muted
        parts = []
        for rec in result.recommendations:
            sev = rec.severity.value
            files = "".join(f"<li><code>{html.escape(f)}</code></li>" for f in rec.files[:10])
            more = rec.n_files - min(len(rec.files), 10)
            parts.append(
                f"<div style='margin:10px 0;padding:8px 12px;border-left:4px solid {colors[sev]}'>"
                f"<b style='color:{colors[sev]}'>{SEVERITY_ICON[sev]} {html.escape(self.t(f'severity.{sev}'))}</b> "
                f"<b>{html.escape(self.t(rec.message_key, **rec.params))}</b><br>"
                f"<span style='color:{muted}'>{html.escape(self.t('report.why'))} "
                f"{html.escape(self.t(rec.reason_key, **rec.params))}</span>"
                + (f"<ul>{files}</ul>" if files else "")
                + (f"<i style='color:{muted}'>{html.escape(self.t('report.more_files', count=more))}</i>" if more > 0 else "")
                + "</div>")
        return "".join(parts) or f"<p>{html.escape(self.t('report.no_recommendations'))}</p>"


def model_advice_html(t: Translate, result, palette: UiPalette) -> str:
    """Model and training-parameter advice as HTML (Results and Basic analysis pages)."""
    advice = result.model_advice
    if advice is None:
        return html.escape(t("report.none"))
    batch = str(advice.batch) if advice.batch else f"{advice.batch_range[0]}–{advice.batch_range[1]} (batch=-1)"
    rows = [(t("report.model.model"), advice.model), (t("report.model.imgsz"), str(advice.imgsz))]
    if advice.imgsz_alternatives:
        rows.append((t("report.model.imgsz_alt"), ", ".join(map(str, advice.imgsz_alternatives))))
    rows += [(t("report.model.batch"), batch),
             (t("report.model.epochs"), f"{advice.epochs[0]}–{advice.epochs[1]}"),
             (t("report.model.patience"), str(advice.patience))] + [(k, str(v)) for k, v in advice.settings.items()]
    table = "".join(f"<tr><td style='padding:4px 12px 4px 0;color:{palette.muted}'>{html.escape(k)}</td>"
                    f"<td style='padding:4px 0;font-weight:600'>{html.escape(v)}</td></tr>" for k, v in rows)
    reasons = "".join(f"<li>{html.escape(t(f'model.reason.{r.code}', **r.params))}</li>" for r in advice.reasons)
    return (f"<p style='background:{palette.note_bg};padding:8px;border-radius:6px'>{html.escape(t('model.disclaimer'))}</p>"
            f"<table>{table}</table><h4>{html.escape(t('report.model.reasons'))}</h4><ul>{reasons}</ul>")
