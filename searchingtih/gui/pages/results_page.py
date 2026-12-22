"""'Results' page: everything an analysis produced, shown after 'Start analysis'.

Top: summary cards (with the readiness score). Then the class distribution and the algorithm
findings/duration charts, the algorithm results table, and tabs with recommendations (readiness, what
changed since the last analysis, findings with their files), model advice (with a copyable training
command) and the detail charts.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable

import pandas as pd
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QTabWidget, QVBoxLayout, QWidget

from searchingtih.core.advisor.diff import AnalysisDiff, diff_results
from searchingtih.core.advisor.readiness import Readiness, compute_readiness
from searchingtih.core.advisor.recommendation import Recommendation
from searchingtih.gui.pages.other_pages import (MAX_TABLE_ROWS, _split_name, dataset_roots,
                                                save_rows)
from searchingtih.gui.state import AppState
from searchingtih.gui.theme import UiPalette, chart_theme, resolve
from searchingtih.gui.widgets.animation import animate_tabs
from searchingtih.gui.widgets.common import ChartView, DataTable, DonutView, EmptyState, FlowText, StatCard, panel, plain_tip, truncated_text
from searchingtih.gui.widgets.files import copy_text, dataset_file, reveal
from searchingtih.report import charts
from searchingtih.report.commands import format_penalty, training_command
from searchingtih.report.digest import DigestEntry, digest, shared
from searchingtih.report.render import LEVEL_ICON

Translate = Callable[..., str]


#: Files listed under a recommendation before "… and N more" (all of them can be exported).
SHOWN_FILES = 10
#: Links in the recommendations text (see ``_on_link``).
_LINK = re.compile(r"(?P<action>reveal|copy|export):(?P<rec>[0-9]{1,6})(?::(?P<file>[0-9]{1,6}))?")
#: Smallest height of the detail tabs' contents (px).
TAB_MIN_PX = 400


def _number(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def level_color(palette: UiPalette, level: str) -> str:
    """Color of a readiness level."""
    return {"ready": palette.accent, "almost": palette.info, "needs_work": palette.warning}.get(level, palette.error)


def _signed(value: float) -> str:
    return f"+{value:g}" if value > 0 else f"{value:g}"


class ResultsPage(QWidget):
    """Summary, class distribution, algorithm results, recommendations, model advice and detail charts."""

    load_requested = Signal()
    start_requested = Signal()
    copied = Signal(str)                    # i18n key of a "copied …" status message

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        self.palette = resolve(state.theme)
        self.charts = chart_theme(self.palette)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)
        self.empty = EmptyState(t)
        self.empty.load_requested.connect(self.load_requested)
        self.empty.start_requested.connect(self.start_requested)
        layout.addWidget(self.empty)
        layout.addWidget(self._summary_panel())
        row = QHBoxLayout()
        row.setSpacing(14)
        row.addWidget(self._distribution_panel(), 3)
        row.addWidget(self._algorithm_panel(), 2)
        layout.addLayout(row)
        frame, inner, _ = panel(t("gui.dashboard.results"))
        self.results_table = DataTable()
        self.results_table.setMinimumHeight(170)
        self.results_table.set_context(t)
        self.results_table.setAccessibleName(t("gui.dashboard.results"))
        inner.addWidget(self.results_table)
        layout.addWidget(frame)
        layout.addWidget(self._detail_tabs(), 1)
        state.current_changed.connect(self.refresh)
        self.refresh()

    # ------------------------------------------------------------------ panels
    def _summary_panel(self) -> QWidget:
        frame, layout, _ = panel(self.t("gui.dashboard.summary"))
        cards = QHBoxLayout()
        (self.card_ready, self.card_images, self.card_labels, self.card_objects, self.card_classes, self.card_bad,
         self.card_recs) = (StatCard() for _ in range(7))
        for card in (self.card_ready, self.card_images, self.card_labels, self.card_objects, self.card_classes, self.card_bad,
                     self.card_recs):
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
        self.recommendations = FlowText(TAB_MIN_PX)
        self.recommendations.setOpenLinks(False)          # file links reveal / export, never navigate
        self.recommendations.anchorClicked.connect(self._on_link)
        rec_title = self.t("report.section.recommendations")
        self.recommendations.setAccessibleName(rec_title)
        self.model = FlowText(TAB_MIN_PX)
        self.model.setAccessibleName(self.t("report.section.model"))
        model_tab = QWidget()
        model_layout = QVBoxLayout(model_tab)
        model_layout.setContentsMargins(0, 0, 0, 0)
        model_layout.addWidget(self.model, 1)
        command_row = QHBoxLayout()
        self.command_button = QPushButton(self.t("gui.model.copy_command"))
        self.command_button.setToolTip(self.t("gui.model.copy_command_tip"))
        self.command_button.clicked.connect(self._copy_command)
        self.command_text = QLabel()
        self.command_text.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        self.command_text.setObjectName("muted")
        self.command_text.setWordWrap(True)
        self.command_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        command_row.addWidget(self.command_button)
        command_row.addWidget(self.command_text, 1)
        model_layout.addLayout(command_row)
        self.heatmap, self.sizes, self.per_image = ChartView(), ChartView(), ChartView()
        charts_tab = QWidget()
        grid = QHBoxLayout(charts_tab)
        grid.addWidget(self.heatmap, 1)
        grid.addWidget(self.sizes, 2)
        self.leakage = DataTable()
        self.leakage.set_context(self.t, self._root, file_column=3)
        leakage_tab = QWidget()
        leakage_layout = QVBoxLayout(leakage_tab)
        leakage_layout.setContentsMargins(0, 0, 0, 0)
        leakage_layout.addWidget(self.leakage, 1)
        self.leakage_note = QLabel()
        self.leakage_note.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        self.leakage_note.setObjectName("muted")
        leakage_layout.addWidget(self.leakage_note)
        self.tabs.addTab(self.recommendations, rec_title)
        self.tabs.addTab(model_tab, self.t("report.section.model"))
        self.tabs.addTab(charts_tab, self.t("report.section.geometry"))
        self.tabs.addTab(self.per_image, self.t("report.per_image"))
        self.tabs.addTab(leakage_tab, self.t("report.section.leakage"))
        # The minimum belongs to the pages, not to the tab widget: it must be free to grow with long texts.
        for page in (charts_tab, self.per_image, leakage_tab):
            page.setMinimumHeight(TAB_MIN_PX)
        animate_tabs(self.tabs)
        return self.tabs

    # ------------------------------------------------------------------ view
    def _root(self):
        entry = self.state.current_entry()
        return entry.path if entry else None

    def refresh(self) -> None:
        entry = self.state.current_entry()
        result = entry.result if entry else None
        self.empty.update_for(entry)
        if result is None:
            self._show_empty()
            return
        self._readiness = compute_readiness(result)
        self._diff = diff_results(entry.previous, result) if entry.previous is not None else None
        self._show_summary(result)
        self._show_algorithms(result)
        self._show_details(result)

    def _show_empty(self) -> None:
        t = self.t
        self._readiness, self._diff = None, None
        for card, key in ((self.card_ready, "gui.card.readiness"), (self.card_images, "gui.card.images"),
                          (self.card_labels, "gui.card.label_files"),
                          (self.card_objects, "gui.card.objects"),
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
        self.leakage_note.setText("")
        self.command_text.setText("")
        self.command_button.setEnabled(False)
        self.card_ready.setToolTip("")

    def _show_summary(self, result) -> None:
        t = self.t
        readiness = self._readiness
        self.card_ready.set_count(t("gui.card.readiness"), int(round(readiness.score)),
                                  lambda v: t("gui.card.readiness_value", score=v))
        self.card_ready.value.setStyleSheet(f"color:{level_color(self.palette, readiness.level)}")
        self.card_ready.setToolTip(plain_tip("\n".join([t(readiness.level_key)] + [
            f"−{format_penalty(f.penalty)}: {t(f.key, **f.params)}" for f in readiness.factors])))
        boxes = int(result.distribution.split_summary["boxes"].sum())
        images = result.dataset.num_images
        if images is None:                       # no image folder, or the file-name check is off
            self.card_images.set(t("gui.card.images"), "–")
        else:
            self.card_images.set_count(t("gui.card.images"), images, _number)
        self.card_labels.set_count(t("gui.card.label_files"), result.dataset.num_label_files, _number)
        self.card_objects.set_count(t("gui.card.objects"), boxes, _number)
        self.card_classes.set_count(t("gui.card.classes"), result.dataset.num_classes)
        self.card_bad.set_count(t("gui.card.bad_lines"), result.validation.n_bad_lines, _number)
        self.card_recs.set_count(t("gui.card.recommendations"), len(result.recommendations))
        class_boxes, names, splits = result.distribution.class_boxes, result.dataset.class_names, list(result.dataset.splits)
        self.class_donut.set_donuts(
            lambda columns: charts.class_donut(class_boxes, names, splits, t, self.charts, columns), len(splits))
        self.class_chart.set_chart(lambda: charts.class_distribution(class_boxes, names, splits, t, self.charts))

    def _show_algorithms(self, result) -> None:
        t = self.t
        algos = result.algorithms
        names = [t(f"algo.{a.algorithm}.name") for a in algos]
        if algos:
            self.findings_chart.set_chart(lambda: charts.algorithm_bars(names, [a.n_findings for a in algos],
                                                                         t("report.axis.findings"), t, self.charts))
            self.duration_chart.set_chart(lambda: charts.algorithm_bars(names, [round(a.duration_s, 2) for a in algos],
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
        command = training_command(result)
        self.command_text.setText(command)
        self.command_button.setEnabled(bool(command))
        self.heatmap.set_chart(lambda: charts.center_heatmap(result.geometry.heatmap, t, self.charts))
        if len(result.geometry.train_size_buckets):
            self.sizes.set_chart(lambda: charts.size_buckets(result.geometry.train_size_buckets,
                                                              result.dataset.class_names, t, self.charts))
        else:
            self.sizes.set_placeholder(t("report.none"))
        self.per_image.set_chart(lambda: charts.boxes_per_image(result.distribution.boxes_per_image_hist,
                                                                 list(result.dataset.splits), t, self.charts))
        groups = result.leakage.groups if result.leakage is not None else None
        if groups is not None and len(groups):
            self.leakage.fill([t("report.col.level"), t("report.col.group"), t("report.col.split"),
                               t("report.col.file"), t("report.col.objects")],
                              [[t(f"report.level.{r.level}"), int(r.group_id), _split_name(t, r.split),
                                r.file, int(r.n_boxes)] for r in groups.head(MAX_TABLE_ROWS).itertuples()])
            self.leakage_note.setText(truncated_text(t, min(len(groups), MAX_TABLE_ROWS), len(groups)))
        else:
            self.leakage.fill([t("report.col.message")], [[t("report.none")]])
            self.leakage_note.setText("")

    def _readiness_html(self) -> str:
        readiness: Readiness = self._readiness
        color = level_color(self.palette, readiness.level)
        factors = "".join(f"<li>{html.escape(self.t(f.key, **f.params))} "
                          f"<span style='color:{self.palette.muted}'>(−{format_penalty(f.penalty)})</span></li>"
                          for f in readiness.factors)
        return (f"<div style='margin:4px 0 12px 0'><span style='font-size:20px;font-weight:700;color:{color}'>"
                f"{html.escape(self.t('gui.card.readiness_value', score=int(round(readiness.score))))}</span> "
                f"<b style='color:{color}'>{html.escape(self.t(readiness.level_key))}</b><br>"
                f"<span style='color:{self.palette.muted}'>{html.escape(self.t('gui.readiness.explain'))}</span>"
                + (f"<ul>{factors}</ul>" if factors else "") + "</div>")

    def _diff_html(self) -> str:
        diff: AnalysisDiff | None = self._diff
        if diff is None:
            return ""
        t, muted = self.t, self.palette.muted
        lines = [t("gui.diff.counts", images=_signed(diff.label_files.delta), objects=_signed(diff.boxes.delta),
                   classes=_signed(diff.classes.delta), bad=_signed(diff.bad_lines.delta)),
                 t("gui.diff.recommendations", resolved=len(diff.resolved), added=len(diff.added)),
                 t("gui.diff.score", old=int(round(diff.score.old)), new=int(round(diff.score.new)),
                   delta=_signed(round(diff.score.delta)))]
        resolved = "".join(f"<li>✔ {html.escape(t(r.message_key, **r.params))}</li>" for r in diff.resolved)
        added = "".join(f"<li>✚ {html.escape(t(r.message_key, **r.params))}</li>" for r in diff.added)
        return (f"<div style='margin:4px 0 12px 0;padding:8px 12px;border-left:4px solid {self.palette.info}'>"
                f"<b>{html.escape(t('gui.diff.title'))}</b><br>"
                + "<br>".join(f"<span style='color:{muted}'>{html.escape(line)}</span>" for line in lines)
                + (f"<ul>{resolved}{added}</ul>" if resolved or added else "") + "</div>")

    def _recommendations_html(self, result) -> str:
        palette = self.palette
        colors = {"error": palette.warning, "warning": palette.info, "info": palette.muted}   # advice, not alarms
        parts = [self._readiness_html(), self._diff_html()]
        for entry in digest(result.recommendations, self.t):
            parts.append(self._entry_html(entry, colors[entry.severity]))
        if not result.recommendations:
            parts.append(f"<p>{html.escape(self.t('report.no_recommendations'))}</p>")
        return "".join(parts)

    def _entry_html(self, entry: DigestEntry, color: str) -> str:
        """One kind of recommendation: what was found per class/file, then the suggestion and reason once."""
        t, palette = self.t, self.palette
        tips = [t(rec.tip_key, **rec.params) for rec in entry.items]
        reasons = [t(rec.reason_key, **rec.params) for rec in entry.items]
        tip, reason = shared(tips), shared(reasons)
        lines = []
        for position, (index, rec) in enumerate(zip(entry.indexes, entry.items)):
            texts = [t(rec.message_key, **rec.params), *([] if tip else [tips[position]]),
                     *([] if reason else [reasons[position]])]
            lines.append(f"<li>{html.escape(' '.join(texts))}{self._files_html(index, rec)}</li>")
        common = "".join(f"<br><b style='color:{tint}'>{html.escape(t(label))}</b> "
                         f"<span style='color:{ink}'>{html.escape(text)}</span>"
                         for label, text, tint, ink in (("report.tip", tip, palette.info, palette.text),
                                                        ("report.why", reason, palette.muted, palette.muted)) if text)
        return (f"<div style='margin:12px 0;padding:8px 12px;border-left:4px solid {color}'>"
                f"<b style='color:{color}'>{LEVEL_ICON[entry.severity]}</b> <b>{html.escape(entry.title)}</b>"
                f" <span style='color:{palette.accent}'>· {html.escape(entry.action)}</span>"
                f"<ul style='margin:4px 0 0 0'>{''.join(lines)}</ul>{common.removeprefix('<br>')}</div>")

    def _files_html(self, index: int, rec: Recommendation) -> str:
        """Links to the first files of a recommendation and to copy/export all of them."""
        if not rec.files:
            return ""
        t, accent, muted = self.t, self.palette.accent, self.palette.muted
        links = [f"<a href='reveal:{index}:{n}' style='color:{accent}'><code>{html.escape(name)}</code></a>"
                 for n, name in enumerate(rec.files[:SHOWN_FILES])]
        more = rec.n_files - len(links)
        if more > 0:
            links.append(f"<i style='color:{muted}'>{html.escape(t('report.more_files', count=more))}</i>")
        links.append(f"<a href='copy:{index}' style='color:{accent}'>{html.escape(t('gui.rec.copy_files'))}</a>"
                     f" · <a href='export:{index}' style='color:{accent}'>{html.escape(t('gui.rec.export_files'))}</a>")
        return "".join(f"<br>{link}" for link in links)

    # ------------------------------------------------------------------ actions
    def _on_link(self, url: QUrl) -> None:
        """``reveal:<rec>:<file>``, ``copy:<rec>`` or ``export:<rec>`` from the recommendations text."""
        entry = self.state.current_entry()
        if entry is None or entry.result is None:
            return
        link = _LINK.fullmatch(url.toString())
        if link is None or int(link["rec"]) >= len(entry.result.recommendations):
            return
        action, rec = link["action"], entry.result.recommendations[int(link["rec"])]
        if action == "reveal" and link["file"] is not None and int(link["file"]) < len(rec.files):
            path = dataset_file(entry.path, rec.files[int(link["file"])])
            if path is not None:
                reveal(path)
        elif action == "copy":
            copy_text("\n".join(rec.files))
            self.copied.emit("gui.status.copied_files")
        elif action == "export":
            save_rows(self, self.t, pd.DataFrame({"file": list(rec.files)}), dataset_roots(self.state),
                      f"{rec.code}_files")

    def _copy_command(self) -> None:
        if self.command_text.text():
            copy_text(self.command_text.text())
            self.copied.emit("gui.status.copied_command")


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
