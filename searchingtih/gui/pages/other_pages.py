"""Datasets, Validation, Results and Reports pages."""

from __future__ import annotations

import html
import webbrowser
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from searchingtih.core.errors import SearchingtihError
from searchingtih.gui.state import AppState
from searchingtih.gui.widgets.common import ChartView, DataTable, panel
from searchingtih.i18n import SUPPORTED_LANGUAGES
from searchingtih.report import charts
from searchingtih.report.theme import DARK

Translate = Callable[..., str]
MAX_TABLE_ROWS = 5000
SEVERITY_ICON = {"error": "✖", "warning": "▲", "info": "●"}


def _split_name(t: Translate, split: str | None) -> str:
    return t(f"split.{split}") if split else ""


class DatasetsPage(QWidget):
    """Loaded datasets and the structure of the selected one."""

    add_requested = Signal()
    remove_requested = Signal()
    analyze_requested = Signal()

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        frame, inner, _ = panel(t("gui.datasets.title"))
        buttons = QHBoxLayout()
        for key, slot in (("gui.datasets.add", self.add_requested.emit), ("gui.datasets.remove", self.remove_requested.emit),
                          ("gui.datasets.analyze", self.analyze_requested.emit)):
            button = QPushButton(t(key))
            button.clicked.connect(slot)
            buttons.addWidget(button)
        buttons.addStretch(1)
        inner.addLayout(buttons)
        self.info = QLabel()
        self.info.setWordWrap(True)
        inner.addWidget(self.info)
        self.splits = DataTable()
        inner.addWidget(self.splits)
        self.issues = DataTable()
        inner.addWidget(QLabel(t("gui.datasets.load_issues")))
        inner.addWidget(self.issues, 1)
        layout.addWidget(frame)
        state.current_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        entry = self.state.current_entry()
        if entry is None:
            self.info.setText(self.t("gui.datasets.empty"))
            self.splits.fill([], [])
            self.issues.fill([], [])
            return
        status = self.t(f"gui.status.{entry.status}")
        text = f"<b>{html.escape(entry.name)}</b> — {html.escape(str(entry.path))}<br>{status}"
        if entry.error:
            text += f"<br><span style='color:#ec6263'>{html.escape(entry.error)}</span>"
        result = entry.result
        if result is not None:
            source = result.dataset.classes.source
            if source == "inferred":
                source = self.t("gui.datasets.source_inferred")
            text += "<br>" + html.escape(self.t("gui.datasets.classes", count=result.dataset.num_classes, source=source))
            summary = result.distribution.split_summary
            self.splits.fill([self.t("report.col.split"), self.t("report.col.images"), self.t("report.col.background"),
                              self.t("report.col.objects")],
                             [[_split_name(self.t, s), int(r.files), int(r.background_files), int(r.boxes)]
                              for s, r in summary.iterrows()])
            issues = sorted(result.dataset.issues, key=lambda i: -i.severity.rank)[:MAX_TABLE_ROWS]
            self.issues.fill([self.t("report.col.severity"), self.t("report.col.split"), self.t("report.col.file"),
                              self.t("report.col.message")],
                             [[f"{SEVERITY_ICON[i.severity.value]} {self.t(f'severity.{i.severity.value}')}",
                               _split_name(self.t, i.split), i.file or "",
                               self.t(i.message_key, **{"split": _split_name(self.t, i.split), **i.params})]
                              for i in issues])
        else:
            self.splits.fill([], [])
            self.issues.fill([], [])
        self.info.setText(text)


class ValidationPage(QWidget):
    """Box findings and dataset-level validation issues, filterable by code."""

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        frame, inner, _ = panel(t("gui.validation.title"))
        self.filter = QComboBox()
        self.filter.currentIndexChanged.connect(self._fill_findings)
        inner.addWidget(self.filter)
        self.findings = DataTable()
        inner.addWidget(self.findings, 2)
        inner.addWidget(QLabel(t("report.issues")))
        self.issues = DataTable()
        inner.addWidget(self.issues, 1)
        layout.addWidget(frame)
        state.current_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        entry = self.state.current_entry()
        result = entry.result if entry else None
        self.filter.blockSignals(True)
        self.filter.clear()
        self.filter.addItem(self.t("gui.validation.all"), "")
        if result is not None:
            for code, count in result.validation.counts_by_code().items():
                if (result.validation.findings["code"] == code).any():
                    self.filter.addItem(f"{self.t(f'finding.{code}')} ({count})", code)
        self.filter.blockSignals(False)
        self._fill_findings()
        if result is None:
            self.issues.fill([], [])
            return
        issues = sorted(result.validation.issues, key=lambda i: -i.severity.rank)
        self.issues.fill([self.t("report.col.severity"), self.t("report.col.split"), self.t("report.col.file"),
                          self.t("report.col.message")],
                         [[self.t(f"severity.{i.severity.value}"), _split_name(self.t, i.split), i.file or "",
                           self.t(i.message_key, **i.params)] for i in issues])

    def _fill_findings(self, *_: object) -> None:
        entry = self.state.current_entry()
        result = entry.result if entry else None
        if result is None:
            self.findings.fill([], [])
            return
        findings = result.validation.findings
        code = self.filter.currentData()
        if code:
            findings = findings[findings["code"] == code]
        rows = []
        for row in findings.head(MAX_TABLE_ROWS).itertuples():
            related = "" if row.related_line is None or str(row.related_line) == "<NA>" else int(row.related_line)
            rows.append([self.t(f"severity.{row.severity}"), _split_name(self.t, str(row.split)), row.file,
                         int(row.line), self.t(f"issue.{row.code}", related_line=related, value=row.value,
                                               class_id=row.class_id)])
        self.findings.fill([self.t("report.col.severity"), self.t("report.col.split"), self.t("report.col.file"),
                            self.t("report.col.line"), self.t("report.col.message")], rows)


class ResultsPage(QWidget):
    """Recommendations, model advice and the main charts."""

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        self.tabs = QTabWidget()
        self.recommendations = QTextBrowser()
        self.model = QTextBrowser()
        self.heatmap, self.sizes, self.per_image = ChartView(), ChartView(), ChartView()
        charts_tab = QWidget()
        grid = QHBoxLayout(charts_tab)
        grid.addWidget(self.heatmap, 1)
        grid.addWidget(self.sizes, 2)
        self.leakage = DataTable()
        self.tabs.addTab(self.recommendations, t("report.section.recommendations"))
        self.tabs.addTab(self.model, t("report.section.model"))
        self.tabs.addTab(charts_tab, t("report.section.geometry"))
        self.tabs.addTab(self.per_image, t("report.per_image"))
        self.tabs.addTab(self.leakage, t("report.section.leakage"))
        layout.addWidget(self.tabs)
        state.current_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        entry = self.state.current_entry()
        result = entry.result if entry else None
        empty = f"<p style='color:#8b939c'>{html.escape(self.t('gui.dashboard.no_result'))}</p>"
        if result is None:
            self.recommendations.setHtml(empty)
            self.model.setHtml(empty)
            for chart in (self.heatmap, self.sizes, self.per_image):
                chart.set_placeholder(self.t("gui.dashboard.no_result"))
            self.leakage.fill([], [])
            return
        self.recommendations.setHtml(self._recommendations_html(result))
        self.model.setHtml(self._model_html(result))
        self.heatmap.set_figure(charts.center_heatmap(result.geometry.heatmap, self.t, DARK))
        if len(result.geometry.train_size_buckets):
            self.sizes.set_figure(charts.size_buckets(result.geometry.train_size_buckets,
                                                      result.dataset.class_names, self.t, DARK))
        self.per_image.set_figure(charts.boxes_per_image(result.distribution.boxes_per_image_hist,
                                                         list(result.dataset.splits), self.t, DARK))
        groups = result.leakage.groups if result.leakage is not None else None
        if groups is not None and len(groups):
            self.leakage.fill([self.t("report.col.level"), self.t("report.col.group"), self.t("report.col.split"),
                               self.t("report.col.file"), self.t("report.col.objects")],
                              [[self.t(f"report.level.{r.level}"), int(r.group_id), _split_name(self.t, r.split),
                                r.file, int(r.n_boxes)] for r in groups.head(MAX_TABLE_ROWS).itertuples()])
        else:
            self.leakage.fill([self.t("report.col.message")], [[self.t("report.none")]])

    def _recommendations_html(self, result) -> str:
        colors = {"error": "#ec6263", "warning": "#f2b33d", "info": "#58a6ff"}
        parts = []
        for rec in result.recommendations:
            sev = rec.severity.value
            files = "".join(f"<li><code>{html.escape(f)}</code></li>" for f in rec.files[:10])
            more = rec.n_files - min(len(rec.files), 10)
            parts.append(
                f"<div style='margin:10px 0;padding:8px 12px;border-left:4px solid {colors[sev]}'>"
                f"<b style='color:{colors[sev]}'>{SEVERITY_ICON[sev]} {html.escape(self.t(f'severity.{sev}'))}</b> "
                f"<b>{html.escape(self.t(rec.message_key, **rec.params))}</b><br>"
                f"<span style='color:#9aa3ad'>{html.escape(self.t('report.why'))} "
                f"{html.escape(self.t(rec.reason_key, **rec.params))}</span>"
                + (f"<ul>{files}</ul>" if files else "")
                + (f"<i style='color:#8b939c'>{html.escape(self.t('report.more_files', count=more))}</i>" if more > 0 else "")
                + "</div>")
        return "".join(parts) or f"<p>{html.escape(self.t('report.no_recommendations'))}</p>"

    def _model_html(self, result) -> str:
        advice = result.model_advice
        if advice is None:
            return html.escape(self.t("report.none"))
        batch = str(advice.batch) if advice.batch else f"{advice.batch_range[0]}–{advice.batch_range[1]} (batch=-1)"
        rows = [(self.t("report.model.model"), advice.model), (self.t("report.model.imgsz"), str(advice.imgsz))]
        if advice.imgsz_alternatives:
            rows.append((self.t("report.model.imgsz_alt"), ", ".join(map(str, advice.imgsz_alternatives))))
        rows += [(self.t("report.model.batch"), batch),
                 (self.t("report.model.epochs"), f"{advice.epochs[0]}–{advice.epochs[1]}"),
                 (self.t("report.model.patience"), str(advice.patience))] + [(k, str(v)) for k, v in advice.settings.items()]
        table = "".join(f"<tr><td style='padding:4px 12px 4px 0;color:#9aa3ad'>{html.escape(k)}</td>"
                        f"<td><code>{html.escape(v)}</code></td></tr>" for k, v in rows)
        reasons = "".join(f"<li>{html.escape(self.t(f'model.reason.{r.code}', **r.params))}</li>" for r in advice.reasons)
        return (f"<p style='background:#2a2410;padding:8px;border-radius:6px'>{html.escape(self.t('model.disclaimer'))}</p>"
                f"<table>{table}</table><h4>{html.escape(self.t('report.model.reasons'))}</h4><ul>{reasons}</ul>")


class ReportsPage(QWidget):
    """Generate the HTML report of the selected dataset."""

    report_requested = Signal(str)

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        frame, inner, _ = panel(t("gui.reports.title"))
        note = QLabel(t("gui.reports.note"))
        note.setWordWrap(True)
        note.setObjectName("muted")
        inner.addWidget(note)
        row = QHBoxLayout()
        self.language = QComboBox()
        for lang in SUPPORTED_LANGUAGES:
            self.language.addItem(t(f"gui.language.{lang}"), lang)
        self.language.setCurrentIndex(SUPPORTED_LANGUAGES.index(state.language))
        button = QPushButton(t("gui.reports.create"))
        button.setObjectName("primary")
        button.clicked.connect(lambda: self.report_requested.emit(self.language.currentData()))
        row.addWidget(QLabel(t("gui.reports.language")))
        row.addWidget(self.language)
        row.addWidget(button)
        row.addStretch(1)
        inner.addLayout(row)
        self.history = QListWidget()
        self.history.itemDoubleClicked.connect(lambda item: webbrowser.open(Path(item.text()).as_uri()))
        inner.addWidget(QLabel(t("gui.reports.history")))
        inner.addWidget(self.history, 1)
        layout.addWidget(frame)

        for path in state.report_history:
            self.history.addItem(QListWidgetItem(str(path)))

    def add_history(self, path: Path) -> None:
        self.state.report_history.insert(0, path)
        self.history.insertItem(0, QListWidgetItem(str(path)))


def choose_report_path(parent: QWidget, t: Translate, default_name: str) -> Path | None:
    """Ask where to save the report."""
    path, _ = QFileDialog.getSaveFileName(parent, t("gui.reports.save_as"), default_name, "HTML (*.html)")
    return Path(path) if path else None


def show_error(parent: QWidget, t: Translate, exc: SearchingtihError | tuple[str, dict]) -> None:
    """User-facing error dialog (translated; never a traceback)."""
    key, params = (exc.message_key, exc.params) if isinstance(exc, SearchingtihError) else exc
    box = QMessageBox(QMessageBox.Icon.Warning, t("gui.error.title"), t(key, **params), parent=parent)
    box.addButton(t("gui.common.ok"), QMessageBox.ButtonRole.AcceptRole)
    box.exec()
