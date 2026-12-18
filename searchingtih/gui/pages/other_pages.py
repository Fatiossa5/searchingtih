"""Datasets, Validation and Reports pages (Results: results_page.py)."""

from __future__ import annotations

import html
import webbrowser
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QVBoxLayout, QWidget)

from searchingtih.core.errors import SearchingtihError
from searchingtih.gui.state import AppState
from searchingtih.gui.widgets.common import DataTable, panel
from searchingtih.i18n import SUPPORTED_LANGUAGES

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
            text += "<br>" + html.escape(self.t("gui.datasets.format", format=self.t(f"format.{result.dataset.format}")))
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
        # Loading issues too: unparseable lines are counted in "Invalid lines" but recorded while reading.
        issues = sorted([*result.dataset.issues, *result.validation.issues],
                        key=lambda i: -i.severity.rank)[:MAX_TABLE_ROWS]
        self.issues.fill([self.t("report.col.severity"), self.t("report.col.split"), self.t("report.col.file"),
                          self.t("report.col.message")],
                         [[self.t(f"severity.{i.severity.value}"), _split_name(self.t, i.split),
                           f"{i.file}:{i.line}" if i.file and i.line else i.file or "",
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
        self.history.itemDoubleClicked.connect(lambda item: _open_report(Path(item.text())))
        inner.addWidget(QLabel(t("gui.reports.history")))
        inner.addWidget(self.history, 1)
        layout.addWidget(frame)

        for path in state.report_history:
            self.history.addItem(QListWidgetItem(str(path)))

    def add_history(self, path: Path) -> None:
        self.state.report_history.insert(0, path)
        self.history.insertItem(0, QListWidgetItem(str(path)))
        self.state.history_changed.emit()


def _open_report(path: Path) -> None:
    """Open a report from the history; only existing ``.html`` files (the list comes from saved settings)."""
    if path.is_absolute() and path.suffix.lower() == ".html" and path.is_file():
        webbrowser.open(path.as_uri())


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
