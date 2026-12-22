"""Datasets (with the first-run welcome), Validation and Reports pages (Results: results_page.py)."""

from __future__ import annotations

import html
import logging
import webbrowser
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QVBoxLayout, QWidget)

from searchingtih.core.errors import SearchingtihError
from searchingtih.gui.logs import LOG_FILE
from searchingtih.gui.state import AppState
from searchingtih.gui.theme import UiPalette, resolve
from searchingtih.gui.widgets.common import DataTable, EmptyState, FloatingIcon, panel, truncated_text
from searchingtih.i18n import SUPPORTED_LANGUAGES

Translate = Callable[..., str]
MAX_TABLE_ROWS = 5000
SEVERITY_ICON = {"error": "✖", "warning": "▲", "info": "●"}
SEVERITIES = ("error", "warning", "info")


def _split_name(t: Translate, split: str | None) -> str:
    return t(f"split.{split}") if split else ""


def dataset_roots(state: AppState) -> list[Path]:
    """Folders nothing may be written into (every loaded dataset)."""
    return [entry.path for entry in state.datasets]


class Welcome(QWidget):
    """First-run screen: what the tool does and the one button that starts it (or drop a folder)."""

    load_requested = Signal()

    def __init__(self, t: Translate, palette: UiPalette) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 60, 40, 40)
        layout.setSpacing(14)
        layout.addStretch(1)
        layout.addWidget(FloatingIcon(palette, "folder", 76), 0, Qt.AlignmentFlag.AlignCenter)
        title = QLabel(t("gui.welcome.title"))
        title.setObjectName("welcomeTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text = QLabel(t("gui.welcome.text"))
        text.setWordWrap(True)
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text.setObjectName("welcomeText")
        button = QPushButton(t("gui.welcome.choose"))
        button.setObjectName("primary")
        button.setMinimumWidth(260)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(self.load_requested)
        hint = QLabel(t("gui.welcome.hint"))
        hint.setObjectName("muted")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setWordWrap(True)
        for widget in (title, text):
            layout.addWidget(widget)
        layout.addSpacing(8)
        layout.addWidget(button, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(hint)
        layout.addStretch(2)
        self.button = button


class DatasetsPage(QWidget):
    """Loaded datasets and the structure of the selected one; the welcome screen while none is loaded."""

    add_requested = Signal()
    remove_requested = Signal()
    analyze_requested = Signal()

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        self.palette = resolve(state.theme)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 4, 24, 20)
        self.welcome = Welcome(t, self.palette)
        self.welcome.load_requested.connect(self.add_requested)
        layout.addWidget(self.welcome)
        frame, inner, _ = panel(t("gui.datasets.title"))
        self.frame = frame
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
        self.splits.setAccessibleName(t("report.col.split"))
        self.splits.set_context(t)
        inner.addWidget(self.splits)
        self.issues = DataTable()
        self.issues.setAccessibleName(t("gui.datasets.load_issues"))
        self.issues.set_context(t, self._root, file_column=2)
        inner.addWidget(QLabel(t("gui.datasets.load_issues")))
        inner.addWidget(self.issues, 1)
        layout.addWidget(frame)
        state.current_changed.connect(self.refresh)
        state.datasets_changed.connect(self.refresh)
        self.refresh()

    def _root(self) -> Path | None:
        entry = self.state.current_entry()
        return entry.path if entry else None

    def refresh(self) -> None:
        self.welcome.setVisible(not self.state.datasets)
        self.frame.setVisible(bool(self.state.datasets))
        entry = self.state.current_entry()
        if entry is None:
            self.info.setText(self.t("gui.datasets.empty"))
            self.splits.fill([], [])
            self.issues.fill([], [])
            return
        status = self.t(f"gui.status.{entry.status}")
        text = f"<b>{html.escape(entry.name)}</b> — {html.escape(str(entry.path))}<br>{status}"
        if entry.error:
            text += f"<br><span style='color:{self.palette.error}'>{html.escape(entry.error)}</span>"
        result = entry.result
        if result is not None:
            source = result.dataset.classes.source
            if source == "inferred":
                source = self.t("gui.datasets.source_inferred")
            text += "<br>" + html.escape(self.t("gui.datasets.classes", count=result.dataset.num_classes, source=source))
            text += "<br>" + html.escape(self.t("gui.datasets.format", format=self.t(f"format.{result.dataset.format}")))
            summary = result.distribution.split_summary
            images = {name: layout.n_images for name, layout in result.dataset.splits.items()}
            self.splits.fill([self.t("report.col.split"), self.t("report.col.image_files"),
                              self.t("report.col.label_files"), self.t("report.col.background"),
                              self.t("report.col.objects")],
                             [[_split_name(self.t, s), "–" if images.get(s) is None else images[s], int(r.files),
                               int(r.background_files), int(r.boxes)]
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
    """Box findings (searchable, filterable by code / severity / split, exportable) and dataset-level
    validation issues; below them the check of the labels against model predictions."""

    load_requested = Signal()
    start_requested = Signal()

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 4, 24, 20)
        layout.setSpacing(14)
        self.empty = EmptyState(t, resolve(state.theme))
        self.empty.load_requested.connect(self.load_requested)
        self.empty.start_requested.connect(self.start_requested)
        layout.addWidget(self.empty)
        frame, inner, _ = panel(t("gui.validation.title"))
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText(t("gui.validation.search"))
        self.search.setAccessibleName(t("gui.validation.search"))
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._fill_findings)
        self.filter = QComboBox()
        self.filter.setAccessibleName(t("gui.validation.filter_code"))
        self.filter.currentIndexChanged.connect(self._fill_findings)
        self.severity_filter = QComboBox()
        self.severity_filter.setAccessibleName(t("report.col.severity"))
        self.severity_filter.addItem(t("gui.validation.all_severities"), "")
        for severity in SEVERITIES:
            self.severity_filter.addItem(t(f"severity.{severity}"), severity)
        self.severity_filter.currentIndexChanged.connect(self._fill_findings)
        self.split_filter = QComboBox()
        self.split_filter.setAccessibleName(t("report.col.split"))
        self.split_filter.currentIndexChanged.connect(self._fill_findings)
        self.export_button = QPushButton(t("gui.validation.export"))
        self.export_button.setToolTip(t("gui.validation.export_tip"))
        self.export_button.clicked.connect(self._export)
        filters.addWidget(self.search, 2)
        filters.addWidget(self.filter, 2)
        filters.addWidget(self.severity_filter, 1)
        filters.addWidget(self.split_filter, 1)
        filters.addWidget(self.export_button)
        inner.addLayout(filters)
        self.findings = DataTable()
        self.findings.setAccessibleName(t("gui.validation.title"))
        self.findings.set_context(t, self._root, file_column=2)
        self.findings.setMinimumHeight(260)
        inner.addWidget(self.findings, 2)
        self.findings_note = QLabel()
        self.findings_note.setObjectName("muted")
        inner.addWidget(self.findings_note)
        inner.addWidget(QLabel(t("report.issues")))
        self.issues = DataTable()
        self.issues.setAccessibleName(t("report.issues"))
        self.issues.set_context(t, self._root, file_column=2)
        self.issues.setMinimumHeight(160)
        inner.addWidget(self.issues, 1)
        layout.addWidget(frame)
        from searchingtih.gui.pages.tools_panels import PredictionPanel   # noqa: PLC0415 - avoids an import cycle
        self.predictions = PredictionPanel(state, t)
        layout.addWidget(self.predictions)
        self._filtered = pd.DataFrame()
        state.current_changed.connect(self.refresh)
        self.refresh()

    def _root(self) -> Path | None:
        entry = self.state.current_entry()
        return entry.path if entry else None

    def refresh(self) -> None:
        entry = self.state.current_entry()
        result = entry.result if entry else None
        self.empty.update_for(entry)
        self.filter.blockSignals(True)
        self.split_filter.blockSignals(True)
        self.filter.clear()
        self.filter.addItem(self.t("gui.validation.all"), "")
        self.split_filter.clear()
        self.split_filter.addItem(self.t("gui.validation.all_splits"), "")
        if result is not None:
            for code, count in result.validation.counts_by_code().items():
                if (result.validation.findings["code"] == code).any():
                    self.filter.addItem(f"{self.t(f'finding.{code}')} ({count})", code)
            for split in result.dataset.splits:
                self.split_filter.addItem(_split_name(self.t, split), split)
        self.filter.blockSignals(False)
        self.split_filter.blockSignals(False)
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

    def _message(self, row) -> str:
        related = "" if row.related_line is None or str(row.related_line) == "<NA>" else int(row.related_line)
        return self.t(f"issue.{row.code}", related_line=related, value=row.value, class_id=row.class_id)

    def filtered_findings(self) -> pd.DataFrame:
        """The findings matching the current filters, with a translated ``message`` column."""
        entry = self.state.current_entry()
        result = entry.result if entry else None
        if result is None:
            return pd.DataFrame()
        findings = result.validation.findings
        code, severity, split = (self.filter.currentData(), self.severity_filter.currentData(),
                                 self.split_filter.currentData())
        if code:
            findings = findings[findings["code"] == code]
        if severity:
            findings = findings[findings["severity"].astype(str) == severity]
        if split:
            findings = findings[findings["split"].astype(str) == split]
        findings = findings.copy()
        findings["message"] = [self._message(row) for row in findings.itertuples()]
        needle = self.search.text().strip().casefold()
        if needle:
            text = findings["file"].astype(str).str.casefold() + " " + findings["message"].str.casefold()
            findings = findings[text.str.contains(needle, regex=False)]
        return findings

    def _fill_findings(self, *_: object) -> None:
        findings = self.filtered_findings()
        self._filtered = findings
        if findings.empty and not len(findings.columns):
            self.findings.fill([], [])
            self.findings_note.setText("")
            self.export_button.setEnabled(False)
            return
        rows = [[self.t(f"severity.{row.severity}"), _split_name(self.t, str(row.split)), row.file, int(row.line),
                 row.message] for row in findings.head(MAX_TABLE_ROWS).itertuples()]
        self.findings.fill([self.t("report.col.severity"), self.t("report.col.split"), self.t("report.col.file"),
                            self.t("report.col.line"), self.t("report.col.message")], rows)
        self.findings_note.setText(truncated_text(self.t, len(rows), len(findings)))
        self.export_button.setEnabled(len(findings) > 0)

    def _export(self) -> None:
        save_rows(self, self.t, self._filtered, dataset_roots(self.state), "findings")


def save_rows(parent: QWidget, t: Translate, rows: pd.DataFrame, roots: Sequence[Path], name: str) -> Path | None:
    """Ask for a .csv / .txt file and write ``rows`` there (every row, not only the shown ones)."""
    from searchingtih.report.export import export_rows   # noqa: PLC0415 - report layer only when used
    from searchingtih.report.render import check_output_path   # noqa: PLC0415

    if rows is None or rows.empty:
        return None
    path, _ = QFileDialog.getSaveFileName(parent, t("gui.validation.export"), f"{name}.csv",
                                          t("gui.export.filter_rows"))
    if not path:
        return None
    target = Path(path)
    try:
        check_output_path(target, list(roots))
        export_rows(rows, target)
    except SearchingtihError as exc:
        show_error(parent, t, exc)
        return None
    except OSError:
        show_error(parent, t, ("gui.error.save_failed", {"path": str(target)}))
        return None
    except Exception as exc:  # noqa: BLE001 - never a traceback for the user
        logging.getLogger(__name__).exception("Export failed")
        show_error(parent, t, ("gui.error.unexpected", {"reason": type(exc).__name__, "log": str(LOG_FILE)}))
        return None
    return target


class ReportsPage(QWidget):
    """Generate the HTML report of the selected dataset, or export its results as JSON / CSV."""

    report_requested = Signal(str)
    json_requested = Signal()
    csv_requested = Signal()

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 4, 24, 20)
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
        button.setToolTip(t("gui.shortcut.report"))
        button.clicked.connect(lambda: self.report_requested.emit(self.language.currentData()))
        row.addWidget(QLabel(t("gui.reports.language")))
        row.addWidget(self.language)
        row.addWidget(button)
        row.addSpacing(16)
        for key, signal in (("gui.reports.export_json", self.json_requested),
                            ("gui.reports.export_csv", self.csv_requested)):
            export = QPushButton(t(key))
            export.clicked.connect(signal)
            row.addWidget(export)
        row.addStretch(1)
        inner.addLayout(row)
        export_note = QLabel(t("gui.reports.export_note"))
        export_note.setWordWrap(True)
        export_note.setObjectName("muted")
        inner.addWidget(export_note)
        self.history = QListWidget()
        self.history.setAccessibleName(t("gui.reports.history"))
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


def choose_report_path(parent: QWidget, t: Translate, default_name: str, file_filter: str = "HTML (*.html)") -> Path | None:
    """Ask where to save the report."""
    path, _ = QFileDialog.getSaveFileName(parent, t("gui.reports.save_as"), default_name, file_filter)
    return Path(path) if path else None


def show_error(parent: QWidget, t: Translate, exc: SearchingtihError | tuple[str, dict]) -> None:
    """User-facing error dialog (translated; never a traceback)."""
    key, params = (exc.message_key, exc.params) if isinstance(exc, SearchingtihError) else exc
    box = QMessageBox(QMessageBox.Icon.Warning, t("gui.error.title"), t(key, **params), parent=parent)
    box.addButton(t("gui.common.ok"), QMessageBox.ButtonRole.AcceptRole)
    box.exec()
