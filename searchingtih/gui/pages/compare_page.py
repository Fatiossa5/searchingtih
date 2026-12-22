"""'Compare' page: pick analysed datasets, set class-name synonyms, compare, export a report."""

from __future__ import annotations

import logging
from collections.abc import Callable

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QTabWidget,
                               QVBoxLayout, QWidget)

from searchingtih.core.compare import ComparisonResult, DatasetSummary, compare, parse_aliases
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.options import CompareOptions
from searchingtih.gui.logs import LOG_FILE
from searchingtih.gui.state import AppState, DatasetEntry
from searchingtih.gui.theme import chart_theme, resolve
from searchingtih.gui.widgets.animation import animate_tabs
from searchingtih.gui.widgets.common import ChartView, DataTable, FlowText, panel
from searchingtih.report import charts
from searchingtih.report.compare_render import comparison_tables

Translate = Callable[..., str]


#: Item data role holding the dataset path in the selection list.
_PATH_ROLE = Qt.ItemDataRole.UserRole + 1
#: Decimals shown in comparison tables (shares: 1).
_DIGITS = 3


def _frame_rows(frame: pd.DataFrame, digits: int = _DIGITS) -> list[list[object]]:
    return [[None if pd.isna(v) else (round(v, digits) if isinstance(v, float) else v) for v in row]
            for row in frame.itertuples(index=False)]


def _display_names(entries: list[DatasetEntry]) -> list[str]:
    """Folder names, extended with the parent folder where two names collide."""
    names = [e.name for e in entries]
    return [f"{e.path.parent.name}/{e.name}" if names.count(e.name) > 1 else e.name for e in entries]


class ComparePage(QWidget):
    """Multi-dataset comparison."""

    report_requested = Signal()
    #: Payload: a SearchingtihError or a ``(message_key, params)`` tuple (as accepted by show_error).
    error = Signal(object)

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        self.charts = chart_theme(resolve(state.theme))
        self.result: ComparisonResult | None = state.comparison
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        frame, inner, _ = panel(t("compare.title"))
        note = QLabel(t("gui.compare.note"))
        note.setObjectName("muted")
        note.setWordWrap(True)
        inner.addWidget(note)
        self.selection = QListWidget()
        self.selection.setMaximumHeight(150)
        self.selection.itemChanged.connect(self._remember_check)
        self._unchecked: set[str] = set()      # paths the user unticked (kept across list rebuilds)
        self.guide = QLabel(t("gui.compare.empty"))
        self.guide.setObjectName("muted")
        inner.addWidget(self.selection)
        inner.addWidget(self.guide)
        self.stale = QLabel(t("gui.compare.stale"))
        self.stale.setObjectName("muted")
        self.stale.setVisible(False)
        row = QHBoxLayout()
        self.aliases = QLineEdit(state.compare_aliases)
        self.aliases.setPlaceholderText(t("gui.compare.aliases_hint"))
        run = QPushButton(t("gui.compare.run"))
        run.setObjectName("primary")
        run.clicked.connect(self.run_comparison)
        report = QPushButton(t("gui.compare.report"))
        report.clicked.connect(self.report_requested)
        row.addWidget(QLabel(t("gui.compare.aliases")))
        row.addWidget(self.aliases, 1)
        row.addWidget(run)
        row.addWidget(report)
        inner.addLayout(row)
        inner.addWidget(self.stale)
        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        animate_tabs(self.tabs)
        self.overview, self.class_map, self.share, self.divergence, self.size = (DataTable() for _ in range(5))
        self.share_chart, self.divergence_chart = ChartView(), ChartView()
        self.issues = FlowText()
        share_tab, divergence_tab = QWidget(), QWidget()
        share_layout, divergence_layout = QHBoxLayout(share_tab), QHBoxLayout(divergence_tab)
        share_layout.addWidget(self.share_chart, 3)
        share_layout.addWidget(self.share, 2)
        divergence_layout.addWidget(self.divergence_chart, 2)
        divergence_layout.addWidget(self.divergence, 3)
        for widget, key in ((self.overview, "compare.overview"), (self.class_map, "compare.class_map"),
                            (share_tab, "compare.class_share"), (divergence_tab, "compare.divergence"),
                            (self.size, "compare.size"), (self.issues, "compare.issues")):
            self.tabs.addTab(widget, t(key))
        inner.addWidget(self.tabs, 1)
        layout.addWidget(frame)
        state.datasets_changed.connect(self._on_datasets_changed)
        self._fill_selection()
        self._show()

    def _on_datasets_changed(self) -> None:
        self._fill_selection()
        if self.result is not None and self.state.comparison is None:
            self.stale.setVisible(True)      # inputs changed: keep the tables, say they are outdated

    def _remember_check(self, item: QListWidgetItem) -> None:
        path = item.data(_PATH_ROLE)
        if item.flags() & Qt.ItemFlag.ItemIsEnabled:
            (self._unchecked.discard if item.checkState() == Qt.CheckState.Checked else self._unchecked.add)(path)

    def view(self) -> tuple[set[str], ComparisonResult | None, bool]:
        """Unticked paths, the shown comparison and whether it is outdated, for :meth:`restore`."""
        return set(self._unchecked), self.result, not self.stale.isHidden()

    def restore(self, view: tuple[set[str], ComparisonResult | None, bool]) -> None:
        """Show the same again after a rebuild."""
        self._unchecked, result, outdated = view
        self._fill_selection()
        if result is not self.result:
            self.result = result
            self._show()
        self.stale.setVisible(outdated)

    def _fill_selection(self) -> None:
        self.selection.blockSignals(True)
        self.selection.clear()
        for index, (entry, name) in enumerate(zip(self.state.datasets, _display_names(self.state.datasets))):
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setData(_PATH_ROLE, str(entry.path))
            done = entry.result is not None
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable if done
                          else item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            checked = done and str(entry.path) not in self._unchecked
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            item.setToolTip(str(entry.path) if done else self.t("gui.compare.needs_analysis"))
            self.selection.addItem(item)
        self.selection.blockSignals(False)
        self.selection.setVisible(bool(self.state.datasets))
        self.guide.setVisible(not self.state.datasets)

    def run_comparison(self) -> None:
        """Compare the checked, analysed datasets."""
        chosen = [self.state.datasets[self.selection.item(i).data(Qt.ItemDataRole.UserRole)]
                  for i in range(self.selection.count())
                  if self.selection.item(i).checkState() == Qt.CheckState.Checked]
        try:
            options = CompareOptions(aliases=parse_aliases(self.aliases.text()))
            self.result = compare([DatasetSummary.from_result(e.result) for e in chosen if e.result], options)
            self.state.comparison = self.result
            self.state.compare_aliases = self.aliases.text()
            self.stale.setVisible(False)
            self._show()
        except SearchingtihError as exc:
            self.error.emit(exc)
        except Exception as exc:  # noqa: BLE001 - never an unhandled exception in a slot
            logging.getLogger(__name__).exception("Comparison failed")
            self.error.emit(("gui.error.unexpected", {"reason": type(exc).__name__, "log": str(LOG_FILE)}))

    def _show(self) -> None:
        result = self.result
        if result is None:
            for table in (self.overview, self.class_map, self.share, self.divergence, self.size):
                table.fill([], [])
            self.share_chart.set_placeholder(self.t("gui.compare.empty"))
            self.divergence_chart.set_placeholder("")
            self.issues.setPlainText(self.t("gui.compare.empty"))
            return
        t = self.t
        keys = [d.key for d in result.datasets]
        tables = comparison_tables(result, t)
        for name, widget in (("overview", self.overview), ("class_map", self.class_map),
                             ("divergence", self.divergence), ("size", self.size)):
            headers, frame = tables[name]
            widget.fill(headers, _frame_rows(frame))
        headers, frame = tables["share"]
        self.share.fill(headers, _frame_rows(frame, 1))
        self.share_chart.set_chart(lambda: charts.dataset_class_share(result.class_share, t, self.charts))
        if len(keys) > 2:
            self.divergence_chart.set_chart(lambda: charts.divergence_matrix(result.divergence, keys, t, self.charts))
        else:
            self.divergence_chart.set_placeholder(t("gui.compare.matrix_needs_three"))
        self.issues.setPlainText("\n".join(f"• {t(i.message_key, **i.params)}" for i in result.issues)
                                 or t("report.none"))
