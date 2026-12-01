"""'Compare' page: pick analysed datasets, set class-name synonyms, compare, export a report."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QTabWidget,
                               QTextBrowser, QVBoxLayout, QWidget)

from searchingtih.core.compare import ComparisonResult, DatasetSummary, compare
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.options import CompareOptions
from searchingtih.gui.state import AppState
from searchingtih.gui.widgets.common import ChartView, DataTable, panel
from searchingtih.report import charts
from searchingtih.report.theme import DARK

Translate = Callable[..., str]


def parse_aliases(text: str) -> dict[str, str]:
    """``"pedestrian=person, motorbike=motorcycle"`` → mapping (empty parts ignored).

    Raises:
        SearchingtihError: ``invalid_option`` for parts without exactly one ``=``.
    """
    aliases: dict[str, str] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        pieces = [p.strip() for p in part.split("=")]
        if len(pieces) != 2 or not all(pieces):
            raise SearchingtihError("invalid_option", name="aliases", value=repr(part))
        aliases[pieces[0]] = pieces[1]
    return aliases


def _frame_rows(frame: pd.DataFrame) -> list[list[object]]:
    return [[None if pd.isna(v) else (round(v, 3) if isinstance(v, float) else v) for v in row]
            for row in frame.itertuples(index=False)]


class ComparePage(QWidget):
    """Multi-dataset comparison."""

    report_requested = Signal()
    error = Signal(object)

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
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
        inner.addWidget(self.selection)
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
        self.tabs = QTabWidget()
        self.overview, self.class_map, self.share, self.divergence, self.size = (DataTable() for _ in range(5))
        self.share_chart, self.divergence_chart = ChartView(), ChartView()
        self.issues = QTextBrowser()
        share_tab, divergence_tab = QWidget(), QWidget()
        share_layout, divergence_layout = QHBoxLayout(share_tab), QHBoxLayout(divergence_tab)
        share_layout.addWidget(self.share_chart, 3)
        share_layout.addWidget(self.share, 2)
        divergence_layout.addWidget(self.divergence_chart, 1)
        divergence_layout.addWidget(self.divergence, 1)
        for widget, key in ((self.overview, "compare.overview"), (self.class_map, "compare.class_map"),
                            (share_tab, "compare.class_share"), (divergence_tab, "compare.divergence"),
                            (self.size, "compare.size"), (self.issues, "compare.issues")):
            self.tabs.addTab(widget, t(key))
        inner.addWidget(self.tabs, 1)
        layout.addWidget(frame)
        state.datasets_changed.connect(self._fill_selection)
        self._fill_selection()
        self._show()

    def _fill_selection(self) -> None:
        self.selection.clear()
        for index, entry in enumerate(self.state.datasets):
            item = QListWidgetItem(entry.name)
            item.setData(Qt.ItemDataRole.UserRole, index)
            done = entry.result is not None
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable if done
                          else item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            item.setCheckState(Qt.CheckState.Checked if done else Qt.CheckState.Unchecked)
            item.setToolTip(str(entry.path) if done else self.t("gui.compare.needs_analysis"))
            self.selection.addItem(item)

    def run_comparison(self) -> None:
        """Compare the checked, analysed datasets."""
        chosen = [self.state.datasets[self.selection.item(i).data(Qt.ItemDataRole.UserRole)]
                  for i in range(self.selection.count())
                  if self.selection.item(i).checkState() == Qt.CheckState.Checked]
        try:
            options = CompareOptions(aliases=parse_aliases(self.aliases.text()))
            self.result = compare([DatasetSummary.from_result(e.result) for e in chosen if e.result], options)
        except SearchingtihError as exc:
            self.error.emit(exc)
            return
        self.state.comparison = self.result
        self.state.compare_aliases = self.aliases.text()
        self._show()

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
        overview = result.overview.reset_index()
        self.overview.fill([t("compare.col.dataset"), t("report.col.images"), t("report.col.objects"),
                            t("report.card.classes"), t("report.col.background"), t("compare.col.boxes_per_image"),
                            t("report.size.small_pct"), t("report.card.bad_lines"), t("gui.dashboard.image_width"),
                            t("gui.dashboard.image_height")], _frame_rows(overview))
        class_map = result.class_map.reset_index()
        class_map["match"] = class_map["match"].map(lambda m: t(f"compare.match.{m}"))
        self.class_map.fill([t("report.col.class"), *keys, t("compare.col.match")], _frame_rows(class_map))
        self.share.fill([t("report.col.class"), *keys], _frame_rows(result.class_share.reset_index()))
        self.share_chart.set_figure(charts.dataset_class_share(result.class_share, t, DARK))
        divergence = result.divergence.assign(level=lambda f: f["level"].map(lambda lv: t(f"report.shift.{lv}")))
        self.divergence.fill([t("compare.col.a"), t("compare.col.b"), t("report.col.js"), t("report.col.cramers_v"),
                              t("report.col.p_value"), t("report.col.shift"), t("compare.col.shared")],
                             _frame_rows(divergence))
        if len(keys) > 2:
            self.divergence_chart.set_figure(charts.divergence_matrix(result.divergence, keys, t, DARK))
        else:
            self.divergence_chart.set_placeholder(t("gui.compare.matrix_needs_three"))
        self.size.fill([t("compare.col.dataset"), t("report.size.small_pct"), t("report.size.medium_pct"),
                        t("report.size.large_pct"), t("report.col.tiny")], _frame_rows(result.size_pct.reset_index()))
        self.issues.setPlainText("\n".join(f"• {t(i.message_key, **i.params)}" for i in result.issues)
                                 or t("report.none"))
