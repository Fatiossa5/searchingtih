"""'Basic analysis' page: model training advice (with a copyable training command), plain per-class
image/label counts (double-click a class for its details) and the leakage-safe split suggestion.

The counts and advice are already computed by the analysis (``DistributionResult.class_images`` /
``class_boxes`` / ``split_summary`` and ``AnalysisResult.model_advice``); this page lays them out.
"""

from __future__ import annotations

import html
from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget

from searchingtih.core.models import TOTAL
from searchingtih.gui.pages.class_detail import ClassDetailDialog
from searchingtih.gui.pages.other_pages import _split_name
from searchingtih.gui.pages.results_page import model_advice_html
from searchingtih.gui.pages.tools_panels import SplitPanel
from searchingtih.gui.state import AppState
from searchingtih.gui.theme import resolve
from searchingtih.gui.widgets.common import DataTable, EmptyState, panel
from searchingtih.gui.widgets.files import copy_text
from searchingtih.report.commands import training_command

Translate = Callable[..., str]


class BasicPage(QWidget):
    """Training advice on top, then images/labels per split and per class, then the split suggestion."""

    load_requested = Signal()
    start_requested = Signal()
    copied = Signal(str)                    # i18n key of a "copied …" status message

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        self.palette = resolve(state.theme)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)
        self.empty = EmptyState(t)
        self.empty.load_requested.connect(self.load_requested)
        self.empty.start_requested.connect(self.start_requested)
        layout.addWidget(self.empty)

        frame, inner, _ = panel(t("gui.basic.model"))
        self.model = QTextBrowser()
        self.model.setMinimumHeight(260)
        self.model.setAccessibleName(t("gui.basic.model"))
        inner.addWidget(self.model)
        command_row = QHBoxLayout()
        self.command_button = QPushButton(t("gui.model.copy_command"))
        self.command_button.setToolTip(t("gui.model.copy_command_tip"))
        self.command_button.clicked.connect(self._copy_command)
        self.command_text = QLabel()
        self.command_text.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        self.command_text.setObjectName("muted")
        self.command_text.setWordWrap(True)
        self.command_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        command_row.addWidget(self.command_button)
        command_row.addWidget(self.command_text, 1)
        inner.addLayout(command_row)
        layout.addWidget(frame)

        frame, inner, _ = panel(t("gui.basic.splits"))
        self.split_table = DataTable()
        self.split_table.setMinimumHeight(150)
        self.split_table.set_context(t)
        inner.addWidget(self.split_table)
        layout.addWidget(frame)

        frame, inner, _ = panel(t("gui.basic.classes"))
        self.class_table = DataTable()
        self.class_table.setMinimumHeight(360)
        self.class_table.set_context(t)
        self.class_table.setToolTip(t("gui.basic.class_hint"))
        self.class_table.itemDoubleClicked.connect(self._open_class)
        inner.addWidget(self.class_table)
        hint = QLabel(t("gui.basic.class_hint"))
        hint.setObjectName("muted")
        inner.addWidget(hint)
        layout.addWidget(frame, 1)
        self.split_panel = SplitPanel(state, t)
        layout.addWidget(self.split_panel)

        state.current_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        entry = self.state.current_entry()
        result = entry.result if entry else None
        self.empty.update_for(entry)
        if result is None:
            self.model.setHtml(f"<p style='color:{self.palette.muted}'>{html.escape(self.t('gui.dashboard.no_result'))}</p>")
            self.split_table.fill([], [])
            self.class_table.fill([], [])
            self.command_text.setText("")
            self.command_button.setEnabled(False)
            return
        self.model.setHtml(model_advice_html(self.t, result, self.palette))
        command = training_command(result)
        self.command_text.setText(command)
        self.command_button.setEnabled(bool(command))
        self._fill_splits(result)
        self._fill_classes(result)

    def _fill_splits(self, result) -> None:
        t, summary = self.t, result.distribution.split_summary
        headers = [t("gui.basic.col.split"), t("gui.basic.col.images"), t("gui.basic.col.label_files"),
                   t("gui.basic.col.background"), t("gui.basic.col.labels")]
        images = {name: layout.n_images for name, layout in result.dataset.splits.items()}
        rows = [[_split_name(t, split), "–" if images.get(split) is None else images[split], int(row["files"]),
                 int(row["background_files"]), int(row["boxes"])] for split, row in summary.iterrows()]
        total = result.dataset.num_images
        rows.append([t("gui.basic.total"), "–" if total is None else total, int(summary["files"].sum()),
                     int(summary["background_files"].sum()), int(summary["boxes"].sum())])
        self.split_table.fill(headers, rows)

    def _fill_classes(self, result) -> None:
        t = self.t
        images, labels = result.distribution.class_images, result.distribution.class_boxes
        names = result.dataset.class_names
        splits = [s for s in labels.columns if s != TOTAL]
        headers = [t("gui.basic.col.class")]
        for split in splits:
            name = _split_name(t, split)
            headers += [t("gui.basic.col.images_in", split=name), t("gui.basic.col.labels_in", split=name)]
        headers += [t("gui.basic.col.total_images"), t("gui.basic.col.total_labels")]
        rows = []
        for class_id in labels[TOTAL].sort_values(ascending=False, kind="stable").index:
            name = names[class_id] if class_id < len(names) else str(class_id)
            row = [QTableWidgetItem(f"{class_id} · {name}")]
            row[0].setData(Qt.ItemDataRole.UserRole, int(class_id))
            for split in splits:
                row += [int(images.at[class_id, split]), int(labels.at[class_id, split])]
            row += [int(images.at[class_id, TOTAL]), int(labels.at[class_id, TOTAL])]
            rows.append(row)
        self.class_table.fill(headers, rows)

    def _copy_command(self) -> None:
        if self.command_text.text():
            copy_text(self.command_text.text())
            self.copied.emit("gui.status.copied_command")

    def _open_class(self, item: QTableWidgetItem) -> None:
        first = self.class_table.item(item.row(), 0)
        class_id = first.data(Qt.ItemDataRole.UserRole) if first is not None else None
        entry = self.state.current_entry()
        if class_id is None or entry is None or entry.result is None:
            return
        self.open_class(int(class_id))

    def open_class(self, class_id: int) -> ClassDetailDialog | None:
        """Show the details of one class (returns the dialog, already closed)."""
        entry = self.state.current_entry()
        if entry is None or entry.result is None:
            return None
        dialog = ClassDetailDialog(entry.result, class_id, self.t, self.palette, entry.path, self)
        dialog.exec()
        return dialog
