"""'Basic analysis' page: model training advice and plain per-class image/label counts.

Everything shown is already computed by the analysis (``DistributionResult.class_images`` /
``class_boxes`` / ``split_summary`` and ``AnalysisResult.model_advice``); this page only lays it out.
"""

from __future__ import annotations

import html
from collections.abc import Callable

from PySide6.QtWidgets import QTextBrowser, QVBoxLayout, QWidget

from searchingtih.core.models import TOTAL
from searchingtih.gui.pages.other_pages import _split_name
from searchingtih.gui.pages.results_page import model_advice_html
from searchingtih.gui.state import AppState
from searchingtih.gui.theme import resolve
from searchingtih.gui.widgets.common import DataTable, panel

Translate = Callable[..., str]


class BasicPage(QWidget):
    """Training advice on top, then images/labels per split and per class."""

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        self.palette = resolve(state.theme)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        frame, inner, _ = panel(t("gui.basic.model"))
        self.model = QTextBrowser()
        self.model.setMinimumHeight(260)
        inner.addWidget(self.model)
        layout.addWidget(frame)

        frame, inner, _ = panel(t("gui.basic.splits"))
        self.split_table = DataTable()
        self.split_table.setMinimumHeight(150)
        inner.addWidget(self.split_table)
        layout.addWidget(frame)

        frame, inner, _ = panel(t("gui.basic.classes"))
        self.class_table = DataTable()
        self.class_table.setMinimumHeight(360)
        inner.addWidget(self.class_table)
        layout.addWidget(frame, 1)

        state.current_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        entry = self.state.current_entry()
        result = entry.result if entry else None
        if result is None:
            self.model.setHtml(f"<p style='color:{self.palette.muted}'>{html.escape(self.t('gui.dashboard.no_result'))}</p>")
            self.split_table.fill([], [])
            self.class_table.fill([], [])
            return
        self.model.setHtml(model_advice_html(self.t, result, self.palette))
        self._fill_splits(result)
        self._fill_classes(result)

    def _fill_splits(self, result) -> None:
        t, summary = self.t, result.distribution.split_summary
        headers = [t("gui.basic.col.split"), t("gui.basic.col.images"), t("gui.basic.col.background"),
                   t("gui.basic.col.labels")]
        rows = [[_split_name(t, split), int(row["files"]), int(row["background_files"]),
                 int(row["boxes"])] for split, row in summary.iterrows()]
        rows.append([t("gui.basic.total"), int(summary["files"].sum()),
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
            row = [f"{class_id} · {name}"]
            for split in splits:
                row += [int(images.at[class_id, split]), int(labels.at[class_id, split])]
            row += [int(images.at[class_id, TOTAL]), int(labels.at[class_id, TOTAL])]
            rows.append(row)
        self.class_table.fill(headers, rows)
