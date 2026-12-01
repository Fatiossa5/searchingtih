"""Main 'Algorithms' page, laid out like the UI reference.

Left: algorithm cards, parameters, start button, findings/duration chart.
Right: dataset summary cards and the class distribution chart.
Bottom: analysis results table.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QFormLayout, QGridLayout, QHBoxLayout, QPushButton, QSpinBox, QDoubleSpinBox,
                               QVBoxLayout, QWidget)

from searchingtih.core.algorithms import get_algorithm, list_algorithms
from searchingtih.core.options import BALANCING_TARGETS, AdvisorOptions, GeometryOptions
from searchingtih.gui.state import AppState
from searchingtih.gui.widgets.algorithms import AlgorithmCard, ParamForm
from searchingtih.gui.widgets.common import ChartView, DataTable, StatCard, panel
from searchingtih.report import charts
from searchingtih.report.theme import DARK

Translate = Callable[..., str]


class DashboardPage(QWidget):
    """Algorithm selection + summary + results (the reference screen)."""

    start_requested = Signal()

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        self._running = False
        known = {a.id for a in list_algorithms()}
        enabled = [a for a in state.config.algorithms.enabled if a in known]
        self._focused = enabled[0] if enabled else "kmeans"
        root = QGridLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setHorizontalSpacing(14)
        root.setVerticalSpacing(14)
        root.addWidget(self._selection_panel(), 0, 0)
        root.addWidget(self._summary_panel(), 0, 1, 2, 1)
        root.addWidget(self._comparison_panel(), 1, 0)
        root.addWidget(self._results_panel(), 2, 0, 1, 2)
        root.setColumnStretch(0, 3)
        root.setColumnStretch(1, 2)
        root.setRowStretch(2, 1)
        state.current_changed.connect(self.refresh)
        self.refresh()

    # ------------------------------------------------------------------ panels
    def _selection_panel(self) -> QWidget:
        frame, layout, _ = panel(self.t("gui.dashboard.selection"))
        grid = QGridLayout()
        grid.setSpacing(10)
        enabled = set(self.state.config.algorithms.enabled)
        for index, algorithm in enumerate(list_algorithms()):
            card = AlgorithmCard(algorithm, self.t, algorithm.id in enabled)
            card.toggled.connect(self._on_toggle)
            card.focused.connect(self._on_focus)
            grid.addWidget(card, index // 4, index % 4)
        layout.addLayout(grid)

        params_row = QHBoxLayout()
        params_box, params_layout, _ = panel(self.t("gui.dashboard.parameters"))
        self.param_form = ParamForm(self.t)
        self.param_form.changed.connect(self._on_params)
        params_layout.addWidget(self.param_form)
        params_layout.addStretch(1)
        params_row.addWidget(params_box, 1)
        params_row.addWidget(self._global_settings(), 1)
        layout.addLayout(params_row)
        self._on_focus(self._focused)

        self.start_button = QPushButton(self.t("gui.dashboard.start"))
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start_requested)
        layout.addWidget(self.start_button)
        return frame

    def _global_settings(self) -> QWidget:
        """Resolution, training size, GPU memory and balancing target (affect pixel sizes and advice)."""
        box, layout, _ = panel(self.t("gui.dashboard.dataset_settings"))
        form = QFormLayout()
        geometry, advisor = self.state.config.geometry, self.state.config.advisor
        self.width_edit, self.height_edit = QSpinBox(), QSpinBox()
        for edit, value in ((self.width_edit, geometry.image_width), (self.height_edit, geometry.image_height)):
            edit.setRange(0, 100_000)
            edit.setSpecialValueText(self.t("gui.dashboard.unknown"))
            edit.setValue(value or 0)
            edit.valueChanged.connect(self._on_global)
        self.imgsz_edit = QSpinBox()
        self.imgsz_edit.setRange(32, 10_000)
        self.imgsz_edit.setSingleStep(32)
        self.imgsz_edit.setValue(geometry.train_imgsz)
        self.imgsz_edit.valueChanged.connect(self._on_global)
        self.vram_edit = QDoubleSpinBox()
        self.vram_edit.setRange(0, 1024)
        self.vram_edit.setSpecialValueText(self.t("gui.dashboard.unknown"))
        self.vram_edit.setSuffix(" GB")
        self.vram_edit.setValue(advisor.gpu_vram_gb or 0)
        self.vram_edit.valueChanged.connect(self._on_global)
        self.balance_combo = QComboBox()
        for target in BALANCING_TARGETS:
            self.balance_combo.addItem(self.t(f"balance.method.{target}"), target)
        self.balance_combo.setCurrentIndex(BALANCING_TARGETS.index(advisor.balancing_target))
        self.balance_combo.currentIndexChanged.connect(self._on_global)
        form.addRow(self.t("gui.dashboard.image_width"), self.width_edit)
        form.addRow(self.t("gui.dashboard.image_height"), self.height_edit)
        form.addRow(self.t("gui.dashboard.train_imgsz"), self.imgsz_edit)
        form.addRow(self.t("gui.dashboard.gpu_vram"), self.vram_edit)
        form.addRow(self.t("gui.dashboard.balancing"), self.balance_combo)
        layout.addLayout(form)
        layout.addStretch(1)
        return box

    def _summary_panel(self) -> QWidget:
        frame, layout, _ = panel(self.t("gui.dashboard.summary"))
        cards = QHBoxLayout()
        self.card_images, self.card_classes, self.card_bad = StatCard(), StatCard(), StatCard()
        for card in (self.card_images, self.card_classes, self.card_bad):
            cards.addWidget(card)
        layout.addLayout(cards)
        dist_box, dist_layout, _ = panel(self.t("gui.dashboard.class_distribution"))
        self.class_chart = ChartView(self.t("gui.dashboard.no_result"))
        dist_layout.addWidget(self.class_chart)
        layout.addWidget(dist_box, 1)
        return frame

    def _comparison_panel(self) -> QWidget:
        frame, layout, _ = panel(self.t("gui.dashboard.comparison"))
        row = QHBoxLayout()
        self.findings_chart = ChartView(self.t("gui.dashboard.no_result"))
        self.duration_chart = ChartView("")
        row.addWidget(self.findings_chart)
        row.addWidget(self.duration_chart)
        layout.addLayout(row)
        return frame

    def _results_panel(self) -> QWidget:
        frame, layout, _ = panel(self.t("gui.dashboard.results"))
        self.results_table = DataTable()
        layout.addWidget(self.results_table)
        return frame

    # ------------------------------------------------------------------ events
    def _selection(self):
        return self.state.config.algorithms

    def _on_toggle(self, algorithm_id: str, checked: bool) -> None:
        enabled = [a for a in self._selection().enabled if a != algorithm_id]
        if checked:
            order = [a.id for a in list_algorithms()]
            enabled = sorted(set(enabled) | {algorithm_id}, key=order.index)
        self.state.set_config(self.state.config.replace(
            algorithms=dataclasses.replace(self._selection(), enabled=tuple(enabled))))

    def _on_focus(self, algorithm_id: str) -> None:
        self._focused = algorithm_id
        algorithm = get_algorithm(algorithm_id)
        self.param_form.show_algorithm(algorithm, dict(self._selection().params.get(algorithm_id, {})))

    def _on_params(self, algorithm_id: str, values: dict) -> None:
        params = {k: dict(v) for k, v in self._selection().params.items()}
        params[algorithm_id] = values
        self.state.set_config(self.state.config.replace(
            algorithms=dataclasses.replace(self._selection(), params=params)))

    def _on_global(self, *_: object) -> None:
        width, height = self.width_edit.value(), self.height_edit.value()
        known = width > 0 and height > 0
        hint = self.t("gui.dashboard.width_height_both") if (width > 0) != (height > 0) else ""
        self.width_edit.setToolTip(hint)
        self.height_edit.setToolTip(hint)
        geometry = dataclasses.replace(self.state.config.geometry, image_width=width if known else None,
                                       image_height=height if known else None, train_imgsz=self.imgsz_edit.value())
        advisor = dataclasses.replace(self.state.config.advisor, gpu_vram_gb=self.vram_edit.value() or None,
                                      balancing_target=self.balance_combo.currentData())
        self.state.set_config(self.state.config.replace(geometry=geometry, advisor=advisor))

    def set_running(self, running: bool) -> None:
        self._running = running
        self.start_button.setEnabled(not running and self.state.current_entry() is not None)

    # ------------------------------------------------------------------ view
    def refresh(self) -> None:
        entry = self.state.current_entry()
        result = entry.result if entry else None
        self.start_button.setEnabled(entry is not None and not self._running)
        if result is None:
            self.card_images.set(self.t("gui.card.images"), "–")
            self.card_classes.set(self.t("gui.card.classes"), "–")
            self.card_bad.set(self.t("gui.card.bad_lines"), "–")
            self.class_chart.set_placeholder(self.t("gui.dashboard.no_result"))
            self.findings_chart.set_placeholder(self.t("gui.dashboard.no_result"))
            self.duration_chart.set_placeholder("")
            self.results_table.fill([], [])
            return
        self.card_images.set(self.t("gui.card.images"), f"{result.dataset.num_label_files:,}".replace(",", " "))
        self.card_classes.set(self.t("gui.card.classes"), str(result.dataset.num_classes))
        self.card_bad.set(self.t("gui.card.bad_lines"), f"{result.validation.n_bad_lines:,}".replace(",", " "))
        splits = list(result.dataset.splits)
        self.class_chart.set_figure(charts.class_distribution(result.distribution.class_boxes,
                                                              result.dataset.class_names, splits, self.t, DARK))
        algos = result.algorithms
        names = [self.t(f"algo.{a.algorithm}.name") for a in algos]
        if algos:
            self.findings_chart.set_figure(charts.algorithm_bars(names, [a.n_findings for a in algos],
                                                                 self.t("report.axis.findings"), self.t, DARK))
            self.duration_chart.set_figure(charts.algorithm_bars(names, [round(a.duration_s, 2) for a in algos],
                                                                 self.t("report.axis.seconds"), self.t, DARK))
        else:
            self.findings_chart.set_placeholder(self.t("gui.dashboard.no_algorithms"))
            self.duration_chart.set_placeholder("")
        rows = [[self.t(f"algo.{a.algorithm}.name"), a.n_findings, self.t(f"algo.{a.algorithm}.finding"),
                 round(a.duration_s, 2),
                 self.t(f"error.{a.error}", **a.error_params) if a.error else self.t("gui.dashboard.ok")]
                for a in algos]
        self.results_table.fill([self.t("report.col.algorithm"), self.t("report.col.findings"),
                                 self.t("report.col.finding_meaning"), self.t("report.col.duration"),
                                 self.t("report.col.status")], rows)
