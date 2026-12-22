"""'Algorithms' page (one screen without scrolling, docs/ARAYUZ.md section 2): every analysis setting in one place — algorithm cards and their parameters,
dataset/training information, checks and thresholds, settings-file import/export — and the start button.

Results are shown on the separate 'Results' page (results_page.py) after the analysis. Interface
preferences (theme, language, animations) are in the Settings dialog.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QBoxLayout, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QPushButton, QSpinBox, QVBoxLayout, QWidget)

from searchingtih.core.algorithms import get_algorithm, list_algorithms
from searchingtih.core.config import AnalysisConfig, load_config, save_config
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.options import BALANCING_TARGETS
from searchingtih.gui.state import AppState
from searchingtih.gui.theme import resolve
from searchingtih.gui.widgets.algorithms import AlgorithmCard, ParamForm
from searchingtih.gui.widgets.common import panel, setting_row
from searchingtih.gui.widgets.nav import ToggleSwitch

Translate = Callable[..., str]


#: Narrowest page (px) with four cards per row / with the three settings panels side by side; below it
#: the cards go two per row and the panels below each other, so the page never scrolls sideways.
WIDE_CARDS_PX, WIDE_PANELS_PX = 880, 900
#: Height shares of the cards and of the panels (1.7 : 1.15), and the longest dataset name in the dock (px).
CARDS_STRETCH, PANELS_STRETCH, DOCK_NAME_PX = 34, 23, 420


class DashboardPage(QWidget):
    """Algorithm and parameter selection, checks, thresholds and settings files."""

    start_requested = Signal()
    config_loaded = Signal()                 # a settings file replaced the configuration: rebuild the page
    error = Signal(object)                   # SearchingtihError or (key, params) to show

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        self._running = False
        known = {a.id for a in list_algorithms()}
        enabled = [a for a in state.config.algorithms.enabled if a in known]
        self._focused = enabled[0] if enabled else "kmeans"
        self.palette = resolve(state.theme)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 4, 24, 8)
        root.setSpacing(10)
        root.addLayout(self._cards_section(), CARDS_STRETCH)
        root.addLayout(self._panels_section(), PANELS_STRETCH)
        self.dock = self._dock()
        state.current_changed.connect(self.refresh)
        state.config_changed.connect(self._show_selection)
        self.refresh()

    # ------------------------------------------------------------------ sections
    def _cards_section(self) -> QGridLayout:
        self._cards_grid = grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)              # the cards bring the room for their shadow themselves
        self._cards: list[AlgorithmCard] = []
        enabled = set(self.state.config.algorithms.enabled)
        for index, algorithm in enumerate(list_algorithms()):
            card = AlgorithmCard(algorithm, self.t, algorithm.id in enabled, self.palette)
            card.toggled.connect(self._on_toggle)
            card.focused.connect(self._on_focus)
            grid.addWidget(card, index // 4, index % 4)
            self._cards.append(card)
        return grid

    def _panels_section(self) -> QHBoxLayout:
        self._panels_row = row = QHBoxLayout()
        row.setSpacing(10)
        params_box, params_layout, _ = panel(self.t("gui.dashboard.parameters"))
        self.param_form = ParamForm(self.t)
        self.param_form.changed.connect(self._on_params)
        params_layout.addWidget(self.param_form)
        params_layout.addStretch(1)
        self._panels = (params_box, self._global_settings(), self._analysis_settings())
        for box, stretch in zip(self._panels, (4, 4, 5)):           # 1 : 1 : 1.25
            box.layout().setSpacing(6)
            row.addWidget(box, stretch)
        self._on_focus(self._focused)
        return row

    def _dock(self) -> QWidget:
        """The bar at the bottom: what will be analysed, and the button that starts it."""
        dock = QWidget()
        dock.setObjectName("dock")
        outer = QVBoxLayout(dock)
        outer.setContentsMargins(24, 2, 24, 14)
        plate = QFrame()
        plate.setObjectName("panel")
        row = QHBoxLayout(plate)
        row.setContentsMargins(18, 9, 10, 9)
        self.dock_name = QLabel()
        self.dock_name.setTextFormat(Qt.TextFormat.PlainText)        # names come from the data
        self.dock_name.setObjectName("sectionTitle")
        self.dock_info = QLabel()
        self.dock_info.setObjectName("muted")
        self.start_button = QPushButton(self.t("gui.dashboard.start"))
        self.start_button.setToolTip(self.t("gui.shortcut.start"))
        self.start_button.setObjectName("primary")
        self.start_button.setMinimumWidth(190)
        self.start_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_button.clicked.connect(self.start_requested)
        row.addWidget(self.dock_name)
        row.addWidget(self.dock_info, 1)
        row.addWidget(self.start_button)
        outer.addWidget(plate)
        return dock

    def parts(self) -> list[QWidget]:
        """What enters one after the other when the page opens."""
        return [*self._cards, *self._panels]

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._arrange(event.size().width())

    def _arrange(self, width: int) -> None:
        """Cards per row and direction of the settings panels for a page of ``width`` px."""
        columns = 4 if width >= WIDE_CARDS_PX else 2
        if self._cards_grid.itemAtPosition(0, columns - 1) is None or \
                (columns == 2 and self._cards_grid.itemAtPosition(0, 2) is not None):
            for index, card in enumerate(self._cards):
                self._cards_grid.addWidget(card, index // columns, index % columns)
        direction = QBoxLayout.Direction.LeftToRight if width >= WIDE_PANELS_PX else QBoxLayout.Direction.TopToBottom
        if self._panels_row.direction() != direction:
            self._panels_row.setDirection(direction)

    def _global_settings(self) -> QWidget:
        """Resolution, training size, GPU memory and balancing target (affect pixel sizes and advice)."""
        box, layout, _ = panel(self.t("gui.dashboard.dataset_settings"))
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
        layout.addWidget(setting_row(self.t("gui.dashboard.image_width"), self.width_edit))
        layout.addWidget(setting_row(self.t("gui.dashboard.image_height"), self.height_edit))
        layout.addWidget(setting_row(self.t("gui.dashboard.train_imgsz"), self.imgsz_edit))
        layout.addWidget(setting_row(self.t("gui.dashboard.gpu_vram"), self.vram_edit))
        layout.addWidget(setting_row(self.t("gui.dashboard.balancing"), self.balance_combo))
        layout.addStretch(1)
        return box

    def _analysis_settings(self) -> QWidget:
        """Checks and thresholds (formerly in the Settings dialog) and settings-file import/export."""
        box, layout, _ = panel(self.t("gui.settings.group.analysis"))
        config = self.state.config
        self.check_images, self.run_leakage = ToggleSwitch(self.palette), ToggleSwitch(self.palette)
        self.check_images.setChecked(config.load.check_image_names)
        self.run_leakage.setChecked(config.run_leakage)
        self.check_images.setAccessibleName(self.t("gui.settings.check_images"))
        self.run_leakage.setAccessibleName(self.t("gui.settings.run_leakage"))
        # Ranges follow the options' own validation (ValidationOptions / DistributionOptions).
        self.iou, self.ratio, self.seed = QDoubleSpinBox(), QDoubleSpinBox(), QSpinBox()
        self.iou.setDecimals(3)
        self.iou.setRange(0.001, 1.0)
        self.iou.setSingleStep(0.05)
        self.iou.setValue(config.validation.near_duplicate_iou)
        self.ratio.setDecimals(3)        # same precision as stored: an untouched value never changes
        self.ratio.setRange(1.01, 1000.0)
        self.ratio.setSingleStep(0.5)
        self.ratio.setValue(config.distribution.consistency_ratio)
        self.seed.setRange(0, 2_147_483_647)   # the largest value a spin box can hold
        self.seed.setValue(config.algorithms.seed)
        for field in (self.iou, self.ratio, self.seed):
            field.valueChanged.connect(self._on_checks)
        for switch in (self.check_images, self.run_leakage):
            switch.toggled.connect(self._on_checks)
        layout.addWidget(setting_row(self.t("gui.settings.check_images"), self.check_images))
        layout.addWidget(setting_row(self.t("gui.settings.run_leakage"), self.run_leakage))
        layout.addWidget(setting_row(self.t("gui.settings.near_duplicate_iou"), self.iou))
        layout.addWidget(setting_row(self.t("gui.settings.consistency_ratio"), self.ratio))
        layout.addWidget(setting_row(self.t("gui.settings.seed"), self.seed))
        layout.addStretch(1)
        files = QHBoxLayout()
        for key, slot in (("gui.settings.load", self._load_file), ("gui.settings.save", self._save_file)):
            button = QPushButton(self.t(key))
            button.setObjectName("link")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(slot)
            files.addWidget(button)
        files.addStretch(1)
        layout.addLayout(files)
        return box

    def _collect_checks(self) -> AnalysisConfig:
        config = self.state.config
        return config.replace(
            load=dataclasses.replace(config.load, check_image_names=self.check_images.isChecked()),
            validation=dataclasses.replace(config.validation, near_duplicate_iou=round(self.iou.value(), 3)),
            distribution=dataclasses.replace(config.distribution, consistency_ratio=round(self.ratio.value(), 3)),
            algorithms=dataclasses.replace(config.algorithms, seed=self.seed.value()),
            run_leakage=self.run_leakage.isChecked())

    def _on_checks(self, *_: object) -> None:
        try:
            self.state.set_config(self._collect_checks())
        except SearchingtihError as exc:
            self.error.emit(exc)

    def _load_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, self.t("gui.settings.load"), "", "JSON (*.json)")
        if path:
            try:
                self.state.set_config(load_config(path))
            except SearchingtihError as exc:
                self.error.emit(exc)
                return
            self.config_loaded.emit()

    def _save_file(self) -> None:
        from searchingtih.report.render import check_output_path   # noqa: PLC0415 - report layer only when used

        path, _ = QFileDialog.getSaveFileName(self, self.t("gui.settings.save"), "searchingtih.json", "JSON (*.json)")
        if path:
            try:
                check_output_path(Path(path), [d.path for d in self.state.datasets])   # never into a dataset
                save_config(self.state.config, Path(path))
            except (SearchingtihError, OSError) as exc:
                self.error.emit(exc if isinstance(exc, SearchingtihError) else ("gui.error.save_failed", {"path": path}))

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
        self.start_button.setEnabled(entry is not None and not self._running)
        name = self.t("gui.dock.no_dataset") if entry is None else entry.name
        self.dock_name.setText(self.dock_name.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, DOCK_NAME_PX))
        self._show_selection()

    def _show_selection(self) -> None:
        self.dock_info.setText(self.t("gui.dock.selected", count=len(self._selection().enabled)))
