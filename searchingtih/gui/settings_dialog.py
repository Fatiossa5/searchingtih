"""Settings dialog: language, checks, key thresholds and config file import/export."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QPushButton, QSpinBox, QVBoxLayout)

from searchingtih.core.config import AnalysisConfig, load_config, save_config
from searchingtih.core.errors import SearchingtihError
from searchingtih.i18n import SUPPORTED_LANGUAGES
from searchingtih.report.render import check_output_path

Translate = Callable[..., str]


class SettingsDialog(QDialog):
    """Edits a copy of the configuration; ``result_config``/``result_language`` hold the outcome."""

    def __init__(self, config: AnalysisConfig, language: str, t: Translate, on_error: Callable, parent=None,
                 dataset_roots: Sequence[Path] = ()) -> None:
        super().__init__(parent)
        self.t, self.on_error = t, on_error
        self.dataset_roots = list(dataset_roots)   # settings files are never written into a dataset
        self.setWindowTitle(t("gui.settings.title"))
        self.setMinimumWidth(460)
        self.result_config, self.result_language = config, language
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.language = QComboBox()
        for lang in SUPPORTED_LANGUAGES:
            self.language.addItem(t(f"gui.language.{lang}"), lang)
        self.language.setCurrentIndex(SUPPORTED_LANGUAGES.index(language))
        self.check_images = QCheckBox(t("gui.settings.check_images"))
        self.setMinimumWidth(560)
        self.run_leakage = QCheckBox(t("gui.settings.run_leakage"))
        # Ranges follow the options' own validation (ValidationOptions / DistributionOptions).
        self.iou = QDoubleSpinBox()
        self.iou.setDecimals(3)
        self.iou.setRange(0.001, 1.0)
        self.iou.setSingleStep(0.05)
        self.ratio = QDoubleSpinBox()
        self.ratio.setDecimals(2)
        self.ratio.setRange(1.01, 1000.0)
        self.ratio.setSingleStep(0.5)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2_000_000_000)
        form.addRow(t("gui.settings.language"), self.language)
        form.addRow("", self.check_images)
        form.addRow("", self.run_leakage)
        form.addRow(t("gui.settings.near_duplicate_iou"), self.iou)
        form.addRow(t("gui.settings.consistency_ratio"), self.ratio)
        form.addRow(t("gui.settings.seed"), self.seed)
        layout.addLayout(form)
        files = QHBoxLayout()
        for key, slot in (("gui.settings.load", self._load), ("gui.settings.save", self._save)):
            button = QPushButton(t(key))
            button.clicked.connect(slot)
            files.addWidget(button)
        layout.addLayout(files)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(t("gui.common.ok"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(t("gui.common.cancel"))
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._show(config)

    def _show(self, config: AnalysisConfig) -> None:
        self.check_images.setChecked(config.load.check_image_names)
        self.run_leakage.setChecked(config.run_leakage)
        self.iou.setValue(config.validation.near_duplicate_iou)
        self.ratio.setValue(config.distribution.consistency_ratio)
        self.seed.setValue(config.algorithms.seed)
        self.result_config = config

    def _collect(self) -> AnalysisConfig:
        config = self.result_config
        return config.replace(
            load=dataclasses.replace(config.load, check_image_names=self.check_images.isChecked()),
            validation=dataclasses.replace(config.validation, near_duplicate_iou=round(self.iou.value(), 3)),
            distribution=dataclasses.replace(config.distribution, consistency_ratio=round(self.ratio.value(), 3)),
            algorithms=dataclasses.replace(config.algorithms, seed=self.seed.value()),
            run_leakage=self.run_leakage.isChecked())

    def _load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, self.t("gui.settings.load"), "", "JSON (*.json)")
        if path:
            try:
                self._show(load_config(path))
            except SearchingtihError as exc:
                self.on_error(exc)

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, self.t("gui.settings.save"), "searchingtih.json", "JSON (*.json)")
        if path:
            try:
                check_output_path(Path(path), self.dataset_roots)
                save_config(self._collect(), Path(path))
            except (SearchingtihError, OSError) as exc:
                self.on_error(exc if isinstance(exc, SearchingtihError) else ("gui.error.save_failed", {"path": path}))

    def _accept(self) -> None:
        try:
            self.result_config = self._collect()
        except SearchingtihError as exc:
            self.on_error(exc)
            return
        self.result_language = self.language.currentData()
        self.accept()
