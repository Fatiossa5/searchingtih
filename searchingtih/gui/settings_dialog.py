"""Settings dialog: theme, language, checks, key thresholds and config file import/export.

Grouped cards: Appearance (theme and language as segmented buttons), Analysis (switches) and
Thresholds; settings-file import/export as links next to Cancel / Save.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QDialog, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QPushButton, QSpinBox, QVBoxLayout, QWidget)

from searchingtih.core.config import AnalysisConfig, load_config, save_config
from searchingtih.core.errors import SearchingtihError
from searchingtih.gui.theme import DARK_UI, DEFAULT_THEME, THEMES, UiPalette
from searchingtih.gui.widgets.nav import ToggleSwitch
from searchingtih.i18n import SUPPORTED_LANGUAGES
from searchingtih.report.render import check_output_path

Translate = Callable[..., str]
#: Width of the number fields in the Thresholds card (px).
FIELD_PX = 150


class Segmented(QWidget):
    """Joined, mutually exclusive buttons; ``value()`` is the data of the checked one."""

    def __init__(self, options: Sequence[tuple[str, str]], current: str) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.group = QButtonGroup(self)
        self._values = [value for value, _ in options]
        for index, (value, text) in enumerate(options):
            button = QPushButton(text)
            button.setObjectName("segment")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            if index == 0:
                button.setProperty("position", "first")
            elif index == len(options) - 1:
                button.setProperty("position", "last")
            button.setChecked(value == current)
            self.group.addButton(button, index)
            layout.addWidget(button)

    def value(self) -> str:
        return self._values[max(0, self.group.checkedId())]


class SettingsDialog(QDialog):
    """Edits a copy of the configuration; ``result_config`` / ``result_language`` / ``result_theme`` hold the outcome."""

    def __init__(self, config: AnalysisConfig, language: str, t: Translate, on_error: Callable, parent=None,
                 dataset_roots: Sequence[Path] = (), theme: str = DEFAULT_THEME,
                 palette: UiPalette | None = None) -> None:
        super().__init__(parent)
        self.t, self.on_error = t, on_error
        self.palette = palette or DARK_UI
        self.dataset_roots = list(dataset_roots)   # settings files are never written into a dataset
        self.setWindowTitle(t("gui.settings.title"))
        self.setMinimumWidth(560)
        self.result_config, self.result_language, self.result_theme = config, language, theme
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 22, 26, 20)
        layout.setSpacing(8)
        heading = QLabel(t("gui.settings.title"))
        heading.setObjectName("settingsHeading")
        layout.addWidget(heading)

        self.theme = Segmented([(name, t(f"gui.theme.{name}")) for name in THEMES], theme)
        self.language = Segmented([(lang, t(f"gui.language.{lang}")) for lang in SUPPORTED_LANGUAGES], language)
        layout.addLayout(self._group(t("gui.settings.group.appearance"), [
            (t("gui.settings.theme"), self.theme), (t("gui.settings.language"), self.language)]))

        self.check_images = ToggleSwitch(self.palette)
        self.run_leakage = ToggleSwitch(self.palette)
        layout.addLayout(self._group(t("gui.settings.group.analysis"), [
            (t("gui.settings.check_images"), self.check_images), (t("gui.settings.run_leakage"), self.run_leakage)]))

        # Ranges follow the options' own validation (ValidationOptions / DistributionOptions).
        self.iou = QDoubleSpinBox()
        self.iou.setDecimals(3)
        self.iou.setRange(0.001, 1.0)
        self.iou.setSingleStep(0.05)
        self.ratio = QDoubleSpinBox()
        self.ratio.setDecimals(3)        # same precision as _collect: an untouched value never changes
        self.ratio.setRange(1.01, 1000.0)
        self.ratio.setSingleStep(0.5)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2_147_483_647)   # the largest value a spin box can hold
        for field in (self.iou, self.ratio, self.seed):
            field.setFixedWidth(FIELD_PX)
        layout.addLayout(self._group(t("gui.settings.group.thresholds"), [
            (t("gui.settings.near_duplicate_iou"), self.iou), (t("gui.settings.consistency_ratio"), self.ratio),
            (t("gui.settings.seed"), self.seed)]))

        layout.addSpacing(10)
        footer = QHBoxLayout()
        for key, slot in (("gui.settings.load", self._load), ("gui.settings.save", self._save)):
            button = QPushButton(t(key))
            button.setObjectName("link")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(slot)
            footer.addWidget(button)
        footer.addStretch(1)
        cancel = QPushButton(t("gui.common.cancel"))
        cancel.clicked.connect(self.reject)
        ok = QPushButton(t("gui.common.ok"))
        ok.setObjectName("primary")
        ok.setDefault(True)
        ok.clicked.connect(self._accept)
        footer.addWidget(cancel)
        footer.addWidget(ok)
        layout.addLayout(footer)
        self._show(config)

    def _group(self, title: str, rows: Sequence[tuple[str, QWidget]]) -> QVBoxLayout:
        """A small caps group title above a rounded card with one 'label …… control' row per entry."""
        group = QVBoxLayout()
        group.setSpacing(6)
        label = QLabel(title)
        label.setObjectName("settingsGroup")
        group.addSpacing(10)
        group.addWidget(label)
        card = QFrame()
        card.setObjectName("settingsCard")
        inner = QVBoxLayout(card)
        inner.setContentsMargins(16, 10, 16, 10)
        inner.setSpacing(10)
        for text, control in rows:
            row = QHBoxLayout()
            name = QLabel(text)
            name.setWordWrap(True)
            row.addWidget(name, 1)
            row.addSpacing(16)
            row.addWidget(control, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            inner.addLayout(row)
        group.addWidget(card)
        return group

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
        self.result_language = self.language.value()
        self.result_theme = self.theme.value()
        self.accept()
