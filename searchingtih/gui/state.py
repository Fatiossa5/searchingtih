"""Application state shared by the pages (no widgets here)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from searchingtih.core.config import AnalysisConfig
from searchingtih.core.pipeline import AnalysisResult
from searchingtih.gui.theme import DEFAULT_THEME

#: Dataset entry status (i18n: ``gui.status.<value>``).
STATUSES = ("pending", "running", "done", "failed")


@dataclass
class DatasetEntry:
    """A dataset folder loaded into the app and its latest analysis."""

    path: Path
    status: str = "pending"
    result: AnalysisResult | None = None
    error: str = ""

    @property
    def name(self) -> str:
        return self.path.name


class AppState(QObject):
    """Loaded datasets, the current selection, the active configuration, the UI language and theme."""

    datasets_changed = Signal()
    current_changed = Signal()
    config_changed = Signal()
    language_changed = Signal()
    theme_changed = Signal()
    history_changed = Signal()

    def __init__(self, config: AnalysisConfig | None = None, language: str = "tr", theme: str = DEFAULT_THEME) -> None:
        super().__init__()
        self.theme = theme                # "dark", "light" or "system" (gui.theme.THEMES)
        self.datasets: list[DatasetEntry] = []
        self.current = -1
        self.config = config or AnalysisConfig()
        self.language = language
        self.report_history: list[Path] = []
        self.comparison = None            # ComparisonResult of the Compare page
        self.compare_aliases = ""

    def current_entry(self) -> DatasetEntry | None:
        """The selected dataset, if any."""
        return self.datasets[self.current] if 0 <= self.current < len(self.datasets) else None

    def add_dataset(self, path: Path) -> DatasetEntry:
        """Add a folder (or select it if it is already loaded)."""
        resolved = path.resolve()
        for index, entry in enumerate(self.datasets):
            if entry.path == resolved:
                self.select(index)
                return entry
        entry = DatasetEntry(resolved)
        self.datasets.append(entry)
        self.datasets_changed.emit()
        self.select(len(self.datasets) - 1)
        return entry

    def remove_current(self) -> None:
        """Remove the selected dataset."""
        if self.current_entry() is None:
            return
        del self.datasets[self.current]
        self.comparison = None
        self.current = min(self.current, len(self.datasets) - 1)
        self.datasets_changed.emit()
        self.current_changed.emit()

    def select(self, index: int) -> None:
        if index != self.current and -1 <= index < len(self.datasets):
            self.current = index
            self.current_changed.emit()

    def notify_entry_changed(self) -> None:
        """Call after an entry's status or result changed (a comparison is then outdated)."""
        self.comparison = None
        self.datasets_changed.emit()
        self.current_changed.emit()

    def set_config(self, config: AnalysisConfig) -> None:
        self.config = config
        self.config_changed.emit()

    def set_language(self, language: str) -> None:
        if language != self.language:
            self.language = language
            self.language_changed.emit()

    def set_theme(self, theme: str) -> None:
        if theme != self.theme:
            self.theme = theme
            self.theme_changed.emit()
