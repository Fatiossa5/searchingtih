"""Session persistence with QSettings: language, theme, configuration, loaded datasets, report history.

Only paths and settings are stored, never analysis results; a restored dataset is analysed again
(labels only, like any analysis).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from PySide6.QtCore import QSettings

from searchingtih.core.config import AnalysisConfig
from searchingtih.core.errors import SearchingtihError
from searchingtih.gui.state import AppState
from searchingtih.gui.theme import DEFAULT_THEME, THEMES
from searchingtih.i18n import SUPPORTED_LANGUAGES

#: Report history entries kept between sessions.
MAX_HISTORY = 50


def app_settings() -> QSettings:
    """The per-user settings store of the desktop app."""
    return QSettings("Searchingtih", "Searchingtih")


def _strings(value: object) -> list[str]:
    """QSettings returns a str (one item), a list, or None depending on the backend."""
    if value is None:
        return []
    items = [value] if isinstance(value, str) else [str(v) for v in value]
    return [item for item in items if item]   # an empty list may come back as 


def save_state(settings: QSettings, state: AppState) -> None:
    """Store everything needed to restore the session."""
    settings.setValue("language", state.language)
    settings.setValue("theme", state.theme)
    settings.setValue("config", json.dumps(state.config.to_dict()))
    settings.setValue("datasets", [str(e.path) for e in state.datasets])
    current = state.current_entry()
    settings.setValue("current", str(current.path) if current else "")
    settings.setValue("report_history", [str(p) for p in state.report_history[:MAX_HISTORY]])
    settings.sync()


def restore_state(settings: QSettings) -> AppState:
    """Rebuild the state of the previous session; invalid or missing values fall back to defaults."""
    language = str(settings.value("language", "tr"))
    config = AnalysisConfig()
    raw = settings.value("config")
    if raw:
        try:
            config = AnalysisConfig.from_dict(json.loads(str(raw)))
        except (ValueError, TypeError, SearchingtihError):
            logging.getLogger(__name__).warning("Stored configuration ignored (invalid)")
    theme = str(settings.value("theme", DEFAULT_THEME))
    state = AppState(config, language if language in SUPPORTED_LANGUAGES else "tr",
                     theme if theme in THEMES else DEFAULT_THEME)
    state.report_history = [Path(p) for p in _strings(settings.value("report_history"))][:MAX_HISTORY]
    for path in _strings(settings.value("datasets")):
        if Path(path).is_dir():
            state.add_dataset(Path(path))
    current = str(settings.value("current", ""))
    for index, entry in enumerate(state.datasets):
        if current and str(entry.path) == current:
            state.select(index)
    return state
