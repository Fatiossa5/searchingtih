"""Session persistence with QSettings: language, theme, interface preferences, configuration, loaded
datasets with a short summary of their last analysis, report history.

Full analysis results are not stored here: they live in the result cache (``core.cache``), which the
main window consults when a restored dataset is opened.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from PySide6.QtCore import QSettings

from searchingtih.core.config import AnalysisConfig
from searchingtih.core.errors import SearchingtihError
from searchingtih.gui.state import AppState
from searchingtih.gui.theme import DEFAULT_THEME, THEMES
from searchingtih.i18n import SUPPORTED_LANGUAGES

#: Report history entries kept between sessions.
MAX_HISTORY = 50
#: Keys of a dataset's saved summary (see ``DatasetEntry.summary``) and their types.
SUMMARY_FIELDS = {"analyzed_at": str, "images": int, "labels": int, "classes": int, "errors": int, "score": float}
#: Longest text summary field kept (an ISO timestamp is 25 characters).
MAX_SUMMARY_TEXT = 40


def app_settings() -> QSettings:
    """The per-user settings store of the desktop app."""
    return QSettings("Searchingtih", "Searchingtih")


def _strings(value: object) -> list[str]:
    """QSettings returns a str (one item), a list, or None depending on the backend."""
    if value is None:
        return []
    items = [value] if isinstance(value, str) else [str(v) for v in value]
    return [item for item in items if item]   # an empty list may come back as 


def _summary(raw: object) -> dict:
    """Keep only known summary fields of the expected type (the store may hold anything)."""
    if not isinstance(raw, dict):
        return {}
    clean = {}
    for key, kind in SUMMARY_FIELDS.items():
        value = raw.get(key)
        if isinstance(value, bool) or value is None:
            continue
        if kind is float and isinstance(value, (int, float)):
            if math.isfinite(value):           # json.loads accepts NaN / Infinity
                clean[key] = float(value)
        elif kind is int and isinstance(value, int):
            if 0 <= value < 2**53:
                clean[key] = value
        elif kind is str and isinstance(value, str):
            if len(value) <= MAX_SUMMARY_TEXT:
                clean[key] = value
    if "labels" not in clean and "images" in clean:     # up to 0.3.0 "images" was the number of label files
        clean["labels"] = clean.pop("images")
    return clean


def _flag(settings: QSettings, key: str, default: bool) -> bool:
    """A boolean setting ('true'/'false' strings on some backends)."""
    value = settings.value(key, default)
    return value if isinstance(value, bool) else str(value).lower() == "true"


def save_state(settings: QSettings, state: AppState) -> None:
    """Store everything needed to restore the session."""
    settings.setValue("language", state.language)
    settings.setValue("theme", state.theme)
    settings.setValue("reduce_motion", state.reduce_motion)
    settings.setValue("show_overlay", state.show_overlay)
    settings.setValue("summaries", json.dumps({str(e.path): e.summary for e in state.datasets if e.summary}))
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
    state.reduce_motion = _flag(settings, "reduce_motion", False)
    state.show_overlay = _flag(settings, "show_overlay", True)
    state.report_history = [Path(p) for p in _strings(settings.value("report_history"))][:MAX_HISTORY]
    try:
        summaries = json.loads(str(settings.value("summaries", "{}")))
    except ValueError:
        summaries = {}
    if not isinstance(summaries, dict):
        summaries = {}
    for path in _strings(settings.value("datasets")):
        if Path(path).is_dir():
            entry = state.add_dataset(Path(path))
            entry.summary = _summary(summaries.get(path))
            if entry.summary:
                entry.status = "done"      # the result itself comes from the cache when the set is opened
    current = str(settings.value("current", ""))
    for index, entry in enumerate(state.datasets):
        if current and str(entry.path) == current:
            state.select(index)
    return state
