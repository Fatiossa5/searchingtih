"""Key-based translator backed by flat JSON catalogues."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE = "tr"
SUPPORTED_LANGUAGES: tuple[str, ...] = ("tr", "en")
_LOCALE_DIR = Path(__file__).with_name("locales")
#: List/tuple params are shown as a comma-separated list of at most this many items.
MAX_LISTED = 8


@lru_cache(maxsize=None)
def load_catalog(language: str) -> dict[str, str]:
    """Load the flat ``key -> template`` catalogue for ``language``.

    Args:
        language: Language code, one of :data:`SUPPORTED_LANGUAGES`.

    Returns:
        Mapping of message keys to ``str.format`` templates.

    Raises:
        ValueError: If the language is not supported.
    """
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language: {language!r}")
    path = _LOCALE_DIR / f"{language}.json"
    with path.open("r", encoding="utf-8") as handle:
        data: dict[str, str] = json.load(handle)
    return data


class Translator:
    """Translate message keys into the selected language.

    Lookup order: selected language → default language (Turkish) → the key itself.
    Missing keys never raise; they are logged so the localization agent can catch them.
    """

    def __init__(self, language: str = DEFAULT_LANGUAGE) -> None:
        """Create a translator.

        Args:
            language: Language code; unsupported codes fall back to the default language.
        """
        self.language = language if language in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE
        self._catalog = load_catalog(self.language)
        self._fallback = load_catalog(DEFAULT_LANGUAGE)

    def has(self, key: str) -> bool:
        """Return ``True`` if ``key`` exists in the selected language."""
        return key in self._catalog

    def t(self, key: str, **params: Any) -> str:
        """Translate ``key`` and fill ``{placeholders}`` with ``params``.

        Args:
            key: Message key, e.g. ``"error.dataset_not_found"``.
            **params: Values for the template placeholders. String values of params whose name
                ends with ``_key`` are message keys and are translated first.

        Returns:
            The formatted message. If formatting fails, the raw template is returned.
        """
        template = self._catalog.get(key) or self._fallback.get(key)
        if template is None:
            logger.warning("Missing translation key: %s", key)
            return key
        # Params named "*_key" hold message keys themselves (e.g. "half.bottom"); translate them.
        params = {name: self.t(value) if name.endswith("_key") and isinstance(value, str)
                  else _join(value) if isinstance(value, (list, tuple)) else value
                  for name, value in params.items()}
        try:
            return template.format(**params)
        except (KeyError, IndexError, ValueError, TypeError):
            logger.warning("Bad placeholders for key %s with params %s", key, sorted(params))
            return template


def _join(values: list | tuple) -> str:
    """``[a, b, c]`` → ``"a, b, c"`` (at most :data:`MAX_LISTED` items, then ``…``)."""
    shown = ", ".join(str(v) for v in values[:MAX_LISTED])
    return shown + (", …" if len(values) > MAX_LISTED else "")
