"""Fatal error type of the engine.

Errors carry a *code* plus parameters instead of a human sentence, so every presentation
layer can render them in the user's language via the i18n key ``error.<code>``.
"""

from __future__ import annotations

from typing import Any


class SearchingtihError(Exception):
    """A fatal, user-actionable error (e.g. the selected folder is not a dataset).

    Attributes:
        code: Stable identifier, e.g. ``"no_splits_found"``.
        params: Values for the message placeholders.
    """

    def __init__(self, code: str, **params: Any) -> None:
        self.code = code
        self.params = params
        super().__init__(f"{code} {params}" if params else code)

    @property
    def message_key(self) -> str:
        """The i18n key describing this error."""
        return f"error.{self.code}"
