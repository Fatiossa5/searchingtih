"""Localization helpers.

All user-facing text lives in ``locales/<lang>.json``. Code refers to messages by key::

    from searchingtih.i18n import Translator
    tr = Translator("tr")
    tr.t("error.dataset_not_found", path="C:/data")
"""

from searchingtih.i18n.translator import DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES, Translator, load_catalog

__all__ = ["DEFAULT_LANGUAGE", "SUPPORTED_LANGUAGES", "Translator", "load_catalog"]
