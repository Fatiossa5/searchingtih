"""Every translation key used in the GUI, report, CLI and templates exists in both languages,
and the placeholders passed in code match the templates."""

from __future__ import annotations

import ast
import re
import string
from pathlib import Path

import pytest

import searchingtih
from searchingtih.i18n import SUPPORTED_LANGUAGES, load_catalog

PKG = Path(searchingtih.__file__).parent
#: Code that shows text to users (core only raises keys; those are checked in test_i18n.py).
SCANNED = [PKG / "cli.py", *sorted((PKG / "gui").rglob("*.py")), *sorted((PKG / "report").rglob("*.py"))]
TEMPLATES = sorted((PKG / "report" / "templates").glob("*.j2"))


def _is_translate(call: ast.Call) -> bool:
    func = call.func
    return (isinstance(func, ast.Name) and func.id == "t") or (isinstance(func, ast.Attribute) and func.attr == "t")


def _calls() -> list[tuple[str, int, ast.Call]]:
    found = []
    for path in SCANNED:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args and _is_translate(node):
                found.append((path.relative_to(PKG).as_posix(), node.lineno, node))
    return found


def _literal_keys() -> list[tuple[str, int, str, ast.Call]]:
    return [(f, line, call.args[0].value, call) for f, line, call in _calls()
            if isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)]


def _fstring_prefixes() -> list[tuple[str, int, str]]:
    found = []
    for f, line, call in _calls():
        arg = call.args[0]
        if isinstance(arg, ast.JoinedStr) and arg.values and isinstance(arg.values[0], ast.Constant):
            found.append((f, line, str(arg.values[0].value)))
    return found


def _placeholders(template: str) -> set[str]:
    return {name.split(".")[0].split("[")[0] for _, name, _, _ in string.Formatter().parse(template) if name}


def test_scanner_finds_translation_calls() -> None:
    """Sanity check: the scan sees the GUI's translate calls (a broken scan would pass vacuously)."""
    keys = {key for _, _, key, _ in _literal_keys()}
    assert len(keys) > 100 and "gui.overlay.done" in keys and "gui.sidebar.history" in keys


@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_every_literal_key_exists(language: str) -> None:
    """t("some.key") in GUI / report / CLI code refers to an existing key."""
    catalog = load_catalog(language)
    missing = sorted({f"{f}:{line} {key}" for f, line, key, _ in _literal_keys()
                      if "." in key and key not in catalog})
    assert missing == []


@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_every_fstring_key_family_exists(language: str) -> None:
    """t(f"gui.status.{x}") style calls have at least one key with that prefix."""
    catalog = load_catalog(language)
    missing = sorted({f"{f}:{line} {prefix}…" for f, line, prefix in _fstring_prefixes()
                      if prefix.endswith(".") and not any(k.startswith(prefix) for k in catalog)})
    assert missing == []


def test_dynamic_gui_key_families_are_complete() -> None:
    """Keys built from fixed value lists (statuses, themes, languages, stages, formats) all exist."""
    from searchingtih.core.formats import FORMAT_EXTENSIONS
    from searchingtih.core.progress import STAGES
    from searchingtih.gui.state import STATUSES
    from searchingtih.gui.theme import THEMES

    for language in SUPPORTED_LANGUAGES:
        catalog = load_catalog(language)
        expected = ([f"gui.status.{s}" for s in STATUSES] + [f"gui.theme.{t}" for t in THEMES]
                    + [f"gui.language.{lang}" for lang in SUPPORTED_LANGUAGES] + [f"stage.{s}" for s in STAGES]
                    + [f"format.{f}" for f in (*FORMAT_EXTENSIONS, "yolo", "createml")])
        assert sorted(k for k in expected if k not in catalog) == []


def test_literal_calls_pass_the_template_placeholders() -> None:
    """Keyword arguments given to t("key", ...) cover every {placeholder} of the template (en),
    otherwise the user sees the raw template."""
    catalog = load_catalog("en")
    problems = []
    for f, line, key, call in _literal_keys():
        if key not in catalog or any(kw.arg is None for kw in call.keywords):   # **params: not checkable
            continue
        given = {kw.arg for kw in call.keywords}
        needed = _placeholders(catalog[key])
        if needed - given:
            problems.append(f"{f}:{line} {key} missing {sorted(needed - given)}")
    assert problems == []


@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_template_keys_exist(language: str) -> None:
    """t("…") calls in the Jinja report templates refer to existing keys."""
    catalog = load_catalog(language)
    keys = set()
    for path in TEMPLATES:
        keys |= set(re.findall(r"""\bt\(\s*["']([a-z0-9_.]+)["']""", path.read_text(encoding="utf-8")))
    assert keys and sorted(k for k in keys if k not in catalog) == []


def test_new_gui_texts_are_translated_differently() -> None:
    """The redesign's new texts are real translations (Turkish differs from English, none empty)."""
    tr, en = load_catalog("tr"), load_catalog("en")
    for key in ("gui.theme.dark", "gui.theme.light", "gui.theme.system", "gui.settings.theme",
                "gui.settings.group.appearance", "gui.settings.group.analysis", "gui.settings.group.thresholds",
                "gui.sidebar.history", "gui.sidebar.empty", "gui.sidebar.summary", "gui.overlay.running",
                "gui.overlay.done"):
        assert tr[key].strip() and en[key].strip() and tr[key] != en[key], key
