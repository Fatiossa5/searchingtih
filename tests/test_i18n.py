"""Tests for locale catalogues and searchingtih.i18n.Translator."""

from __future__ import annotations

import json
import re
import string
from collections.abc import Callable
from pathlib import Path

import pytest

import searchingtih
from searchingtih.core.loader import LoadOptions, load_dataset
from searchingtih.i18n import Translator, load_catalog
from tests.fixtures.synthetic import DatasetSpec, write_raw

PKG_DIR = Path(searchingtih.__file__).parent
LOCALE_DIR = PKG_DIR / "i18n" / "locales"


def _placeholders(template: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


def _source_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in PKG_DIR.rglob("*.py"))


def test_locale_files_are_valid_flat_json() -> None:
    """Both locale files parse and are flat str->str maps."""
    for lang in ("tr", "en"):
        data = json.loads((LOCALE_DIR / f"{lang}.json").read_text(encoding="utf-8"))
        assert data and all(isinstance(k, str) and isinstance(v, str) for k, v in data.items())


def test_key_sets_equal() -> None:
    """tr.json and en.json define exactly the same keys."""
    tr, en = load_catalog("tr"), load_catalog("en")
    assert set(tr) - set(en) == set()
    assert set(en) - set(tr) == set()


def test_placeholders_equal() -> None:
    """Each key uses the same {placeholders} in both languages."""
    tr, en = load_catalog("tr"), load_catalog("en")
    diff = {k: (_placeholders(tr[k]), _placeholders(en[k])) for k in tr if k in en
            and _placeholders(tr[k]) != _placeholders(en[k])}
    assert diff == {}


def test_all_issue_codes_have_keys() -> None:
    """Every Issue("<code>") used in the code base has an issue.<code> key."""
    codes = set(re.findall(r'Issue\(\s*"([a-z0-9_]+)"', _source_text()))
    assert codes, "no Issue codes found - regex broken?"
    catalog = load_catalog("en")
    assert sorted(c for c in codes if f"issue.{c}" not in catalog) == []


def test_all_error_keys_exist() -> None:
    """Every SearchingtihError("<code>") used in the code base has an error.<code> key."""
    keys = {f"error.{code}" for code in re.findall(r'SearchingtihError\(\s*"([a-z0-9_]+)"', _source_text())}
    assert keys
    catalog = load_catalog("tr")
    assert sorted(k for k in keys if k not in catalog) == []


def test_split_and_severity_keys_exist() -> None:
    """Canonical split names and severities have display keys."""
    from searchingtih.core.issues import Severity
    from searchingtih.core.models import SPLIT_ORDER

    catalog = load_catalog("tr")
    for split in SPLIT_ORDER:
        assert f"split.{split}" in catalog
    for sev in Severity:
        assert f"severity.{sev.value}" in catalog


def test_translator_formats() -> None:
    """t() fills placeholders in the selected language."""
    assert Translator("en").t("error.dataset_not_found", path="X") == "Folder not found: X"
    assert "X" in Translator("tr").t("error.dataset_not_found", path="X")


def test_translator_missing_key_returns_key() -> None:
    """A missing key is returned as-is, never raises."""
    assert Translator("en").t("does.not.exist") == "does.not.exist"
    assert Translator("en").has("does.not.exist") is False


def test_translator_missing_param_returns_template() -> None:
    """Missing placeholder values return the raw template instead of raising."""
    en = load_catalog("en")
    assert Translator("en").t("error.dataset_not_found") == en["error.dataset_not_found"]


def test_unsupported_language_falls_back_to_tr() -> None:
    """Unsupported language codes fall back to Turkish; load_catalog rejects them."""
    assert Translator("de").language == "tr"
    with pytest.raises(ValueError):
        load_catalog("de")


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_real_issues_format_cleanly(make_dataset: Callable[..., Path], lang: str) -> None:
    """Issues produced by the loader carry exactly the params their templates need."""
    spec = DatasetSpec(
        ["cat", "", "cat"],
        {"train": {"a": ["0 0.5 0.5 0.1", "0 abc 0.5 0.1 0.1", "0 nan 0.5 0.1 0.1", "1.5 0.5 0.5 0.1 0.1"],
                   "nolabel": [BOX_LINE]},
         "valid": {"b": [BOX_LINE]}, "val": {}, "test": {}},
        class_source="both", extra_images={"train": ["bg"]},
    )
    root = make_dataset(spec)
    write_raw(root, "data.yaml", "nc: 5\nnames: [x, y]\n")
    write_raw(root, "train/labels/bin.txt", b"\x00")
    write_raw(root, "train/labels/big.txt", "0 0.5 0.5 0.1 0.1\n" * 50)
    (root / "train" / "images" / "nolabel.jpg").unlink()
    ds = load_dataset(root, LoadOptions(max_label_file_bytes=200))
    tr = Translator(lang)
    catalog = load_catalog(lang)
    seen = set()
    for issue in ds.issues:
        seen.add(issue.code)
        template = catalog[issue.message_key]
        assert _placeholders(template) <= set(issue.params), (issue.code, issue.params)
        text = tr.t(issue.message_key, **issue.params)
        assert text != template or not _placeholders(template)
    assert {"wrong_value_count", "non_numeric_value", "non_finite_value", "invalid_class_id",
            "duplicate_split_alias", "empty_split", "class_source_mismatch", "nc_mismatch",
            "empty_class_name", "duplicate_class_name", "binary_file", "file_too_large",
            "image_without_label", "label_without_image"} <= seen


BOX_LINE = "0 0.5 0.5 0.1 0.1"
