"""Architecture guards: layering and locale completeness for algorithms."""

from __future__ import annotations

import subprocess
import sys

from searchingtih.core.algorithms import list_algorithms
from searchingtih.i18n import load_catalog

FORBIDDEN_IN_CORE = ("PySide6", "matplotlib", "searchingtih.gui", "searchingtih.report", "searchingtih.i18n")


def test_core_imports_no_presentation_modules() -> None:
    """Importing the whole engine must not load GUI, plotting, report or i18n modules."""
    code = (
        "import sys, searchingtih.core, searchingtih.core.algorithms, searchingtih.core.distribution, "
        "searchingtih.core.geometry, searchingtih.core.leakage\n"
        f"bad = [m for m in sys.modules if m.startswith({FORBIDDEN_IN_CORE!r})]\n"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_every_algorithm_and_param_is_localized() -> None:
    """Each algorithm has name/desc/finding keys and each parameter a label, in both languages."""
    for lang in ("tr", "en"):
        catalog = load_catalog(lang)
        for algorithm in list_algorithms():
            for part in ("name", "desc", "finding"):
                assert f"algo.{algorithm.id}.{part}" in catalog, (lang, algorithm.id, part)
            for spec in algorithm.params:
                assert f"param.{spec.name}" in catalog, (lang, spec.name)
