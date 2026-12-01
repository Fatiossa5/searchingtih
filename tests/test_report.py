"""Tests for the HTML report and the command-line interface."""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from pathlib import Path

import pytest

from searchingtih.cli import main
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.pipeline import run_analysis
from searchingtih.report.render import render_html, write_report
from tests.fixtures.synthetic import DatasetSpec, box_line, random_split

SECTIONS = ("summary", "recommendations", "model", "distribution", "geometry", "validation", "leakage", "algorithms")


def _dataset(make_dataset: Callable[..., Path], extra: dict | None = None) -> Path:
    rng = random.Random(3)
    train = random_split(120, 3, rng, class_weights=[8, 3, 1])
    train["bad"] = ["0 1.5 0.5 0.1 0.1"]
    valid = random_split(30, 3, rng)
    valid["leak"] = train["img_000003"]
    train.update(extra or {})
    return make_dataset(DatasetSpec(["car", "person", "dog"], {"train": train, "valid": valid}))


@pytest.fixture
def result(make_dataset: Callable[..., Path]):
    config = AnalysisConfig(algorithms=AlgorithmSelection(enabled=("kmeans", "isolation_forest", "pca")))
    return run_analysis(_dataset(make_dataset), config)


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_report_is_offline_and_complete(result, lang: str) -> None:
    html = render_html(result, lang)
    assert not re.search(r'(src|href)\s*=\s*"(https?:)?//', html), "report must not load external resources"
    for section in SECTIONS:
        assert f'id="{section}"' in html, section
    assert html.count("<svg") >= 6
    assert "report." not in re.sub(r"<[^>]+>", "", html), "untranslated report key leaked into the text"
    assert f'lang="{lang}"' in html


def test_report_mentions_assumptions(result) -> None:
    html = render_html(result, "tr")
    assert "640×640" in html                       # assumed resolution stated
    assert "medyana çıkarma" in html               # balancing target stated
    assert "BAŞLANGIÇ" in html                      # model advice disclaimer


def test_hostile_file_and_class_names_are_escaped(make_dataset: Callable[..., Path]) -> None:
    """Class names with HTML and file names with special characters appear escaped, never as markup.

    (Windows forbids < and > in file names, so the file name uses & and ' instead.)
    """
    hostile = '<img src=x onerror=alert(1)>'
    root = _dataset(make_dataset, {"evil": ["7 0.5 0.5 0.1 0.1"]})  # unknown class → listed in findings
    (root / "train" / "labels" / "evil.txt").rename(root / "train" / "labels" / "a&b'x.txt")
    (root / "classes.txt").write_text(f"car\n{hostile}\ndog\n", encoding="utf-8")
    html = render_html(run_analysis(root, AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))), "en")
    assert hostile not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "a&amp;b&#39;x.txt" in html and "a&b'x.txt" not in html


def test_write_report_creates_utf8_file(result, tmp_path: Path) -> None:
    path = write_report(result, tmp_path / "r.html", "tr")
    assert path.read_text(encoding="utf-8").startswith("<!doctype html>")


def test_cli_analyze_writes_report(make_dataset: Callable[..., Path], tmp_path: Path, capsys) -> None:
    out = tmp_path / "out.html"
    code = main(["analyze", str(_dataset(make_dataset)), "--out", str(out), "--lang", "en", "--quiet",
                 "--algorithms", "none", "--image-size", "1280x720", "--gpu-vram", "8",
                 "--save-config", str(tmp_path / "cfg.json")])
    assert code == 0 and out.exists()
    assert "Report written" in capsys.readouterr().out
    assert (tmp_path / "cfg.json").exists()


def test_cli_reports_user_errors(tmp_path: Path, capsys) -> None:
    code = main(["analyze", str(tmp_path / "missing"), "--quiet", "--lang", "en"])
    assert code == 1
    assert "Folder not found" in capsys.readouterr().err


def test_cli_lists_algorithms(capsys) -> None:
    assert main(["algorithms", "--lang", "en"]) == 0
    out = capsys.readouterr().out
    assert "kmeans" in out and "Isolation Forest" in out
