"""Regression tests for the module 9 review findings (GUI, CLI, config, layering)."""

from __future__ import annotations

import ast
import os
import random
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from searchingtih.cli import main
from searchingtih.core import SearchingtihError
from searchingtih.core.config import AnalysisConfig, AlgorithmSelection
from searchingtih.core.pipeline import run_analysis
from searchingtih.report.render import write_atomic
from searchingtih.report.theme import LIGHT
from tests.fixtures.synthetic import DatasetSpec, random_split

PACKAGE = Path(__file__).resolve().parents[1] / "searchingtih"


def _dataset(make_dataset: Callable[..., Path], n: int = 60) -> Path:
    rng = random.Random(4)
    return make_dataset(DatasetSpec(["a", "b"], {"train": random_split(n, 2, rng), "valid": random_split(15, 2, rng)}))


# --------------------------------------------------------------------------- layering (static)

def _imports(path: Path) -> set[str]:
    """Every module imported anywhere in a file (including inside functions)."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("layer, forbidden", [
    ("core", ("PySide6", "matplotlib", "jinja2", "searchingtih.gui", "searchingtih.report", "searchingtih.cli",
              "searchingtih.i18n")),
    ("report", ("PySide6", "searchingtih.gui", "searchingtih.cli")),
    ("i18n", ("PySide6", "matplotlib", "searchingtih.core", "searchingtih.gui", "searchingtih.report")),
])
def test_layer_imports(layer: str, forbidden: tuple[str, ...]) -> None:
    offenders = [(str(path.relative_to(PACKAGE)), name) for path in (PACKAGE / layer).rglob("*.py")
                 for name in _imports(path) if name.startswith(forbidden)]
    assert offenders == []


# --------------------------------------------------------------------------- config / CLI

@pytest.mark.parametrize("data", [
    {"algorithms": {"enabled": ["bogus"]}},
    {"algorithms": {"params": {"kmeans": {"k": "abc"}}}},
    {"algorithms": {"params": {"kmeans": {"k": 999}}}},
    {"algorithms": {"params": {"bogus": {}}}},
])
def test_config_validates_algorithms_at_load(data: dict) -> None:
    with pytest.raises(SearchingtihError):
        AnalysisConfig.from_dict(data)


def test_cli_unwritable_output_is_a_message(make_dataset, tmp_path: Path, capsys) -> None:
    code = main(["analyze", str(_dataset(make_dataset)), "--out", str(tmp_path / "missing" / "r.html"),
                 "--quiet", "--lang", "en", "--algorithms", "none"])
    err = capsys.readouterr().err
    assert code == 1 and "Traceback" not in err and "cannot be written" in err


def test_cli_save_config_not_inside_dataset(make_dataset, tmp_path: Path, capsys) -> None:
    root = _dataset(make_dataset)
    code = main(["analyze", str(root), "--out", str(tmp_path / "r.html"), "--save-config", str(root / "c.json"),
                 "--quiet", "--lang", "en", "--algorithms", "none"])
    assert code == 1 and not (root / "c.json").exists()


@pytest.mark.parametrize("args, expected", [(["--imgsz", "0"], 1), (["--algorithms", ","], 1)])
def test_cli_rejects_silent_values(make_dataset, tmp_path: Path, args: list[str], expected: int) -> None:
    code = main(["analyze", str(_dataset(make_dataset)), "--out", str(tmp_path / "r.html"), "--quiet", *args])
    assert code == expected


def test_write_atomic_leaves_no_temp_file(tmp_path: Path) -> None:
    target = tmp_path / "a_folder"
    target.mkdir()
    with pytest.raises(OSError):
        write_atomic(target, "x")           # replacing a directory fails …
    assert not (tmp_path / "a_folder.tmp").exists()   # … and the temporary file is cleaned up


def test_no_label_files_is_an_error(make_dataset) -> None:
    root = make_dataset(DatasetSpec(["a"], {"train": {}}))
    (root / "train" / "images").mkdir(parents=True, exist_ok=True)
    (root / "train" / "images" / "x.jpg").touch()
    result = run_analysis(root, AnalysisConfig(algorithms=AlgorithmSelection(enabled=())))
    assert any(r.code == "no_label_files" and r.severity.value == "error" for r in result.recommendations)


def test_split_colors_are_fixed_per_split() -> None:
    assert LIGHT.split_color("test") == LIGHT.categorical[2]   # never valid's color when valid is absent


# --------------------------------------------------------------------------- GUI

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    import matplotlib
    matplotlib.use("QtAgg")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _window(monkeypatch):
    from searchingtih.gui import main_window
    shown: list = []
    monkeypatch.setattr(main_window, "show_error", lambda parent, t, exc: shown.append(exc))
    return main_window.MainWindow(), shown


def test_close_during_analysis_waits_for_thread(app, make_dataset, monkeypatch) -> None:
    window, _ = _window(monkeypatch)
    window.state.add_dataset(_dataset(make_dataset, 400))
    window.start_analysis()
    thread = window.runner._thread
    window.close()                          # must cancel and wait, not abandon the thread
    assert thread is None or not thread.isRunning()


def test_start_disabled_while_running_and_running_entry_not_removable(app, make_dataset, tmp_path, monkeypatch) -> None:
    window, _ = _window(monkeypatch)
    first = _dataset(make_dataset, 400)
    window.state.add_dataset(first)
    window.start_analysis()
    window.state.add_dataset(tmp_path)      # selection change triggers refresh()
    assert not window.dashboard.start_button.isEnabled()
    window.state.select(0)
    window.remove_dataset()
    assert len(window.state.datasets) == 2  # running dataset kept
    window.runner.shutdown()
    start = time.time()
    while window.runner.busy and time.time() - start < 30:
        app.processEvents()
    window.close()


def test_invalid_params_in_state_do_not_break_rebuild(app, monkeypatch) -> None:
    """Parameter editors fall back to defaults for out-of-range values instead of raising."""
    from searchingtih.core.algorithms import get_algorithm
    from searchingtih.gui.widgets.algorithms import ParamForm
    form = ParamForm(lambda key, **p: key)
    form.show_algorithm(get_algorithm("kmeans"), {"k": "abc"})
    form.show_algorithm(get_algorithm("kmeans"), {"k": 999})


def test_write_atomic_never_touches_existing_tmp_name(tmp_path: Path) -> None:
    (tmp_path / "r.html.tmp").write_text("user file", encoding="utf-8")
    write_atomic(tmp_path / "r.html", "x")
    assert (tmp_path / "r.html.tmp").read_text(encoding="utf-8") == "user file"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.html", "r.html.tmp"]


def test_load_option_ceilings() -> None:
    with pytest.raises(SearchingtihError):
        AnalysisConfig.from_dict({"load": {"max_label_file_bytes": 10**15}})


def test_cli_save_config_cannot_overwrite_report(make_dataset, tmp_path: Path) -> None:
    out = tmp_path / "r.html"
    code = main(["analyze", str(_dataset(make_dataset)), "--out", str(out), "--save-config", str(out),
                 "--quiet", "--algorithms", "none"])
    assert code == 1 and not out.exists()
