"""Command-line interface: every command and option, usage errors and user-error paths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from searchingtih import __version__
from searchingtih import cli
from searchingtih.cli import build_parser, main
from searchingtih.core.config import AnalysisConfig, load_config, save_config
from tests.fixtures.synthetic import DatasetSpec, build_dataset

NO_ALGOS = ["--algorithms", "none"]


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Two classes, train (2 files, 3 boxes) and valid (1 file, 1 box)."""
    return build_dataset(tmp_path / "ds", DatasetSpec(
        ["cat", "dog"],
        {"train": {"a": ["0 0.5 0.5 0.2 0.2", "1 0.3 0.3 0.1 0.1"], "b": ["0 0.6 0.6 0.2 0.2"]},
         "valid": {"c": ["1 0.4 0.4 0.2 0.2"]}}))


def _analyze(dataset: Path, out: Path, *extra: str) -> int:
    return main(["analyze", str(dataset), "--out", str(out), "--quiet", *extra])


# ---------------------------------------------------------------------------------------------- parser / meta
def test_version_flag_prints_version(capsys) -> None:
    """--version prints the package version and exits 0."""
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0 and __version__ in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["analyze"],                                         # path missing
    ["analyze", "x", "--lang", "de"],                    # unsupported language
    ["analyze", "x", "--image-size", "1920"],            # one number
    ["analyze", "x", "--image-size", "1920x1080x3"],     # three numbers
    ["analyze", "x", "--image-size", "axb"],             # not numbers
    ["analyze", "x", "--imgsz", "big"],
    ["analyze", "x", "--gpu-vram", "lots"],
    ["analyze", "x", "--balance", "mean"],
    ["compare"],                                         # no paths
    ["bogus"],
])
def test_usage_errors_exit_with_2(argv: list[str], capsys) -> None:
    """Malformed command lines are argparse usage errors (exit 2, message on stderr, no traceback)."""
    with pytest.raises(SystemExit) as exc:
        main(argv)
    err = capsys.readouterr().err
    assert exc.value.code == 2 and "usage:" in err and "Traceback" not in err


def test_image_size_parser_accepts_upper_case_x() -> None:
    """'1920X1080' is read like '1920x1080'."""
    args = build_parser().parse_args(["analyze", "d", "--image-size", "1920X1080"])
    assert args.image_size == (1920, 1080)


def test_no_command_opens_gui(monkeypatch) -> None:
    """Without a command the desktop app is started and its exit code returned."""
    import searchingtih.gui.app as gui_app

    monkeypatch.setattr(gui_app, "run_gui", lambda: 7)
    assert main([]) == 7


def test_no_command_without_gui_prints_help(monkeypatch, capsys) -> None:
    """When the GUI cannot be imported (PySide6 missing) the help text is shown instead."""
    import builtins

    real_import = builtins.__import__

    def failing(name, *args, **kwargs):
        if name == "searchingtih.gui.app":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing)
    assert main([]) == 0
    assert "usage:" in capsys.readouterr().out


@pytest.mark.parametrize("lang", ["en", "tr"])
def test_algorithms_command_lists_every_algorithm(capsys, lang: str) -> None:
    """'algorithms' prints one entry per registered algorithm with its localized name."""
    from searchingtih.core.algorithms import list_algorithms
    from searchingtih.i18n import Translator

    assert main(["algorithms", "--lang", lang]) == 0
    out = capsys.readouterr().out
    t = Translator(lang).t
    for algorithm in list_algorithms():
        assert algorithm.id in out and t(f"algo.{algorithm.id}.name") in out


# ---------------------------------------------------------------------------------------------- analyze: happy paths
@pytest.mark.parametrize("lang", ["tr", "en"])
def test_analyze_writes_report_in_each_language(dataset: Path, tmp_path: Path, capsys, lang: str) -> None:
    """The report is written in the requested language; the success line is printed in it too."""
    from searchingtih.i18n import Translator

    out = tmp_path / f"r_{lang}.html"
    assert _analyze(dataset, out, "--lang", lang, *NO_ALGOS) == 0
    html = out.read_text(encoding="utf-8")
    assert f'lang="{lang}"' in html
    printed = capsys.readouterr().out
    assert Translator(lang).t("cli.done", path=str(out.resolve()), count=0, errors=0).split(":")[0] in printed


def test_analyze_default_output_goes_to_current_folder(dataset: Path, tmp_path: Path, monkeypatch) -> None:
    """Without --out the report is '<dataset>_report.html' in the current folder."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert main(["analyze", str(dataset), "--quiet", *NO_ALGOS]) == 0
    assert (work / "ds_report.html").is_file()


def test_analyze_progress_goes_to_stderr(dataset: Path, tmp_path: Path, capsys) -> None:
    """Without --quiet every stage is announced once on stderr; stdout has only the result line."""
    from searchingtih.i18n import Translator

    assert main(["analyze", str(dataset), "--out", str(tmp_path / "r.html"), "--lang", "en", *NO_ALGOS]) == 0
    captured = capsys.readouterr()
    t = Translator("en").t
    assert captured.err.count(t("stage.load")) == 1 and t("stage.validate") in captured.err
    assert t("stage.load") not in captured.out


def test_analyze_options_reach_the_effective_config(dataset: Path, tmp_path: Path) -> None:
    """Every analysis option ends up in the saved effective configuration."""
    saved = tmp_path / "eff.json"
    code = _analyze(dataset, tmp_path / "r.html", "--algorithms", "kmeans, pca", "--image-size", "1280x720",
                    "--imgsz", "960", "--gpu-vram", "12", "--balance", "half_max", "--no-image-check",
                    "--no-leakage", "--save-config", str(saved))
    assert code == 0
    config = load_config(saved)
    assert config.algorithms.enabled == ("kmeans", "pca")
    assert (config.geometry.image_width, config.geometry.image_height, config.geometry.train_imgsz) == (1280, 720, 960)
    assert config.advisor.gpu_vram_gb == 12 and config.advisor.balancing_target == "half_max"
    assert config.load.check_image_names is False and config.run_leakage is False


def test_analyze_command_line_overrides_config_file(dataset: Path, tmp_path: Path) -> None:
    """Options given on the command line win over the --config file; the rest comes from the file."""
    base = tmp_path / "base.json"
    defaults = AnalysisConfig()
    save_config(defaults.replace(run_leakage=True), base)
    data = json.loads(base.read_text(encoding="utf-8"))
    data["algorithms"]["seed"] = 99
    base.write_text(json.dumps(data), encoding="utf-8")
    saved = tmp_path / "eff.json"
    assert _analyze(dataset, tmp_path / "r.html", "--config", str(base), "--no-leakage", *NO_ALGOS,
                    "--save-config", str(saved)) == 0
    config = load_config(saved)
    assert config.algorithms.seed == 99 and config.run_leakage is False and config.algorithms.enabled == ()


def test_save_config_is_not_written_when_analysis_fails(tmp_path: Path) -> None:
    """--save-config is only written after a successful analysis."""
    saved = tmp_path / "eff.json"
    code = main(["analyze", str(tmp_path / "missing"), "--out", str(tmp_path / "r.html"), "--quiet",
                 "--save-config", str(saved)])
    assert code == 1 and not saved.exists()


# ---------------------------------------------------------------------------------------------- analyze: user errors
@pytest.mark.parametrize("args", [
    ["--gpu-vram", "nan"],
    ["--gpu-vram", "-4"],
    ["--gpu-vram", "inf"],
    ["--imgsz", "-640"],
    ["--imgsz", "100000"],
    ["--image-size", "0x0"],
    ["--image-size=-5x10"],  # "=": before Python 3.14 argparse takes a separate "-5x10" for an option
    ["--algorithms", "not_an_algorithm"],
    ["--algorithms", " , , "],
])
def test_invalid_option_values_are_user_errors(dataset: Path, tmp_path: Path, capsys, args: list[str]) -> None:
    """Values argparse accepts but the options reject: exit 1, translated message, no report, no traceback."""
    out = tmp_path / "r.html"
    assert _analyze(dataset, out, "--lang", "en", *args) == 1
    err = capsys.readouterr().err
    assert err.strip() and "Traceback" not in err and not out.exists()


def test_missing_config_file_is_a_user_error(dataset: Path, tmp_path: Path, capsys) -> None:
    """A --config path that does not exist is reported, not raised."""
    assert _analyze(dataset, tmp_path / "r.html", "--config", str(tmp_path / "nope.json"), "--lang", "en") == 1
    assert "nope.json" in capsys.readouterr().err


def test_report_cannot_overwrite_the_config_file(dataset: Path, tmp_path: Path) -> None:
    """--out pointing at the --config file is refused before anything is written."""
    config = tmp_path / "c.json"
    save_config(AnalysisConfig(), config)
    before = config.read_bytes()
    assert _analyze(dataset, config, "--config", str(config), *NO_ALGOS) == 1
    assert config.read_bytes() == before


def test_report_cannot_be_written_into_the_dataset(dataset: Path) -> None:
    """--out inside the dataset folder is refused (the tool never writes into a dataset)."""
    out = dataset / "report.html"
    assert _analyze(dataset, out, *NO_ALGOS) == 1 and not out.exists()


def test_report_path_that_is_a_directory_is_a_user_error(dataset: Path, tmp_path: Path, capsys) -> None:
    """An existing folder given as --out is reported (exit 1), never a traceback."""
    folder = tmp_path / "folder"
    folder.mkdir()
    assert _analyze(dataset, folder, "--lang", "en", *NO_ALGOS) == 1
    assert "Traceback" not in capsys.readouterr().err


def test_error_message_uses_requested_language(tmp_path: Path, capsys) -> None:
    """User errors are printed in the language chosen with --lang."""
    from searchingtih.i18n import Translator

    missing = tmp_path / "missing"
    messages = {}
    for lang in ("tr", "en"):
        assert main(["analyze", str(missing), "--quiet", "--lang", lang]) == 1
        messages[lang] = capsys.readouterr().err
        expected = Translator(lang).t("error.dataset_not_found", path=str(missing))
        assert expected in messages[lang]
    assert messages["tr"] != messages["en"]


def test_unexpected_os_error_is_a_message(dataset: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    """An OSError while writing (disk full, permissions …) becomes exit 1 with a message."""
    import searchingtih.report.render as render

    def broken(*args, **kwargs):
        raise PermissionError(13, "Permission denied", str(tmp_path / "r.html"))

    monkeypatch.setattr(render, "write_report", broken)
    assert _analyze(dataset, tmp_path / "r.html", "--lang", "en", *NO_ALGOS) == 1
    err = capsys.readouterr().err
    assert "Permission denied" in err and "Traceback" not in err


# ---------------------------------------------------------------------------------------------- compare
def test_compare_default_output_and_progress(dataset: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    """compare writes comparison_report.html in the current folder and names each dataset on stderr."""
    second = build_dataset(tmp_path / "second", DatasetSpec(["cat", "dog"], {"train": {"x": ["0 0.5 0.5 0.1 0.1"]}}))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert main(["compare", str(dataset), str(second), "--lang", "en"]) == 0
    captured = capsys.readouterr()
    assert (work / "comparison_report.html").is_file()
    assert "ds" in captured.err and "second" in captured.err


@pytest.mark.parametrize("alias", ["a=b=c", "=b", "a=", "a=b,c=a,b=a"])
def test_compare_rejects_malformed_aliases(dataset: Path, tmp_path: Path, alias: str) -> None:
    """Aliases that are not exactly 'name=synonym' are user errors (exit 1, no report)."""
    second = build_dataset(tmp_path / "second", DatasetSpec(["cat"], {"train": {"x": ["0 0.5 0.5 0.1 0.1"]}}))
    out = tmp_path / "c.html"
    assert main(["compare", str(dataset), str(second), "--out", str(out), "--alias", alias, "--quiet"]) == 1
    assert not out.exists()


def test_compare_alias_cycle_is_rejected(dataset: Path, tmp_path: Path) -> None:
    """Two aliases forming a cycle (a→b, b→a) are refused."""
    second = build_dataset(tmp_path / "second", DatasetSpec(["cat"], {"train": {"x": ["0 0.5 0.5 0.1 0.1"]}}))
    out = tmp_path / "c.html"
    code = main(["compare", str(dataset), str(second), "--out", str(out), "--alias", "cat=dog",
                 "--alias", "dog=cat", "--quiet"])
    assert code == 1 and not out.exists()


def test_compare_with_invalid_image_size_value(dataset: Path, tmp_path: Path) -> None:
    """compare validates --image-size like analyze (0x0 is a user error)."""
    out = tmp_path / "c.html"
    assert main(["compare", str(dataset), str(dataset), "--out", str(out), "--image-size", "0x0", "--quiet"]) == 1


def test_cli_module_has_no_stray_handlers() -> None:
    """The dispatcher knows exactly the documented commands."""
    sub = next(a for a in build_parser()._actions if a.dest == "command")
    assert set(sub.choices) == {"analyze", "compare", "algorithms", "predictions", "split"}
    assert callable(cli.main)
