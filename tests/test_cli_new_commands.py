"""New command-line features: ``analyze --json/--csv`` with the readiness line, the ``predictions`` and
``split`` commands, and the training command built from the model advice (report/commands.py)."""

from __future__ import annotations

import json
import random
import shlex
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from searchingtih.cli import build_parser, main
from searchingtih.cli import _config_from_args
from searchingtih.core.advisor.readiness import compute_readiness
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig
from searchingtih.core.pipeline import run_analysis
from searchingtih.i18n import Translator
from searchingtih.report.commands import _arg, training_command
from tests.fixtures.synthetic import DatasetSpec, box_line, build_dataset, random_split, write_raw

T = Translator("en").t
FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """24 random train files + 6 valid files, 2 classes (images are zero-byte placeholders)."""
    rng = random.Random(5)
    return build_dataset(tmp_path / "ds", DatasetSpec(["cat", "dog"], {
        "train": random_split(24, 2, rng, max_boxes=3), "valid": random_split(6, 2, rng, max_boxes=3)}))


def _pred(class_id: int, xc: float, yc: float, w: float, h: float, conf: float) -> str:
    return f"{box_line(class_id, xc, yc, w, h)} {conf:.4f}"


@pytest.fixture
def pred_case(tmp_path: Path) -> tuple[Path, Path]:
    """Hand-built label / prediction pair with exactly one missed, one wrong-class and one spurious label.

    train/a: cat at (0.2, 0.2) predicted correctly; cat at (0.85, 0.15) nothing predicted → spurious;
             a confident dog at (0.6, 0.6) with no label → missed.
    train/b: dog at (0.5, 0.5) predicted as cat (IoU 1, conf 0.8) → wrong class.
    valid/c: no prediction file → counted as "without predictions", never spurious.
    """
    root = build_dataset(tmp_path / "pds", DatasetSpec(["cat", "dog"], {
        "train": {"a": [box_line(0, 0.2, 0.2, 0.1, 0.1), box_line(0, 0.85, 0.15, 0.1, 0.1)],
                  "b": [box_line(1, 0.5, 0.5, 0.2, 0.2)]},
        "valid": {"c": [box_line(1, 0.4, 0.4, 0.2, 0.2)]}}))
    preds = tmp_path / "preds"
    write_raw(preds, "a.txt", _pred(0, 0.2, 0.2, 0.1, 0.1, 0.95) + "\n" + _pred(1, 0.6, 0.6, 0.2, 0.2, 0.9) + "\n")
    write_raw(preds, "b.txt", _pred(0, 0.5, 0.5, 0.2, 0.2, 0.8) + "\n")
    return root, preds


def _files(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*")}


# ---------------------------------------------------------------------------------------------- analyze
def test_analyze_writes_json_csv_and_prints_readiness(dataset: Path, tmp_path: Path, capsys) -> None:
    """--json and --csv write their files next to the report; stdout carries the readiness score that
    compute_readiness gives for the same settings."""
    out, js, csv_dir = tmp_path / "r.html", tmp_path / "res.json", tmp_path / "tables"
    argv = ["analyze", str(dataset), "--out", str(out), "--json", str(js), "--csv", str(csv_dir),
            "--algorithms", "none", "--lang", "en", "--quiet"]
    assert main(argv) == 0
    stdout = capsys.readouterr().out
    assert out.is_file() and js.is_file()
    assert isinstance(json.loads(js.read_text(encoding="utf-8")), dict)
    assert {"findings.csv", "class_distribution.csv", "split_summary.csv", "recommendations.csv",
            "size_buckets.csv"} <= {p.name for p in csv_dir.iterdir()}
    split_summary = pd.read_csv(csv_dir / "split_summary.csv", encoding="utf-8-sig")
    assert int(split_summary["files"].sum()) == 30
    readiness = compute_readiness(run_analysis(dataset, _config_from_args(build_parser().parse_args(argv[:2] + argv[8:]))))
    assert T("cli.readiness", score=round(readiness.score), level=T(readiness.level_key)) in stdout
    assert stdout.count(T("cli.exported", path="")) == 2


@pytest.mark.parametrize("option", ["--json", "--csv"])
def test_analyze_export_inside_dataset_is_refused_before_analysis(dataset: Path, tmp_path: Path, capsys,
                                                                   option: str) -> None:
    """An export path inside the dataset is refused (exit 1) before anything is written, report included."""
    out = tmp_path / "r.html"
    target = dataset / ("x.json" if option == "--json" else "tables")
    before = _files(dataset)
    code = main(["analyze", str(dataset), "--out", str(out), option, str(target), "--algorithms", "none",
                 "--lang", "en", "--quiet"])
    assert code == 1
    assert "Error:" in capsys.readouterr().err
    assert not out.exists() and _files(dataset) == before


def test_analyze_json_onto_report_path_is_refused(dataset: Path, tmp_path: Path) -> None:
    """--json pointing at the --out report file would overwrite it: refused with exit 1."""
    out = tmp_path / "same.html"
    assert main(["analyze", str(dataset), "--out", str(out), "--json", str(out), "--algorithms", "none",
                 "--quiet"]) == 1
    assert not out.exists()


# ---------------------------------------------------------------------------------------------- predictions
def test_predictions_prints_counts_and_writes_csv(pred_case, tmp_path: Path, capsys) -> None:
    """The hand-built case gives exactly 1 missed, 1 wrong class, 0 poor location and 1 spurious label;
    the CSV holds those 3 findings."""
    root, preds = pred_case
    csv = tmp_path / "suspects.csv"
    assert main(["predictions", str(root), str(preds), "--csv", str(csv), "--lang", "en"]) == 0
    stdout = capsys.readouterr().out
    assert T("gui.predictions.summary", files=2, predictions=3, unmatched=0, without=1) in stdout
    for kind, count in (("missed_label", 1), ("wrong_class", 1), ("poor_location", 0), ("spurious_label", 1)):
        assert f"{T(f'predictions.kind.{kind}')}: {count}" in stdout
    frame = pd.read_csv(csv, encoding="utf-8-sig")
    assert sorted(frame["kind"]) == ["missed_label", "spurious_label", "wrong_class"]
    assert set(frame["file"]) == {"train/labels/a.txt", "train/labels/b.txt"}


def test_predictions_csv_inside_dataset_is_refused(pred_case, capsys) -> None:
    """--csv inside the dataset folder: exit 1 with an error, nothing written."""
    root, preds = pred_case
    target = root / "suspects.csv"
    assert main(["predictions", str(root), str(preds), "--csv", str(target), "--lang", "en"]) == 1
    assert "Error:" in capsys.readouterr().err and not target.exists()


def test_predictions_missing_folder_is_a_user_error(pred_case, tmp_path: Path, capsys) -> None:
    """A predictions folder that does not exist is a translated error (exit 1), not a traceback."""
    root, _ = pred_case
    assert main(["predictions", str(root), str(tmp_path / "nope"), "--lang", "en"]) == 1
    assert T("error.dataset_not_found", path=str(tmp_path / "nope")) in capsys.readouterr().err


def test_predictions_limit_caps_printed_rows(pred_case, capsys) -> None:
    """--limit 1 prints one finding row (the highest score), --limit 0 none."""
    root, preds = pred_case
    assert main(["predictions", str(root), str(preds), "--limit", "1", "--lang", "en"]) == 0
    rows = [line for line in capsys.readouterr().out.splitlines() if "labels/" in line]
    assert len(rows) == 1
    assert main(["predictions", str(root), str(preds), "--limit", "0", "--lang", "en"]) == 0
    assert not [line for line in capsys.readouterr().out.splitlines() if "labels/" in line]


# ---------------------------------------------------------------------------------------------- split
def test_split_writes_lists_and_data_yaml(dataset: Path, tmp_path: Path, capsys) -> None:
    """30 single files at 0.8/0.1/0.1 → 24/3/3 absolute, existing image paths; data.yaml names the lists
    and the classes."""
    out = tmp_path / "splits"
    assert main(["split", str(dataset), "--out", str(out), "--lang", "en"]) == 0
    assert T("gui.split.written", path=str(out / "data.yaml")) in capsys.readouterr().out
    lines = {name: (out / name).read_text(encoding="utf-8").splitlines() for name in ("train.txt", "val.txt", "test.txt")}
    assert [len(v) for v in lines.values()] == [24, 3, 3]
    every = [Path(p) for v in lines.values() for p in v]
    assert len(set(every)) == 30 and all(p.is_absolute() and p.is_file() for p in every)
    data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert data["nc"] == 2 and data["names"] == ["cat", "dog"]
    assert (data["train"], data["val"], data["test"]) == ("train.txt", "val.txt", "test.txt")


def test_split_without_out_only_prints(dataset: Path, tmp_path: Path, capsys) -> None:
    """Without --out the summary is printed and no file is written anywhere in the dataset."""
    before = _files(dataset)
    assert main(["split", str(dataset), "--lang", "en"]) == 0
    stdout = capsys.readouterr().out
    assert T("gui.split.moved", moved=0, total=30).split(":")[0] in stdout
    assert _files(dataset) == before


def test_split_test_zero_writes_no_test_list(dataset: Path, tmp_path: Path) -> None:
    """--test 0 writes only train/val lists and data.yaml has no 'test' key."""
    out = tmp_path / "two"
    assert main(["split", str(dataset), "--out", str(out), "--train", "0.8", "--val", "0.2", "--test", "0"]) == 0
    assert not (out / "test.txt").exists()
    assert "test" not in yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))


def test_split_out_inside_dataset_is_refused(dataset: Path, capsys) -> None:
    """--out inside the dataset: exit 1, split_output_inside_dataset message, the dataset is untouched."""
    before = _files(dataset)
    assert main(["split", str(dataset), "--out", str(dataset / "lists"), "--lang", "en"]) == 1
    assert T("error.split_output_inside_dataset", path="")[:40] in capsys.readouterr().err
    assert _files(dataset) == before


def test_split_existing_output_needs_overwrite(dataset: Path, tmp_path: Path, capsys) -> None:
    """A second run into the same folder fails without --overwrite (files unchanged) and works with it."""
    out = tmp_path / "splits"
    assert main(["split", str(dataset), "--out", str(out)]) == 0
    (out / "train.txt").write_text("sentinel\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["split", str(dataset), "--out", str(out), "--lang", "en"]) == 1
    assert T("error.split_output_exists", path="")[:30] in capsys.readouterr().err
    assert (out / "train.txt").read_text(encoding="utf-8") == "sentinel\n"
    assert main(["split", str(dataset), "--out", str(out), "--overwrite"]) == 0
    assert len((out / "train.txt").read_text(encoding="utf-8").splitlines()) == 24


@pytest.mark.parametrize("shares", [("0.5", "0.1", "0.1"), ("0", "0.5", "0.5"), ("1.2", "0.1", "-0.3")])
def test_split_invalid_shares_are_user_errors(dataset: Path, tmp_path: Path, capsys, shares) -> None:
    """Shares that do not add up to 1 or are out of range: exit 1 with invalid_option, nothing written."""
    out = tmp_path / "bad"
    code = main(["split", str(dataset), "--out", str(out), "--train", shares[0], "--val", shares[1],
                 "--test", shares[2], "--lang", "en"])
    assert code == 1 and "Error:" in capsys.readouterr().err and not out.exists()


# ---------------------------------------------------------------------------------------------- training command
def test_training_command_format_and_quoting(tmp_path: Path) -> None:
    """The command starts with 'yolo detect train', uses the dataset's data.yaml, the advised model / imgsz /
    upper epoch bound / batch (-1 when unknown) / patience, and survives a path with spaces (double quotes,
    which mean the same in cmd, PowerShell and POSIX shells)."""
    rng = random.Random(1)
    root = build_dataset(tmp_path / "my data set", DatasetSpec(["a", "b"], {
        "train": random_split(20, 2, rng, max_boxes=3), "valid": random_split(5, 2, rng, max_boxes=3)},
        class_source="both"))
    result = run_analysis(root, FAST)
    advice = result.model_advice
    command = training_command(result)
    assert command.startswith("yolo detect train ")
    tokens = shlex.split(command)
    args = dict(token.split("=", 1) for token in tokens[3:])
    assert args["data"] == (root / "data.yaml").as_posix()
    assert args["model"] == advice.model and args["imgsz"] == str(advice.imgsz)
    assert args["epochs"] == str(advice.epochs[1]) and args["patience"] == str(advice.patience)
    assert args["batch"] == (str(advice.batch) if advice.batch else "-1")
    assert f'data="{(root / "data.yaml").as_posix()}"' in command        # quoted because of the spaces


def test_training_command_prefers_existing_data_file(tmp_path: Path) -> None:
    """Without data.yaml but with dataset.yaml, the command points at dataset.yaml; without any, at data.yaml."""
    rng = random.Random(2)
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a", "b"], {
        "train": random_split(20, 2, rng, max_boxes=3), "valid": random_split(5, 2, rng, max_boxes=3)}))
    result = run_analysis(root, FAST)
    assert f"data={(root / 'data.yaml').as_posix()} " in training_command(result)
    (root / "dataset.yaml").write_text("nc: 2\nnames: [a, b]\n", encoding="utf-8")
    assert f"data={(root / 'dataset.yaml').as_posix()} " in training_command(result)


def test_training_command_empty_without_advice() -> None:
    """No model advice → empty string (the copy button is then disabled)."""
    assert training_command(SimpleNamespace(model_advice=None)) == ""


@pytest.mark.parametrize("value, expected", [(True, "true"), (False, "false"), (0.1, "0.1"), (-1, "-1"),
                                             ("plain", "plain"), ("a b", '"a b"'), ("it's", None)])
def test_training_command_argument_quoting(value, expected) -> None:
    """Booleans are lower-case, plain values are left alone, values with spaces are double-quoted and values
    a shell could interpret (quotes, $, &, …) are refused (None)."""
    assert _arg(value) == expected
