"""Command-line interface.

Examples::

    python -m searchingtih analyze D:/data/cars --out cars_report.html
    python -m searchingtih analyze D:/data/cars --lang en --image-size 1920x1080 --gpu-vram 8 \\
        --algorithms kmeans,isolation_forest,lof,pca --balance median
    python -m searchingtih analyze D:/data/cars --json cars.json --csv cars_tables
    python -m searchingtih predictions D:/data/cars runs/detect/predict/labels --csv suspects.csv
    python -m searchingtih split D:/data/cars --out D:/splits/cars --train 0.8 --val 0.1 --test 0.1
    python -m searchingtih algorithms          # list algorithms with their one-sentence description
    python -m searchingtih                     # open the desktop app
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import dataclasses
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from searchingtih import __version__
from searchingtih.core.algorithms import is_available, list_algorithms
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig, load_config, save_config
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.options import BALANCING_TARGETS
from searchingtih.core.progress import ProgressEvent
from searchingtih.i18n import DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES, Translator


#: Control and text-direction characters a crafted file name could use to manipulate the terminal.
_UNSAFE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def _print(text: str, **kwargs: Any) -> None:
    """``print`` without terminal control characters (names come from the data)."""
    print(_UNSAFE.sub("\ufffd", text), **kwargs)


def _image_size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT, e.g. 1920x1080") from None
    return width, height


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the ``searchingtih`` command."""
    parser = argparse.ArgumentParser(prog="searchingtih", description="Label-only analysis of object-detection datasets (YOLO, COCO, Pascal VOC, CreateML, TF CSV, TFRecord).")
    parser.add_argument("--version", action="version", version=f"searchingtih {__version__}")
    sub = parser.add_subparsers(dest="command")

    analyze = sub.add_parser("analyze", help="analyse a dataset folder and write an HTML report")
    analyze.add_argument("path", help="dataset root folder")
    analyze.add_argument("--out", help="report file (default: <dataset>_report.html in the current folder)")
    analyze.add_argument("--lang", choices=SUPPORTED_LANGUAGES, default=DEFAULT_LANGUAGE, help="report language")
    analyze.add_argument("--config", help="JSON settings file (see --save-config)")
    analyze.add_argument("--save-config", help="write the effective settings to this JSON file")
    analyze.add_argument("--algorithms", help="comma-separated algorithm ids ('none' to skip)")
    analyze.add_argument("--image-size", type=_image_size, help="real image resolution, e.g. 1920x1080")
    analyze.add_argument("--imgsz", type=int, help="planned training image size (default 640)")
    analyze.add_argument("--gpu-vram", type=float, help="GPU memory in GB for batch advice")
    analyze.add_argument("--balance", choices=BALANCING_TARGETS, help="class balancing target")
    analyze.add_argument("--no-image-check", action="store_true", help="do not compare image file names")
    analyze.add_argument("--no-leakage", action="store_true", help="skip the leakage analysis")
    analyze.add_argument("--json", help="also write a machine-readable JSON summary to this file")
    analyze.add_argument("--csv", help="also write the result tables as CSV files into this folder")
    analyze.add_argument("--quiet", action="store_true", help="no progress output")

    comp = sub.add_parser("compare", help="analyse several dataset folders and write a comparison report")
    comp.add_argument("paths", nargs="+", help="two or more dataset root folders")
    comp.add_argument("--out", help="report file (default: comparison_report.html in the current folder)")
    comp.add_argument("--alias", action="append", default=[], help="class synonym, e.g. pedestrian=person (repeatable)")
    comp.add_argument("--image-size", type=_image_size,
                      help="real image resolution used for all datasets, e.g. 1920x1080")
    comp.add_argument("--lang", choices=SUPPORTED_LANGUAGES, default=DEFAULT_LANGUAGE, help="report language")
    comp.add_argument("--quiet", action="store_true", help="no progress output")

    pred = sub.add_parser("predictions", help="find likely label mistakes with saved model predictions")
    pred.add_argument("path", help="dataset root folder")
    pred.add_argument("predictions", help="folder of YOLO prediction .txt files (save_txt save_conf)")
    pred.add_argument("--min-confidence", type=float, help="ignore predictions below this confidence (default 0.5)")
    pred.add_argument("--match-iou", type=float, help="IoU that counts as the same box (default 0.5)")
    pred.add_argument("--csv", help="write every finding to this CSV file")
    pred.add_argument("--limit", type=int, default=20, help="findings printed (default 20)")
    pred.add_argument("--lang", choices=SUPPORTED_LANGUAGES, default=DEFAULT_LANGUAGE, help="output language")

    split = sub.add_parser("split", help="suggest a leakage-safe, class-balanced train/val/test split")
    split.add_argument("path", help="dataset root folder")
    split.add_argument("--out", help="write train.txt / val.txt / test.txt and data.yaml to this folder "
                                     "(outside the dataset); without it only the summary is printed")
    split.add_argument("--train", type=float, default=0.8, help="train share (default 0.8)")
    split.add_argument("--val", type=float, default=0.1, help="validation share (default 0.1)")
    split.add_argument("--test", type=float, default=0.1, help="test share, 0 for none (default 0.1)")
    split.add_argument("--seed", type=int, default=0, help="seed for equally sized groups (default 0)")
    split.add_argument("--overwrite", action="store_true", help="replace existing list files in --out")
    split.add_argument("--lang", choices=SUPPORTED_LANGUAGES, default=DEFAULT_LANGUAGE, help="output language")

    sub.add_parser("algorithms", help="list available algorithms").add_argument(
        "--lang", choices=SUPPORTED_LANGUAGES, default=DEFAULT_LANGUAGE)
    return parser


def _config_from_args(args: argparse.Namespace) -> AnalysisConfig:
    """Settings file (if any) overridden by explicit command-line options."""
    config = load_config(args.config) if args.config else AnalysisConfig()
    if args.algorithms is not None:
        ids = () if args.algorithms.strip().lower() == "none" else tuple(a.strip() for a in args.algorithms.split(",") if a.strip())
        if not ids and args.algorithms.strip().lower() != "none":
            raise SearchingtihError("invalid_option", name="--algorithms", value=repr(args.algorithms))
        config = config.replace(algorithms=dataclasses.replace(config.algorithms, enabled=ids))
    geometry = config.geometry
    if args.image_size:
        geometry = dataclasses.replace(geometry, image_width=args.image_size[0], image_height=args.image_size[1])
    if args.imgsz is not None:
        geometry = dataclasses.replace(geometry, train_imgsz=args.imgsz)
    advisor = config.advisor
    if args.gpu_vram is not None:
        advisor = dataclasses.replace(advisor, gpu_vram_gb=args.gpu_vram)
    if args.balance:
        advisor = dataclasses.replace(advisor, balancing_target=args.balance)
    load = dataclasses.replace(config.load, check_image_names=False) if args.no_image_check else config.load
    return config.replace(geometry=geometry, advisor=advisor, load=load,
                          run_leakage=config.run_leakage and not args.no_leakage)


def _progress_printer(t: Translator) -> Callable[[ProgressEvent], None]:
    last = {"stage": ""}

    def show(event: ProgressEvent) -> None:
        if event.stage != last["stage"]:
            last["stage"] = event.stage
            _print(f"  • {t.t(f'stage.{event.stage}')}", file=sys.stderr, flush=True)
    return show


def _check_output_paths(out: Path, args: argparse.Namespace) -> None:
    """Before analysing: outputs must not land inside the dataset, overwrite the settings file,
    or point to a folder that does not exist (failing only after a long analysis is frustrating)."""
    from searchingtih.report.render import check_output_path

    dataset = Path(args.path)
    check_output_path(out, [dataset], [Path(args.config)] if args.config else [], must_be_writable=True)
    if args.save_config:
        check_output_path(Path(args.save_config), [dataset], [out], must_be_writable=True)
    inputs = [Path(p) for p in (args.config, args.save_config) if p]   # never overwrite a settings file
    if args.json:
        check_output_path(Path(args.json), [dataset], [out, *inputs], must_be_writable=True)
    if args.csv:
        json_file = [Path(args.json)] if args.json else []
        check_output_path(Path(args.csv), [dataset], [out, *inputs, *json_file])


def _analyze(args: argparse.Namespace) -> int:
    from searchingtih.core.pipeline import run_analysis   # heavy imports only when needed
    from searchingtih.report.render import write_report

    t = Translator(args.lang)
    config = _config_from_args(args)
    out = (Path(args.out) if args.out else Path.cwd() / f"{Path(args.path).resolve().name}_report.html").resolve()
    _check_output_paths(out, args)
    result = run_analysis(args.path, config, progress=None if args.quiet else _progress_printer(t))
    write_report(result, out, args.lang)
    if args.save_config:   # only after a successful analysis
        save_config(config, args.save_config)
    _print(t.t("cli.done", path=str(out), count=len(result.recommendations), errors=result.n_errors))
    _print_readiness(t, result)
    if args.json or args.csv:
        from searchingtih.report.export import write_csv, write_json

        if args.json:
            _print(t.t("cli.exported", path=str(write_json(result, Path(args.json), args.lang, [Path(args.path)]))))
        if args.csv:
            write_csv(result, Path(args.csv), [Path(args.path)])
            _print(t.t("cli.exported", path=str(Path(args.csv).resolve())))
    return 0


def _print_readiness(t: Translator, result) -> None:
    """Readiness score, level and its main reasons."""
    from searchingtih.core.advisor.readiness import compute_readiness, whole_points
    from searchingtih.report.commands import format_penalty

    readiness = compute_readiness(result)
    _print(t.t("cli.readiness", score=whole_points(readiness.score), level=t.t(readiness.level_key)))
    for factor in readiness.factors:
        _print(f"  −{format_penalty(factor.penalty)}  {t.t(factor.key, **factor.params)}")


def _predictions(args: argparse.Namespace) -> int:
    from searchingtih.core.pipeline import run_analysis
    from searchingtih.core.predictions import KINDS, PredictionOptions, check_predictions
    from searchingtih.report.export import export_rows
    from searchingtih.report.render import check_output_path

    t = Translator(args.lang)
    if args.csv:   # neither the dataset nor the prediction files may be overwritten
        check_output_path(Path(args.csv), [Path(args.path), Path(args.predictions)], must_be_writable=True)
    options = PredictionOptions(**{name: value for name, value in (("min_confidence", args.min_confidence),
                                                                    ("match_iou", args.match_iou)) if value is not None})
    config = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()), run_leakage=False)   # only labels are needed
    result = run_analysis(args.path, config)
    check = check_predictions(result.dataset, Path(args.predictions), options, valid_mask=result.validation.valid_mask)
    counts = check.findings["kind"].astype(str).value_counts()
    _print(t.t("gui.predictions.summary", files=check.n_matched_files, predictions=check.n_predictions,
              unmatched=len(check.unmatched_prediction_files), without=check.files_without_predictions))
    for kind in KINDS:
        _print(f"  {t.t(f'predictions.kind.{kind}')}: {int(counts.get(kind, 0))}")
    for issue in check.issues:
        _print(f"  ! {t.t(issue.message_key, **issue.params)}")
    for row in check.findings.head(max(0, args.limit)).itertuples():
        line = f":{int(row.line)}" if row.line >= 0 else ""
        _print(f"  {float(row.score):.2f}  {t.t(f'predictions.kind.{row.kind}')}  {row.file}{line}")
    if args.csv:
        _print(t.t("cli.exported", path=str(export_rows(check.findings, Path(args.csv),
                                                       [Path(args.path), Path(args.predictions)]))))
    return 0


def _split(args: argparse.Namespace) -> int:
    from searchingtih.core.pipeline import run_analysis
    from searchingtih.core.split_suggest import SplitOptions, check_split_output, suggest_split, write_split_lists
    from searchingtih.report.commands import split_balance_text

    t = Translator(args.lang)
    options = SplitOptions(train_frac=args.train, val_frac=args.val, test_frac=args.test, seed=args.seed)
    if args.out:   # before the (possibly long) analysis
        check_split_output(Path(args.path), Path(args.out), overwrite=args.overwrite)
    config = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))   # leakage groups are needed, algorithms not
    result = run_analysis(args.path, config)
    suggestion = suggest_split(result, options)
    q = suggestion.quality
    _print(t.t("gui.split.moved", moved=suggestion.n_moved, total=len(suggestion.assignment)))
    _print(t.t("gui.split.leakage", before=q.n_cross_split_groups_current, after=q.n_cross_split_groups_suggested))
    _print(split_balance_text(t.t, q))
    for split, row in suggestion.split_sizes.iterrows():
        _print(f"  {t.t(f'split.{split}')}: {int(row.n_images)} ({float(row.images_pct):.1f} %)")
    issues = list(suggestion.issues)
    if args.out:
        paths = write_split_lists(result, suggestion, Path(args.out), overwrite=args.overwrite, issues=issues)
        _print(t.t("gui.split.written", path=str(paths["data"])))
    for issue in issues:
        _print(f"  ! {t.t(issue.message_key, **issue.params)}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    from searchingtih.core.compare import DatasetSummary, compare, parse_alias
    from searchingtih.core.options import CompareOptions
    from searchingtih.core.pipeline import run_analysis
    from searchingtih.report.compare_render import write_compare_report
    from searchingtih.report.render import check_output_path

    t = Translator(args.lang)
    out = (Path(args.out) if args.out else Path.cwd() / "comparison_report.html").resolve()
    if len(args.paths) < 2:   # before any (possibly long) analysis
        raise SearchingtihError("compare_need_two")
    check_output_path(out, [Path(p) for p in args.paths], must_be_writable=True)
    options = CompareOptions(aliases=dict(parse_alias(item) for item in args.alias))
    config = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))   # algorithms are not compared
    if args.image_size:
        config = config.replace(geometry=dataclasses.replace(
            config.geometry, image_width=args.image_size[0], image_height=args.image_size[1]))
    summaries = []
    for path in args.paths:
        if not args.quiet:
            _print(f"  • {Path(path).name}", file=sys.stderr, flush=True)
        summaries.append(DatasetSummary.from_result(run_analysis(path, config)))
    write_compare_report(compare(summaries, options), out, args.lang)
    _print(t.t("compare.cli.done", path=str(out)))
    return 0


def _list_algorithms(args: argparse.Namespace) -> int:
    t = Translator(args.lang)
    for algorithm in list_algorithms():
        mark = "" if is_available(algorithm) else f" ({t.t('cli.not_installed')})"
        _print(f"{algorithm.id:18s} {t.t(f'algo.{algorithm.id}.name')}{mark}\n{'':18s} {t.t(f'algo.{algorithm.id}.desc')}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit code (0 ok, 1 user error, 2 usage error)."""
    for stream in (sys.stdout, sys.stderr):   # Windows consoles default to a legacy code page
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        try:
            from searchingtih.gui.app import run_gui
        except ImportError:
            parser.print_help()
            return 0
        return run_gui()
    try:
        handlers = {"analyze": _analyze, "compare": _compare, "algorithms": _list_algorithms,
                    "predictions": _predictions, "split": _split}
        return handlers[args.command](args)
    except SearchingtihError as exc:
        t = Translator(getattr(args, "lang", DEFAULT_LANGUAGE))
        _print(t.t("cli.error", message=t.t(exc.message_key, **exc.params)), file=sys.stderr)
        return 1
    except OSError as exc:   # unwritable output etc.: a message, never a traceback
        t = Translator(getattr(args, "lang", DEFAULT_LANGUAGE))
        message = t.t("error.write_failed", path=str(exc.filename or ""))
        _print(t.t("cli.error", message=f"{message} ({exc.strerror or type(exc).__name__})"), file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
