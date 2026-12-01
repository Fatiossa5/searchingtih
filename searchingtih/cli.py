"""Command-line interface.

Examples::

    python -m searchingtih analyze D:/data/cars --out cars_report.html
    python -m searchingtih analyze D:/data/cars --lang en --image-size 1920x1080 --gpu-vram 8 \\
        --algorithms kmeans,isolation_forest,lof,pca --balance median
    python -m searchingtih algorithms          # list algorithms with their one-sentence description
    python -m searchingtih                     # open the desktop app
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path

from searchingtih import __version__
from searchingtih.core.algorithms import is_available, list_algorithms
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig, load_config, save_config
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.options import BALANCING_TARGETS, AdvisorOptions, GeometryOptions
from searchingtih.core.progress import ProgressEvent
from searchingtih.i18n import DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES, Translator


def _image_size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT, e.g. 1920x1080") from None
    return width, height


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the ``searchingtih`` command."""
    parser = argparse.ArgumentParser(prog="searchingtih", description="Label-only YOLO dataset analysis.")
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
    analyze.add_argument("--quiet", action="store_true", help="no progress output")

    comp = sub.add_parser("compare", help="analyse several dataset folders and write a comparison report")
    comp.add_argument("paths", nargs="+", help="two or more dataset root folders")
    comp.add_argument("--out", help="report file (default: comparison_report.html in the current folder)")
    comp.add_argument("--alias", action="append", default=[], help="class synonym, e.g. pedestrian=person (repeatable)")
    comp.add_argument("--lang", choices=SUPPORTED_LANGUAGES, default=DEFAULT_LANGUAGE, help="report language")
    comp.add_argument("--quiet", action="store_true", help="no progress output")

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


def _progress_printer(t: Translator):
    last = {"stage": ""}

    def show(event: ProgressEvent) -> None:
        if event.stage != last["stage"]:
            last["stage"] = event.stage
            print(f"  • {t.t(f'stage.{event.stage}')}", file=sys.stderr, flush=True)
    return show


def _check_output_paths(out: Path, args: argparse.Namespace) -> None:
    """Before analysing: outputs must not land inside the dataset, overwrite the settings file,
    or point to a folder that does not exist (failing only after a long analysis is frustrating)."""
    from searchingtih.report.render import check_output_path

    dataset = Path(args.path)
    check_output_path(out, [dataset], [Path(args.config)] if args.config else [])
    targets = [out]
    if args.save_config:
        save = Path(args.save_config)
        check_output_path(save, [dataset])
        targets.append(save.resolve())
    for target in targets:
        if not target.parent.is_dir() or target.is_dir():
            raise SearchingtihError("output_not_writable", path=str(target))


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
    errors = sum(1 for r in result.recommendations if r.severity.value == "error")
    print(t.t("cli.done", path=str(out), count=len(result.recommendations), errors=errors))
    return 0


def _compare(args: argparse.Namespace) -> int:
    from searchingtih.core.compare import DatasetSummary, compare
    from searchingtih.core.options import CompareOptions
    from searchingtih.core.pipeline import run_analysis
    from searchingtih.report.compare_render import write_compare_report
    from searchingtih.report.render import check_output_path

    t = Translator(args.lang)
    out = (Path(args.out) if args.out else Path.cwd() / "comparison_report.html").resolve()
    check_output_path(out, [Path(p) for p in args.paths])
    if not out.parent.is_dir() or out.is_dir():
        raise SearchingtihError("output_not_writable", path=str(out))
    aliases = {}
    for item in args.alias:
        name, _, target = item.partition("=")
        if not name.strip() or not target.strip():
            raise SearchingtihError("invalid_option", name="--alias", value=repr(item))
        aliases[name.strip()] = target.strip()
    options = CompareOptions(aliases=aliases)
    config = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))   # algorithms are not compared
    summaries = []
    for path in args.paths:
        if not args.quiet:
            print(f"  • {Path(path).name}", file=sys.stderr, flush=True)
        summaries.append(DatasetSummary.from_result(run_analysis(path, config)))
    write_compare_report(compare(summaries, options), out, args.lang)
    print(t.t("compare.cli.done", path=str(out)))
    return 0


def _list_algorithms(args: argparse.Namespace) -> int:
    t = Translator(args.lang)
    for algorithm in list_algorithms():
        mark = "" if is_available(algorithm) else f" ({t.t('cli.not_installed')})"
        print(f"{algorithm.id:18s} {t.t(f'algo.{algorithm.id}.name')}{mark}\n{'':18s} {t.t(f'algo.{algorithm.id}.desc')}")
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
        handlers = {"analyze": _analyze, "compare": _compare, "algorithms": _list_algorithms}
        return handlers[args.command](args)
    except SearchingtihError as exc:
        t = Translator(getattr(args, "lang", DEFAULT_LANGUAGE))
        print(t.t("cli.error", message=t.t(exc.message_key, **exc.params)), file=sys.stderr)
        return 1
    except OSError as exc:   # unwritable output etc.: a message, never a traceback
        t = Translator(getattr(args, "lang", DEFAULT_LANGUAGE))
        message = t.t("error.output_not_writable", path=str(exc.filename or ""))
        print(t.t("cli.error", message=f"{message} ({exc.strerror or type(exc).__name__})"), file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
