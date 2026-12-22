"""Ready-to-use texts built from a result: the Ultralytics training command, readiness penalties."""

from __future__ import annotations

import math
from pathlib import Path

#: File names Ultralytics reads the dataset description from, in order of preference.
DATA_FILES = ("data.yaml", "data.yml", "dataset.yaml")
#: Shown instead of a value that is not safe to paste into a shell (e.g. a folder named ``a$(x)&b``).
PLACEHOLDER = "DATASET_FOLDER/data.yaml"
#: Characters besides letters and digits that mean the same in cmd, PowerShell and POSIX shells.
SAFE_PUNCTUATION = frozenset("_.:/\\+- ")


def _safe(text: str) -> bool:
    return bool(text) and all(c.isalnum() or c in SAFE_PUNCTUATION for c in text)


def _arg(value: object) -> str | None:
    """A command-line value, double-quoted when it has spaces; ``None`` when it is unsafe to paste.

    Only letters, digits and ``_ . : / \\ + -`` and spaces are allowed: nothing a shell expands
    (``$ % ! ` ( ) & ; | < > ' "``), so the copied command can never run anything else.
    """
    text = str(value).lower() if isinstance(value, bool) else str(value)
    if not _safe(text):
        return None
    return f'"{text}"' if " " in text else text


def training_command(result) -> str:
    """``yolo detect train …`` with the suggested model, image size, epochs, batch, patience and the
    non-default settings (``""`` when there is no model advice).

    The epoch count is the upper end of the suggested range (early stopping ends sooner); without a
    known GPU memory the batch is ``-1`` (Ultralytics' automatic batch size).
    """
    advice = result.model_advice
    if advice is None:
        return ""
    root = Path(result.dataset.root)
    data = next((root / name for name in DATA_FILES if (root / name).is_file()), root / DATA_FILES[0])
    args = {"data": data.as_posix(), "model": advice.model, "imgsz": advice.imgsz, "epochs": advice.epochs[1],
            "batch": advice.batch if advice.batch else -1, "patience": advice.patience, **dict(advice.settings)}
    parts = []
    for key, value in args.items():
        text = _arg(value)
        if text is None and key != "data":
            continue                    # a setting that cannot be pasted safely is left out
        parts.append(f"{key}={PLACEHOLDER if text is None else text}")
    return "yolo detect train " + " ".join(parts)


def format_penalty(penalty: float) -> str:
    """A readiness penalty for display: whole points, one decimal below 1 (``0.5``, never ``0``)."""
    return f"{penalty:.1f}" if penalty < 1 else f"{penalty:.0f}"


def split_balance_text(t, quality) -> str:
    """The class-share line of a split suggestion (``quality``: its ``SplitQuality``) in the language of ``t``.

    The deviation is undefined (NaN) while the training or every evaluation split has no objects.
    """
    before, after = quality.max_share_diff_pp_current, quality.max_share_diff_pp_suggested
    if math.isnan(before) or math.isnan(after):
        return t("gui.split.balance_unknown")
    return t("gui.split.balance", before=before, after=after)
