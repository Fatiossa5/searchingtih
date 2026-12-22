"""Condenses recommendations: one entry per kind instead of one paragraph per class or file.

A dataset with ten weak classes yields ten recommendations that differ only in a name and a number.
:func:`digest` turns them into a single line — a few words saying what was found, the affected
classes/splits as short chips, and a few words saying what to do. Everything else (full sentences,
reasons, files) stays available as details.

Algorithm: group by ``code`` (keeping every recommendation of the group), take the highest severity of
the group, order groups by severity, then by how much they concern (number of chips or files), then by
the engine's own order; build each chip from the raw params with the template ``rec.<code>.chip``
(``what: how much``), the most pressing first.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from searchingtih.core.advisor.recommendation import Recommendation

Translate = Callable[..., str]

#: Chips shown before "+N".
MAX_CHIPS = 8
#: Codes whose chips are sorted by a param, most pressing first: (param, descending).
CHIP_ORDER: dict[str, tuple[str, bool]] = {"low_eval_support": ("split_count", False), "add_class_samples": ("add", True)}

#: Codes whose chip is only a name (which may itself contain ``": "``), without an amount.
NAMES_ONLY = frozenset({"class_missing_in_train", "class_missing_in_eval", "rule_failed"})


@dataclass(frozen=True)
class Chip:
    """A short fact: what (class, split; may be empty) and how much (may be empty)."""

    label: str
    value: str


@dataclass(frozen=True)
class DigestEntry:
    """All recommendations of one kind.

    Attributes:
        code: Recommendation code.
        severity: Highest severity in the group (``error`` / ``warning`` / ``info``).
        title: What was found, in a few words.
        action: What to do, in a few words.
        chips: The first :data:`MAX_CHIPS` facts.
        more_chips: Facts not shown.
        items: The recommendations, in engine order.
        indexes: Their positions in the original list.
    """

    code: str
    severity: str
    title: str
    action: str
    chips: tuple[Chip, ...]
    more_chips: int
    items: tuple[Recommendation, ...] = field(repr=False)
    indexes: tuple[int, ...]


def _chips(code: str, items: Sequence[Recommendation], t: Translate) -> list[Chip]:
    if code in CHIP_ORDER:
        param, descending = CHIP_ORDER[code]
        items = sorted(items, key=lambda rec: rec.params[param], reverse=descending)
    if code == "unused_classes":                  # one recommendation naming all of them
        return [Chip("", str(name)) for rec in items for name in rec.params["names"]]
    chips = []
    for rec in items:
        text = t(f"rec.{code}.chip", **rec.params)
        label, _, value = ("", "", text) if code in NAMES_ONLY else text.rpartition(": ")
        if label or value:                        # an empty template: the title says it all
            chips.append(Chip(label, value))
    return chips


def digest(recommendations: Sequence[Recommendation], t: Translate) -> list[DigestEntry]:
    """Group ``recommendations`` by kind, most important first (see the module description)."""
    groups: dict[str, list[tuple[int, Recommendation]]] = {}
    for index, rec in enumerate(recommendations):
        groups.setdefault(rec.code, []).append((index, rec))
    entries = []
    for code, members in groups.items():
        items = tuple(rec for _, rec in members)
        chips = _chips(code, items, t)
        top = max(items, key=lambda rec: rec.severity.rank)
        entries.append((
            (-top.severity.rank, -max(len(items), sum(rec.n_files for rec in items)), members[0][0]),
            DigestEntry(code, top.severity.value, t(f"rec.{code}.short"), t(f"rec.{code}.do", **items[0].params),
                        tuple(chips[:MAX_CHIPS]), max(0, len(chips) - MAX_CHIPS), items,
                        tuple(index for index, _ in members))))
    return [entry for _, entry in sorted(entries, key=lambda pair: pair[0])]


def shared(texts: Sequence[str]) -> str | None:
    """The common text if all ``texts`` are equal, else ``None`` (then each belongs to its own item)."""
    return texts[0] if texts and len(set(texts)) == 1 else None
