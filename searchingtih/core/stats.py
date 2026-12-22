"""Shared statistics for comparing two class-count distributions (splits or whole datasets)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Homogeneity:
    """Chi-square homogeneity test, Cramér's V and Jensen-Shannon distance of two count vectors.

    Attributes:
        chi2: Test statistic (no Yates correction).
        p_value: Probability of a difference at least this large by chance.
        dof: Degrees of freedom.
        cramers_v: Effect size (shrinks with unequal sample sizes; informational).
        js_distance: Jensen-Shannon distance, base 2 (0 identical, 1 disjoint).
        low_expected_frac: Share of cells with expected count < 5 (p unreliable above 0.2).
    """

    chi2: float
    p_value: float
    dof: int
    cramers_v: float
    js_distance: float
    low_expected_frac: float


def homogeneity(a: np.ndarray, b: np.ndarray) -> Homogeneity | None:
    """Compare two aligned count vectors (same categories in the same order).

    Categories absent from both are dropped. Returns ``None`` when the test is undefined
    (fewer than two categories or an empty side).
    """
    from scipy.spatial.distance import jensenshannon  # noqa: PLC0415 - loaded on first use, see core/preload.py
    from scipy.stats import chi2_contingency  # noqa: PLC0415 - loaded on first use, see core/preload.py

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = (a + b) > 0
    table = np.vstack([a[keep], b[keep]])
    if table.shape[1] < 2 or table[0].sum() == 0 or table[1].sum() == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chi2, p_value, dof, expected = chi2_contingency(table, correction=False)
    cramers_v = float(np.sqrt(chi2 / table.sum()))  # 2-row table: min(rows, cols) - 1 == 1
    js = float(jensenshannon(table[0] / table[0].sum(), table[1] / table[1].sum(), base=2))
    return Homogeneity(float(chi2), float(p_value), int(dof), cramers_v, js, float((expected < 5).mean()))


def shift_level(js: float, small: float, medium: float, large: float) -> str:
    """Band of a Jensen-Shannon distance: ``none`` | ``small`` | ``medium`` | ``large``."""
    if js >= large:
        return "large"
    if js >= medium:
        return "medium"
    return "small" if js >= small else "none"
