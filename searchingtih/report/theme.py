"""Chart colors for light and dark surfaces, and the CSS variables of the HTML reports.

Values are the validated reference palette of the project's data-viz method (categorical order
is a CVD-safety mechanism — never reorder or cycle it). The accent (teal, docs/ARAYUZ.md) is used only for single-series charts, where identity is given by the title.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CATEGORICAL_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
CATEGORICAL_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
#: Sequential blue ramp (light → dark), steps 100…700.
SEQUENTIAL_BLUE = ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
                   "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")


@dataclass(frozen=True)
class ChartTheme:
    """Surface, ink and series colors for one mode."""

    name: str
    surface: str
    page: str
    ink: str
    ink_secondary: str
    grid: str
    axis: str
    categorical: tuple[str, ...]
    accent: str
    sequential: tuple[str, ...]

    def split_color(self, split: str | int) -> str:
        """Fixed color per split (train, valid, test → first three slots), whatever splits exist."""
        index = split if isinstance(split, int) else ("train", "valid", "test").index(split)
        return self.categorical[index]


LIGHT = ChartTheme("light", "#ffffff", "#e9f2f1", "#12302f", "#5d7977", "#d3e3e1", "#a9c3c0",
                   CATEGORICAL_LIGHT, "#0e9488", SEQUENTIAL_BLUE)
DARK = ChartTheme("dark", "#132726", "#0b1817", "#e4f3f0", "#8ba9a5", "#1f3a38", "#3d5f5b",
                  CATEGORICAL_DARK, "#16a89b", SEQUENTIAL_BLUE[::-1])


# ----------------------------------------------------------------------------- HTML reports
#: Page variables of the reports (docs/ARAYUZ.md, section 1C): the dark theme only changes these values.
#: Added to that list: ``axis``, ``on`` (icon on the highlight), ``info`` and ``warn``.
_PAGE_LIGHT = {"bg": "#e9f2f1", "ink": "#12302f", "mut": "#5d7977", "line": "#d3e3e1", "card": "#ffffff",
               "tint": "#e1f4f1", "soft": "#f7fbfa", "track": "#e6efee", "teal": "#0e9488", "teal2": "#0b766d",
               "amber": "#e08a1e", "axis": "#a9c3c0", "on": "#ffffff", "info": "#1f62d0", "warn": "#8a5a00"}
_PAGE_DARK = {"bg": "#0b1817", "ink": "#e4f3f0", "mut": "#8ba9a5", "line": "#1f3a38", "card": "#132726",
              "tint": "#183634", "soft": "#0f2120", "track": "#21403d", "teal": "#16a89b", "teal2": "#4fd8c8",
              "amber": "#f0a03a", "axis": "#3d5f5b", "on": "#04211e", "info": "#6aabf1", "warn": "#f0a03a"}


def _variables(page: dict[str, str], charts: ChartTheme) -> dict[str, str]:
    return {**page, **{f"c{i}": color for i, color in enumerate(charts.categorical)},
            **{f"s{i}": color for i, color in enumerate(charts.sequential)}}


#: CSS variable name → color, per theme.
CSS_LIGHT, CSS_DARK = _variables(_PAGE_LIGHT, LIGHT), _variables(_PAGE_DARK, DARK)


def _token(index: int) -> str:
    """A placeholder color no real palette uses; one per CSS variable."""
    return f"#fe{index:02x}01"


_TOKENS = {name: _token(index) for index, name in enumerate(CSS_LIGHT)}
#: Theme for report charts: every color is a placeholder that :func:`use_variables` turns into its variable.
VARIABLES = ChartTheme("light", _TOKENS["card"], _TOKENS["bg"], _TOKENS["ink"], _TOKENS["mut"], _TOKENS["line"],
                       _TOKENS["axis"], tuple(_TOKENS[f"c{i}"] for i in range(len(CATEGORICAL_LIGHT))),
                       _TOKENS["teal"], tuple(_TOKENS[f"s{i}"] for i in range(len(SEQUENTIAL_BLUE))))
_NAME_OF = {token: name for name, token in _TOKENS.items()}
_ANY_TOKEN = re.compile("|".join(_NAME_OF))
_TAG = re.compile(r"<[^>]*>")


def use_variables(svg: str) -> str:
    """Replace the placeholder colors of a chart drawn with :data:`VARIABLES` by ``var(--…)``."""
    def replace(tag: re.Match[str]) -> str:
        return _ANY_TOKEN.sub(lambda match: f"var(--{_NAME_OF[match.group()]})", tag.group())
    return _TAG.sub(replace, svg)                  # inside tags only: a class may be named like a color


def theme_css() -> str:
    """``:root`` and dark-theme variable blocks of the reports."""
    def block(values: dict[str, str]) -> str:
        return ";".join(f"--{name}:{color}" for name, color in values.items())
    return f":root{{{block(CSS_LIGHT)}}}\nhtml[data-theme=dark]{{color-scheme:dark;{block(CSS_DARK)}}}"
