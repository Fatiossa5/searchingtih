"""Chart colors for light (report) and dark (GUI) surfaces.

Values are the validated reference palette of the project's data-viz method (categorical order
is a CVD-safety mechanism — never reorder or cycle it). The GUI accent (cyan, from the UI
reference) is used only for single-series charts, where identity is given by the title.
"""

from __future__ import annotations

from dataclasses import dataclass

CATEGORICAL_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
CATEGORICAL_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
#: Sequential blue ramp (light → dark), steps 100…700.
SEQUENTIAL_BLUE = ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
                   "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}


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


LIGHT = ChartTheme("light", "#ffffff", "#f9f9f9", "#191919", "#666666", "#e7e7e7", "#c2c2c2",
                   CATEGORICAL_LIGHT, "#1f9fb8", SEQUENTIAL_BLUE)
DARK = ChartTheme("dark", "#191919", "#0b0b0b", "#efefef", "#9c9c9c", "#303030", "#474747",
                  CATEGORICAL_DARK, "#3bc4db", SEQUENTIAL_BLUE[::-1])
