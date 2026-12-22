"""Chart builders shared by the HTML report and the GUI.

Every function returns a :class:`matplotlib.figure.Figure` built with the object-oriented API
(no ``pyplot`` global state), so the same figure can be saved as SVG for the report or embedded
in a Qt canvas. Labels come from the caller's translator; nothing is hard-coded.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from searchingtih.report.theme import LIGHT, ChartTheme

if TYPE_CHECKING:            # matplotlib is loaded when the first chart is drawn: the window opens faster
    from matplotlib.figure import Figure

#: ``t(key, **params) -> str`` translator function.
Translate = Callable[..., str]
#: Bar charts show at most this many classes; the rest are summed into "other".
MAX_BARS = 25
#: Co-occurrence heatmaps show at most this many classes.
MAX_MATRIX = 20
#: Scatter plots draw at most this many points (keeps SVG small and the canvas fast).
MAX_POINTS = 4000
#: Class names longer than this are shortened in charts (full names are in the tables).
MAX_LABEL = 28


def label(text: object) -> str:
    """Chart-safe user text: middle-elided and with '$' escaped (never parsed as mathtext).

    Eliding in the middle keeps both the prefix and the distinguishing suffix of long names
    such as ``very_long_class_name_number_17``.
    """
    value = str(text)
    if len(value) > MAX_LABEL:
        head = (MAX_LABEL - 1) // 2
        value = value[:head] + "…" + value[-(MAX_LABEL - 1 - head):]
    return value.replace("$", r"\$")


def _new_figure(theme: ChartTheme, figsize: tuple[float, float]) -> Figure:
    """An empty figure in the theme's colors with the layout engine every chart uses."""
    from matplotlib.figure import Figure  # noqa: PLC0415 - loaded with the first chart

    return Figure(figsize=figsize, dpi=100, facecolor=theme.surface, layout="constrained")


def _cells(ax, values: np.ndarray, theme: ChartTheme, extent: tuple[float, float, float, float],
           vmin: float | None = None, vmax: float | None = None) -> Any:
    """Draw a heat map as one shape per color step (NaN cells stay empty); returns the mappable for a color bar.

    Unlike an embedded picture, every cell keeps an exact theme color, so a report can switch themes.
    ``extent``: left, right, bottom, top of the grid (row 0 at the top).
    """
    from matplotlib.cm import ScalarMappable  # noqa: PLC0415 - loaded with the first chart
    from matplotlib.colors import ListedColormap, Normalize  # noqa: PLC0415
    from matplotlib.patches import PathPatch  # noqa: PLC0415
    from matplotlib.path import Path  # noqa: PLC0415

    finite = values[np.isfinite(values)]
    low = float(finite.min()) if vmin is None and finite.size else (vmin or 0.0)
    high = float(finite.max()) if vmax is None and finite.size else (vmax or 0.0)
    steps = len(theme.sequential)
    span = high - low if high > low else 1.0
    level = np.where(np.isfinite(values), np.clip((np.nan_to_num(values) - low) / span * steps, 0, steps - 1), -1).astype(int)
    left, right, bottom, top = extent
    width, height = (right - left) / values.shape[1], (bottom - top) / values.shape[0]
    square = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)], dtype=float) * (width, height)
    codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
    for step, color in enumerate(theme.sequential):
        rows, columns = np.nonzero(level == step)
        if rows.size:
            corners = np.column_stack([left + columns * width, top + rows * height])
            path = Path((corners[:, None, :] + square[None]).reshape(-1, 2), codes * rows.size)
            ax.add_patch(PathPatch(path, facecolor=color, edgecolor=color, linewidth=0.3))
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
    ax.grid(False)
    return ScalarMappable(Normalize(low, low + span), ListedColormap(list(theme.sequential)))


def _color_bar(fig: Figure, ax, mappable: Any, text: str, theme: ChartTheme) -> None:
    """The scale beside a heat map."""
    bar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
    bar.ax.set_facecolor(theme.surface)
    bar.ax.tick_params(colors=theme.ink_secondary, labelsize=8, length=0)
    bar.outline.set_edgecolor(theme.axis)
    bar.set_label(text, color=theme.ink_secondary, fontsize=8.5)


def _plain_log_axis(axis) -> None:
    """Log-axis ticks as plain numbers (no mathtext powers)."""
    from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: PLC0415 - loaded with the first chart

    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def _figure(theme: ChartTheme, width: float = 7.0, height: float = 3.6) -> tuple[Figure, object]:
    fig = _new_figure(theme, figsize=(width, height))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_facecolor(theme.surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.axis)
    ax.tick_params(which="both", colors=theme.ink_secondary, labelsize=8.5, length=0)
    ax.grid(True, color=theme.grid, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(theme.ink_secondary)
    ax.yaxis.label.set_color(theme.ink_secondary)
    return fig, ax


def _legend(ax, theme: ChartTheme) -> None:
    """One-row legend above the plot area (never covers data)."""
    count = len(ax.get_legend_handles_labels()[0])
    if count == 0:      # nothing drawn (dataset without labels): matplotlib would warn on stderr
        return
    legend = ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.0, 1.0),
                       ncol=count, borderaxespad=0.2, handlelength=1.2, columnspacing=1.2)
    for text in legend.get_texts():
        text.set_color(theme.ink_secondary)


def _finish(fig: Figure) -> Figure:
    """Figures use the constrained layout engine, which re-fits labels whenever the canvas is resized."""
    return fig


def _top_rows(table: pd.DataFrame, value_column: str, limit: int, other_label: str) -> pd.DataFrame:
    """Largest ``limit`` rows by ``value_column``; the remainder summed into one 'other' row."""
    ordered = table.sort_values(value_column, ascending=False, kind="stable")
    if len(ordered) <= limit:
        return ordered
    head, rest = ordered.iloc[:limit - 1], ordered.iloc[limit - 1:]
    other = pd.DataFrame([rest.sum(numeric_only=True)], index=[f"{other_label} ({len(rest)})"])
    return pd.concat([head, other])


def class_distribution(class_boxes: pd.DataFrame, names: Sequence[str], splits: Sequence[str], t: Translate,
                       theme: ChartTheme = LIGHT) -> Figure:
    """Objects per class, one horizontal bar group per class and one series per split."""
    table = class_boxes[list(splits)].copy()
    table.index = [label(names[i]) if i < len(names) else str(i) for i in table.index]
    table["_total"] = table.sum(axis=1)
    table = _top_rows(table, "_total", MAX_BARS, t("report.other")).iloc[::-1]
    height = max(2.6, 0.32 * len(table) * max(1, len(splits)) ** 0.5 + 1.0)
    fig, ax = _figure(theme, 7.0, height)
    y = np.arange(len(table))
    bar = 0.8 / max(1, len(splits))
    for i, split in enumerate(splits):
        # First split on top of each group so the bar order matches the legend order.
        ax.barh(y + ((len(splits) - 1) / 2 - i) * bar, table[split].to_numpy(), height=bar * 0.9,
                color=theme.split_color(split), label=t(f"split.{split}"))
    ax.set_yticks(y, table.index, fontsize=8.5, color=theme.ink)
    # The summed 'other' row would dwarf the named classes: scale to them and print its total.
    other_rows = [i for i, name in enumerate(table.index) if str(name).startswith(t("report.other"))]
    named = table.drop(table.index[other_rows])[list(splits)] if other_rows else None
    if other_rows and named is not None and len(named) and named.to_numpy().max() > 0:
        limit = float(named.to_numpy().max()) * 1.15
        ax.set_xlim(0, limit)
        for i in other_rows:
            ax.text(limit * 0.99, y[i], f"→ {int(table.iloc[i][list(splits)].sum()):,}".replace(",", " "),
                    ha="right", va="center", fontsize=8, color=theme.ink_secondary)
    ax.set_xlabel(t("report.axis.objects"))
    ax.grid(axis="y", visible=False)
    if len(splits) > 1:
        _legend(ax, theme)
    return _finish(fig)


#: Donut charts show at most this many named classes (fixed categorical slots); the rest is "other".
MAX_SLICES = 7
#: Classes below this share (%) of all objects are folded into "other" in donut charts.
MIN_SLICE_PCT = 2.0


def class_donut(class_boxes: pd.DataFrame, names: Sequence[str], splits: Sequence[str], t: Translate,
                theme: ChartTheme = LIGHT, columns: int | None = None) -> Figure:
    """Class shares as one donut per split (same class → same color in every ring).

    The largest classes (at most ``MAX_SLICES``, each ≥ ``MIN_SLICE_PCT`` % of all objects) get
    the categorical slots in fixed order; every other class is summed into one gray "other" slice.
    ``columns``: donuts per row (default: all in one row); narrow canvases wrap them into rows.
    """
    table = class_boxes[list(splits)].astype(float)
    totals = table.sum(axis=1).sort_values(ascending=False, kind="stable")
    grand = float(totals.sum())
    keep = [int(c) for c, v in totals.items() if grand > 0 and 100.0 * v / grand >= MIN_SLICE_PCT][:MAX_SLICES]
    rest = [c for c in table.index if int(c) not in keep]
    labels = [label(names[c]) if c < len(names) else str(c) for c in keep]
    colors = list(theme.categorical[:len(keep)])
    if rest:
        labels.append(f"{t('report.other')} ({len(rest)})")
        colors.append(theme.axis)
    count = max(1, len(splits))
    cols = max(1, min(count, columns or count))
    rows = -(-count // cols)
    fig = _new_figure(theme, figsize=(max(3.4, 2.9 * cols), 0.9 + 3.0 * rows))
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    for ax in axes[len(splits):]:
        ax.set_visible(False)      # empty cells of the last row
    wedges = []
    for ax, split in zip(axes, splits):
        values = [float(table.at[c, split]) for c in keep] + ([float(table.loc[rest, split].sum())] if rest else [])
        total = sum(values)
        ax.set_facecolor(theme.surface)
        if total <= 0:
            ax.pie([1], colors=[theme.grid], radius=1.0, wedgeprops={"width": 0.36, "edgecolor": theme.surface})
        else:
            wedges, _, autotexts = ax.pie(
                values, colors=colors, startangle=90, counterclock=False, radius=1.0, pctdistance=0.82,
                autopct=lambda pct: f"{pct:.0f}%" if pct >= 6 else "",
                wedgeprops={"width": 0.36, "edgecolor": theme.surface, "linewidth": 2})
            for i, text in enumerate(autotexts):   # gray "other" slice: ink text; colored slices: surface text
                other = bool(rest) and i == len(autotexts) - 1
                text.set_color(theme.ink if other else (theme.surface if theme.name == "light" else theme.page))
                text.set_fontsize(7.5)
                text.set_fontweight("bold")
        ax.text(0, 0.1, f"{int(total):,}".replace(",", " "), ha="center", va="center", fontsize=12,
                fontweight="bold", color=theme.ink)
        ax.text(0, -0.18, t(f"split.{split}"), ha="center", va="center", fontsize=8, color=theme.ink_secondary)
        ax.set_aspect("equal")
    if wedges:
        legend = fig.legend(wedges, labels, loc="outside lower center", ncol=min(4, len(labels)), frameon=False,
                            fontsize=8, handlelength=1.0, columnspacing=1.2)
        for text in legend.get_texts():
            text.set_color(theme.ink_secondary)
    return _finish(fig)


def boxes_per_image(hist: pd.DataFrame, splits: Sequence[str], t: Translate, theme: ChartTheme = LIGHT) -> Figure:
    """Share of images (%) with N objects: grouped bars per count (discrete values), one series per split."""
    fig, ax = _figure(theme)
    present = [(i, s) for i, s in enumerate(splits) if s in hist.columns and hist[s].sum() > 0]
    x = hist.index.to_numpy()
    width = 0.8 / max(1, len(present))
    for k, (i, split) in enumerate(present):
        share = 100.0 * hist[split] / hist[split].sum()
        ax.bar(x + (k - (len(present) - 1) / 2) * width, share.to_numpy(), width=width * 0.92,
               color=theme.split_color(split), label=t(f"split.{split}"))
    ax.set_xlabel(t("report.axis.objects_per_image"))
    ax.set_ylabel(t("report.axis.images_pct"))
    if len(splits) > 1:
        _legend(ax, theme)
    return _finish(fig)


def center_heatmap(heatmap: np.ndarray, t: Translate, theme: ChartTheme = LIGHT, size: float = 3.6) -> Figure:
    """Box-center density on the image plane (row 0 = image top)."""
    fig = _new_figure(theme, figsize=(size + 0.8, size))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_facecolor(theme.surface)
    image = _cells(ax, np.asarray(heatmap, dtype=float), theme, (0.0, 1.0, 1.0, 0.0))
    ax.set_xticks([0, 0.5, 1]), ax.set_yticks([0, 0.5, 1])
    ax.tick_params(colors=theme.ink_secondary, labelsize=8, length=0)
    for spine in ax.spines.values():
        spine.set_color(theme.axis)
    _color_bar(fig, ax, image, t("report.axis.boxes"), theme)
    return _finish(fig)


def log_histogram(counts: np.ndarray, edges: np.ndarray, xlabel: str, t: Translate,
                  theme: ChartTheme = LIGHT, reference_lines: Sequence[float] = ()) -> Figure:
    """Single-series histogram on a log x-axis (areas, aspect ratios); optional reference lines."""
    fig, ax = _figure(theme, 7.0, 3.0)
    widths = np.diff(edges)
    ax.bar(edges[:-1], counts, width=widths, align="edge", color=theme.accent, edgecolor=theme.surface, linewidth=0.6)
    ax.set_xscale("log")
    _plain_log_axis(ax.xaxis)
    for value in reference_lines:
        ax.axvline(value, color=theme.ink_secondary, linewidth=1, linestyle="--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(t("report.axis.boxes"))
    return _finish(fig)


def linear_histogram(counts: np.ndarray, edges: np.ndarray, xlabel: str, t: Translate,
                     theme: ChartTheme = LIGHT) -> Figure:
    """Single-series histogram on a linear axis (normalized widths/heights)."""
    fig, ax = _figure(theme, 7.0, 2.8)
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=theme.accent,
           edgecolor=theme.surface, linewidth=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(t("report.axis.boxes"))
    return _finish(fig)


def size_buckets(buckets: pd.DataFrame, names: Sequence[str], t: Translate, theme: ChartTheme = LIGHT) -> Figure:
    """Small / medium / large share per class as 100 % stacked bars (ordinal blue steps)."""
    table = buckets.copy()
    table.index = [label(names[i]) if i < len(names) else str(i) for i in table.index]
    table = table.sort_values("n", ascending=False, kind="stable").head(MAX_BARS).iloc[::-1]
    fig, ax = _figure(theme, 7.0, max(2.4, 0.3 * len(table) + 1.0))
    y = np.arange(len(table))
    left = np.zeros(len(table))
    steps = (theme.sequential[3], theme.sequential[7], theme.sequential[11])
    for bucket, color in zip(("small", "medium", "large"), steps):
        values = table[f"{bucket}_pct"].to_numpy(dtype=float)
        ax.barh(y, values, left=left, height=0.7, color=color, edgecolor=theme.surface, linewidth=1.5,
                label=t(f"report.size.{bucket}"))
        left += values
    ax.set_yticks(y, table.index, fontsize=8.5, color=theme.ink)
    ax.set_xlim(0, 100)
    ax.set_xlabel(t("report.axis.boxes_pct"))
    ax.grid(axis="y", visible=False)
    _legend(ax, theme)
    return _finish(fig)


def cooccurrence(matrix: pd.DataFrame, names: Sequence[str], t: Translate, theme: ChartTheme = LIGHT) -> Figure:
    """Images containing both classes (most frequent classes only)."""
    order = np.argsort(-np.diag(matrix.to_numpy()), kind="stable")[:MAX_MATRIX]
    sub = matrix.iloc[order, order].astype(float)
    # The diagonal (images with the class) dwarfs the pairs; hide it so co-occurrence is visible.
    values = sub.to_numpy().copy()
    np.fill_diagonal(values, np.nan)
    sub = pd.DataFrame(values, index=sub.index, columns=sub.columns)
    labels = [label(names[i]) if i < len(names) else str(i) for i in sub.index]
    size = max(3.6, 0.32 * len(labels) + 1.8)
    fig = _new_figure(theme, figsize=(size + 0.8, size))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_facecolor(theme.surface)
    count = len(labels)
    image = _cells(ax, sub.to_numpy(), theme, (-0.5, count - 0.5, count - 0.5, -0.5))
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=7.5, color=theme.ink)
    ax.set_yticks(range(len(labels)), labels, fontsize=7.5, color=theme.ink)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _color_bar(fig, ax, image, t("report.axis.images"), theme)
    return _finish(fig)


def algorithm_bars(labels: Sequence[str], values: Sequence[float], xlabel: str, t: Translate,
                   theme: ChartTheme = LIGHT) -> Figure:
    """One horizontal bar per algorithm (findings or duration; one measure per chart)."""
    fig, ax = _figure(theme, 7.0, max(2.0, 0.38 * len(labels) + 0.9))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.6, color=theme.accent)
    for yi, value in zip(y, values):
        ax.text(value, yi, f"  {value:g}", va="center", fontsize=8, color=theme.ink_secondary)
    ax.set_yticks(y, [label(text) for text in labels], fontsize=8.5, color=theme.ink)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    return _finish(fig)


def embedding_scatter(points: pd.DataFrame, splits: Sequence[str], t: Translate, theme: ChartTheme = LIGHT) -> Figure:
    """2-D image map colored by split (three series at most: all-pairs-safe slots)."""
    fig, ax = _figure(theme, 6.0, 4.6)
    if len(points) > MAX_POINTS:
        points = points.sample(MAX_POINTS, random_state=0)
    for i, split in enumerate(splits):
        sub = points[points["split"] == split]
        if len(sub):
            ax.scatter(sub["x"], sub["y"], s=9, color=theme.split_color(split), alpha=0.75, linewidths=0,
                       label=t(f"split.{split}"))
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    _legend(ax, theme)
    return _finish(fig)


def anchors_scatter(anchors: pd.DataFrame, t: Translate, theme: ChartTheme = LIGHT) -> Figure:
    """K-Means anchor sizes (pixels at training scale); marker area ∝ share of boxes."""
    fig, ax = _figure(theme, 5.0, 4.0)
    sizes = 30 + 8 * anchors["share_pct"].to_numpy()
    ax.scatter(anchors["width_px"], anchors["height_px"], s=sizes, color=theme.accent,
               edgecolors=theme.surface, linewidths=2)
    ax.set_xlabel(t("report.axis.width_px"))
    ax.set_ylabel(t("report.axis.height_px"))
    return _finish(fig)


#: Datasets get the categorical slots in fixed order; never cycled (more are not drawn).
MAX_DATASETS = 8


def dataset_class_share(share: pd.DataFrame, t: Translate, theme: ChartTheme = LIGHT) -> Figure:
    """Class shares (%) per dataset: grouped horizontal bars, one series per dataset (≤ 8)."""
    keys = list(share.columns)[:MAX_DATASETS]
    table = share[keys].copy()
    table.index = [label(name) for name in table.index]
    table["_total"] = table.sum(axis=1)
    table = _top_rows(table, "_total", MAX_BARS, t("report.other")).iloc[::-1]
    fig, ax = _figure(theme, 7.0, max(2.6, 0.28 * len(table) * max(1, len(keys)) ** 0.5 + 1.0))
    y = np.arange(len(table))
    bar = 0.8 / max(1, len(keys))
    for i, key in enumerate(keys):
        ax.barh(y + ((len(keys) - 1) / 2 - i) * bar, table[key].to_numpy(), height=bar * 0.9,
                color=theme.categorical[i], label=label(key))
    ax.set_yticks(y, table.index, fontsize=8.5, color=theme.ink)
    ax.set_xlabel(t("report.axis.boxes_pct"))
    ax.grid(axis="y", visible=False)
    _legend(ax, theme)
    return fig


def divergence_matrix(divergence: pd.DataFrame, keys: Sequence[str], t: Translate, theme: ChartTheme = LIGHT) -> Figure:
    """Pairwise Jensen-Shannon distance between dataset class distributions (0 = identical)."""
    index = {k: i for i, k in enumerate(keys)}
    values = np.full((len(keys), len(keys)), np.nan)          # stays empty where nothing could be compared
    np.fill_diagonal(values, 0.0)
    for row in divergence.itertuples():
        values[index[row.a], index[row.b]] = values[index[row.b], index[row.a]] = row.js_distance
    top = max(0.3, float(np.nanmax(values)))
    size = max(3.2, 0.5 * len(keys) + 2.0)
    fig = _new_figure(theme, figsize=(size + 0.8, size))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_facecolor(theme.surface)
    image = _cells(ax, values, theme, (-0.5, len(keys) - 0.5, len(keys) - 0.5, -0.5), 0.0, top)
    labels = [label(k) for k in keys]
    ax.set_xticks(range(len(keys)), labels, rotation=45, ha="right", fontsize=8, color=theme.ink)
    ax.set_yticks(range(len(keys)), labels, fontsize=8, color=theme.ink)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(len(keys)):
        for j in range(len(keys)):
            if i != j and np.isfinite(values[i, j]):
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color=theme.surface if values[i, j] > 0.5 * top else theme.ink)
    _color_bar(fig, ax, image, label(t("report.col.js")), theme)
    return fig
