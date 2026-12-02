"""Static report figures (matplotlib) with a consistent, colour-blind-validated style.

Colour rules:

* Each class keeps one fixed categorical colour in every figure (colour follows the entity).
* Tiers are states, so they use the status palette and are always named in a legend.
* Magnitudes (heatmaps) use a single-hue sequential ramp.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"

#: Fixed class -> colour (categorical slots 1-6 of the validated palette, in order).
CLASS_COLORS: Dict[str, str] = {
    "car": "#257de0",
    "two_wheeler": "#f47230",
    "auto": "#00b894",
    "bus": "#f2a600",
    "truck": "#ee7fac",
    "plate": "#008a17",
    "none": "#9c9c9c",
}
#: Tier -> status colour (always shown with a text label).
TIER_COLORS: Dict[str, str] = {
    "accept": "#0aac23",
    "review": "#fbb315",
    "reject": "#dc3c3d",
    "dropped": "#9c9c9c",
    "fix": "#f18a59",
}
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"]
)


def apply_style() -> None:
    """Set recessive axes, hairline grid and readable type for every figure."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def stacked_barh(
    table: pd.DataFrame,
    colors: Dict[str, str],
    title: str,
    xlabel: str,
    path: Path,
    normalize: bool = False,
) -> Path:
    """Horizontal stacked bars: one bar per row, one segment per column, with a 2px gap.

    Args:
        table: Counts; rows are bars, columns are segments (totals rows/cols must be removed).
        colors: Column name -> colour.
        title: Figure title.
        xlabel: X-axis label.
        path: Output PNG path.
        normalize: Show shares (%) instead of counts; totals are printed at the bar end.
    """
    data = table.div(table.sum(axis=1), axis=0) * 100 if normalize else table
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(data) + 1.4))
    left = np.zeros(len(data))
    for col in data.columns:
        vals = data[col].to_numpy(dtype=float)
        ax.barh(
            data.index.astype(str),
            vals,
            left=left,
            height=0.6,
            color=colors.get(col),
            edgecolor="white",
            linewidth=2,
            label=str(col),
        )
        left += vals
    totals = table.sum(axis=1)
    for y, (end, tot) in enumerate(zip(left, totals)):
        ax.text(
            end + (1 if normalize else max(left) * 0.01),
            y,
            f"n={int(tot)}",
            va="center",
            color=INK_2,
            fontsize=9,
        )
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    if normalize:
        ax.set_xlim(0, 112)
    ax.legend(
        ncol=len(data.columns), loc="upper left", bbox_to_anchor=(0, -0.12 - 0.6 / (len(data) + 2))
    )
    return _save(fig, path)


def hist_by_group(
    values: Dict[str, Sequence[float]],
    colors: Dict[str, str],
    title: str,
    xlabel: str,
    path: Path,
    bins: int = 40,
    log_x: bool = False,
    vline: Optional[float] = None,
    vline_label: str = "",
) -> Path:
    """Overlaid step histograms (2px lines, never filled overlaps), one per group."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    all_vals = np.concatenate([np.asarray(v, float) for v in values.values() if len(v)])
    if log_x:
        edges = np.logspace(np.log10(max(all_vals.min(), 1e-6)), np.log10(all_vals.max()), bins)
        ax.set_xscale("log")
    else:
        edges = np.linspace(all_vals.min(), all_vals.max(), bins)
    for name, vals in values.items():
        if len(vals):
            ax.hist(
                vals,
                bins=edges,
                histtype="step",
                linewidth=2,
                color=colors.get(name),
                label=f"{name} (n={len(vals)})",
            )
    if vline is not None:
        ax.axvline(vline, color=INK_2, linestyle="--", linewidth=1)
        ax.text(
            vline, ax.get_ylim()[1] * 0.95, f" {vline_label}", color=INK_2, va="top", fontsize=9
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("boxes")
    ax.set_title(title)
    ax.legend(loc="upper right")
    return _save(fig, path)


def boxplot_by_class(
    objects: pd.DataFrame, column: str, title: str, ylabel: str, path: Path, log_y: bool = True
) -> Path:
    """Box plot of a per-object measure for each class present."""
    classes = [c for c in CLASS_COLORS if c in set(objects["class"])]
    data = [objects.loc[objects["class"] == c, column].dropna() for c in classes]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bp = ax.boxplot(
        data,
        labels=[f"{c}\n(n={len(d)})" for c, d in zip(classes, data)],
        patch_artist=True,
        widths=0.5,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 2},
    )
    for patch, cls in zip(bp["boxes"], classes):
        patch.set_facecolor(CLASS_COLORS[cls])
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    if log_y:
        ax.set_yscale("log")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return _save(fig, path)


def bar_series(
    series: pd.Series,
    color: str,
    title: str,
    xlabel: str,
    ylabel: str,
    path: Path,
    label_bars: bool = True,
) -> Path:
    """Single-series vertical bar chart (no legend; the title names the series)."""
    fig, ax = plt.subplots(figsize=(max(6, 0.32 * len(series) + 2), 3.6))
    xs = series.index.astype(str)
    bars = ax.bar(xs, series.to_numpy(), color=color, width=0.7, edgecolor="white", linewidth=2)
    if label_bars and len(series) <= 12:
        ax.bar_label(bars, padding=2, color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return _save(fig, path)


def position_heatmap(objects: pd.DataFrame, cls: str, title: str, path: Path) -> Path:
    """2-D histogram of normalised box centres for one class (sequential single hue)."""
    df = objects[objects["class"] == cls]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    h = ax.hist2d(df["cx"], df["cy"], bins=24, range=[[0, 1], [0, 1]], cmap=SEQUENTIAL)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x (fraction of image width)")
    ax.set_ylabel("y (fraction of image height)")
    ax.set_title(title)
    fig.colorbar(h[3], ax=ax, label="boxes", shrink=0.85)
    return _save(fig, path)
