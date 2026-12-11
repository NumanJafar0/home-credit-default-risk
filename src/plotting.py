"""Shared chart style so every figure in the report reads as one system."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from . import config

# Categorical slots in fixed order (colour-blind-safe sequence); never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
REPAID, DEFAULTED = SERIES[0], SERIES[1]          # TARGET = 0 / TARGET = 1, used consistently
NEUTRAL = "#9c9c9c"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SEQUENTIAL = "Blues"
DIVERGING = "RdBu_r"   # blue <-> red with neutral midpoint, for correlations


def set_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "font.family": "DejaVu Sans",
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def save(fig, name: str) -> None:
    """Save a figure to reports/figures/<name>.png."""
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"{name}.png")


def thousands(x, _pos=None) -> str:
    return f"{x:,.0f}"
