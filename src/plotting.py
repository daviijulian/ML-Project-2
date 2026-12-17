"""One look for every active learning figure, so a strategy keeps its colour across the report.

Colour = strategy (colour-blind-safe Okabe-Ito palette), solid = with revotes,
dashed = new segments only, circles = 2 votes per pick (soft labels).
"""
from pathlib import Path

import numpy as np

STRATEGY_COLORS = {"random": "#777777", "entropy": "#0072B2", "least_confidence": "#E69F00",
                   "lmu": "#D55E00", "badge": "#009E73"}
FIGURE_DIR = Path("results/figures")


def mean_curve(runs, column, votes, seeds="seed"):
    """Mean and std over seeds of one column at the given vote counts.

    Every run is interpolated between its rounds; NaN where a run has not
    started yet or has already stopped.
    """
    values = [np.interp(votes, run["votes_used"], run[column], left=np.nan, right=np.nan)
              for _, run in runs.groupby(seeds)]
    return np.mean(values, axis=0), np.std(values, axis=0, ddof=1)


def plot_curve(ax, runs, column, strategy, allow_revote, label, xmax, soft=False, band=True, scale=100):
    """Draw one strategy's mean learning curve, with a band of +- 1 std over seeds."""
    votes = np.linspace(runs.groupby("seed")["votes_used"].min().max(),
                        min(xmax, runs.groupby("seed")["votes_used"].max().min()), 300)
    mean, std = mean_curve(runs, column, votes)
    color = STRATEGY_COLORS[strategy]
    ax.plot(votes, mean * scale, color=color, linestyle="-" if allow_revote else "--", linewidth=1.8, label=label,
            marker="o" if soft else None, markevery=30, markersize=4.5)
    if band:
        ax.fill_between(votes, (mean - std) * scale, (mean + std) * scale, color=color, alpha=0.12, linewidth=0)


def clean_axes(ax):
    """Light grid behind the data, no top and right border."""
    ax.grid(color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save_figure(fig, name):
    """Save a figure as PDF for the report."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{name}.pdf", bbox_inches="tight")
