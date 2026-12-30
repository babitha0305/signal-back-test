"""Plots built only from files already in results/. Nothing is scored here."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID_LINE, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SIGNALS = ["momentum", "reversal", "trend"]


def _style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_axisbelow(True)


def equity(plt, out: Path):
    growth = (1 + pd.read_csv(out / "daily_returns_5bps.csv", index_col=0, parse_dates=True)).cumprod()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
    for ax, name in zip(axes, SIGNALS):
        ax.plot(growth["equal_weight_benchmark"], color=ORANGE, lw=1.6, label="Equal-weight ETFs (long-only, no costs)")
        ax.plot(growth[name], color=BLUE, lw=1.6, label="Signal (dollar-neutral, after 5 bps costs)")
        ax.axhline(1, color=AXIS, lw=1)
        ax.set_title(name.capitalize(), loc="left", color=INK, fontsize=11)
        ax.grid(axis="y", color=GRID_LINE, lw=0.8)
        _style(ax)
    axes[0].set_ylabel("Growth of 1", color=MUTED, fontsize=9)
    fig.suptitle("Frozen signals against the equal-weight benchmark, 2018 to 2026", x=0.01, ha="left", color=INK, fontsize=13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower left", ncol=2, frameon=False, fontsize=9, labelcolor=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out / "equity_curves.png", dpi=150)


def intervals(plt, out: Path):
    load = lambda label: json.loads((out / f"{label}.json").read_text())["results"]
    refit, cost, stocks = load("rolling_refit_A"), load("cost_sensitivity_B"), load("second_universe_C")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharex=True, sharey=True)
    for ax, name in zip(axes, SIGNALS):
        rows = [
            ("Frozen, 5 bps (main)", cost[name]["5"]),  # identical to test_results.json
            ("A: rolling re-fit", refit[name]),
            ("B: 0 bps", cost[name]["0"]),
            ("B: 10 bps", cost[name]["10"]),
            ("B: 20 bps", cost[name]["20"]),
            ("C: 20 US stocks", stocks[name]),
        ]
        for y, (_, row) in enumerate(rows):
            ax.plot(row["sharpe_ci_all_looks"], [y, y], color=BLUE, lw=1.2)
            ax.plot(row["sharpe_ci_bonferroni"], [y, y], color=BLUE, lw=4.5, alpha=0.45, solid_capstyle="butt")
            ax.plot(row["sharpe"], y, "o", color=BLUE, ms=8, mec="white", mew=1.5)
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks(range(len(rows)), [label for label, _ in rows])
        ax.set_title(name.capitalize(), loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Annualised Sharpe ratio", color=MUTED, fontsize=9)
        ax.grid(axis="x", color=GRID_LINE, lw=0.8)
        _style(ax)
    axes[0].invert_yaxis()
    fig.suptitle("Test-period Sharpe ratios: a signal passes only if its thin line is entirely above zero",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.text(0.01, 0.02, "Dot: Sharpe ratio. Thick bar: interval adjusted for 3 signals. "
             "Thin line: interval adjusted for all 21 signal intervals.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out / "sharpe_intervals.png", dpi=150)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path("results")
    equity(plt, out)
    intervals(plt, out)


if __name__ == "__main__":
    main()
