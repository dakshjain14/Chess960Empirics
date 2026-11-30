"""fig_volatility.py -- paper figure: variance of the game result in
standard chess and in Chess960, by rating gap, classical and rapid.

For each rating-gap bin, plots Var(S) of the favourite's score (S in
{0, 0.5, 1}) for standard chess and Chess960 side by side, each with its
95% two-way player-cluster bootstrap interval, joined by a thin grey line.
The label above each pair is the relative increase in variance, Chess960 over
standard, in percent; a star marks pairs whose ratio interval excludes 1. Under each bin is
the number of standard / Chess960 games. Reads
data/results/outcome_volatility.csv (written by
pipeline.analysis.volatility.outcome_volatility) -- no new computation.

Run:  PYTHONPATH=. .venv-pipeline/bin/python figure_scripts/fig_volatility.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from pipeline.config import CORPUS_COLORS, RESULTS_DIR
from pipeline.figures.figures_restructured import save_png_and_pdf

FIGURES_DIR = RESULTS_DIR / "figures"
GAP_BINS = ("0-100", "101-250", "251+")
GAP_LABELS = ("0–100", "101–250", "251+")
PANELS = (("classical", "Classical"), ("rapid", "Rapid"))
SERIES = (("standard", "Standard", -0.13), ("chess960", "Chess960", 0.13))  # (csv prefix, label, x offset)
COLORS = {"standard": CORPUS_COLORS["standard"], "chess960": CORPUS_COLORS["freestyle"]}
Y_MAX = 0.27


def main() -> None:
    df = pd.read_csv(RESULTS_DIR / "outcome_volatility.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), sharey=True)
    for ax, (fmt, title) in zip(axes, PANELS):
        sub = df[df["format"] == fmt].set_index("gap_bin").loc[list(GAP_BINS)]
        for x, (_, row) in enumerate(sub.iterrows()):
            ax.plot([x + SERIES[0][2], x + SERIES[1][2]], [row["standard_var"], row["chess960_var"]],
                    color="#9A9A9A", linewidth=0.9, zorder=2)
            top = 0.0
            for key, _, dx in SERIES:
                lo, hi = row[f"{key}_var_ci_lower"], row[f"{key}_var_ci_upper"]
                ax.plot([x + dx, x + dx], [lo, hi], color=COLORS[key], linewidth=1.6, solid_capstyle="round", zorder=3)
                ax.plot(x + dx, row[f"{key}_var"], marker="o", markersize=7, color=COLORS[key],
                        markeredgecolor="white", markeredgewidth=0.8, zorder=4)
                top = max(top, hi)
            pct = (row["ratio_chess960_over_standard"] - 1) * 100
            star = "*" if row["ratio_ci_lower"] > 1 else ""
            ax.text(x, top + 0.011, f"{pct:+.0f}%{star}", ha="center", va="bottom", fontsize=9, color="#222222")
        ax.set_xticks(range(len(GAP_BINS)))
        ax.set_xticklabels([f"{lab}\n{int(r['standard_n']):,} / {int(r['chess960_n']):,}"
                            for lab, (_, r) in zip(GAP_LABELS, sub.iterrows())], fontsize=8)
        ax.set_xlim(-0.5, len(GAP_BINS) - 0.5)
        ax.set_ylim(0, Y_MAX)
        ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Rating gap between the players (Elo)\nand number of games (standard / Chess960)", fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=8.5)
    axes[0].set_ylabel("Variance of the game result", fontsize=9)
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=7, color=COLORS[key], label=label)
               for key, label, _ in SERIES]
    axes[1].legend(handles=handles, loc="upper right", frameon=False, fontsize=8.5, handletextpad=0.2,
                   borderaxespad=0.1, ncol=2, columnspacing=1.0)
    fig.tight_layout()
    save_png_and_pdf(fig, FIGURES_DIR / "fig_volatility.png")


if __name__ == "__main__":
    main()
