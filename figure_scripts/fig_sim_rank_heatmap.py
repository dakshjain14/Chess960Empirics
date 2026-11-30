"""fig_sim_rank_heatmap.py -- paper figure: how Chess960 changes each
player's chance of finishing in each place of the simulated Weissenhaus
2025 rapid round-robin. One row per player (highest-rated first), one
column per final place; each cell is the Chess960 minus standard difference
in the probability of that place, in percentage points. Vermillion: likelier
under Chess960; blue: likelier under standard chess (the paper's two format
colours). Differences within two Monte Carlo standard errors are printed
in grey. Reads data/results/simulation/rank_distribution_weissenhaus_rr_
rapid.csv (written by pipeline.simulation.rank_distribution) -- no new
computation.

Run:  PYTHONPATH=. .venv-pipeline/bin/python figure_scripts/fig_sim_rank_heatmap.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from pipeline.config import CORPUS_COLORS, RESULTS_DIR
from pipeline.figures.figures_restructured import save_png_and_pdf

SIM_DIR = RESULTS_DIR / "simulation"
FIGURES_DIR = RESULTS_DIR / "figures"
ORDINALS = ("1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "10th")


def _surname(name: str) -> str:
    return name.split(",")[0].strip() if "," in name else name.strip()


def main() -> None:
    df = pd.read_csv(SIM_DIR / "rank_distribution_weissenhaus_rr_rapid.csv")
    place_cols = [c for c in df.columns if c.startswith("place_")]
    c960 = df[df.corpus == "freestyle"].sort_values("seed").reset_index(drop=True)
    std = df[df.corpus == "standard"].sort_values("seed").reset_index(drop=True)
    p1, p0 = c960[place_cols].to_numpy(), std[place_cols].to_numpy()
    diff = (p1 - p0) * 100.0
    # Monte Carlo standard error of each difference (independent simulations per format)
    se = np.sqrt(p1 * (1 - p1) / c960["n_sims"].to_numpy()[:, None] + p0 * (1 - p0) / std["n_sims"].to_numpy()[:, None]) * 100.0
    beyond_noise = np.abs(diff) > 2 * se
    out = c960[["seed", "player_name", "rating"]].copy()
    for j, c in enumerate(place_cols):
        out[f"diff_pp_{c}"] = diff[:, j]
        out[f"se_pp_{c}"] = se[:, j]
    out.to_csv(FIGURES_DIR / "fig_sim_rank_heatmap.csv", index=False)

    n = len(c960)
    limit = float(np.ceil(np.abs(diff).max()))
    cmap = LinearSegmentedColormap.from_list("format_diverging", [CORPUS_COLORS["standard"], "#FFFFFF", CORPUS_COLORS["freestyle"]])
    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    im = ax.imshow(diff, cmap=cmap, norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit), aspect="auto", alpha=0.85)
    for i in range(n):
        for j in range(len(place_cols)):
            ax.text(j, i, f"{diff[i, j]:+.1f}".replace("-", "−"), ha="center", va="center", fontsize=7.5,
                    color="#1A1A1A" if beyond_noise[i, j] else "#9A9A9A",
                    fontweight="bold" if beyond_noise[i, j] else "normal")
    ax.set_xticks(range(len(place_cols)))
    ax.set_xticklabels(ORDINALS[:len(place_cols)], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Final place", fontsize=9, labelpad=6)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{_surname(r.player_name)} ({int(r.rating)})" for r in c960.itertuples()], fontsize=8.5)
    ax.set_xticks(np.arange(-0.5, len(place_cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Chess960 − standard (percentage points)", fontsize=8)
    cbar.ax.tick_params(labelsize=7.5, length=0)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    save_png_and_pdf(fig, FIGURES_DIR / "fig_sim_rank_heatmap.png")


if __name__ == "__main__":
    main()
