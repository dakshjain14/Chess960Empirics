"""fig9_sim_draws_hist.py -- restructured-paper Figure: draws-per-event
distribution, Weissenhaus field, rapid primary model. Step histograms
(Chess960 vs. standard) with each mean marked. Reads
data/results/simulation/draws_per_event_distribution_weissenhaus_rr_rapid.csv
(written by pipeline.simulation.seed_outcomes) -- no new computation.
Paris: CSV only (already written by seed_outcomes.py), no figure, per the
task.

Run:  PYTHONPATH=. .venv-pipeline/bin/python figure_scripts/fig9_sim_draws_hist.py
"""
from __future__ import annotations

import pandas as pd

from pipeline.config import RESULTS_DIR
from pipeline.figures.figures_restructured import draws_per_event_histogram

SIM_DIR = RESULTS_DIR / "simulation"
FIGURES_DIR = RESULTS_DIR / "figures"


def main() -> None:
    df = pd.read_csv(SIM_DIR / "draws_per_event_distribution_weissenhaus_rr_rapid.csv")
    df.to_csv(FIGURES_DIR / "fig9_sim_draws_hist.csv", index=False)
    draws_per_event_histogram(df["draws_chess960"].to_numpy(), df["draws_standard"].to_numpy(),
                               FIGURES_DIR / "fig9_sim_draws_hist.png")


if __name__ == "__main__":
    main()
