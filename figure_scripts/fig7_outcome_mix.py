"""fig7_outcome_mix.py -- restructured-paper Figure: horizontal 100%
stacked bars, outcome mix (favorite win / draw / underdog win) among close
games (|delta Elo| <= 100, equal ratings dropped), classical/rapid x
Chess960/standard. Reads data/results/figures/fig7_outcome_mix.csv
(written by pipeline.analysis.near_equals_outcome_mix) -- no new
computation.

Run:  PYTHONPATH=. .venv-pipeline/bin/python figure_scripts/fig7_outcome_mix.py
"""
from __future__ import annotations

import pandas as pd

from pipeline.config import RESULTS_DIR
from pipeline.figures.figures_restructured import outcome_mix_bars

FIGURES_DIR = RESULTS_DIR / "figures"


def main() -> None:
    df = pd.read_csv(FIGURES_DIR / "fig7_outcome_mix.csv")
    outcome_mix_bars(df, FIGURES_DIR / "fig7_outcome_mix.png")


if __name__ == "__main__":
    main()
