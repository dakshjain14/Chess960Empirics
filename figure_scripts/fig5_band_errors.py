"""fig5_band_errors.py -- restructured-paper Figure: 2x2 grid, rows = OTR
(%) and opening errors (CPL>=100 per 100 moves, moves 1-15), columns =
classical/rapid, x-axis = the paper's own rating bands, Chess960 vs.
standard. Reads data/results/figures/fig5_band_errors.csv (written by
pipeline.analysis.band_metrics). Also marks the two named players' own mean
OTR on the top row (fig5_band_errors_named_players.csv).

Run:  PYTHONPATH=. .venv-pipeline/bin/python figure_scripts/fig5_band_errors.py
"""
from __future__ import annotations

import pandas as pd

from pipeline.config import RESULTS_DIR
from pipeline.figures.figures_restructured import band_metric_grid_plot

FIGURES_DIR = RESULTS_DIR / "figures"


def _band_label(rating: float) -> str:
    if rating >= 2700:
        return "2700+"
    lo = int(rating // 100 * 100)
    return f"{lo}\u2013{lo + 99}"


def _named_player_rows() -> pd.DataFrame:
    """Each named player's mean OTR over all clock-complete games in a format
    (every time control pooled: OTR is unit-free), placed at the band of the
    player's mean rating in those games."""
    from pipeline.analysis.c9_time_per_move import build_phase_time_table
    from pipeline.analysis.named_players import TARGET_PLAYERS, build_player_table

    games = build_player_table(build_phase_time_table())
    rows = []
    for fide_id, name in TARGET_PLAYERS.items():
        pg = games[(games.fide_id == fide_id) & games["otr"].notna()]
        for (fmt, corpus), g in pg.groupby(["format", "corpus"]):
            rows.append({"player": name, "format": fmt, "corpus": corpus, "n_games": len(g),
                         "mean_rating": float(g["own_rating"].mean()),
                         "band": _band_label(float(g["own_rating"].mean())),
                         "otr_pct": float(g["otr"].mean()) * 100})
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_csv(FIGURES_DIR / "fig5_band_errors.csv")
    named = _named_player_rows()
    named.to_csv(FIGURES_DIR / "fig5_band_errors_named_players.csv", index=False)
    print(named.to_string())
    band_metric_grid_plot(df, FIGURES_DIR / "fig5_band_errors.png", named_players=named)


if __name__ == "__main__":
    main()
