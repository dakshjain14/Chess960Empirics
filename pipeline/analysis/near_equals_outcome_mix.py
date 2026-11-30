"""Outcome mix (favourite win / draw / underdog win) among close games
(|delta Elo| <= 100), equal-rated games dropped (undefined
favourite/underdog), Chess960 vs. standard, classical and rapid. Reuses
c5_bin_table.py's get_c34/prep (same close-game sample construction C4/C5
use) restricted to the <=100 gap bin.

Writes data/results/figures/fig7_outcome_mix.csv, and prints the resulting
draw rates next to the tournament simulator's own close-game draw rates
(outcome_model_sanity_check.csv's actual_draw_rate_table5 column, from
pipeline.simulation.run_simulation) as a consistency check.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.near_equals_outcome_mix
"""
from __future__ import annotations

import pandas as pd

from pipeline.analysis.c5_bin_table import get_c34, prep
from pipeline.config import FORMATS, RESULTS_DIR

FIGURES_RESULTS_DIR = RESULTS_DIR / "figures"
GAP_MAX = 100.0


def main() -> pd.DataFrame:
    FIGURES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for fmt in FORMATS:
        for corpus in ("freestyle", "standard"):
            raw = get_c34(corpus, fmt)
            we = pd.to_numeric(raw["white_elo"], errors="coerce")
            be = pd.to_numeric(raw["black_elo"], errors="coerce")
            n_total_valid = int((we.notna() & be.notna()).sum())
            n_equal = int((we.notna() & be.notna() & (we == be)).sum())

            work = prep(raw)
            close = work[work["_gap"] <= GAP_MAX]
            n = len(close)
            draw_pct = float(close["_draw"].mean()) * 100
            underdog_win_pct = float((close["_lower_won"] & ~close["_draw"]).mean()) * 100
            favourite_win_pct = 100.0 - draw_pct - underdog_win_pct
            rows.append({
                "format": fmt, "corpus": corpus, "n": n,
                "n_equal_rated_dropped_from_full_sample": n_equal, "n_total_valid_result_games": n_total_valid,
                "favourite_win_pct": favourite_win_pct, "draw_pct": draw_pct, "underdog_win_pct": underdog_win_pct,
            })
    out = pd.DataFrame(rows)
    path = FIGURES_RESULTS_DIR / "fig7_outcome_mix.csv"
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))
    print(f"\n-> wrote {path}")

    try:
        sanity = pd.read_csv(RESULTS_DIR / "simulation" / "outcome_model_sanity_check.csv")
        print("\n=== Simulator's close-game draw rates (outcome_model_sanity_check.csv), for comparison ===")
        print(sanity[["format", "corpus", "n_close_games", "actual_draw_rate_table5"]].to_string(index=False))
    except FileNotFoundError:
        print("\n(outcome_model_sanity_check.csv not found -- skipping comparison print)")

    return out


if __name__ == "__main__":
    main()
