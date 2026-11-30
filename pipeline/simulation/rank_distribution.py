"""Simulation extension: the full distribution of final places for every
player, with ties in points broken by the Weissenhaus 2025 regulations'
order -- (1) direct encounter among the tied players, (2) number of wins,
(3) Sonneborn-Berger score -- and any tie that survives all three broken at
random. Purely additive: reuses run_simulation.py's fit_all_models /
run_field_simulations unchanged (same fields, fits and seeded simulate()
call as seed_outcomes.py) and derives every number from the returned
per-game outcomes. The only new random draws are the last-resort tie
breakers, from a separate fixed-seed generator.

Writes data/results/simulation/rank_distribution_{field}_{tc}.csv: one row
per (corpus, seed/player) with n_sims and place_1 ... place_n, the share of
simulated events in which that player finishes in that place.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.simulation.rank_distribution [--from-tracked]
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.simulation.run_simulation import FIELDS, OUT_DIR, fit_all_models, run_field_simulations

TIEBREAK_SEED = 20250207  # last-resort random tie-break only


def final_places(outcomes: np.ndarray, colored_rounds: list[list[tuple[int, int]]], n: int,
                 seed: int = TIEBREAK_SEED) -> np.ndarray:
    """outcomes: (n_sims, n_games) result codes (0 = White win, 1 = draw,
    2 = Black win) in round-then-pair order, as tournament.simulate returns.
    Returns (n_sims, n) integer places, 0 = first.

    Order: points, then direct encounter (points scored against the players
    tied on the same total), then number of wins, then Sonneborn-Berger
    (sum over opponents of points scored against them times their final
    total), then a random draw."""
    pairs = [(w, b) for rnd in colored_rounds for (w, b) in rnd]
    n_sims = outcomes.shape[0]
    pts = np.zeros((n_sims, n, n))
    for g, (w, b) in enumerate(pairs):
        o = outcomes[:, g]
        pts[:, w, b] += np.where(o == 0, 1.0, np.where(o == 1, 0.5, 0.0))
        pts[:, b, w] += np.where(o == 2, 1.0, np.where(o == 1, 0.5, 0.0))
    played = np.zeros((n, n), dtype=bool)
    for w, b in pairs:
        played[w, b] = played[b, w] = True
    scores = pts.sum(axis=2)
    same_total = scores[:, :, None] == scores[:, None, :]
    direct = (pts * same_total).sum(axis=2)
    wins = ((pts == 1.0) & played[None, :, :]).sum(axis=2)
    sonneborn_berger = (pts * scores[:, None, :]).sum(axis=2)
    lottery = np.random.default_rng(seed).random((n_sims, n))
    # np.lexsort sorts by the LAST key first
    order = np.lexsort((lottery, -sonneborn_berger, -wins, -direct, -scores), axis=1)
    places = np.empty_like(order)
    places[np.arange(n_sims)[:, None], order] = np.arange(n)[None, :]
    return places


def place_table(field_result: dict) -> pd.DataFrame:
    ratings_df = field_result["ratings_df"].reset_index(drop=True)
    n = len(ratings_df)
    rows = []
    for label, corpus in (("chess960", "freestyle"), ("standard", "standard")):
        places = final_places(field_result["sims"][label]["outcomes"], field_result["colored_rounds"], n)
        for seed_idx, row in ratings_df.iterrows():
            rec = {"corpus": corpus, "seed": seed_idx + 1, "player_name": row["player_name"], "rating": row["rating"],
                   "n_sims": int(places.shape[0])}
            for k in range(n):
                rec[f"place_{k + 1}"] = float((places[:, seed_idx] == k).mean())
            rows.append(rec)
    return pd.DataFrame(rows)


def main(from_tracked: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fits_primary, _samples = fit_all_models("primary")
    time_controls = ["rapid"] if from_tracked else ["rapid", "classical"]
    for field_key in FIELDS:
        for tc in time_controls:
            print(f"[rank_distribution] {field_key} ({tc})")
            table = place_table(run_field_simulations(field_key, tc, fits_primary))
            path = OUT_DIR / f"rank_distribution_{field_key}_{tc}.csv"
            table.to_csv(path, index=False)
            print(f"-> wrote {path} ({len(table)} rows)")
    if from_tracked:
        print("[run_all.sh --from-tracked] classical time control skipped for the same "
              "reason run_simulation.py skips it -- needs the untracked FIDE classical list")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--from-tracked", action="store_true")
    args = parser.parse_args()
    main(from_tracked=args.from_tracked)
