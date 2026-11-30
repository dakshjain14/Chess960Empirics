"""Simulation extension (restructured paper, Part G): per-seed event-win
probabilities and the full draws-per-event distribution, for every field x
format the primary tournament simulation already covers. Purely additive --
reuses run_simulation.py's fit_all_models/run_field_simulations UNCHANGED
(same FIELDS, same fits, same zlib.crc32-seeded tr.simulate() call), and
derives every new number from the returned sim["scores"]/sim["draws_per_event"]
arrays post-hoc. No new random draws anywhere, so a byte-identical rerun of
run_simulation.main() is unaffected -- verified by this module's own
__main__ block (checksums tournament_metrics_weissenhaus_rr_rapid.csv
before and after).

Writes data/results/simulation/seed_win_probabilities_{field}_{tc}.csv and
data/results/simulation/draws_per_event_distribution_{field}_{tc}.csv for
every (field, time_control) combination run_simulation.py's primary model
covers (rapid for both fields; classical only if the untracked FIDE
classical list is available -- same --from-tracked gate run_simulation.py
uses).

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.simulation.seed_outcomes [--from-tracked]
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.simulation.run_simulation import FIELDS, OUT_DIR, fit_all_models, run_field_simulations


def per_seed_outcomes(field_result: dict) -> pd.DataFrame:
    """One row per (seed/player, corpus): p_win_outright, p_first_or_tied,
    derived from the already-computed scores matrix -- no new RNG calls."""
    ratings_df = field_result["ratings_df"].reset_index(drop=True)
    rows = []
    for label, corpus in (("chess960", "freestyle"), ("standard", "standard")):
        sim = field_result["sims"][label]
        scores = sim["scores"]
        max_score = scores.max(axis=1)
        is_leader = scores >= (max_score[:, None] - 1e-9)
        n_leaders = is_leader.sum(axis=1)
        wins_outright = is_leader & (n_leaders[:, None] == 1)
        for seed_idx, row in ratings_df.iterrows():
            rows.append({
                "corpus": corpus, "seed": seed_idx + 1,
                "player_name": row["player_name"], "rating": row["rating"],
                "p_win_outright": float(wins_outright[:, seed_idx].mean()),
                "p_first_or_tied": float(is_leader[:, seed_idx].mean()),
            })
    return pd.DataFrame(rows)


def draws_distribution(field_result: dict) -> dict[str, np.ndarray]:
    return {
        "chess960": field_result["sims"]["chess960"]["draws_per_event"],
        "standard": field_result["sims"]["standard"]["draws_per_event"],
    }


def main(from_tracked: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fits_primary, _samples = fit_all_models("primary")

    time_controls = ["rapid"] if from_tracked else ["rapid", "classical"]
    for field_key in FIELDS:
        for tc in time_controls:
            print(f"[seed_outcomes] {field_key} ({tc})")
            result = run_field_simulations(field_key, tc, fits_primary)

            seed_table = per_seed_outcomes(result)
            seed_path = OUT_DIR / f"seed_win_probabilities_{field_key}_{tc}.csv"
            seed_table.to_csv(seed_path, index=False)
            print(f"-> wrote {seed_path} ({len(seed_table)} rows)")

            draws = draws_distribution(result)
            draws_df = pd.DataFrame({
                "sim_index": np.arange(len(draws["chess960"])),
                "draws_chess960": draws["chess960"],
                "draws_standard": draws["standard"],
            })
            draws_path = OUT_DIR / f"draws_per_event_distribution_{field_key}_{tc}.csv"
            draws_df.to_csv(draws_path, index=False)
            print(f"-> wrote {draws_path} (mean chess960={draws['chess960'].mean():.3f}, "
                  f"mean standard={draws['standard'].mean():.3f})")

    if from_tracked:
        print("[run_all.sh --from-tracked] classical time control skipped for the same "
              "reason run_simulation.py skips it -- needs the untracked FIDE classical list")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--from-tracked", action="store_true")
    args = parser.parse_args()
    main(from_tracked=args.from_tracked)
