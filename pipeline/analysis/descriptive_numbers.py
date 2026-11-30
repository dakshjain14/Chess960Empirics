"""Descriptive numbers quoted directly in prose, with no other dedicated
output file of their own: the game-count funnel, mean opening ACPL by
corpus x time control, and the ratio of opening errors (CPL>=100 in
moves 1-15) between corpora.

Opening ACPL and CPL>=100 both use the same move window and cap as the
rest of this pipeline's opening-accuracy measures: moves 1-15 per player
(OPENING_WINDOW_MOVES), each evaluation capped at +-1000cp before the
centipawn-loss difference is taken (h1_stage1_extract_per_move.py's own
eval capping, already baked into per_move_data.parquet's and
game_features.parquet's cpl/opening_acpl columns -- not re-applied here).

Reads only tracked files: data/results/h1_pipeline_exclusions.parquet
(the exclusion funnel), data/results/event_list.csv (the final sample's
game count), data/processed/game_features.parquet (mean opening ACPL),
and data/processed/per_move_data.parquet (the CPL>=100 error ratio).

Writes data/results/descriptive_numbers.csv.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.descriptive_numbers
"""
from __future__ import annotations

import pandas as pd

from pipeline.analysis.volatility import cpl100_opening_counts
from pipeline.config import FORMATS, PROCESSED_DIR, RESULTS_DIR


def game_count_funnel() -> list[dict]:
    exclusions = pd.read_parquet(RESULTS_DIR / "h1_pipeline_exclusions.parquet")
    event_list = pd.read_csv(RESULTS_DIR / "event_list.csv")

    n_excluded = len(exclusions)
    n_final = int(event_list["games_analyzed"].sum())
    n_collected = n_excluded + n_final
    return [
        {"quantity": "games_collected", "value": n_collected},
        {"quantity": "games_excluded_before_any_test", "value": n_excluded},
        {"quantity": "final_sample", "value": n_final},
    ]


def mean_opening_acpl() -> list[dict]:
    gf = pd.read_parquet(PROCESSED_DIR / "game_features.parquet")
    rows = []
    for fmt in FORMATS:
        sub = gf[gf["format"] == fmt]
        for corpus in ("freestyle", "standard"):
            vals = pd.to_numeric(sub[sub["corpus"] == corpus]["opening_acpl"], errors="coerce").dropna()
            rows.append({
                "quantity": f"mean_opening_acpl_{corpus}_{fmt}",
                "value": float(vals.mean()), "n": int(len(vals)),
            })
    return rows


def opening_error_ratio() -> list[dict]:
    """Reuses volatility.cpl100_opening_counts()'s own per-game-then-averaged
    construction (mean count of CPL>=100 moves per game, then the ratio of
    those means) rather than a flat per-move average -- the two are not the
    same once games contribute different numbers of eval'd moves, and only
    the per-game version matches the paper's own ratio."""
    counts = cpl100_opening_counts()
    rows = []
    for _, r in counts.iterrows():
        fmt = r["format"]
        rows.append({"quantity": f"opening_error_rate_per_game_freestyle_{fmt}",
                      "value": float(r["chess960_mean_cpl100_per_game"]), "n": int(r["chess960_n_games"])})
        rows.append({"quantity": f"opening_error_rate_per_game_standard_{fmt}",
                      "value": float(r["standard_mean_cpl100_per_game"]), "n": int(r["standard_n_games"])})
        rows.append({"quantity": f"opening_error_ratio_chess960_over_standard_{fmt}",
                      "value": float(r["ratio_chess960_over_standard"]), "n": None})
    return rows


def main() -> pd.DataFrame:
    rows = game_count_funnel() + mean_opening_acpl() + opening_error_ratio()
    out = pd.DataFrame(rows)[["quantity", "value", "n"]]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "descriptive_numbers.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"\n-> wrote {path}")
    return out


if __name__ == "__main__":
    main()
