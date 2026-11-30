"""Check 12: do the rapid opening results (H1b's OTR gap, the rating-accuracy
interaction theta) hold when rapid Chess960 is restricted to over-the-board
games -- dropping the online Freestyle Chess Play-in qualifiers? Standard is
unchanged (it has no online games to drop).

Both quantities are computed with the primary estimate's own method and
code, only with the Chess960 side pre-filtered to source_type !=
"playin_online" before it reaches that method -- not a separate
re-implementation:

(a) OTR pooled difference: `h1_stage3_band_gap.derive_shared_band_edges` /
    `process_combo` (same banding code Stage 3 uses, re-deriving edges on
    this OTB-only rapid pool, per this pipeline's "never share bins across
    subsets" rule) feeding `h1_band_tests.pooled_h1b_summary`'s player-block
    bootstrap mean/diff (the same method behind h1b_pooled_summary.csv).
(b) Rating-accuracy interaction theta: `hypothesis_tests.test_rating_
    accuracy_gradient`, the same pooled-OLS interaction model behind
    rating_accuracy_gradient_results.csv, on game_features.parquet rows
    with the Chess960 side pre-filtered the same way.

Reads only tracked game_features.parquet. Writes
data/results/review_checks/check12_otb_opening.csv.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.review_checks.check12_otb_opening
"""
from __future__ import annotations

import pandas as pd

from pipeline.analysis.h1_band_tests import _diff_ci_clustered
from pipeline.analysis.h1_stage3_band_gap import derive_shared_band_edges, process_combo
from pipeline.analysis.hypothesis_tests import cluster_bootstrap_ci, test_rating_accuracy_gradient
from pipeline.config import PROCESSED_DIR, REVIEW_CHECKS_DIR

FMT = "rapid"
GAME_FEATURES_PATH = PROCESSED_DIR / "game_features.parquet"


def main() -> pd.DataFrame:
    gf = pd.read_parquet(GAME_FEATURES_PATH)
    gf_otb = gf[gf["source_type"] != "playin_online"]  # no-op for standard; drops Freestyle's online Play-ins

    # (a) OTR pooled difference, rapid only, re-banded on the OTB-only pool.
    band_edges, _ = derive_shared_band_edges(gf_otb, FMT)
    fs_banded, *_ = process_combo(gf_otb, "freestyle", FMT, band_edges)
    std_banded, *_ = process_combo(gf_otb, "standard", FMT, band_edges)

    fs_otr = fs_banded["otr"].astype(float).to_numpy()
    std_otr = std_banded["otr"].astype(float).to_numpy()
    fs_players = fs_banded["player_name"].to_numpy()
    std_players = std_banded["player_name"].to_numpy()

    fs_pt, fs_lo, fs_hi = cluster_bootstrap_ci(fs_otr, fs_players, "mean")
    std_pt, std_lo, std_hi = cluster_bootstrap_ci(std_otr, std_players, "mean")
    diff, diff_lo, diff_hi = _diff_ci_clustered(fs_otr, fs_players, std_otr, std_players)

    n_fs_otr = int(pd.notna(fs_otr).sum())
    n_fs_players = len(set(fs_players))

    # (b) Rating-accuracy interaction theta, rapid only, OTB-restricted Chess960.
    fs_gf = gf_otb[gf_otb["corpus"] == "freestyle"]
    std_gf = gf_otb[gf_otb["corpus"] == "standard"]
    gradient = test_rating_accuracy_gradient(fs_gf, std_gf, FMT).iloc[0]
    n_fs_games = int(gradient["corpus_chess960_n"])
    n_fs_games_players = fs_gf.loc[fs_gf["format"] == FMT, "player_name"].nunique()

    rows = [
        {
            "quantity": "otr_pooled_diff_pp", "estimate": diff * 100, "ci_lower": diff_lo * 100,
            "ci_upper": diff_hi * 100, "p_value": float("nan"),
            "n_chess960_games": n_fs_otr, "n_chess960_players": n_fs_players,
        },
        {
            "quantity": "rating_accuracy_interaction_theta", "estimate": gradient["interaction_coefficient"],
            "ci_lower": float("nan"), "ci_upper": float("nan"), "p_value": gradient["interaction_p_value"],
            "n_chess960_games": n_fs_games, "n_chess960_players": n_fs_games_players,
        },
    ]
    out = pd.DataFrame(rows)[["quantity", "estimate", "ci_lower", "ci_upper", "p_value",
                               "n_chess960_games", "n_chess960_players"]]

    REVIEW_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    path = REVIEW_CHECKS_DIR / "check12_otb_opening.csv"
    out.to_csv(path, index=False)
    print(out.round(4).to_string(index=False))
    print(f"\nFull-corpus (unrestricted) Chess960 mean OTR for comparison: {fs_pt*100:.2f} "
          f"[{fs_lo*100:.2f}, {fs_hi*100:.2f}]  (standard: {std_pt*100:.2f} [{std_lo*100:.2f}, {std_hi*100:.2f}])")
    print(f"\n-> wrote {path}")
    return out


if __name__ == "__main__":
    main()
