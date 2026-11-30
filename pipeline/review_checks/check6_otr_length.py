"""Check 6: OTR and game length.

(a) Absolute minutes spent on moves 1-15, by corpus/format/rating band.
(b) Median game length (full-game move count) by corpus (and format).
(c) Refit the OTR gap (Chess960 - standard) controlling for game length
    (total moves played), to see whether it survives once game length is
    held constant -- OTR's denominator is total game time, so a corpus that
    plays longer games mechanically dilutes OTR even at a fixed amount of
    opening-clock use.

Reads only tracked per_move_data.parquet / game_features.parquet. Writes to
data/results/review_checks/check6_*.csv. Modifies nothing existing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from pipeline.config import REVIEW_CHECKS_DIR

OPENING_WINDOW_MOVES = 15


def main() -> None:
    pm = pd.read_parquet(
        "data/processed/per_move_data.parquet",
        columns=["game_id", "corpus", "format", "side", "player_name", "move_number", "time_spent", "own_rating"],
    )
    pm["time_spent"] = pd.to_numeric(pm["time_spent"], errors="coerce")

    # (a) opening minutes by corpus/format/rating band
    edges = list(range(2000, 2801, 100))
    labels = [f"{lo}-{lo + 99}" for lo in edges[:-1]] + ["2800+"]
    opening = pm[pm["move_number"] <= OPENING_WINDOW_MOVES].copy()
    opening_side = (
        opening.groupby(["game_id", "corpus", "format", "side", "player_name"], as_index=False)
        .agg(opening_seconds=("time_spent", "sum"), own_rating=("own_rating", "first"))
    )
    opening_side["opening_minutes"] = opening_side["opening_seconds"] / 60.0
    opening_side["band"] = pd.cut(opening_side["own_rating"], bins=edges, labels=labels[:-1], right=False).astype(object)
    opening_side.loc[opening_side["own_rating"] >= 2800, "band"] = "2800+"

    rows_a = []
    for fmt in ("classical", "rapid"):
        for band in labels:
            for corpus, label in (("freestyle", "Chess960"), ("standard", "Standard")):
                sub = opening_side[
                    (opening_side["format"] == fmt) & (opening_side["corpus"] == corpus) & (opening_side["band"] == band)
                ]["opening_minutes"]
                if len(sub) == 0:
                    continue
                rows_a.append({
                    "format": fmt, "band": band, "corpus": label, "n": len(sub),
                    "mean_opening_minutes": sub.mean(), "median_opening_minutes": sub.median(),
                })
    pd.DataFrame(rows_a).to_csv(REVIEW_CHECKS_DIR / "check6a_opening_minutes_by_band.csv", index=False)

    # (b) median game length (moves) by corpus / format -- full-game move
    # count per game_id (max move_number reached by either side)
    game_len = pm.groupby(["game_id", "corpus", "format"])["move_number"].max().reset_index(name="game_length_moves")
    rows_b = []
    for fmt in ("classical", "rapid"):
        for corpus, label in (("freestyle", "Chess960"), ("standard", "Standard")):
            sub = game_len[(game_len["format"] == fmt) & (game_len["corpus"] == corpus)]["game_length_moves"]
            rows_b.append({
                "format": fmt, "corpus": label, "n_games": len(sub),
                "median_game_length_moves": sub.median(), "mean_game_length_moves": sub.mean(),
            })
    pd.DataFrame(rows_b).to_csv(REVIEW_CHECKS_DIR / "check6b_game_length_by_corpus.csv", index=False)

    # (c) OTR gap controlling for game length
    gf = pd.read_parquet("data/processed/game_features.parquet")
    gf["otr"] = pd.to_numeric(gf["otr"], errors="coerce")
    gf["own_rating"] = pd.to_numeric(gf["own_rating"], errors="coerce")
    gf = gf.merge(game_len[["game_id", "game_length_moves"]], on="game_id", how="left")
    gf = gf.dropna(subset=["otr", "own_rating", "game_length_moves"])

    rows_c = []
    for fmt in ("classical", "rapid"):
        sub = gf[gf["format"] == fmt].copy()
        sub["corpus_fs"] = (sub["corpus"] == "freestyle").astype(float)

        # without game-length control (replicates the paper's pooled OTR gap)
        X0 = sm.add_constant(sub[["corpus_fs", "own_rating"]].astype(float))
        fit0 = sm.OLS(sub["otr"].astype(float), X0).fit(
            cov_type="cluster", cov_kwds={"groups": sub["player_name"].to_numpy()}
        )
        # with game-length control
        X1 = sm.add_constant(sub[["corpus_fs", "own_rating", "game_length_moves"]].astype(float))
        fit1 = sm.OLS(sub["otr"].astype(float), X1).fit(
            cov_type="cluster", cov_kwds={"groups": sub["player_name"].to_numpy()}
        )
        rows_c.append({
            "format": fmt, "n": len(sub),
            "otr_gap_no_length_control_pp": fit0.params["corpus_fs"] * 100,
            "ci_lower_no_control_pp": fit0.conf_int().loc["corpus_fs", 0] * 100,
            "ci_upper_no_control_pp": fit0.conf_int().loc["corpus_fs", 1] * 100,
            "otr_gap_with_length_control_pp": fit1.params["corpus_fs"] * 100,
            "ci_lower_with_control_pp": fit1.conf_int().loc["corpus_fs", 0] * 100,
            "ci_upper_with_control_pp": fit1.conf_int().loc["corpus_fs", 1] * 100,
            "game_length_coef_pp_per_move": fit1.params["game_length_moves"] * 100,
            "game_length_p": fit1.pvalues["game_length_moves"],
        })
    cdf = pd.DataFrame(rows_c)
    cdf.to_csv(REVIEW_CHECKS_DIR / "check6c_otr_gap_length_controlled.csv", index=False)

    print("=== (a) opening minutes (head) ===")
    print(pd.DataFrame(rows_a).head(10).to_string(index=False))
    print("\n=== (b) median game length by corpus ===")
    print(pd.DataFrame(rows_b).to_string(index=False))
    print("\n=== (c) OTR gap with/without game-length control ===")
    print(cdf.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
