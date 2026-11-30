"""Check 3: is Claim 2 (steeper gradient, larger within-band spread in
Chess960) an artifact of the raw-centipawn scale?

(a) Refit the gradient interaction with log(ACPL + 1) instead of raw ACPL.
(b) Convert CPL to a win-probability-loss measure via the published Lichess
    sigmoid (winPercent(cp) = 50 + 50*(2/(1+exp(-0.00368208*cp)) - 1)),
    applied as win_prob_loss = winPercent(0) - winPercent(-cpl). This is an
    approximation, kept as-is rather than reconstructed from
    per_move_data.parquet's (now tracked) eval_before_cp/eval_after_cp
    columns: we treat the pre-move position as neutral (eval 0) and ask how
    much expected score a loss of that size costs from a neutral position,
    not the position's actual pre-move eval. Flagged explicitly as an
    approximation, not a reconstruction.
(c) Within-band coefficient of variation (SD / mean) of opening ACPL,
    Chess960 vs standard, instead of raw SD.

Reads only tracked game_features.parquet / per_move_data.parquet. Writes to
data/results/review_checks/check3_*.csv. Modifies nothing existing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import levene

from pipeline.config import REVIEW_CHECKS_DIR

OPENING_WINDOW_MOVES = 15
LICHESS_K = 0.00368208


def win_percent(cp: np.ndarray) -> np.ndarray:
    return 50.0 + 50.0 * (2.0 / (1.0 + np.exp(-LICHESS_K * cp)) - 1.0)


def fit_interaction(df_c960: pd.DataFrame, df_std: pd.DataFrame, fmt: str, y_col: str) -> dict:
    c = df_c960.loc[df_c960["format"] == fmt, ["own_rating", y_col, "player_name"]].dropna()
    s = df_std.loc[df_std["format"] == fmt, ["own_rating", y_col, "player_name"]].dropna()
    pooled = pd.concat([c.assign(corpus_standard=0.0), s.assign(corpus_standard=1.0)], ignore_index=True)
    pooled["interact"] = pooled["own_rating"] * pooled["corpus_standard"]
    X = sm.add_constant(pooled[["own_rating", "corpus_standard", "interact"]].astype(float))
    fit = sm.OLS(pooled[y_col].astype(float).to_numpy(), X).fit(
        cov_type="cluster", cov_kwds={"groups": pooled["player_name"].to_numpy()}
    )
    return {
        "format": fmt, "n_chess960": len(c), "n_standard": len(s),
        "interaction_coef": float(fit.params["interact"]),
        "interaction_ci_lower": float(fit.conf_int().loc["interact", 0]),
        "interaction_ci_upper": float(fit.conf_int().loc["interact", 1]),
        "interaction_p": float(fit.pvalues["interact"]),
    }


def main() -> None:
    gf = pd.read_parquet("data/processed/game_features.parquet")
    gf["own_rating"] = pd.to_numeric(gf["own_rating"], errors="coerce")
    gf["opening_acpl"] = pd.to_numeric(gf["opening_acpl"], errors="coerce")
    gf = gf.dropna(subset=["own_rating", "opening_acpl"])
    gf["log_acpl"] = np.log1p(gf["opening_acpl"])

    c960_gf = gf[gf["corpus"] == "freestyle"]
    std_gf = gf[gf["corpus"] == "standard"]

    # (a) log(ACPL + 1)
    rows_a = [fit_interaction(c960_gf, std_gf, fmt, "log_acpl") for fmt in ("classical", "rapid")]
    pd.DataFrame(rows_a).to_csv(REVIEW_CHECKS_DIR / "check3a_log_acpl_interaction.csv", index=False)

    # (b) win-probability-loss, per-move then aggregated to opening-window mean per side
    pm = pd.read_parquet(
        "data/processed/per_move_data.parquet",
        columns=["game_id", "corpus", "format", "side", "player_name", "move_number", "cpl", "own_rating"],
    )
    pm = pm[pm["move_number"] <= OPENING_WINDOW_MOVES].copy()
    pm["cpl"] = pd.to_numeric(pm["cpl"], errors="coerce")
    pm["wp_loss"] = win_percent(0.0) - win_percent(-pm["cpl"])
    wp = (
        pm.dropna(subset=["wp_loss"])
        .groupby(["game_id", "corpus", "format", "side", "player_name"], as_index=False)
        .agg(wp_loss_mean=("wp_loss", "mean"), own_rating=("own_rating", "first"))
    )
    c960_wp = wp[wp["corpus"] == "freestyle"]
    std_wp = wp[wp["corpus"] == "standard"]
    rows_b = [fit_interaction(c960_wp, std_wp, fmt, "wp_loss_mean") for fmt in ("classical", "rapid")]
    pd.DataFrame(rows_b).to_csv(REVIEW_CHECKS_DIR / "check3b_winprob_loss_interaction.csv", index=False)

    # variance comparison on the win-prob-loss scale, by band (same shared-grid
    # convention as C2, built independently here from own_rating quantile-free
    # 100-point bands matching the pipeline's own band edges)
    edges = list(range(2000, 2901, 100))
    labels = [f"{lo}-{lo + 99}" if lo != 2800 else "2800+" for lo in edges[:-1]]
    wp["band"] = pd.cut(wp["own_rating"], bins=edges + [10_000], labels=labels + [labels[-1]], right=False) \
        if False else pd.cut(wp["own_rating"], bins=edges, labels=labels, right=False, include_lowest=True)
    wp["band"] = wp["band"].astype(object)
    wp.loc[wp["own_rating"] >= 2800, "band"] = "2800+"

    rows_c = []
    for fmt in ("classical", "rapid"):
        for band in labels:
            fs = wp[(wp["format"] == fmt) & (wp["corpus"] == "freestyle") & (wp["band"] == band)]["wp_loss_mean"]
            sd = wp[(wp["format"] == fmt) & (wp["corpus"] == "standard") & (wp["band"] == band)]["wp_loss_mean"]
            if len(fs) < 20 or len(sd) < 20:
                status = "insufficient_n"
                lev_p = float("nan")
            else:
                status = "ok"
                lev_p = float(levene(fs, sd, center="median").pvalue)
            rows_c.append({
                "format": fmt, "band": band, "n_chess960": len(fs), "n_standard": len(sd),
                "sd_chess960_wploss": fs.std(), "sd_standard_wploss": sd.std(),
                "cv_chess960_wploss": fs.std() / fs.mean() if fs.mean() else float("nan"),
                "cv_standard_wploss": sd.std() / sd.mean() if sd.mean() else float("nan"),
                "brown_forsythe_p": lev_p, "status": status,
            })
    pd.DataFrame(rows_c).to_csv(REVIEW_CHECKS_DIR / "check3b_winprob_loss_variance_by_band.csv", index=False)

    # (c) coefficient of variation on the raw ACPL scale, by band (mirrors C2
    # exactly but reports CV = SD/mean instead of raw SD)
    gf["band"] = pd.cut(gf["own_rating"], bins=edges, labels=labels, right=False, include_lowest=True).astype(object)
    gf.loc[gf["own_rating"] >= 2800, "band"] = "2800+"
    rows_d = []
    for fmt in ("classical", "rapid"):
        for band in labels:
            fs = gf[(gf["format"] == fmt) & (gf["corpus"] == "freestyle") & (gf["band"] == band)]["opening_acpl"]
            sd = gf[(gf["format"] == fmt) & (gf["corpus"] == "standard") & (gf["band"] == band)]["opening_acpl"]
            rows_d.append({
                "format": fmt, "band": band, "n_chess960": len(fs), "n_standard": len(sd),
                "mean_chess960": fs.mean(), "mean_standard": sd.mean(),
                "sd_chess960": fs.std(), "sd_standard": sd.std(),
                "cv_chess960": fs.std() / fs.mean() if fs.mean() else float("nan"),
                "cv_standard": sd.std() / sd.mean() if sd.mean() else float("nan"),
            })
    cv_df = pd.DataFrame(rows_d)
    cv_df["cv_ratio_chess960_over_standard"] = cv_df["cv_chess960"] / cv_df["cv_standard"]
    cv_df.to_csv(REVIEW_CHECKS_DIR / "check3c_cv_by_band.csv", index=False)

    print("=== (a) log(ACPL+1) interaction ===")
    print(pd.DataFrame(rows_a).to_string(index=False))
    print("\n=== (b) win-prob-loss interaction ===")
    print(pd.DataFrame(rows_b).to_string(index=False))
    print("\n=== (c) coefficient-of-variation ratio by band ===")
    print(cv_df[["format", "band", "cv_chess960", "cv_standard", "cv_ratio_chess960_over_standard"]].to_string(index=False))
    print("\nbands where CV ratio > 1 (Chess960 more dispersed, proportionally):",
          int((cv_df["cv_ratio_chess960_over_standard"] > 1).sum()), "/", len(cv_df))


if __name__ == "__main__":
    main()
