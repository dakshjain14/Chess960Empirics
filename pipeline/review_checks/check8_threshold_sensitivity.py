"""Check 8: close-game draw and underdog-win AMEs at |deltaElo| <= 50, 100,
150, 200, with 95% CIs, plotted. Reads only tracked scalars Parquet files.
Writes data/results/review_checks/check8_threshold_sensitivity.csv and .png. Modifies
nothing existing.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.stats.sandwich_covariance as swc

from pipeline import run_pipeline as rp
from pipeline.config import REVIEW_CHECKS_DIR

_WHITE, _BLACK, _DRAW = "1-0", "0-1", "1/2-1/2"
THRESHOLDS = (50, 100, 150, 200)


def load_sample(fmt: str, gap_max: float) -> pd.DataFrame:
    frames = []
    for corpus in ("freestyle", "standard"):
        path = rp._paths(corpus, fmt, None)["scalars"]
        df = pd.read_parquet(path)
        df = df[df["result"].isin([_WHITE, _BLACK, _DRAW])].copy()
        we = pd.to_numeric(df["white_elo"], errors="coerce")
        be = pd.to_numeric(df["black_elo"], errors="coerce")
        df = df[we.notna() & be.notna()].copy()
        we, be = we[df.index], be[df.index]
        df["abs_gap"] = (we - be).abs()
        df["avg_rating"] = (we + be) / 2.0
        df["draw"] = (df["result"] == _DRAW).astype(float)
        df["corpus"] = corpus
        frames.append(df[df["abs_gap"] <= gap_max])
    df = pd.concat(frames, ignore_index=True)

    eq = df["abs_gap"] == 0
    df2 = df[~eq].copy()
    we = pd.to_numeric(df2["white_elo"], errors="coerce")
    be = pd.to_numeric(df2["black_elo"], errors="coerce")
    lower_is_white = we < be
    white_won = df2["result"] == _WHITE
    black_won = df2["result"] == _BLACK
    df2["underdog_win"] = ((lower_is_white & white_won) | (~lower_is_white & black_won)).astype(float)
    return df, df2


def fit_ame(df: pd.DataFrame, outcome_col: str, extra_terms: str = "") -> dict:
    if df["corpus"].nunique() < 2 or df[outcome_col].nunique() < 2:
        return {"n": len(df), "ame_pp": float("nan"), "ci_lower_pp": float("nan"), "ci_upper_pp": float("nan")}
    formula = f"{outcome_col} ~ C(corpus, Treatment(reference='standard')) + avg_rating{extra_terms}"
    fit = smf.logit(formula, data=df).fit(disp=0)
    g1 = df["white_player"].astype("category").cat.codes.to_numpy()
    g2 = df["black_player"].astype("category").cat.codes.to_numpy()
    cov2way, _, _ = swc.cov_cluster_2groups(fit, g1, g2)
    fit._results.cov_params_default = cov2way
    margeff = fit.get_margeff(at="overall", method="dydx")
    sf = margeff.summary_frame()
    row = [i for i in sf.index if "corpus" in i.lower()][0]
    r = sf.loc[row]
    hi_col = "Cont. Int. Hi." if "Cont. Int. Hi." in r else sf.columns[-1]
    return {"n": len(df), "ame_pp": float(r["dy/dx"]) * 100, "ci_lower_pp": float(r["Conf. Int. Low"]) * 100,
            "ci_upper_pp": float(r[hi_col]) * 100}


def main() -> None:
    rows = []
    for fmt in ("classical", "rapid"):
        for thr in THRESHOLDS:
            draw_df, ud_df = load_sample(fmt, float(thr))
            draw_r = fit_ame(draw_df, "draw")
            ud_r = fit_ame(ud_df, "underdog_win", " + abs_gap")
            rows.append({"format": fmt, "threshold": thr, "outcome": "draw", **draw_r})
            rows.append({"format": fmt, "threshold": thr, "outcome": "underdog_win", **ud_r})

    out = pd.DataFrame(rows)
    out.to_csv(REVIEW_CHECKS_DIR / "check8_threshold_sensitivity.csv", index=False)
    print(out.round(3).to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for ax, (fmt, outcome) in zip(
        axes.flat,
        [("classical", "draw"), ("rapid", "draw"), ("classical", "underdog_win"), ("rapid", "underdog_win")],
    ):
        sub = out[(out["format"] == fmt) & (out["outcome"] == outcome)]
        ax.errorbar(
            sub["threshold"], sub["ame_pp"],
            yerr=[sub["ame_pp"] - sub["ci_lower_pp"], sub["ci_upper_pp"] - sub["ame_pp"]],
            marker="o", capsize=4,
        )
        ax.axhline(0, color="#888888", linewidth=1, linestyle="--")
        ax.set_title(f"{fmt} / {outcome}")
        ax.set_xlabel("|deltaElo| threshold")
        ax.set_ylabel("AME (pp, Chess960 - standard)")
        ax.set_xticks(list(THRESHOLDS))
    fig.tight_layout()
    fig.savefig(REVIEW_CHECKS_DIR / "check8_threshold_sensitivity.png", dpi=200)
    print(f"\n-> wrote {REVIEW_CHECKS_DIR / 'check8_threshold_sensitivity.png'}")


if __name__ == "__main__":
    main()
