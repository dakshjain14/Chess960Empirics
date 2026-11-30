"""Check 7: headline numbers restricted to (a) both players rated >= 2500,
and (b) Chess960 over-the-board games only (excluding online Play-ins).

Headline numbers: OTR gap, ACPL gap, close-game draw AME, underdog-win AME,
each pooled across rating bands/gap within the restriction, per time
control. Reads only tracked Parquet files. Writes
data/results/review_checks/check7_*.csv.
Modifies nothing existing.
"""
from __future__ import annotations

import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.stats.sandwich_covariance as swc

from pipeline import run_pipeline as rp
from pipeline.config import REVIEW_CHECKS_DIR

_WHITE, _BLACK, _DRAW = "1-0", "0-1", "1/2-1/2"
GAP_MAX = 100.0


def otr_acpl_gap(gf: pd.DataFrame, fmt: str) -> dict:
    sub = gf[gf["format"] == fmt].copy()
    sub["corpus_fs"] = (sub["corpus"] == "freestyle").astype(float)

    otr_sub = sub.dropna(subset=["otr"])
    fit_otr = sm.OLS(
        otr_sub["otr"].astype(float), sm.add_constant(otr_sub[["corpus_fs"]].astype(float))
    ).fit(cov_type="cluster", cov_kwds={"groups": otr_sub["player_name"].to_numpy()})

    acpl_sub = sub.dropna(subset=["opening_acpl"])
    fit_acpl = sm.OLS(
        acpl_sub["opening_acpl"].astype(float), sm.add_constant(acpl_sub[["corpus_fs"]].astype(float))
    ).fit(cov_type="cluster", cov_kwds={"groups": acpl_sub["player_name"].to_numpy()})

    return {
        "n_otr": len(otr_sub), "otr_gap_pp": fit_otr.params["corpus_fs"] * 100,
        "n_acpl": len(acpl_sub), "acpl_gap_cp": fit_acpl.params["corpus_fs"],
    }


def load_draw_sample(fmt: str, elite: bool, otb_only_fs: bool) -> pd.DataFrame:
    frames = []
    for corpus in ("freestyle", "standard"):
        path = rp._paths(corpus, fmt, None)["scalars"]
        df = pd.read_parquet(path)
        if corpus == "freestyle" and otb_only_fs:
            df = df[df["source_type"] == "otb"]
        df = df[df["result"].isin([_WHITE, _BLACK, _DRAW])].copy()
        we = pd.to_numeric(df["white_elo"], errors="coerce")
        be = pd.to_numeric(df["black_elo"], errors="coerce")
        df = df[we.notna() & be.notna()].copy()
        we, be = we[df.index], be[df.index]
        if elite:
            df = df[(we >= 2500) & (be >= 2500)]
            we, be = we[df.index], be[df.index]
        df["abs_gap"] = (we - be).abs()
        df["avg_rating"] = (we + be) / 2.0
        df["draw"] = (df["result"] == _DRAW).astype(float)
        df["corpus"] = corpus
        frames.append(df[df["abs_gap"] <= GAP_MAX])
    return pd.concat(frames, ignore_index=True)


def fit_ame(df: pd.DataFrame, outcome_col: str, extra_terms: str = "") -> dict:
    if df["corpus"].nunique() < 2 or df[outcome_col].nunique() < 2:
        return {"n": len(df), "ame_pp": float("nan"), "ci_lower_pp": float("nan"), "ci_upper_pp": float("nan")}
    formula = f"{outcome_col} ~ C(corpus, Treatment(reference='standard')) + avg_rating{extra_terms}"
    try:
        fit = smf.logit(formula, data=df).fit(disp=0)
        g1 = df["white_player"].astype("category").cat.codes.to_numpy()
        g2 = df["black_player"].astype("category").cat.codes.to_numpy()
        cov2way, _, _ = swc.cov_cluster_2groups(fit, g1, g2)
        fit._results.cov_params_default = cov2way
    except Exception:
        return {"n": len(df), "ame_pp": float("nan"), "ci_lower_pp": float("nan"), "ci_upper_pp": float("nan")}
    margeff = fit.get_margeff(at="overall", method="dydx")
    sf = margeff.summary_frame()
    row = [i for i in sf.index if "corpus" in i.lower()]
    if not row:
        return {"n": len(df), "ame_pp": float("nan"), "ci_lower_pp": float("nan"), "ci_upper_pp": float("nan")}
    r = sf.loc[row[0]]
    hi_col = "Cont. Int. Hi." if "Cont. Int. Hi." in r else sf.columns[-1]
    return {"n": len(df), "ame_pp": float(r["dy/dx"]) * 100, "ci_lower_pp": float(r["Conf. Int. Low"]) * 100,
            "ci_upper_pp": float(r[hi_col]) * 100}


def underdog_sample(draw_df: pd.DataFrame) -> pd.DataFrame:
    df = draw_df[draw_df["abs_gap"] > 0].copy()
    we = pd.to_numeric(df["white_elo"], errors="coerce")
    be = pd.to_numeric(df["black_elo"], errors="coerce")
    lower_is_white = we < be
    white_won = df["result"] == _WHITE
    black_won = df["result"] == _BLACK
    df["underdog_win"] = ((lower_is_white & white_won) | (~lower_is_white & black_won)).astype(float)
    return df


def run_scenario(name: str, gf_filter, elite: bool, otb_only_fs: bool) -> list[dict]:
    rows = []
    for fmt in ("classical", "rapid"):
        gf_sub = gf_filter(fmt)
        oa = otr_acpl_gap(gf_sub, fmt) if len(gf_sub) else {"n_otr": 0, "otr_gap_pp": float("nan"), "n_acpl": 0, "acpl_gap_cp": float("nan")}

        draw_df = load_draw_sample(fmt, elite, otb_only_fs)
        draw_r = fit_ame(draw_df, "draw")
        ud_df = underdog_sample(draw_df)
        ud_r = fit_ame(ud_df, "underdog_win", " + abs_gap")

        rows.append({
            "scenario": name, "format": fmt,
            "n_otr": oa["n_otr"], "otr_gap_pp": oa["otr_gap_pp"],
            "n_acpl": oa["n_acpl"], "acpl_gap_cp": oa["acpl_gap_cp"],
            "n_draw_sample": draw_r["n"], "draw_ame_pp": draw_r["ame_pp"],
            "draw_ci_lower_pp": draw_r["ci_lower_pp"], "draw_ci_upper_pp": draw_r["ci_upper_pp"],
            "n_underdog_sample": ud_r["n"], "underdog_ame_pp": ud_r["ame_pp"],
            "underdog_ci_lower_pp": ud_r["ci_lower_pp"], "underdog_ci_upper_pp": ud_r["ci_upper_pp"],
        })
    return rows


def main() -> None:
    gf_full = pd.read_parquet("data/processed/game_features.parquet")
    gf_full["otr"] = pd.to_numeric(gf_full["otr"], errors="coerce")
    gf_full["opening_acpl"] = pd.to_numeric(gf_full["opening_acpl"], errors="coerce")
    gf_full["own_rating"] = pd.to_numeric(gf_full["own_rating"], errors="coerce")

    rows = []
    rows += run_scenario("full_corpus (baseline)", lambda fmt: gf_full[gf_full["format"] == fmt], elite=False, otb_only_fs=False)
    rows += run_scenario("elite >=2500 both players", lambda fmt: gf_full[(gf_full["format"] == fmt) & (gf_full["own_rating"] >= 2500) & (gf_full["opponent_rating"] >= 2500)], elite=True, otb_only_fs=False)
    rows += run_scenario("Chess960 OTB only (excl. online Play-ins)", lambda fmt: gf_full[(gf_full["format"] == fmt) & ((gf_full["corpus"] != "freestyle") | (gf_full["source_type"] == "otb"))], elite=False, otb_only_fs=True)

    out = pd.DataFrame(rows)
    out.to_csv(REVIEW_CHECKS_DIR / "check7_elite_otb_subsets.csv", index=False)
    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
