"""mixed_effects_check.py -- robustness check for Claim 3 (draw) and
Claim 4 (underdog_win): refit each primary close-game model
(c3_close_game_drawrate.py / c5_upset_tests.py) with crossed random
intercepts for White player, Black player and tournament, instead of the
primary model's two-way cluster-robust standard errors. Two mixed-model
specifications are fit per (format, outcome):

  - a logistic mixed GLM (statsmodels BinomialBayesMixedGLM, variational
    Bayes fit) with White/Black/tournament variance components;
  - a linear-probability mixed model (statsmodels MixedLM, REML) with the
    same three crossed random intercepts, as a cross-check whose corpus
    coefficient is already in probability units.

Same close-game samples and fixed-effect covariates as the primary models:
draw ~ corpus + avg_rating, underdog_win ~ corpus + avg_rating + abs_gap,
both restricted to |gap| <= 100 (and, for underdog_win, equal-rated games
additionally dropped). Reads only the tracked scalars Parquet files and the
existing c3_close_game_ame.csv / c5_upset_tests.csv (for the primary-model
comparison column); writes only mixed_effects_check.csv. Does not modify
either of those files or any other existing result.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.mixed_effects_check
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from pipeline import run_pipeline as rp
from pipeline.config import FORMATS, RESULTS_DIR

_WHITE, _BLACK, _DRAW = "1-0", "0-1", "1/2-1/2"
GAP_MAX = 100.0

_VC_FORMULA = {
    "white": "0 + C(white_player)",
    "black": "0 + C(black_player)",
    "tourney": "0 + C(source_event)",
}


def load_draw_sample(fmt: str) -> pd.DataFrame:
    """Pooled freestyle+standard close-game sample, matching
    c3_close_game_drawrate.load() exactly: decisive-or-draw results,
    |white_elo - black_elo| <= 100."""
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
        frames.append(df[df["abs_gap"] <= GAP_MAX])
    return pd.concat(frames, ignore_index=True)


def load_underdog_sample(fmt: str) -> pd.DataFrame:
    """Pooled freestyle+standard close-game sample, matching
    c5_upset_tests.load_close() exactly: the draw sample above, with
    exactly-equal-rated games additionally dropped (underdog undefined)."""
    df = load_draw_sample(fmt)
    df = df[df["abs_gap"] > 0].copy()
    we = pd.to_numeric(df["white_elo"], errors="coerce")
    be = pd.to_numeric(df["black_elo"], errors="coerce")
    lower_is_white = we < be
    white_won = df["result"] == _WHITE
    black_won = df["result"] == _BLACK
    draw = df["result"] == _DRAW
    df["underdog_win"] = ((lower_is_white & white_won) | (~lower_is_white & black_won)).astype(float)
    df["favourite_win"] = ((~draw) & (~df["underdog_win"].astype(bool))).astype(float)
    return df


def _scaled_covariates(df: pd.DataFrame, extra: tuple[str, ...]) -> pd.DataFrame:
    out = df.copy()
    out["corpus_fs"] = (out["corpus"] == "freestyle").astype(int)
    out["avg_rating_s"] = out["avg_rating"] / 100.0
    if "abs_gap" in extra:
        out["abs_gap_s"] = out["abs_gap"] / 100.0
    return out


def fit_logistic_mixed(df: pd.DataFrame, outcome_col: str, extra: tuple[str, ...] = ()) -> dict:
    """Crossed-random-intercept logistic mixed GLM (variational Bayes).
    Returns the corpus coefficient (log-odds), its approximate 95% CI
    (posterior mean +/- 1.96 SD), and the implied Chess960-minus-standard
    effect in percentage points: mean predicted probability over the
    sample with corpus switched to freestyle minus switched to standard,
    fixed effects only (random effects at zero)."""
    d = _scaled_covariates(df, extra)
    fe_terms = ["corpus_fs", "avg_rating_s"] + [f"{e}_s" for e in extra]
    formula = f"{outcome_col} ~ " + " + ".join(fe_terms)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = BinomialBayesMixedGLM.from_formula(formula, _VC_FORMULA, data=d)
        res = model.fit_vb()

    names = list(model.exog_names)
    i = names.index("corpus_fs")
    coef, sd = float(res.fe_mean[i]), float(res.fe_sd[i])
    ci_lo, ci_hi = coef - 1.96 * sd, coef + 1.96 * sd

    fe = np.asarray(res.fe_mean)
    exog = model.exog
    j_fs = names.index("corpus_fs")
    lin_pred = exog @ fe
    lin_fs1 = lin_pred - exog[:, j_fs] * fe[j_fs] + 1.0 * fe[j_fs]
    lin_fs0 = lin_pred - exog[:, j_fs] * fe[j_fs] + 0.0 * fe[j_fs]
    prob_fs1 = 1.0 / (1.0 + np.exp(-lin_fs1))
    prob_fs0 = 1.0 / (1.0 + np.exp(-lin_fs0))
    implied_pp = float(np.mean(prob_fs1 - prob_fs0)) * 100.0

    return {
        "coef_log_odds": coef, "coef_ci_lower": ci_lo, "coef_ci_upper": ci_hi,
        "implied_pp": implied_pp, "n": len(d),
    }


def fit_linear_mixed(df: pd.DataFrame, outcome_col: str, extra: tuple[str, ...] = ()) -> dict:
    """Crossed-random-intercept linear probability mixed model (REML) --
    a single dummy group plus the same three variance components as the
    logistic mixed GLM. The corpus coefficient is already in probability
    units (x100 for percentage points)."""
    d = _scaled_covariates(df, extra)
    d["_grp"] = 1
    fe_terms = ["corpus_fs", "avg_rating_s"] + [f"{e}_s" for e in extra]
    formula = f"{outcome_col} ~ " + " + ".join(fe_terms)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.mixedlm(formula, data=d, groups="_grp", vc_formula=_VC_FORMULA)
        res = model.fit(method="lbfgs", maxiter=200)

    coef = float(res.params["corpus_fs"])
    ci = res.conf_int().loc["corpus_fs"]
    return {
        "ame_pp": coef * 100.0,
        "ci_lower_pp": float(ci[0]) * 100.0,
        "ci_upper_pp": float(ci[1]) * 100.0,
        "n": len(d),
    }


def _verdict(primary_sig: bool, primary_ame: float, mixed_ci_lo: float, mixed_ci_hi: float) -> str:
    mixed_sig = not (mixed_ci_lo <= 0 <= mixed_ci_hi)
    mixed_sign_matches = (mixed_ci_lo + mixed_ci_hi) / 2 * primary_ame >= 0 if primary_ame else True
    if mixed_sign_matches and mixed_sig == primary_sig:
        return "same direction and significance as primary estimate"
    if mixed_sign_matches:
        return "same direction, significance differs from primary estimate"
    return "direction differs from primary estimate"


def main() -> pd.DataFrame:
    c3_ame = pd.read_csv(RESULTS_DIR / "c3_close_game_ame.csv")
    c3_ame = c3_ame[c3_ame["model"] == 1].set_index("format")
    c5 = pd.read_csv(RESULTS_DIR / "c5_upset_tests.csv").set_index("format")

    rows = []
    for fmt in FORMATS:
        draw_df = load_draw_sample(fmt)
        log_draw = fit_logistic_mixed(draw_df, "draw")
        lin_draw = fit_linear_mixed(draw_df, "draw")
        primary = c3_ame.loc[fmt]
        primary_sig = not (primary["ci_lower_pp"] <= 0 <= primary["ci_upper_pp"])
        rows.append({
            "format": fmt, "outcome": "draw",
            "n": log_draw["n"],
            "logistic_mixed_corpus_coef_log_odds": log_draw["coef_log_odds"],
            "logistic_mixed_coef_ci_lower": log_draw["coef_ci_lower"],
            "logistic_mixed_coef_ci_upper": log_draw["coef_ci_upper"],
            "logistic_mixed_implied_pp": log_draw["implied_pp"],
            "linear_mixed_ame_pp": lin_draw["ame_pp"],
            "linear_mixed_ci_lower_pp": lin_draw["ci_lower_pp"],
            "linear_mixed_ci_upper_pp": lin_draw["ci_upper_pp"],
            "primary_ame_pp": primary["ame_pp"],
            "primary_ci_lower_pp": primary["ci_lower_pp"],
            "primary_ci_upper_pp": primary["ci_upper_pp"],
            "verdict": _verdict(primary_sig, primary["ame_pp"],
                                  lin_draw["ci_lower_pp"], lin_draw["ci_upper_pp"]),
        })

        ud_df = load_underdog_sample(fmt)
        log_ud = fit_logistic_mixed(ud_df, "underdog_win", extra=("abs_gap",))
        lin_ud = fit_linear_mixed(ud_df, "underdog_win", extra=("abs_gap",))
        primary_ud = c5.loc[fmt]
        primary_ud_sig = bool(primary_ud["underdog_win_significant"])
        rows.append({
            "format": fmt, "outcome": "underdog_win",
            "n": log_ud["n"],
            "logistic_mixed_corpus_coef_log_odds": log_ud["coef_log_odds"],
            "logistic_mixed_coef_ci_lower": log_ud["coef_ci_lower"],
            "logistic_mixed_coef_ci_upper": log_ud["coef_ci_upper"],
            "logistic_mixed_implied_pp": log_ud["implied_pp"],
            "linear_mixed_ame_pp": lin_ud["ame_pp"],
            "linear_mixed_ci_lower_pp": lin_ud["ci_lower_pp"],
            "linear_mixed_ci_upper_pp": lin_ud["ci_upper_pp"],
            "primary_ame_pp": primary_ud["underdog_win_ame"] * 100.0,
            "primary_ci_lower_pp": primary_ud["underdog_win_ame_ci_lower"] * 100.0,
            "primary_ci_upper_pp": primary_ud["underdog_win_ame_ci_upper"] * 100.0,
            "verdict": _verdict(primary_ud_sig, primary_ud["underdog_win_ame"],
                                  lin_ud["ci_lower_pp"], lin_ud["ci_upper_pp"]),
        })

    out = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "mixed_effects_check.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 220):
        print(out.round(4).to_string(index=False))
    print(f"\n-> wrote {path}")
    return out


if __name__ == "__main__":
    main()
