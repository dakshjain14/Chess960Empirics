"""Check 10: two sensitivity analyses of the close-game draw and
underdog-win models (external review).

(a) Player-identity (dyadic) cluster-robust covariance, in place of C3/C5's
    two-way White-player x Black-player covariance: a player's games are
    linked whichever colour they had, not kept in two separate cluster
    dimensions. Standard dyadic estimator (Fafchamps/Gubert; Cameron,
    Gelbach & Miller's multiway construction specialised to a dyadic
    network): with per-game score contributions s_i (the logit model's
    score_obs) and Hessian H,
        M = sum over players p of (S_p S_p')  -  sum over unordered
            player-pairs d of (S_d S_d')
    where S_p sums s_i over every game involving player p in either
    colour, and S_d sums s_i over every game between the same two
    players. Then V = H^-1 M H^-1. No additional finite-sample
    correction factor is applied (unlike C3/C5's two-way covariance,
    which uses statsmodels' default small-sample multiplier) -- this
    check's "two_way" rows recompute that same two-way covariance via
    swc.cov_cluster_2groups with its default correction, for direct
    comparison against the dyadic rows on exactly the same fit.
(b) The draw model (C3's non-quadratic specification) with the absolute
    rating gap, and separately with the gap and its square, added as
    covariates.

Reuses C3's and C5's own sample-loading and model formulas exactly
(pipeline.analysis.c3_close_game_drawrate.load / fit_ame's non-quadratic
formula, pipeline.analysis.c5_upset_tests.load_close / fit_ame's
formula) -- only the covariance and, for the draw model, the added gap
terms vary here.

Writes data/results/review_checks/check10_clustering_gap.csv.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.review_checks.check10_clustering_gap
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.stats.sandwich_covariance as swc

from pipeline.analysis import c3_close_game_drawrate as c3
from pipeline.analysis import c5_upset_tests as c5
from pipeline.config import FORMATS, REVIEW_CHECKS_DIR

DRAW_SPECS = (
    ("baseline", "_draw ~ C(_corpus, Treatment(reference='standard')) + _avg_rating"),
    ("plus_gap", "_draw ~ C(_corpus, Treatment(reference='standard')) + _avg_rating + _gap"),
    ("plus_gap_gap2", "_draw ~ C(_corpus, Treatment(reference='standard')) + _avg_rating + _gap + I(_gap**2)"),
)
UNDERDOG_FORMULA = "underdog_win ~ C(_corpus, Treatment(reference='standard')) + avg_rating + abs_gap"


def dyadic_cluster_cov(fit, player1: np.ndarray, player2: np.ndarray) -> np.ndarray:
    """Player-identity dyadic cluster-robust covariance (see module
    docstring). player1/player2 are the two per-game role columns (e.g.
    white_player/black_player) -- a player is clustered the same way
    regardless of which column they appear in."""
    xu = fit.model.score_obs(fit.params)
    hinv = np.linalg.inv(fit.model.hessian(fit.params))
    k = xu.shape[1]
    score_cols = [f"_s{j}" for j in range(k)]
    scores = pd.DataFrame(xu, columns=score_cols)
    p1 = pd.Series(player1, name="player").reset_index(drop=True)
    p2 = pd.Series(player2, name="player").reset_index(drop=True)

    long = pd.concat(
        [pd.concat([p1, scores], axis=1), pd.concat([p2, scores], axis=1)],
        ignore_index=True,
    )
    S_p = long.groupby("player")[score_cols].sum().to_numpy()
    M = S_p.T @ S_p

    p1s, p2s = p1.astype(str), p2.astype(str)
    pair_key = np.where(p1s <= p2s, p1s + "\0" + p2s, p2s + "\0" + p1s)
    paired = pd.concat([pd.Series(pair_key, name="_pair"), scores], axis=1)
    S_d = paired.groupby("_pair")[score_cols].sum().to_numpy()
    M -= S_d.T @ S_d

    return hinv @ M @ hinv


def _two_way_cov(fit, player1: np.ndarray, player2: np.ndarray) -> np.ndarray:
    g1 = pd.Series(player1).astype("category").cat.codes.to_numpy()
    g2 = pd.Series(player2).astype("category").cat.codes.to_numpy()
    cov_both, _, _ = swc.cov_cluster_2groups(fit, g1, g2)
    return cov_both


def _ame_row(fit, cov: np.ndarray, target_prefix: str) -> dict:
    fit._results.cov_params_default = cov
    margeff = fit.get_margeff(at="overall", method="dydx")
    sf = margeff.summary_frame()
    row_idx = [i for i in sf.index if target_prefix in i.lower()][0]
    r = sf.loc[row_idx]
    hi_col = "Cont. Int. Hi." if "Cont. Int. Hi." in r else sf.columns[-1]
    return {
        "ame_pp": float(r["dy/dx"]) * 100.0,
        "ci_lower_pp": float(r["Conf. Int. Low"]) * 100.0,
        "ci_upper_pp": float(r[hi_col]) * 100.0,
        "p_value": float(r["Pr(>|z|)"]),
    }


def _fit_both_covariances(pooled: pd.DataFrame, formula: str, white_col: str, black_col: str) -> dict[str, dict]:
    fit = smf.logit(formula, data=pooled).fit(disp=0)
    white, black = pooled[white_col].to_numpy(), pooled[black_col].to_numpy()
    two_way = _ame_row(fit, _two_way_cov(fit, white, black), "_corpus")
    dyadic = _ame_row(fit, dyadic_cluster_cov(fit, white, black), "_corpus")
    return {"two_way": two_way, "dyadic": dyadic}


def main() -> pd.DataFrame:
    REVIEW_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for fmt in FORMATS:
        fs = c3.load("freestyle", fmt)
        std = c3.load("standard", fmt)
        pooled = pd.concat([fs, std], ignore_index=True)
        for spec_name, formula in DRAW_SPECS:
            results = _fit_both_covariances(pooled, formula, "white_player", "black_player")
            for cov_name, r in results.items():
                rows.append({"format": fmt, "outcome": "draw", "specification": spec_name,
                             "covariance": cov_name, "n": len(pooled), **r})

        fs_u, _, _ = c5.load_close("freestyle", fmt)
        std_u, _, _ = c5.load_close("standard", fmt)
        pooled_u = pd.concat([fs_u, std_u], ignore_index=True)
        results_u = _fit_both_covariances(pooled_u, UNDERDOG_FORMULA, "white_player", "black_player")
        for cov_name, r in results_u.items():
            rows.append({"format": fmt, "outcome": "underdog_win", "specification": "baseline",
                         "covariance": cov_name, "n": len(pooled_u), **r})

    out = pd.DataFrame(rows)[["format", "outcome", "specification", "covariance",
                               "ame_pp", "ci_lower_pp", "ci_upper_pp", "p_value", "n"]]
    path = REVIEW_CHECKS_DIR / "check10_clustering_gap.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(out.round(4).to_string(index=False))
    print(f"\n-> wrote {path}")
    return out


if __name__ == "__main__":
    main()
