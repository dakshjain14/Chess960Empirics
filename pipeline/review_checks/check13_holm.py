"""Check 13: Holm step-down correction across the eight primary significance
tests (four claims x classical/rapid) -- does testing all eight claim/format
combinations at once change which results are significant?

Primary test per claim, reusing each claim's own fitting code rather than
refitting independently:
  Claim 1 (opening prep): within-player paired OTR comparison, same players
      both formats (player_overlap.py's paired Wilcoxon test --
      player_paired_comparison_stats.csv's mean_otr row).
  Claim 2 (rating/accuracy gradient): the pooled-OLS interaction p-value
      (hypothesis_tests.test_rating_accuracy_gradient --
      rating_accuracy_gradient_results.csv's interaction_p_value).
  Claim 3 (close-game draw rate): c3_close_game_drawrate.fit_ame's two-way
      player-clustered margeff p-value, model 1 (draw ~ corpus + avg_rating).
  Claim 4 (underdog win rate): c5_upset_tests.fit_ame's two-way
      player-clustered margeff p-value on underdog_win.

Writes data/results/review_checks/check13_holm.csv with the raw and
Holm-adjusted p-value for each of the eight tests.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.review_checks.check13_holm
"""
from __future__ import annotations

import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.stats.sandwich_covariance as swc
from statsmodels.stats.multitest import multipletests

from pipeline.analysis import c3_close_game_drawrate as c3
from pipeline.analysis import c5_upset_tests as c5
from pipeline.config import RESULTS_DIR, REVIEW_CHECKS_DIR


def _two_way_clustered_margeff_p(df: pd.DataFrame, formula: str) -> float:
    fit = smf.logit(formula, data=df).fit(disp=0)
    g1 = df["white_player"].astype("category").cat.codes.to_numpy()
    g2 = df["black_player"].astype("category").cat.codes.to_numpy()
    cov2way, _, _ = swc.cov_cluster_2groups(fit, g1, g2)
    fit._results.cov_params_default = cov2way
    margeff = fit.get_margeff(at="overall", method="dydx")
    sf = margeff.summary_frame()
    row = [i for i in sf.index if "_corpus" in i.lower()][0]
    return float(sf.loc[row, "Pr(>|z|)"])


def claim3_draw_p(fmt: str) -> float:
    pooled = pd.concat([c3.load("freestyle", fmt), c3.load("standard", fmt)], ignore_index=True)
    return _two_way_clustered_margeff_p(pooled, "_draw ~ C(_corpus, Treatment(reference='standard')) + _avg_rating")


def claim4_underdog_p(fmt: str) -> float:
    fs, _, _ = c5.load_close("freestyle", fmt)
    std, _, _ = c5.load_close("standard", fmt)
    pooled = pd.concat([fs, std], ignore_index=True)
    return _two_way_clustered_margeff_p(
        pooled, "underdog_win ~ C(_corpus, Treatment(reference='standard')) + avg_rating + abs_gap"
    )


def holm_adjust(p_values) -> "pd.Series | list":
    """Thin wrapper around statsmodels' Holm step-down correction, pulled
    out of main() so it's directly testable on a synthetic p-value array."""
    _, adj_p, _, _ = multipletests(p_values, method="holm")
    return adj_p


def main() -> pd.DataFrame:
    ppc = pd.read_csv(RESULTS_DIR / "player_paired_comparison_stats.csv").set_index(["format", "metric"])
    gradient = pd.read_csv(RESULTS_DIR / "rating_accuracy_gradient_results.csv", comment="#").set_index("format")

    rows = []
    for fmt in ("classical", "rapid"):
        rows.append({"claim": "Claim 1 (opening prep, within-player OTR)", "format": fmt,
                      "p_value": float(ppc.loc[(fmt, "mean_otr"), "p_value"])})
        rows.append({"claim": "Claim 2 (rating/accuracy gradient)", "format": fmt,
                      "p_value": float(gradient.loc[fmt, "interaction_p_value"])})
        rows.append({"claim": "Claim 3 (close-game draw rate)", "format": fmt,
                      "p_value": claim3_draw_p(fmt)})
        rows.append({"claim": "Claim 4 (underdog win rate)", "format": fmt,
                      "p_value": claim4_underdog_p(fmt)})

    out = pd.DataFrame(rows)
    out["p_value_holm"] = holm_adjust(out["p_value"].to_numpy())
    out["significant_raw"] = out["p_value"] < 0.05
    out["significant_holm"] = out["p_value_holm"] < 0.05

    REVIEW_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    path = REVIEW_CHECKS_DIR / "check13_holm.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"\n-> wrote {path}")
    return out


if __name__ == "__main__":
    main()
