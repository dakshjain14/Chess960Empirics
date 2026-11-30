"""fig_robustness_grid.py -- the table of robustness values: every check for
the four claims, one row per check, one column per (claim, classical/rapid)
cell. Every cell gives the Chess960 - standard estimate with its 95%
interval or p-value, and whether it is significant at the 5% level; a
missing cell means the check does not apply to that claim. Reads only
existing result files -- no new computation:
  h1b_pooled_summary.csv, player_paired_comparison_stats.csv,
  rating_accuracy_gradient_results.csv, loto_gradient.csv, matching_ipw_gradient.csv,
  c3_close_game_ame.csv, c3_close_game_loto_summary.csv, c5_upset_tests.csv,
  c3_close_game_ame_by_structure.csv, mixed_effects_check.csv,
  review_checks/check3a_log_acpl_interaction.csv, check3b_winprob_loss_interaction.csv,
  check5_wild_cluster.csv, check6c_otr_gap_length_controlled.csv,
  check7_elite_otb_subsets.csv, check8_threshold_sensitivity.csv, check10_clustering_gap.csv,
  check11_player_fixed_effects.csv, check12_otb_opening.csv.
Writes fig_robustness_grid.csv, one row per (panel, check, format, estimate) cell.

Run:  PYTHONPATH=. .venv-pipeline/bin/python figure_scripts/fig_robustness_grid.py
"""
from __future__ import annotations

import pandas as pd

from pipeline.config import RESULTS_DIR, REVIEW_CHECKS_DIR

FIGURES_DIR = RESULTS_DIR / "figures"
FMTS = ("classical", "rapid")

# (panel title, ((group title, column key), (group title, column key)))
PANELS = (
    ("opening", (("Claim 1: share of clock\non moves 1–15 (pp)", "otr"),
                 ("Claim 2: rating–accuracy interaction θ\n(cp per 100 rating points)", "theta"))),
    ("outcomes", (("Claim 3: draw probability\n(pp)", "draw"),
                  ("Claim 4: underdog-win probability\n(pp)", "underdog_win"))),
)


def _sig(lo: float, hi: float) -> bool:
    return (lo > 0) or (hi < 0)


def _ci(value: float, lo: float, hi: float, digits: int = 1) -> dict:
    return {"text": f"{value:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]", "significant": _sig(lo, hi)}


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def _est_p(value: float, p: float, digits: int = 1) -> dict:
    return {"text": f"{value:+.{digits}f} ({_p(p)})", "significant": p < 0.05}


def build_opening_rows() -> list[tuple[str, dict]]:
    otr = pd.read_csv(RESULTS_DIR / "h1b_pooled_summary.csv").set_index("format")
    paired = pd.read_csv(RESULTS_DIR / "player_paired_comparison_stats.csv").set_index(["format", "metric"])
    grad = pd.read_csv(RESULTS_DIR / "rating_accuracy_gradient_results.csv", comment="#").set_index("format")
    loto = pd.read_csv(RESULTS_DIR / "loto_gradient.csv").set_index("cell")
    ipw = pd.read_csv(RESULTS_DIR / "matching_ipw_gradient.csv").set_index("format")
    length = pd.read_csv(REVIEW_CHECKS_DIR / "check6c_otr_gap_length_controlled.csv").set_index("format")
    logm = pd.read_csv(REVIEW_CHECKS_DIR / "check3a_log_acpl_interaction.csv").set_index("format")
    wpl = pd.read_csv(REVIEW_CHECKS_DIR / "check3b_winprob_loss_interaction.csv").set_index("format")
    otb = pd.read_csv(REVIEW_CHECKS_DIR / "check12_otb_opening.csv").set_index("quantity")

    rows: list[tuple[str, dict]] = []
    cells = {}
    for fmt in FMTS:
        r = otr.loc[fmt]
        cells[(fmt, "otr")] = _ci(100 * r["diff"], 100 * r.diff_ci_lower, 100 * r.diff_ci_upper)
        g = grad.loc[fmt]
        cells[(fmt, "theta")] = _est_p(100 * g.interaction_coefficient, g.interaction_p_value, 2)
    rows.append(("Primary estimate", cells))

    cells = {}
    for fmt in FMTS:
        lo = loto.loc[f"gradient {fmt} interaction coefficient"]
        pv = loto.loc[f"gradient {fmt} interaction p-value"]
        cells[(fmt, "theta")] = {"text": f"{100 * lo['min']:+.2f} to {100 * lo['max']:+.2f}", "significant": bool(pv["max"] < 0.05)}
    rows.append(("Leave one tournament out (range)", cells))

    cells = {}
    for fmt in FMTS:
        r = paired.loc[(fmt, "mean_otr")]
        cells[(fmt, "otr")] = {"text": f"{100 * r.mean_diff:+.1f} ({int(r.n_positive)} of {int(r.n_pairs)})",
                               "significant": bool(r.p_value < 0.05)}
    rows.append(("Within players seen in both formats (players higher)", cells))

    cells = {}
    for fmt in FMTS:
        r = ipw.loc[fmt]
        cells[(fmt, "theta")] = _est_p(100 * r.ipw_coefficient, r.ipw_p_value, 2)
    rows.append(("Standard corpus reweighted to Chess960 ratings", cells))

    cells = {}
    for fmt in FMTS:
        r = length.loc[fmt]
        cells[(fmt, "otr")] = _ci(r.otr_gap_with_length_control_pp, r.ci_lower_with_control_pp, r.ci_upper_with_control_pp)
    rows.append(("Game length and rating controlled", cells))

    cells = {}
    for fmt in FMTS:
        r = logm.loc[fmt]
        cells[(fmt, "theta")] = {"text": _p(r.interaction_p), "significant": bool(r.interaction_p < 0.05)}
    rows.append(("Outcome on a proportional scale, log(ACPL + 1)", cells))

    cells = {}
    for fmt in FMTS:
        r = wpl.loc[fmt]
        cells[(fmt, "theta")] = {"text": _p(r.interaction_p), "significant": bool(r.interaction_p < 0.05)}
    rows.append(("Outcome as win-probability loss", cells))

    r_otr = otb.loc["otr_pooled_diff_pp"]
    r_theta = otb.loc["rating_accuracy_interaction_theta"]
    cells = {
        ("rapid", "otr"): _ci(r_otr.estimate, r_otr.ci_lower, r_otr.ci_upper),
        ("rapid", "theta"): _est_p(100 * r_theta.estimate, r_theta.p_value, 2),
    }
    rows.append(("Over-the-board Chess960 only", cells))
    return rows


def build_outcome_rows() -> list[tuple[str, dict]]:
    c3 = pd.read_csv(RESULTS_DIR / "c3_close_game_ame.csv")
    c3 = c3[c3.model == 1].set_index("format")
    loto = pd.read_csv(RESULTS_DIR / "c3_close_game_loto_summary.csv").set_index("format")
    c5 = pd.read_csv(RESULTS_DIR / "c5_upset_tests.csv").set_index("format")
    struct = pd.read_csv(RESULTS_DIR / "c3_close_game_ame_by_structure.csv")
    mixed = pd.read_csv(RESULTS_DIR / "mixed_effects_check.csv").set_index(["format", "outcome"])
    wild = pd.read_csv(REVIEW_CHECKS_DIR / "check5_wild_cluster.csv").set_index(["format", "outcome"])
    sub = pd.read_csv(REVIEW_CHECKS_DIR / "check7_elite_otb_subsets.csv")
    thr = pd.read_csv(REVIEW_CHECKS_DIR / "check8_threshold_sensitivity.csv").set_index(["format", "threshold", "outcome"])
    c10 = pd.read_csv(REVIEW_CHECKS_DIR / "check10_clustering_gap.csv").set_index(["format", "outcome", "specification", "covariance"])
    c11 = pd.read_csv(REVIEW_CHECKS_DIR / "check11_player_fixed_effects.csv")
    c11 = c11[c11.model == "player_fixed_effects"].set_index(["format", "outcome"])
    both = [(fmt, outcome) for outcome in ("draw", "underdog_win") for fmt in FMTS]

    rows: list[tuple[str, dict]] = []
    cells = {}
    for fmt in FMTS:
        r = c3.loc[fmt]
        cells[(fmt, "draw")] = _ci(r.ame_pp, r.ci_lower_pp, r.ci_upper_pp)
        u = c5.loc[fmt]
        cells[(fmt, "underdog_win")] = _ci(100 * u.underdog_win_ame, 100 * u.underdog_win_ame_ci_lower, 100 * u.underdog_win_ame_ci_upper)
    rows.append(("Primary estimate", cells))

    cells = {}
    for fmt in FMTS:
        r = loto.loc[fmt]
        cells[(fmt, "draw")] = {"text": f"{r.min_ame_pp:+.1f} to {r.max_ame_pp:+.1f}", "significant": int(r.ci_crosses_zero_count) == 0}
        u = c5.loc[fmt]
        cells[(fmt, "underdog_win")] = {"text": f"{100 * u.underdog_win_loto_min:+.1f} to {100 * u.underdog_win_loto_max:+.1f}",
                                         "significant": bool(u.underdog_win_significant_under_every_loto_exclusion)}
    rows.append(("Leave one tournament out (range)", cells))

    cells = {}
    for fmt, outcome in both:
        r = c10.loc[(fmt, outcome, "baseline", "dyadic")]
        cells[(fmt, outcome)] = _ci(r.ame_pp, r.ci_lower_pp, r.ci_upper_pp)
    rows.append(("Clustering on player identity", cells))

    cells = {}
    for fmt, outcome in both:
        r = wild.loc[(fmt, outcome)]
        cells[(fmt, outcome)] = {"text": f"{r.tourney_wcb_coef_pp:+.1f} ({_p(r.tourney_wcb_pvalue)})", "significant": bool(r.tourney_wcb_significant)}
    rows.append(("Tournament-level wild bootstrap", cells))

    cells = {}
    for fmt, outcome in both:
        r = mixed.loc[(fmt, outcome)]
        cells[(fmt, outcome)] = _ci(r.linear_mixed_ame_pp, r.linear_mixed_ci_lower_pp, r.linear_mixed_ci_upper_pp)
    rows.append(("Mixed model, player and tournament intercepts", cells))

    cells = {}
    for fmt, outcome in both:
        r = c11.loc[(fmt, outcome)]
        cells[(fmt, outcome)] = _ci(r.coef_pp, r.ci_lower_pp, r.ci_upper_pp)
    rows.append(("Player fixed effects", cells))

    cells = {}
    for fmt in FMTS:
        r = c10.loc[(fmt, "draw", "plus_gap", "two_way")]
        cells[(fmt, "draw")] = _ci(r.ame_pp, r.ci_lower_pp, r.ci_upper_pp)
    rows.append(("Rating gap added to the draw model", cells))

    cells = {}
    for fmt in FMTS:
        r = struct[(struct.time_control == fmt) & struct.model.str.startswith("+ structure")].iloc[0]
        cells[(fmt, "draw")] = _ci(r.ame_pp, r.ci_lower_pp, r.ci_upper_pp)
    rows.append(("Tournament-structure covariate", cells))

    for label, key in (("Round-robins only", "round-robin"), ("Swiss tournaments only", "swiss"), ("Knockouts only", "knockout")):
        cells = {}
        for fmt in FMTS:
            hit = struct[(struct.time_control == fmt) & (struct.model == "within-structure") & (struct.structure == key)]
            if len(hit):
                r = hit.iloc[0]
                cells[(fmt, "draw")] = _ci(r.ame_pp, r.ci_lower_pp, r.ci_upper_pp)
        rows.append((label, cells))

    for label, key in (("Players rated 2500 and above", "elite"), ("Over-the-board Chess960 only", "OTB only")):
        cells = {}
        for fmt in FMTS:
            if key == "OTB only" and fmt == "classical":
                continue  # classical Chess960 is entirely over the board: the check changes nothing
            r = sub[sub.scenario.str.contains(key) & (sub.format == fmt)].iloc[0]
            cells[(fmt, "draw")] = _ci(r.draw_ame_pp, r.draw_ci_lower_pp, r.draw_ci_upper_pp)
            cells[(fmt, "underdog_win")] = _ci(r.underdog_ame_pp, r.underdog_ci_lower_pp, r.underdog_ci_upper_pp)
        rows.append((label, cells))

    for t in (50, 200):
        cells = {}
        for fmt, outcome in both:
            r = thr.loc[(fmt, t, outcome)]
            cells[(fmt, outcome)] = _ci(r.ame_pp, r.ci_lower_pp, r.ci_upper_pp)
        rows.append((f"Close-game threshold of {t} Elo", cells))
    return rows


def main() -> pd.DataFrame:
    blocks = {"opening": build_opening_rows(), "outcomes": build_outcome_rows()}
    records = []
    for name, groups in PANELS:
        for label, cells in blocks[name]:
            for _, key in groups:
                for fmt in FMTS:
                    c = cells.get((fmt, key), {})
                    records.append({"panel": name, "check": label, "format": fmt, "estimate": key,
                                    "text": c.get("text", ""), "significant": c.get("significant", "")})
    out = pd.DataFrame(records)
    path = FIGURES_DIR / "fig_robustness_grid.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"\n-> wrote {path}")
    return out


if __name__ == "__main__":
    main()
