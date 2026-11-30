"""Check 1: sign/coding of the Claim 2 interaction theta.

Reads only pipeline/analysis/hypothesis_tests.py (source) and the existing
rating_accuracy_gradient_results.csv (tracked result). Writes
data/results/review_checks/check1_sign.csv. Modifies nothing.
"""
from __future__ import annotations

import pandas as pd

from pipeline.config import REVIEW_CHECKS_DIR

RESULTS = pd.read_csv("data/results/rating_accuracy_gradient_results.csv", comment="#")

rows = []
for _, r in RESULTS.iterrows():
    fmt = r["format"]
    c_slope = r["chess960_slope"]
    s_slope = r["standard_slope"]
    theta = r["interaction_coefficient"]
    # model: opening_acpl ~ own_rating + corpus_standard + own_rating:corpus_standard
    # corpus_standard = 1 for standard, 0 (reference) for Chess960 -- see
    # hypothesis_tests.py's test_rating_accuracy_gradient(), pooled fit.
    # theta is therefore (standard_slope - chess960_slope), in per-1-point
    # units; the displayed slopes are rescaled x100 (per-100-points).
    implied_theta_per100 = (s_slope - c_slope)
    implied_theta_per1 = implied_theta_per100 / 100.0
    rows.append({
        "format": fmt,
        "chess960_slope_per100": c_slope,
        "standard_slope_per100": s_slope,
        "coding": "corpus_standard=1 for standard, 0 (reference) for Chess960",
        "theta_formula": "standard_slope - chess960_slope",
        "implied_theta_per100pts": implied_theta_per100,
        "implied_theta_per1pt": implied_theta_per1,
        "reported_interaction_coefficient_per1pt": theta,
        "matches": abs(implied_theta_per1 - theta) < 1e-6,
        "sign_in_table2_table4": "+" if theta > 0 else "-",
    })

out = pd.DataFrame(rows)
out.to_csv(REVIEW_CHECKS_DIR / "check1_sign.csv", index=False)
print(out.to_string(index=False))
