"""Check 2: full (time control, rating band) listing for Claim 2's
variance comparison, reconciling the directional "larger Chess960 spread"
count against the "17 testable bands" count used elsewhere. Reads only
the existing c2_results.csv. Writes data/results/review_checks/check2_bands.csv.
Modifies nothing.
"""
from __future__ import annotations

import pandas as pd

from pipeline.config import REVIEW_CHECKS_DIR

df = pd.read_csv("data/results/c2_results.csv", comment="#")

df["larger_spread_in_chess960"] = df["sd_freestyle"] > df["sd_standard"]
df["brown_forsythe_ran"] = df["p_value"].notna()
df["brown_forsythe_significant_p05"] = df["p_value"] < 0.05
df["clears_p_0001"] = df["p_value"] < 0.0001
df["player_clustered_ci_available"] = df["status"] == "ok"
df["counted_in_text_17_testable"] = df["status"] == "ok"

cols = ["format", "band", "n_freestyle", "n_standard", "sd_freestyle", "sd_standard",
        "larger_spread_in_chess960", "brown_forsythe_ran", "p_value",
        "brown_forsythe_significant_p05", "clears_p_0001", "status",
        "player_clustered_ci_available", "counted_in_text_17_testable"]
out = df[cols]
out.to_csv(REVIEW_CHECKS_DIR / "check2_bands.csv", index=False)

print(out.to_string(index=False))
print()
print("n bands with larger Chess960 spread (directional):",
      int(df["larger_spread_in_chess960"].sum()), "/ 18")
print("n bands where Brown-Forsythe actually ran (p_value not NaN):",
      int(df["brown_forsythe_ran"].sum()), "/ 18")
print("n bands counted in METHODOLOGY's '17 testable' (status == 'ok'):",
      int((df["status"] == "ok").sum()), "/ 18")
print("n bands significant at p<0.05 among ALL 18 (not just the 17 'testable'):",
      int(df["brown_forsythe_significant_p05"].sum()), "/ 18")
print("n bands clearing p<0.0001 among ALL 18:", int(df["clears_p_0001"].sum()), "/ 18")
excluded = df[df["status"] != "ok"]
print("\nBand(s) excluded from the '17 testable' count:")
print(excluded[["format", "band", "p_value", "status"]].to_string(index=False))
