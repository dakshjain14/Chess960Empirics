"""Close-game draw AME with tournament Structure as a covariate -- uses the
Structure column now on both manifests (see pipeline/analysis/structure_tagger.py and
data/results/structure_review.csv), carried through manifest_loader.py's
generic column passthrough into event_list.csv's "structure" column.

Three models per time control, all on the full |ΔElo|<=100 close-game
sample (not a hand-picked subset):
  1. primary: draw ~ C(corpus) + avg_rating (no structure term) -- same
     specification c3_close_game_drawrate.py's primary AME uses.
  2. + C(structure): adds structure as a categorical covariate, fit on the
     subset with a known structure (round-robin/swiss/knockout/team/other;
     "unknown" rows excluded, since an unknown category isn't informative
     as a covariate level).
  3. within-structure: for every structure category that has close games
     in BOTH corpora for this time control, refit model 1 restricted to
     just that structure's games, to see whether the Chess960 AME holds
     within each pairing structure on its own, not just pooled.

All three use two-way (White-player x Black-player) cluster-robust SEs on
the AME, the same construction c3_close_game_drawrate.py uses.

Writes data/results/c3_close_game_ame_by_structure.csv. Reads only tracked
scalars Parquet files and the two manifests. Modifies nothing else.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.c3_close_game_ame_by_structure
"""
from __future__ import annotations

import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.stats.sandwich_covariance as swc

from pipeline import run_pipeline as rp
from pipeline.config import FREESTYLE_MANIFEST_PATH, RESULTS_DIR, STANDARD_MANIFEST_PATH
from pipeline.ingest import manifest_loader

_WHITE, _BLACK, _DRAW = "1-0", "0-1", "1/2-1/2"
GAP_MAX = 100.0
KNOWN_STRUCTURES = ["round-robin", "swiss", "knockout", "team", "other"]


def _structure_map() -> dict[tuple[str, str], str]:
    manifest = manifest_loader.load_manifest(FREESTYLE_MANIFEST_PATH, STANDARD_MANIFEST_PATH)
    return {
        (row["corpus"], str(row["event"])): str(row["Structure"]).lower()
        for _, row in manifest.iterrows()
    }


def load_close_sample(fmt: str, struct_map: dict[tuple[str, str], str]) -> pd.DataFrame:
    frames = []
    for corpus in ("freestyle", "standard"):
        path = rp._paths(corpus, fmt, None)["scalars"]
        df = pd.read_parquet(path)
        df = df[df["result"].isin([_WHITE, _BLACK, _DRAW])].copy()
        we = pd.to_numeric(df["white_elo"], errors="coerce")
        be = pd.to_numeric(df["black_elo"], errors="coerce")
        df = df[we.notna() & be.notna()].copy()
        we, be = we[df.index], be[df.index]
        df["_gap"] = (we - be).abs()
        df["_avg_rating"] = (we + be) / 2.0
        df["_draw"] = (df["result"] == _DRAW).astype(float)
        df["_corpus"] = corpus
        df["_structure"] = [struct_map.get((corpus, e), "unknown") for e in df["source_event"]]
        frames.append(df[df["_gap"] <= GAP_MAX])
    return pd.concat(frames, ignore_index=True)


def fit_ame(df: pd.DataFrame, extra_terms: str = "") -> dict | None:
    """Chess960 AME with two-way player-clustered 95% CI, or None if
    unfittable (e.g. only one corpus present in the subset)."""
    if df["_corpus"].nunique() < 2:
        return None
    formula = f"_draw ~ C(_corpus, Treatment(reference='standard')) + _avg_rating{extra_terms}"
    try:
        fit = smf.logit(formula, data=df).fit(disp=0)
        g1 = df["white_player"].astype("category").cat.codes.to_numpy()
        g2 = df["black_player"].astype("category").cat.codes.to_numpy()
        cov2way, _, _ = swc.cov_cluster_2groups(fit, g1, g2)
        fit._results.cov_params_default = cov2way
    except Exception:
        return None
    margeff = fit.get_margeff(at="overall", method="dydx")
    sf = margeff.summary_frame()
    row = [i for i in sf.index if "corpus" in i.lower()]
    if not row:
        return None
    r = sf.loc[row[0]]
    hi_col = "Cont. Int. Hi." if "Cont. Int. Hi." in r else sf.columns[-1]
    return {
        "n": len(df), "ame_pp": float(r["dy/dx"]) * 100,
        "ci_lower_pp": float(r["Conf. Int. Low"]) * 100, "ci_upper_pp": float(r[hi_col]) * 100,
    }


def main() -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    struct_map = _structure_map()

    # counts by corpus x time control x structure -- collinearity check
    count_rows = []
    all_rows = []
    for fmt in ("classical", "rapid"):
        df = load_close_sample(fmt, struct_map)
        ct = df.groupby(["_corpus", "_structure"]).size()
        for (corpus, structure), n in ct.items():
            count_rows.append({"corpus": corpus, "time_control": fmt, "structure": structure, "n_close_games": int(n)})

        r_base = fit_ame(df)
        if r_base is not None:
            all_rows.append({"time_control": fmt, "model": "primary (no structure covariate)", "structure": "-", **r_base})

        df_known = df[df["_structure"].isin(KNOWN_STRUCTURES)].copy()
        r_cov = fit_ame(df_known, " + C(_structure)") if df_known["_structure"].nunique() >= 2 else None
        if r_cov is not None:
            all_rows.append({
                "time_control": fmt, "model": "+ structure covariate (known-structure subset)",
                "structure": "-", **r_cov,
            })

        for structure in KNOWN_STRUCTURES:
            sub = df[df["_structure"] == structure]
            corpora_present = set(sub["_corpus"].unique())
            if {"freestyle", "standard"} <= corpora_present:
                r = fit_ame(sub)
                if r is not None:
                    all_rows.append({"time_control": fmt, "model": "within-structure", "structure": structure, **r})

    counts_df = pd.DataFrame(count_rows).sort_values(["time_control", "corpus", "structure"]).reset_index(drop=True)
    results_df = pd.DataFrame(all_rows)

    out_path = RESULTS_DIR / "c3_close_game_ame_by_structure.csv"
    results_df.to_csv(out_path, index=False)

    print("=== Close-game counts by corpus x time control x structure (collinearity check) ===")
    pivot = counts_df.pivot_table(index=["time_control", "structure"], columns="corpus",
                                   values="n_close_games", fill_value=0)
    print(pivot.to_string())

    print("\n=== Chess960 AME, close-game draw model, by structure specification ===")
    print(results_df.round(3).to_string(index=False))
    print(f"\n-> wrote {out_path} ({len(results_df)} rows)")

    return results_df


if __name__ == "__main__":
    main()
