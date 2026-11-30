"""Check 5: tournament-level inference for Claims 3 and 4 close-game AMEs.

Format is constant within a tournament (every Chess960 tournament is
Chess960, every standard tournament is standard), so the primary
two-way White x Black player-clustered SE doesn't directly address
tournament-level dependence. This check refits the same linear-probability
specification (draw ~ corpus + avg_rating; underdog_win ~ corpus +
avg_rating + abs_gap) with a wild cluster bootstrap (Rademacher weights,
9999 draws, null imposed on the corpus coefficient -- Cameron, Gelbach &
Miller 2008's WCB-R), clustered by tournament (source_event), and
separately by "dyad" (the unordered pair of White/Black player identities --
the closest single-cluster-dimension reading of "each player one cluster
regardless of colour" available without a bespoke multiway wild bootstrap).

Implemented on the LINEAR PROBABILITY specification, not the primary
logistic model -- wild cluster bootstrap theory and its fast closed-form
refit (precomputed (X'X)^-1 X') are built around OLS; refitting a logistic
MLE 9999 times per cell was judged out of scope here. This is flagged
explicitly; the mixed-effects check's existing logistic-vs-linear-mixed
comparison already shows the two specifications agree in direction and
significance on this same sample.

Reads only tracked scalars Parquet files. Writes
data/results/review_checks/check5_*.csv.
Modifies nothing existing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import run_pipeline as rp
from pipeline.config import REVIEW_CHECKS_DIR

_WHITE, _BLACK, _DRAW = "1-0", "0-1", "1/2-1/2"
GAP_MAX = 100.0
B = 9999
SEED = 12345


def load_draw_sample(fmt: str) -> pd.DataFrame:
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
    df = load_draw_sample(fmt)
    df = df[df["abs_gap"] > 0].copy()
    we = pd.to_numeric(df["white_elo"], errors="coerce")
    be = pd.to_numeric(df["black_elo"], errors="coerce")
    lower_is_white = we < be
    white_won = df["result"] == _WHITE
    black_won = df["result"] == _BLACK
    df["underdog_win"] = ((lower_is_white & white_won) | (~lower_is_white & black_won)).astype(float)
    return df


def _design(df: pd.DataFrame, outcome: str, extra: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    n = len(df)
    corpus_fs = (df["corpus"] == "freestyle").astype(float).to_numpy()
    cols = [np.ones(n), corpus_fs, df["avg_rating"].to_numpy() / 100.0]
    names = ["const", "corpus_fs", "avg_rating_s"]
    for e in extra:
        cols.append(df[e].to_numpy() / 100.0)
        names.append(f"{e}_s")
    X = np.column_stack(cols)
    y = df[outcome].to_numpy(dtype=float)
    return X, y, names


def _cluster_robust_se(X: np.ndarray, resid: np.ndarray, XtX_inv: np.ndarray, cluster_codes: np.ndarray,
                        j: int, n_clusters: int) -> float:
    """Standard one-way CRVE (Liang-Zeger sandwich), small-sample adjusted
    (G/(G-1))*((N-1)/(N-K)), for coefficient index j. Fully vectorized:
    per-cluster score sums via np.add.at, meat = scores.T @ scores -- no
    Python-level loop over clusters, since this runs inside a 9999-draw
    bootstrap."""
    n, k = X.shape
    Xu = X * resid[:, None]
    scores = np.zeros((n_clusters, k))
    np.add.at(scores, cluster_codes, Xu)
    meat = scores.T @ scores
    adj = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - k))
    cov = adj * XtX_inv @ meat @ XtX_inv
    return float(np.sqrt(cov[j, j]))


def wild_cluster_bootstrap(df: pd.DataFrame, outcome: str, extra: tuple[str, ...],
                            cluster_col: str, B: int = B, seed: int = SEED) -> dict:
    X, y, names = _design(df, outcome, extra)
    j = names.index("corpus_fs")
    n, k = X.shape

    clusters, cluster_codes = np.unique(df[cluster_col].to_numpy(), return_inverse=True)
    g = len(clusters)

    XtX_inv = np.linalg.inv(X.T @ X)
    Xt = X.T

    beta_full = XtX_inv @ (Xt @ y)
    resid_full = y - X @ beta_full
    se_full = _cluster_robust_se(X, resid_full, XtX_inv, cluster_codes, j, g)
    t_obs = beta_full[j] / se_full

    # restricted (null: corpus_fs coef = 0) fit, for WCB-R residuals
    keep = [i for i, nm in enumerate(names) if nm != "corpus_fs"]
    Xr = X[:, keep]
    XrtXr_inv = np.linalg.inv(Xr.T @ Xr)
    beta_r = XrtXr_inv @ (Xr.T @ y)
    yhat_r = Xr @ beta_r
    resid_r = y - yhat_r

    rng = np.random.default_rng(seed)
    t_boot = np.empty(B)
    for b in range(B):
        w = rng.choice([-1.0, 1.0], size=g)
        w_obs = w[cluster_codes]
        # WCB-R: null imposed (corpus_fs = 0) via restricted-model residuals
        # -- Cameron/Gelbach/Miller's recommended DGP for the p-value test.
        y_star = yhat_r + w_obs * resid_r
        beta_star = XtX_inv @ (Xt @ y_star)
        resid_star = y_star - X @ beta_star
        se_star = _cluster_robust_se(X, resid_star, XtX_inv, cluster_codes, j, g)
        t_boot[b] = beta_star[j] / se_star
    p_value = float(np.mean(np.abs(t_boot) >= abs(t_obs)))

    # WCB-U: unrestricted-model residuals, centered on the actual fitted
    # beta_full -- used only for the percentile CI (WCB-R's null-imposed
    # residuals center the bootstrap distribution near zero by construction
    # and are not a valid basis for a CI on the effect itself).
    beta_boot = np.empty(B)
    for b in range(B):
        w = rng.choice([-1.0, 1.0], size=g)
        w_obs = w[cluster_codes]
        y_star_u = X @ beta_full + w_obs * resid_full
        beta_star_u = XtX_inv @ (Xt @ y_star_u)
        beta_boot[b] = beta_star_u[j]
    ci_lo, ci_hi = np.percentile(beta_boot, [2.5, 97.5])

    return {
        "n": n, "n_clusters": g,
        "coef_pp": float(beta_full[j]) * 100.0,
        "crve_ci_lower_pp": float(beta_full[j] - 1.96 * se_full) * 100.0,
        "crve_ci_upper_pp": float(beta_full[j] + 1.96 * se_full) * 100.0,
        "wcb_p_value": p_value,
        "wcb_significant_p05": p_value < 0.05,
        "wcb_percentile_ci_lower_pp": float(ci_lo) * 100.0,
        "wcb_percentile_ci_upper_pp": float(ci_hi) * 100.0,
    }


def main() -> None:
    primary = {
        ("classical", "draw"): (-13.0746906, -21.8691266, -4.2800116),
        ("rapid", "draw"): (-17.6558390, -22.0220528, -13.2896253),
        ("classical", "underdog_win"): (1.6246317, -3.9556411, 7.2049044),
        ("rapid", "underdog_win"): (6.7245963, 3.3354076, 10.1137851),
    }

    rows = []
    for fmt in ("classical", "rapid"):
        draw_df = load_draw_sample(fmt)
        draw_df["dyad"] = draw_df[["white_player", "black_player"]].apply(
            lambda r: "||".join(sorted([str(r["white_player"]), str(r["black_player"])])), axis=1
        )
        ud_df = load_underdog_sample(fmt)
        ud_df["dyad"] = ud_df[["white_player", "black_player"]].apply(
            lambda r: "||".join(sorted([str(r["white_player"]), str(r["black_player"])])), axis=1
        )

        for outcome, df, extra in (
            ("draw", draw_df, ()),
            ("underdog_win", ud_df, ("abs_gap",)),
        ):
            n_tournaments = df["source_event"].nunique()
            n_dyads = df["dyad"].nunique()
            dyad_repeat_share = float((df["dyad"].value_counts() > 1).mean())

            r_tourn = wild_cluster_bootstrap(df, outcome, extra, "source_event")
            r_dyad = wild_cluster_bootstrap(df, outcome, extra, "dyad")
            p_ame, p_lo, p_hi = primary[(fmt, outcome)]

            rows.append({
                "format": fmt, "outcome": outcome, "n": r_tourn["n"],
                "n_tournament_clusters": n_tournaments, "n_dyad_clusters": n_dyads,
                "dyad_clusters_with_gt1_game_share": dyad_repeat_share,
                "primary_ame_pp": p_ame, "primary_ci_lower_pp": p_lo, "primary_ci_upper_pp": p_hi,
                "tourney_wcb_coef_pp": r_tourn["coef_pp"],
                "tourney_wcb_pvalue": r_tourn["wcb_p_value"],
                "tourney_wcb_ci_lower_pp": r_tourn["wcb_percentile_ci_lower_pp"],
                "tourney_wcb_ci_upper_pp": r_tourn["wcb_percentile_ci_upper_pp"],
                "tourney_wcb_significant": r_tourn["wcb_significant_p05"],
                "dyad_wcb_coef_pp": r_dyad["coef_pp"],
                "dyad_wcb_pvalue": r_dyad["wcb_p_value"],
                "dyad_wcb_ci_lower_pp": r_dyad["wcb_percentile_ci_lower_pp"],
                "dyad_wcb_ci_upper_pp": r_dyad["wcb_percentile_ci_upper_pp"],
                "dyad_wcb_significant": r_dyad["wcb_significant_p05"],
            })

    out = pd.DataFrame(rows)
    out.to_csv(REVIEW_CHECKS_DIR / "check5_wild_cluster.csv", index=False)
    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
