"""Check 11: does the Chess960 effect on close-game outcomes survive when
it is identified only from players who appear in both corpora (external
review)?

Reuses C3's and C5's own sample-loading exactly (pipeline.analysis.
c3_close_game_drawrate.load for the draw sample, pipeline.analysis.
c5_upset_tests.load_close for the underdog-win sample) so the game counts
match the paper's close-game sample (|rating gap| <= 100) exactly.

For each time control and outcome, fits three linear probability models
(OLS, so the Chess960 coefficient is already the AME, in probability
units) with two-way White-player x Black-player cluster-robust SEs (the
same swc.cov_cluster_2groups construction C3/C5's fit_ame uses):

  (a) Baseline: outcome ~ chess960 + avg_rating (+ abs_gap for underdog_win).
  (b) Player fixed effects: (a) plus one dummy per player, set to 1 when
      that player is White OR Black in the game (so each game switches on
      two dummies, and the dummies absorb only additive, time-invariant
      player skill -- the chess960 coefficient is then identified solely
      from players seen in both corpora, since a player appearing in only
      one corpus has a dummy that perfectly fits their games either way).
      One player's dummy is dropped as the reference, since the player
      dummies otherwise sum to a constant 2 for every game (each game has
      exactly two participants), which is collinear with the intercept.
  (c) Matched subsample: (a) restricted to games in which BOTH players
      appear in both corpora for that time control and outcome sample.

Writes data/results/review_checks/check11_player_fixed_effects.csv.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.review_checks.check11_player_fixed_effects
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.stats.sandwich_covariance as swc
from scipy import stats as scipy_stats

from pipeline.analysis import c3_close_game_drawrate as c3
from pipeline.analysis import c5_upset_tests as c5
from pipeline.config import FORMATS, REVIEW_CHECKS_DIR

EXPECTED_N = {
    ("classical", "draw"): 2237, ("rapid", "draw"): 2805,
    ("classical", "underdog_win"): 2228, ("rapid", "underdog_win"): 2783,
}
_Z = scipy_stats.norm.ppf(0.975)


def load_draw_sample(fmt: str) -> pd.DataFrame:
    fs, std = c3.load("freestyle", fmt), c3.load("standard", fmt)
    pooled = pd.concat([fs, std], ignore_index=True)
    return pooled.rename(columns={"_draw": "outcome", "_avg_rating": "avg_rating"})


def load_underdog_sample(fmt: str) -> pd.DataFrame:
    fs, _, _ = c5.load_close("freestyle", fmt)
    std, _, _ = c5.load_close("standard", fmt)
    pooled = pd.concat([fs, std], ignore_index=True)
    return pooled.rename(columns={"underdog_win": "outcome"})


def both_corpora_players(df: pd.DataFrame) -> set:
    fs_players = set(df.loc[df._corpus == "freestyle", "white_player"]) | set(df.loc[df._corpus == "freestyle", "black_player"])
    std_players = set(df.loc[df._corpus == "standard", "white_player"]) | set(df.loc[df._corpus == "standard", "black_player"])
    return fs_players & std_players


def _connected_components(white: pd.Series, black: pd.Series) -> dict:
    """Union-find over the player graph (an edge per game, between its
    White and Black player) -- returns {player: component_id}. The games
    here span two otherwise-disconnected corpora, so this graph generally
    has many components, not one."""
    players = sorted(set(white) | set(black))
    idx = {p: i for i, p in enumerate(players)}
    parent = list(range(len(players)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for w, b in zip(white, black):
        ra, rb = find(idx[w]), find(idx[b])
        if ra != rb:
            parent[ra] = rb
    return {p: find(idx[p]) for p in players}


def player_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """One column per player, 1 if that player is White or Black in the
    game. A player fixed effect is only identified up to an additive
    constant within its own connected component of the player graph (who
    played whom), so one (the most frequent) player's column per component
    is dropped as that component's reference -- dropping only one column
    overall would leave the design rank-deficient whenever the graph has
    more than one component, which it does here."""
    white = pd.get_dummies(df["white_player"])
    black = pd.get_dummies(df["black_player"])
    dummies = white.add(black, fill_value=0.0).astype(float)
    dummies = dummies.reindex(sorted(dummies.columns), axis=1)

    component = _connected_components(df["white_player"], df["black_player"])
    counts = dummies.sum()
    by_component: dict[int, list[str]] = {}
    for player in dummies.columns:
        by_component.setdefault(component[player], []).append(player)
    references = [counts.loc[players].idxmax() for players in by_component.values()]
    return dummies.drop(columns=references)


def fit_lpm(df: pd.DataFrame, extra_covariates: list[str], player_fe: bool) -> dict:
    X = pd.DataFrame({"chess960": (df["_corpus"] == "freestyle").astype(float)}, index=df.index)
    for col in extra_covariates:
        X[col] = df[col].to_numpy()
    if player_fe:
        X = pd.concat([X, player_dummies(df)], axis=1)
    X = sm.add_constant(X, has_constant="add")
    y = df["outcome"].astype(float)
    fit = sm.OLS(y, X).fit()

    g1 = df["white_player"].astype("category").cat.codes.to_numpy()
    g2 = df["black_player"].astype("category").cat.codes.to_numpy()
    cov, _, _ = swc.cov_cluster_2groups(fit, g1, g2)
    j = list(X.columns).index("chess960")
    coef = float(fit.params.iloc[j])
    se = float(np.sqrt(cov[j, j]))
    lo, hi = coef - _Z * se, coef + _Z * se
    p = float(2 * (1 - scipy_stats.norm.cdf(abs(coef / se))))
    return {"coef_pp": coef * 100.0, "ci_lower_pp": lo * 100.0, "ci_upper_pp": hi * 100.0, "p_value": p}


def check_sample(fmt: str, outcome: str, df: pd.DataFrame) -> None:
    n = len(df)
    expected = EXPECTED_N[(fmt, outcome)]
    if n != expected:
        raise SystemExit(f"STOP: {fmt} {outcome} sample has n={n}, expected {expected} -- loaders diverged from the paper's sample.")


def run_one(fmt: str, outcome: str, df: pd.DataFrame, extra_covariates: list[str]) -> list[dict]:
    check_sample(fmt, outcome, df)
    both = both_corpora_players(df)
    matched = df[df.white_player.isin(both) & df.black_player.isin(both)]
    n_games_with_overlap_player = int((df.white_player.isin(both) | df.black_player.isin(both)).sum())
    n_players_total = len(set(df.white_player) | set(df.black_player))

    rows = []
    for model_name, run_df, fe in (
        ("baseline", df, False),
        ("player_fixed_effects", df, True),
        ("matched_subsample", matched, False),
    ):
        r = fit_lpm(run_df, extra_covariates, player_fe=fe)
        rows.append({
            "format": fmt, "outcome": outcome, "model": model_name, **r,
            "n_games": len(run_df),
            "n_players": len(set(run_df.white_player) | set(run_df.black_player)),
            "n_players_both_corpora": len(both),
            "n_games_involving_both_corpora_player": n_games_with_overlap_player,
        })
    return rows


def main() -> pd.DataFrame:
    REVIEW_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for fmt in FORMATS:
        rows += run_one(fmt, "draw", load_draw_sample(fmt), ["avg_rating"])
        rows += run_one(fmt, "underdog_win", load_underdog_sample(fmt), ["avg_rating", "abs_gap"])

    out = pd.DataFrame(rows)[["format", "outcome", "model", "coef_pp", "ci_lower_pp", "ci_upper_pp",
                               "p_value", "n_games", "n_players", "n_players_both_corpora",
                               "n_games_involving_both_corpora_player"]]
    path = REVIEW_CHECKS_DIR / "check11_player_fixed_effects.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(out.round(4).to_string(index=False))
    print(f"\n-> wrote {path}")
    return out


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\n[check11_player_fixed_effects] done in {time.time() - t0:.1f}s")
