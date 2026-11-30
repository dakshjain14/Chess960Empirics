"""Claim 3/4 outcome model for the tournament simulator: a multinomial
logistic fit of game result (White win / draw / Black win) on rating
difference (White - Black) and its square, per (corpus, format), over the
FULL decisive-or-draw sample -- not restricted to |gap| <= 100, so the
simulator can price games at any rating gap a round-robin field produces.

Same base exclusions as c3_close_game_drawrate.load()/c5_upset_tests.py
(decisive-or-draw results only, both Elos parseable) minus the |gap| <= 100
restriction those two primary tests apply. Reads only tracked scalars
Parquet files. Writes nothing itself -- callers decide where coefficients/
predictions land (run_simulation.py writes them under
data/results/simulation/).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from pipeline import run_pipeline as rp

_WHITE, _BLACK, _DRAW = "1-0", "0-1", "1/2-1/2"
_RESULT_CODE = {_BLACK: 0, _DRAW: 1, _WHITE: 2}  # ordered: Black win < draw < White win
PRED_DELTAS = (-300, -200, -100, -50, 0, 50, 100, 200, 300)


def load_sample(corpus: str, fmt: str, source_type: str | None = None,
                 min_elo: float | None = None) -> pd.DataFrame:
    """Full decisive-or-draw sample for (corpus, fmt), no gap restriction.
    source_type="otb" restricts to over-the-board rows (robustness check);
    min_elo, if given, requires BOTH players at or above it (robustness
    check)."""
    path = rp._paths(corpus, fmt, None)["scalars"]
    df = pd.read_parquet(path)
    if source_type is not None and "source_type" in df.columns:
        df = df[df["source_type"] == source_type]
    df = df[df["result"].isin([_WHITE, _BLACK, _DRAW])].copy()
    we = pd.to_numeric(df["white_elo"], errors="coerce")
    be = pd.to_numeric(df["black_elo"], errors="coerce")
    df = df[we.notna() & be.notna()].copy()
    we, be = we[df.index], be[df.index]
    if min_elo is not None:
        keep = (we >= min_elo) & (be >= min_elo)
        df, we, be = df[keep], we[keep], be[keep]
    df["white_elo"] = we
    df["black_elo"] = be
    df["delta"] = we - be
    df["delta_sq"] = df["delta"] ** 2
    df["result_code"] = df["result"].map(_RESULT_CODE)
    return df


def fit_model(df: pd.DataFrame):
    """MNLogit of result_code ~ delta + delta_sq, base category = draw (1),
    so the two fitted equations are White-win-vs-draw and Black-win-vs-draw
    log-odds. Returns the fitted MNLogitResults."""
    y = df["result_code"].to_numpy()
    X = sm.add_constant(df[["delta", "delta_sq"]].astype(float))
    # MNLogit's own base-category selection is the lowest-coded class (0 =
    # Black win) by default; reindex so draw (1) is the reference, which
    # makes both fitted equations directly interpretable as "vs. draw".
    y_reordered = np.where(y == 1, 0, np.where(y == 2, 1, 2))  # draw->0, white->1, black->2
    model = sm.MNLogit(y_reordered, X)
    fit = model.fit(disp=0, maxiter=200)
    return fit


def predict_probs(fit, deltas) -> pd.DataFrame:
    """P(white win), P(draw), P(black win) at each delta in `deltas`."""
    deltas = np.asarray(deltas, dtype=float)
    X = sm.add_constant(pd.DataFrame({"delta": deltas, "delta_sq": deltas ** 2}), has_constant="add")
    probs = fit.predict(X)  # columns ordered [draw(0), white(1), black(2)]
    probs = np.asarray(probs)
    return pd.DataFrame({
        "delta": deltas,
        "p_white": probs[:, 1],
        "p_draw": probs[:, 0],
        "p_black": probs[:, 2],
    })


def predict_probs_continuous(fit, deltas: np.ndarray) -> np.ndarray:
    """Vectorized P(white, draw, black) for an arbitrary array of deltas,
    returned as an (n, 3) array in [white, draw, black] column order, for
    use inside the simulator (not written to CSV)."""
    X = sm.add_constant(pd.DataFrame({"delta": deltas, "delta_sq": deltas ** 2}), has_constant="add")
    probs = np.asarray(fit.predict(X))  # [draw, white, black]
    return probs[:, [1, 0, 2]]


def coefficient_table(fit, label: dict) -> pd.DataFrame:
    params = fit.params  # index: const/delta/delta_sq, columns: [white_eq, black_eq] (vs draw)
    bse = fit.bse
    rows = []
    for eq_idx, eq_name in enumerate(("white_vs_draw", "black_vs_draw")):
        for term in params.index:
            rows.append({
                **label, "equation": eq_name, "term": term,
                "coef": float(params.loc[term, eq_idx]),
                "se": float(bse.loc[term, eq_idx]),
                "p_value": float(fit.pvalues.loc[term, eq_idx]),
            })
    return pd.DataFrame(rows)
