"""Sign-recovery test for mixed_effects_check.py's two mixed-model fitters,
on synthetic data with a known corpus effect and known crossed random
intercepts (White player, Black player, tournament)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.analysis.mixed_effects_check import fit_linear_mixed, fit_logistic_mixed


def _synthetic_draw_data(n=400, corpus_effect=-1.2, seed=0) -> pd.DataFrame:
    """n close games, half freestyle half standard, with a known negative
    corpus_effect on draw log-odds (freestyle draws less), plus random
    White/Black/tournament intercepts and a rating covariate -- mirrors
    load_draw_sample()'s column names so the fitters need no special-casing."""
    rng = np.random.default_rng(seed)
    corpus = np.where(rng.random(n) < 0.5, "freestyle", "standard")
    white_player = rng.integers(0, 40, n).astype(str)
    black_player = rng.integers(0, 40, n).astype(str)
    source_event = rng.integers(0, 8, n).astype(str)
    avg_rating = rng.normal(2400, 150, n)

    white_fx = {str(i): rng.normal(0, 0.4) for i in range(40)}
    black_fx = {str(i): rng.normal(0, 0.4) for i in range(40)}
    event_fx = {str(i): rng.normal(0, 0.4) for i in range(8)}

    lin = (
        0.2
        + np.where(corpus == "freestyle", corpus_effect, 0.0)
        + (avg_rating - 2400) / 100.0 * 0.05
        + np.array([white_fx[p] for p in white_player])
        + np.array([black_fx[p] for p in black_player])
        + np.array([event_fx[e] for e in source_event])
    )
    prob = 1.0 / (1.0 + np.exp(-lin))
    draw = (rng.random(n) < prob).astype(float)

    return pd.DataFrame({
        "corpus": corpus,
        "white_player": white_player,
        "black_player": black_player,
        "source_event": source_event,
        "avg_rating": avg_rating,
        "draw": draw,
    })


def test_linear_mixed_recovers_negative_corpus_sign():
    df = _synthetic_draw_data(corpus_effect=-1.2, seed=0)
    result = fit_linear_mixed(df, "draw")
    assert result["ame_pp"] < 0


def test_linear_mixed_recovers_positive_corpus_sign():
    df = _synthetic_draw_data(corpus_effect=+1.2, seed=1)
    result = fit_linear_mixed(df, "draw")
    assert result["ame_pp"] > 0


def test_logistic_mixed_recovers_negative_corpus_sign():
    df = _synthetic_draw_data(corpus_effect=-1.2, seed=0)
    result = fit_logistic_mixed(df, "draw")
    assert result["coef_log_odds"] < 0
    assert result["implied_pp"] < 0
