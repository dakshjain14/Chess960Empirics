"""Tests for check10_clustering_gap.dyadic_cluster_cov."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.stats.sandwich_covariance as swc

from pipeline.review_checks.check10_clustering_gap import dyadic_cluster_cov


def test_dyadic_equals_two_way_when_colours_never_mix():
    """When no player ever appears in both colours, a player's games are
    all captured under a single role (white-only or black-only), so the
    dyadic player-identity clustering has nothing extra to link across
    colours and collapses to the ordinary two-way White-cluster x
    Black-cluster sandwich (statsmodels' cov_cluster_2groups, unadjusted
    -- dyadic_cluster_cov applies no finite-sample correction factor, so
    the comparison here also disables cov_cluster_2groups's default one)."""
    rng = np.random.default_rng(0)
    n = 400
    white_players = rng.choice([f"W{i}" for i in range(15)], size=n)
    black_players = rng.choice([f"B{i}" for i in range(15)], size=n)  # disjoint pools from white
    x = rng.normal(size=n)
    logit = 0.3 * x
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logit))).astype(float)
    df = pd.DataFrame({"y": y, "x": x, "white_player": white_players, "black_player": black_players})

    fit = smf.logit("y ~ x", data=df).fit(disp=0)

    dyadic = dyadic_cluster_cov(fit, df["white_player"].to_numpy(), df["black_player"].to_numpy())

    g1 = df["white_player"].astype("category").cat.codes.to_numpy()
    g2 = df["black_player"].astype("category").cat.codes.to_numpy()
    two_way, _, _ = swc.cov_cluster_2groups(fit, g1, g2, use_correction=False)

    np.testing.assert_allclose(dyadic, two_way, rtol=1e-10, atol=1e-12)


def test_dyadic_differs_when_a_player_switches_colour():
    """Sanity check that the test above isn't vacuous: once a player can
    appear as both white and black, linking their games across colours
    (dyadic) is a materially different cluster structure from treating
    their white-side and black-side appearances as two unrelated
    cluster dimensions (two-way)."""
    rng = np.random.default_rng(1)
    n = 400
    pool = [f"P{i}" for i in range(15)]
    white_players = rng.choice(pool, size=n)
    black_players = rng.choice(pool, size=n)  # same pool -- players switch colours
    x = rng.normal(size=n)
    logit = 0.3 * x
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logit))).astype(float)
    df = pd.DataFrame({"y": y, "x": x, "white_player": white_players, "black_player": black_players})

    fit = smf.logit("y ~ x", data=df).fit(disp=0)

    dyadic = dyadic_cluster_cov(fit, df["white_player"].to_numpy(), df["black_player"].to_numpy())

    g1 = df["white_player"].astype("category").cat.codes.to_numpy()
    g2 = df["black_player"].astype("category").cat.codes.to_numpy()
    two_way, _, _ = swc.cov_cluster_2groups(fit, g1, g2, use_correction=False)

    assert not np.allclose(dyadic, two_way, rtol=1e-6, atol=1e-8)
