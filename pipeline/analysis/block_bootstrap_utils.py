"""Shared player-block bootstrap helper for the restructured-paper analyses
(c9_time_per_move.py, named_players.py, and the new figure scripts). Not
used by any existing reported result -- a new, additive module, not a
modification of hypothesis_tests.py.

player_block_diff_ci computes the Chess960-minus-standard difference-in-
means CI for a per-player-side statistic, resampling each corpus's PLAYER
identities independently (the same single-dimension "player-block"
construction hypothesis_tests.cluster_bootstrap_ci uses for one sample,
extended here to a two-sample difference) -- not pipeline.analysis.
volatility's two-way White/Black bootstrap, which is for per-GAME
statistics with two players per row; these analyses are per-player-SIDE.
"""
from __future__ import annotations

import numpy as np

from pipeline.config import BOOTSTRAP_ITERATIONS, DEFAULT_SEED


def _cluster_boot_means(values: np.ndarray, clusters: np.ndarray, n_iterations: int, rng: np.random.Generator) -> np.ndarray:
    uniq, inv = np.unique(clusters, return_inverse=True)
    k = uniq.size
    if k <= 1:
        return np.full(n_iterations, np.nan)
    sums = np.bincount(inv, weights=values, minlength=k)
    counts = np.bincount(inv, minlength=k).astype(float)
    idx = rng.integers(0, k, size=(n_iterations, k))
    boot_sums = sums[idx].sum(axis=1)
    boot_counts = counts[idx].sum(axis=1)
    return boot_sums / boot_counts


def player_block_diff_ci(
    fs_values: np.ndarray, fs_players: np.ndarray,
    std_values: np.ndarray, std_players: np.ndarray,
    n_iterations: int = BOOTSTRAP_ITERATIONS, seed: int = DEFAULT_SEED,
) -> dict:
    """(point, ci_lower, ci_upper) for mean(fs_values) - mean(std_values),
    each side resampled by its own player-block bootstrap. NaNs in either
    array are dropped (paired with their own player id) before bootstrapping."""
    fs_values = np.asarray(fs_values, dtype=float)
    std_values = np.asarray(std_values, dtype=float)
    fs_mask = ~np.isnan(fs_values)
    std_mask = ~np.isnan(std_values)
    fs_values, fs_players = fs_values[fs_mask], np.asarray(fs_players)[fs_mask]
    std_values, std_players = std_values[std_mask], np.asarray(std_players)[std_mask]

    if len(fs_values) == 0 or len(std_values) == 0:
        return {"n_chess960": len(fs_values), "n_standard": len(std_values),
                "mean_chess960": float("nan"), "mean_standard": float("nan"),
                "diff": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}

    boot_fs = _cluster_boot_means(fs_values, fs_players, n_iterations, np.random.default_rng(seed))
    boot_std = _cluster_boot_means(std_values, std_players, n_iterations, np.random.default_rng(seed + 1))
    diff_boot = boot_fs - boot_std
    lo, hi = np.nanpercentile(diff_boot, [2.5, 97.5])
    return {
        "n_chess960": len(fs_values), "n_standard": len(std_values),
        "mean_chess960": float(fs_values.mean()), "mean_standard": float(std_values.mean()),
        "diff": float(fs_values.mean() - std_values.mean()),
        "ci_lower": float(lo), "ci_upper": float(hi),
    }


def player_block_mean_ci(values: np.ndarray, players: np.ndarray, n_iterations: int = BOOTSTRAP_ITERATIONS, seed: int = DEFAULT_SEED) -> tuple[float, float, float]:
    """(mean, ci_lower, ci_upper) for one sample's player-block bootstrap mean."""
    values = np.asarray(values, dtype=float)
    mask = ~np.isnan(values)
    values, players = values[mask], np.asarray(players)[mask]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    boot = _cluster_boot_means(values, players, n_iterations, np.random.default_rng(seed))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)
