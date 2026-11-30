"""Claim 3 outcome volatility (METHODOLOGY.md's C3 section) and the
CPL>=100 opening-error ratio, both from tracked files only.

Writes outcome_volatility.csv: per (format, gap_bin), Var = w + d/4 -
(w+d/2)^2 (w = favorite win rate, d = draw rate) for each corpus, the
Chess960/standard ratio with a two-way (favourite-player x
underdog-player) cluster-bootstrap 95% CI, and a leave-one-tournament-out
range for the ratio.

Also writes cpl100_opening_tracked.csv: the Chess960-vs-standard ratio of
moves with CPL>=100 in the opening window (moves 1-15), from
per_move_data.parquet alone.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.volatility
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.analysis.c5_bin_table import BIN_LABELS
from pipeline.config import BOOTSTRAP_ITERATIONS, DEFAULT_SEED, FORMATS

N_BOOT = BOOTSTRAP_ITERATIONS
SWING_THRESHOLD_CP = 100.0


def cpl100_opening_counts(per_move_path: "str | None" = None) -> pd.DataFrame:
    """Chess960-vs-standard ratio of moves with CPL>=100 in the opening
    window (moves 1-15), computed from the tracked per_move_data.parquet
    alone.

    Counts are per game (summed over both sides' first 15 moves), averaged
    per (corpus, format). cpl is already capped and null only where no
    [%eval] pair exists for that move, so no extra coverage filter is
    applied here (a game with partial eval coverage still contributes over
    whatever moves have one).

    Writes cpl100_opening_tracked.csv: one row per format, with each
    corpus's mean count per game and the Chess960/standard ratio.
    """
    from pipeline.config import OPENING_WINDOW_MOVES, PROCESSED_DIR, RESULTS_DIR

    path = per_move_path or (PROCESSED_DIR / "per_move_data.parquet")
    pm = pd.read_parquet(path, columns=["game_id", "corpus", "format", "move_number", "cpl"])
    opening = pm[pm["move_number"] <= OPENING_WINDOW_MOVES].copy()
    opening["cpl100"] = opening["cpl"] >= SWING_THRESHOLD_CP
    per_game = opening.groupby(["game_id", "corpus", "format"])["cpl100"].sum().reset_index()
    summary = (
        per_game.groupby(["corpus", "format"])["cpl100"]
        .agg(mean_cpl100_per_game="mean", n_games="count")
        .reset_index()
    )

    rows = []
    for fmt in FORMATS:
        fs = summary[(summary.corpus == "freestyle") & (summary.format == fmt)]
        std = summary[(summary.corpus == "standard") & (summary.format == fmt)]
        fs_val = float(fs["mean_cpl100_per_game"].iloc[0]) if len(fs) else float("nan")
        std_val = float(std["mean_cpl100_per_game"].iloc[0]) if len(std) else float("nan")
        rows.append({
            "format": fmt,
            "chess960_mean_cpl100_per_game": fs_val,
            "standard_mean_cpl100_per_game": std_val,
            "chess960_n_games": int(fs["n_games"].iloc[0]) if len(fs) else 0,
            "standard_n_games": int(std["n_games"].iloc[0]) if len(std) else 0,
            "ratio_chess960_over_standard": fs_val / std_val if std_val else float("nan"),
        })
    out = pd.DataFrame(rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "cpl100_opening_tracked.csv"
    out.to_csv(out_path, index=False)
    print(out.round(4).to_string(index=False))
    print(f"\n[volatility] wrote {out_path.name} ({len(out)} rows)")
    return out


def cluster_codes(arr: np.ndarray) -> tuple[np.ndarray, int]:
    uniq, codes = np.unique(arr, return_inverse=True)
    return codes, uniq.size


def two_way_boot(
    values: np.ndarray, codes1: np.ndarray, n1: int, codes2: np.ndarray, n2: int,
    n_iterations: int, rng: np.random.Generator,
) -> np.ndarray:
    """Multiplicative two-way cluster bootstrap: each iteration
    independently resamples cluster-1 and cluster-2 identities (with
    replacement, same counts as original); a game's bootstrap weight is
    the product of how many times its two identities were drawn."""
    out = np.empty(n_iterations)
    for it in range(n_iterations):
        cnt1 = np.bincount(rng.integers(0, n1, size=n1), minlength=n1).astype(float)
        cnt2 = np.bincount(rng.integers(0, n2, size=n2), minlength=n2).astype(float)
        w = cnt1[codes1] * cnt2[codes2]
        wsum = w.sum()
        out[it] = float((w * values).sum() / wsum) if wsum > 0 else float("nan")
    return out


def _write_outcome_volatility() -> pd.DataFrame:
    from pipeline.config import RESULTS_DIR

    outcome_vol = outcome_volatility()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    vol_path = RESULTS_DIR / "outcome_volatility.csv"
    outcome_vol.to_csv(vol_path, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 260):
        print(outcome_vol.round(4).to_string(index=False))
    print(f"\n[volatility] wrote {vol_path.name} ({len(outcome_vol)} rows)")
    return outcome_vol


# ---------------------------------------------------------------------
# Claim 3 — outcome volatility: Var = w + d/4 - (w+d/2)^2 (w = favorite
# win rate, d = draw rate), mathematically equivalent to the draw-rate
# result at a fixed expected score: at a fixed w, Var increases as d
# falls, so a lower draw rate (C3's result) necessarily raises this
# variance whenever the win rate doesn't move enough to offset it.
# ---------------------------------------------------------------------


def _var_from_w_d(w, d):
    return w + d / 4.0 - (w + d / 2.0) ** 2


def outcome_volatility(n_iterations: int = N_BOOT, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    from pipeline.analysis.c5_bin_table import get_c34, prep

    def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        we = pd.to_numeric(out["white_elo"], errors="coerce")
        be = pd.to_numeric(out["black_elo"], errors="coerce")
        lower_is_white = we < be
        out["underdog_player"] = np.where(lower_is_white, out["white_player"], out["black_player"])
        out["favourite_player"] = np.where(lower_is_white, out["black_player"], out["white_player"])
        out["favourite_win"] = (~out["_lower_won"] & ~out["_draw"]).astype(float)
        out["draw_ind"] = out["_draw"].astype(float)
        return out

    rows = []
    for fmt in FORMATS:
        fs_all = add_indicators(prep(get_c34("freestyle", fmt)))
        std_all = add_indicators(prep(get_c34("standard", fmt)))
        for gb in BIN_LABELS:
            fs = fs_all[fs_all["_gap_bin"] == gb].reset_index(drop=True)
            std = std_all[std_all["_gap_bin"] == gb].reset_index(drop=True)

            w_fs, d_fs = fs["favourite_win"].mean(), fs["draw_ind"].mean()
            w_std, d_std = std["favourite_win"].mean(), std["draw_ind"].mean()
            var_fs, var_std = _var_from_w_d(w_fs, d_fs), _var_from_w_d(w_std, d_std)
            ratio_point = var_fs / var_std if var_std else float("nan")

            codes_fav_fs, n_fav_fs = cluster_codes(fs["favourite_player"].to_numpy())
            codes_und_fs, n_und_fs = cluster_codes(fs["underdog_player"].to_numpy())
            codes_fav_std, n_fav_std = cluster_codes(std["favourite_player"].to_numpy())
            codes_und_std, n_und_std = cluster_codes(std["underdog_player"].to_numpy())

            boot_w_fs = two_way_boot(fs["favourite_win"].to_numpy(), codes_fav_fs, n_fav_fs,
                                      codes_und_fs, n_und_fs, n_iterations, np.random.default_rng(seed))
            boot_d_fs = two_way_boot(fs["draw_ind"].to_numpy(), codes_fav_fs, n_fav_fs,
                                      codes_und_fs, n_und_fs, n_iterations, np.random.default_rng(seed))
            boot_w_std = two_way_boot(std["favourite_win"].to_numpy(), codes_fav_std, n_fav_std,
                                       codes_und_std, n_und_std, n_iterations, np.random.default_rng(seed + 1))
            boot_d_std = two_way_boot(std["draw_ind"].to_numpy(), codes_fav_std, n_fav_std,
                                       codes_und_std, n_und_std, n_iterations, np.random.default_rng(seed + 1))

            var_fs_boot = _var_from_w_d(boot_w_fs, boot_d_fs)
            var_std_boot = _var_from_w_d(boot_w_std, boot_d_std)
            ratio_boot = var_fs_boot / var_std_boot
            ci_lo, ci_hi = np.nanpercentile(ratio_boot, [2.5, 97.5])
            # per-format variance intervals from the same bootstrap draws (plotted by fig_volatility.py)
            var_fs_lo, var_fs_hi = np.nanpercentile(var_fs_boot, [2.5, 97.5])
            var_std_lo, var_std_hi = np.nanpercentile(var_std_boot, [2.5, 97.5])

            all_events = sorted(set(fs["source_event"].dropna().unique()) | set(std["source_event"].dropna().unique()))
            loto_ratios = []
            for ev in all_events:
                fs_ex, std_ex = fs[fs["source_event"] != ev], std[std["source_event"] != ev]
                if len(fs_ex) == len(fs) and len(std_ex) == len(std):
                    continue
                if len(fs_ex) == 0 or len(std_ex) == 0:
                    continue
                w_fs_ex, d_fs_ex = fs_ex["favourite_win"].mean(), fs_ex["draw_ind"].mean()
                w_std_ex, d_std_ex = std_ex["favourite_win"].mean(), std_ex["draw_ind"].mean()
                v_fs_ex, v_std_ex = _var_from_w_d(w_fs_ex, d_fs_ex), _var_from_w_d(w_std_ex, d_std_ex)
                if v_std_ex:
                    loto_ratios.append(v_fs_ex / v_std_ex)
            loto_min = min(loto_ratios) if loto_ratios else float("nan")
            loto_max = max(loto_ratios) if loto_ratios else float("nan")

            rows.append({
                "format": fmt, "gap_bin": gb,
                "chess960_n": len(fs), "standard_n": len(std),
                "chess960_w": w_fs, "chess960_d": d_fs, "chess960_var": var_fs,
                "standard_w": w_std, "standard_d": d_std, "standard_var": var_std,
                "ratio_chess960_over_standard": ratio_point,
                "ratio_ci_lower": float(ci_lo), "ratio_ci_upper": float(ci_hi),
                "loto_ratio_min": loto_min, "loto_ratio_max": loto_max,
                "n_loto_exclusions": len(loto_ratios),
                "chess960_var_ci_lower": float(var_fs_lo), "chess960_var_ci_upper": float(var_fs_hi),
                "standard_var_ci_lower": float(var_std_lo), "standard_var_ci_upper": float(var_std_hi),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cpl100_opening_counts()
    _write_outcome_volatility()
