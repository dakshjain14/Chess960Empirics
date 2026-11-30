"""C9 (restructured paper): mean thinking time per move, opening (moves
1-15) vs. rest of the game (move 16 to the end), for the attention/pacing
section. Reuses the paper's existing per-move time
(per_move_data.parquet's time_spent, the same clock-delta-plus-increment
reconstruction OTR/H1b already use) and existing sample definitions
(full_clock_coverage from game_features.parquet).

Sample: player-sides with full_clock_coverage and >=25 of their own
moves. Primary cut: classical at 90+30 (time_control_pgn == "5400+30")
only; rapid: every base+increment control (exact time_control_pgn string)
with player-sides in both corpora, reported separately.

Writes data/results/figures/c9_time_per_move.csv. Player-block bootstrap
(5,000 resamples, pipeline.analysis.block_bootstrap_utils) on every
mean/difference. Also exposes build_phase_time_table() for
named_players.py and the new figure scripts to reuse directly.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.c9_time_per_move
"""
from __future__ import annotations

import zlib

import pandas as pd

from pipeline.analysis.block_bootstrap_utils import player_block_diff_ci, player_block_mean_ci
from pipeline.config import FREESTYLE_MANIFEST_PATH, PROCESSED_DIR, RESULTS_DIR, STANDARD_MANIFEST_PATH
from pipeline.ingest import manifest_loader

FIGURES_RESULTS_DIR = RESULTS_DIR / "figures"
OPENING_WINDOW_MOVES = 15
MIN_OWN_MOVES = 25
CLASSICAL_PRIMARY_TC = "5400+30"  # 90+30
HIGH_RATING_CUTOFFS = (2700, 2600)
MIN_HIGH_RATING_N = 40


def event_time_control_map(manifest: pd.DataFrame) -> dict[str, str]:
    return {str(row["event"]): str(row.get("time_control_pgn", "")) for _, row in manifest.iterrows()}


def build_phase_time_table() -> pd.DataFrame:
    """One row per (game_id, side): corpus, format, source_event, tc_string,
    player_name, own_rating, n_moves, mean_time_opening_min, mean_time_rest_min."""
    pm = pd.read_parquet(
        PROCESSED_DIR / "per_move_data.parquet",
        columns=["game_id", "source_event", "corpus", "format", "side", "player_name", "move_number", "time_spent"],
    )
    pm["time_spent"] = pd.to_numeric(pm["time_spent"], errors="coerce")

    gf = pd.read_parquet(
        PROCESSED_DIR / "game_features.parquet",
        columns=["game_id", "side", "own_rating", "full_clock_coverage"],
    )

    n_moves = pm.groupby(["game_id", "side"])["move_number"].max().rename("n_moves")
    opening_mean = pm[pm["move_number"] <= OPENING_WINDOW_MOVES].groupby(["game_id", "side"])["time_spent"].mean()
    rest_mean = pm[pm["move_number"] > OPENING_WINDOW_MOVES].groupby(["game_id", "side"])["time_spent"].mean()
    meta = pm.drop_duplicates(subset=["game_id", "side"]).set_index(["game_id", "side"])[
        ["source_event", "corpus", "format", "player_name"]
    ]

    out = meta.join(n_moves).join(opening_mean.rename("mean_time_opening_s")).join(rest_mean.rename("mean_time_rest_s"))
    out = out.reset_index().merge(gf, on=["game_id", "side"], how="left")

    manifest = manifest_loader.load_manifest(FREESTYLE_MANIFEST_PATH, STANDARD_MANIFEST_PATH)
    tc_map = event_time_control_map(manifest)
    out["tc_string"] = out["source_event"].map(tc_map).fillna("")

    out["mean_time_opening_min"] = out["mean_time_opening_s"] / 60.0
    out["mean_time_rest_min"] = out["mean_time_rest_s"] / 60.0

    out = out[out["full_clock_coverage"] & (out["n_moves"] >= MIN_OWN_MOVES)].copy()
    return out


def shared_rapid_controls(df: pd.DataFrame) -> set[str]:
    rapid = df[df.format == "rapid"]
    fs = set(rapid.loc[rapid.corpus == "freestyle", "tc_string"])
    st = set(rapid.loc[rapid.corpus == "standard", "tc_string"])
    return fs & st


def most_populated_shared_rapid_control(df: pd.DataFrame) -> str:
    shared = shared_rapid_controls(df)
    rapid = df[(df.format == "rapid") & (df["tc_string"].isin(shared))]
    counts = rapid.groupby("tc_string").size()
    both_counts = {}
    for tc in shared:
        sub = rapid[rapid.tc_string == tc]
        n_fs = (sub.corpus == "freestyle").sum()
        n_st = (sub.corpus == "standard").sum()
        both_counts[tc] = min(n_fs, n_st)  # the binding constraint for a balanced figure
    return max(both_counts, key=both_counts.get)


def _phase_rows(sub: pd.DataFrame, cut_label: str, rating_label: str, seed_base: int) -> list[dict]:
    """One row per (format, tc_string, phase) -- rapid controls are never
    pooled: each base+increment control present in both corpora gets its
    own row (classical's primary cut is a single control, 90+30, so it
    naturally yields one tc_string group)."""
    rows = []
    group_cols = ["format", "tc_string"]
    for (fmt, tc), fdf in sub.groupby(group_cols):
        fs = fdf[fdf.corpus == "freestyle"]
        std = fdf[fdf.corpus == "standard"]
        tc_seed = seed_base + zlib.crc32(f"{fmt}|{tc}".encode()) % 500  # stable across runs, unlike hash()
        for phase, col in (("opening_1_15", "mean_time_opening_min"), ("rest_16plus", "mean_time_rest_min")):
            seed = tc_seed + (0 if phase == "opening_1_15" else 1)
            m_fs, lo_fs, hi_fs = player_block_mean_ci(fs[col].to_numpy(), fs["player_name"].to_numpy(), seed=seed)
            m_std, lo_std, hi_std = player_block_mean_ci(std[col].to_numpy(), std["player_name"].to_numpy(), seed=seed + 1)
            d = player_block_diff_ci(fs[col].to_numpy(), fs["player_name"].to_numpy(),
                                      std[col].to_numpy(), std["player_name"].to_numpy(), seed=seed)
            rows.append({
                "cut": cut_label, "rating_group": rating_label, "format": fmt, "tc_string": tc, "phase": phase,
                "n_chess960": len(fs), "n_standard": len(std),
                "mean_chess960_min": m_fs, "ci_lower_chess960": lo_fs, "ci_upper_chess960": hi_fs,
                "mean_standard_min": m_std, "ci_lower_standard": lo_std, "ci_upper_standard": hi_std,
                "diff_chess960_minus_standard": d["diff"], "diff_ci_lower": d["ci_lower"], "diff_ci_upper": d["ci_upper"],
            })
    return rows


def main() -> pd.DataFrame:
    FIGURES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_phase_time_table()
    print(f"[c9_time_per_move] {len(df)} player-sides with full clock coverage and >=25 own moves")

    rapid_control = most_populated_shared_rapid_control(df)
    print(f"[c9_time_per_move] shared rapid controls: {sorted(shared_rapid_controls(df))}")
    print(f"[c9_time_per_move] rapid control for figures (most player-sides in both corpora): {rapid_control!r}")

    primary = pd.concat([
        df[(df.format == "classical") & (df.tc_string == CLASSICAL_PRIMARY_TC)],
        df[(df.format == "rapid") & (df["tc_string"].isin(shared_rapid_controls(df)))],
    ])

    rows: list[dict] = []
    rows.extend(_phase_rows(primary, "primary", "all_ratings", 1000))

    high_rating_rows = []
    for (fmt, tc), _g in primary.groupby(["format", "tc_string"]):
        fdf = primary[(primary.format == fmt) & (primary.tc_string == tc)]
        chosen_cutoff, sufficient = HIGH_RATING_CUTOFFS[-1], False
        for cutoff in HIGH_RATING_CUTOFFS:
            hi = fdf[fdf.own_rating >= cutoff]
            n_fs = len(hi[hi.corpus == "freestyle"])
            n_st = len(hi[hi.corpus == "standard"])
            if min(n_fs, n_st) >= MIN_HIGH_RATING_N:
                chosen_cutoff, sufficient = cutoff, True
                break
        sub = fdf[fdf.own_rating >= chosen_cutoff]
        tc_seed = 2000 + chosen_cutoff + zlib.crc32(f"{fmt}|{tc}".encode()) % 500
        r = _phase_rows(sub, "primary", f"{chosen_cutoff}_plus", tc_seed)
        high_rating_rows.extend(r)
        widened = chosen_cutoff != HIGH_RATING_CUTOFFS[0]
        status = "at least 40 player-sides per phase cell" if sufficient else (
            f"widened from {HIGH_RATING_CUTOFFS[0]} -- still has <{MIN_HIGH_RATING_N} player-sides in a phase cell at {chosen_cutoff}+"
            if widened else "at least 40 player-sides per phase cell")
        print(f"[c9_time_per_move] {fmt} {tc!r} high-rating cutoff: {chosen_cutoff}+ ({status})")
    rows.extend(high_rating_rows)

    all_classical = df[df.format == "classical"]
    fs_ratio = (all_classical[all_classical.corpus == "freestyle"]["mean_time_opening_min"] /
                all_classical[all_classical.corpus == "freestyle"]["mean_time_rest_min"])
    std_ratio = (all_classical[all_classical.corpus == "standard"]["mean_time_opening_min"] /
                 all_classical[all_classical.corpus == "standard"]["mean_time_rest_min"])
    ratio_m_fs, ratio_lo_fs, ratio_hi_fs = player_block_mean_ci(
        fs_ratio.to_numpy(), all_classical[all_classical.corpus == "freestyle"]["player_name"].to_numpy(), seed=3000)
    ratio_m_std, ratio_lo_std, ratio_hi_std = player_block_mean_ci(
        std_ratio.to_numpy(), all_classical[all_classical.corpus == "standard"]["player_name"].to_numpy(), seed=3001)
    rows.append({
        "cut": "all_classical_controls_ratio", "rating_group": "all_ratings", "format": "classical",
        "phase": "ratio_opening_over_rest",
        "n_chess960": len(fs_ratio), "n_standard": len(std_ratio),
        "mean_chess960_min": ratio_m_fs, "ci_lower_chess960": ratio_lo_fs, "ci_upper_chess960": ratio_hi_fs,
        "mean_standard_min": ratio_m_std, "ci_lower_standard": ratio_lo_std, "ci_upper_standard": ratio_hi_std,
        "diff_chess960_minus_standard": ratio_m_fs - ratio_m_std, "diff_ci_lower": float("nan"), "diff_ci_upper": float("nan"),
    })

    out = pd.DataFrame(rows)
    path = FIGURES_RESULTS_DIR / "c9_time_per_move.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(out.round(4).to_string(index=False))
    print(f"\n-> wrote {path} ({len(out)} rows)")
    return out


if __name__ == "__main__":
    main()
