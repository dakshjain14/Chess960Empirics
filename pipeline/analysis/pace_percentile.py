"""Opening pace percentile: where a player-side's cumulative clock use
through move n sits relative to a cohort's own distribution of the same
quantity. Cohort = (corpus, format, rating band) -- the paper's own shared
band edges, read directly from the tracked banded_h1_{corpus}_{format}.parquet
files rather than re-derived, so a player's band here is identical to the
one H1a/H1b/C2 already assign them.

**Measure: cumulative share of available time**, not raw minutes --
time used through move n, divided by that game's own available time at
move n (base + n * increment, from the manifest's time_control_pgn for
that game's event -- per manifest_loader.py's own documented rule, the
manifest's value is always the source of a game's time control, never
the PGN's own TimeControl header, which this corpus doesn't trust
uniformly). Every time-control string observed here is either a single
period ("base+inc") or a multi-period one whose first period's move
limit is >=40 ("40/base+inc:..."); since nothing here looks past move 30,
using only the FIRST period's (base, increment) is exact for this
measure, not an approximation. A game whose time control can't be parsed
contributes no rows (counted and reported, not silently dropped).

A raw-minutes measure is not time-control-neutral: rapid's much smaller
clock allocations mechanically compress raw-minute values regardless of
how "fast" a player actually is relative to their own time control, and
even within rapid, controls range from 600+2 to 2700+10 (4.5x). Dividing
by available time removes that scale entirely, so pace percentiles are
comparable across different specific time controls, not just within one.

"Complete clock record through move n" = every one of moves 1..30 (both
colours use their own move-number counter) has a non-null time_spent for
that side -- so every side in the reference tables below has a value at
every one of moves 1-30, not just a reachable subset.

Pace percentile at move n for a value x against a reference cohort =
share of that cohort's move-n cumulative-share distribution strictly
below x (scipy.stats.percentileofscore, kind="mean", which splits ties
evenly -- the standard default for an empirical percentile rank).

Two cohort constructions for the B.4 headline (Chess960 vs. standard):
(1) primary -- same format + rating band, pooling every time control;
(2) matched-TC -- same format + rating band + the game's own exact
time-control string, restricted to the time controls that have games in
both corpora (listed at runtime; most Chess960 rapid controls have no
standard counterpart at all and are excluded from this version, not
silently pooled with a near neighbour).

Reads only tracked per_move_data.parquet, the four banded_h1_*.parquet
files, and the two manifests (for time_control_pgn). Writes
data/results/pace_reference.csv, data/processed/pace_percentiles.parquet,
data/results/c7_pace_vs_standard_cohort.csv, and
data/results/c7_pace_vs_standard_cohort_matched_tc.csv. Modifies nothing
else.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.pace_percentile
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from pipeline.analysis.hypothesis_tests import bootstrap_ci
from pipeline.config import CORPORA, FORMATS, FREESTYLE_MANIFEST_PATH, PROCESSED_DIR, RESULTS_DIR, STANDARD_MANIFEST_PATH
from pipeline.features.clock_parser import parse_pgn_time_control
from pipeline.ingest import manifest_loader

MOVE_CAP = 30
PERCENTILE_MOVES = (10, 15, 20)
REFERENCE_PERCENTILES = (10, 25, 50, 75, 90)
THIN_MIN_SIDES = 30


def load_band_map() -> pd.DataFrame:
    frames = []
    for corpus in CORPORA:
        for fmt in FORMATS:
            path = PROCESSED_DIR / f"banded_h1_{corpus}_{fmt}.parquet"
            frames.append(pd.read_parquet(path, columns=["game_id", "side", "band"]))
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["game_id", "side"])


def event_time_control_map(manifest: pd.DataFrame) -> dict[str, tuple[float | None, float | None, str]]:
    """event -> (base_seconds, increment_seconds, raw time_control_pgn
    string), from the manifest -- the established trusted source for a
    game's time control (see manifest_loader.py's module docstring)."""
    out: dict[str, tuple[float | None, float | None, str]] = {}
    for _, row in manifest.iterrows():
        tc = row.get("time_control_pgn")
        base, inc = parse_pgn_time_control(tc) if pd.notna(tc) else (None, None)
        out[str(row["event"])] = (base, inc, str(tc) if pd.notna(tc) else "")
    return out


def shared_time_controls(manifest: pd.DataFrame, tc_map: dict[str, tuple]) -> dict[str, set[str]]:
    """Per format: the set of time_control_pgn strings with >=1 event in
    BOTH corpora (exact string match -- same base and increment)."""
    out = {}
    for fmt in FORMATS:
        by_corpus: dict[str, set[str]] = {"freestyle": set(), "standard": set()}
        sub = manifest[manifest["format"] == fmt]
        for _, row in sub.iterrows():
            _base, _inc, tc_str = tc_map.get(str(row["event"]), (None, None, ""))
            if tc_str:
                by_corpus[row["corpus"]].add(tc_str)
        out[fmt] = by_corpus["freestyle"] & by_corpus["standard"]
    return out


def build_cum_share_table() -> tuple[pd.DataFrame, dict]:
    """One row per (game_id, side, move_number<=30) for every side with a
    complete 1..30 clock record AND a parseable time control, with
    cum_share = cumulative thinking time through that move / available
    time at that move (base + move_number * increment)."""
    pm = pd.read_parquet(
        PROCESSED_DIR / "per_move_data.parquet",
        columns=["game_id", "source_event", "corpus", "format", "side", "player_name", "move_number", "time_spent"],
    )
    window = pm[pm["move_number"] <= MOVE_CAP].copy()
    window["time_spent"] = pd.to_numeric(window["time_spent"], errors="coerce")

    counts = window.groupby(["game_id", "side"])["time_spent"].agg(n="size", n_na=lambda s: s.isna().sum())
    complete = counts[(counts["n"] == MOVE_CAP) & (counts["n_na"] == 0)].index
    window = window.set_index(["game_id", "side"]).loc[list(complete)].reset_index()

    manifest = manifest_loader.load_manifest(FREESTYLE_MANIFEST_PATH, STANDARD_MANIFEST_PATH)
    tc_map = event_time_control_map(manifest)
    window["_base"] = window["source_event"].map(lambda e: tc_map.get(e, (None, None, ""))[0])
    window["_inc"] = window["source_event"].map(lambda e: tc_map.get(e, (None, None, ""))[1])
    window["tc_string"] = window["source_event"].map(lambda e: tc_map.get(e, (None, None, ""))[2])

    n_sides_before = window.drop_duplicates(subset=["game_id", "side"]).shape[0]
    window = window.dropna(subset=["_base", "_inc"])
    n_sides_unparseable = n_sides_before - window.drop_duplicates(subset=["game_id", "side"]).shape[0]

    window = window.sort_values(["game_id", "side", "move_number"])
    window["cum_seconds"] = window.groupby(["game_id", "side"])["time_spent"].cumsum()
    window["available_seconds"] = window["_base"] + window["move_number"] * window["_inc"]
    window["cum_share"] = window["cum_seconds"] / window["available_seconds"]

    band_map = load_band_map()
    window = window.merge(band_map, on=["game_id", "side"], how="left")
    diag = {"n_sides_unparseable_tc": n_sides_unparseable, "shared_tc": shared_time_controls(manifest, tc_map)}
    return window, diag


def build_reference(cum: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (corpus, fmt, band, move_n), g in cum.groupby(["corpus", "format", "band", "move_number"], observed=True):
        vals = g["cum_share"].to_numpy()
        row = {"corpus": corpus, "format": fmt, "band": band, "move_number": move_n, "n_sides": len(vals)}
        for p in REFERENCE_PERCENTILES:
            row[f"p{p}"] = float(np.percentile(vals, p)) if len(vals) else float("nan")
        row["thin"] = len(vals) < THIN_MIN_SIDES
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["corpus", "format", "band", "move_number"]).reset_index(drop=True)
    return out


def build_cohort_index(cum: pd.DataFrame, extra_keys: tuple[str, ...] = ()) -> dict[tuple, np.ndarray]:
    """(corpus, format, band, [*extra_keys], move_number) -> array of that
    cohort's cum_share values. extra_keys=("tc_string",) builds the
    exact-time-control-matched index instead of the primary one."""
    idx: dict[tuple, np.ndarray] = {}
    keys = ["corpus", "format", "band", *extra_keys, "move_number"]
    for key, g in cum.groupby(keys, observed=True):
        idx[key] = g["cum_share"].to_numpy()
    return idx


def pct_rank(value: float, reference_values: np.ndarray | None) -> float:
    if reference_values is None or len(reference_values) == 0 or pd.isna(value):
        return float("nan")
    return float(stats.percentileofscore(reference_values, value, kind="mean"))


def build_pace_percentiles(cum: pd.DataFrame, cohort_idx: dict) -> pd.DataFrame:
    """Own-cohort (same corpus) pace percentile at moves 10/15/20 for
    every complete-record, parseable-time-control side."""
    at_moves = cum[cum["move_number"].isin(PERCENTILE_MOVES)]
    wide = at_moves.pivot_table(
        index=["game_id", "side", "corpus", "format", "player_name", "band", "tc_string"],
        columns="move_number", values="cum_share",
    ).reset_index()
    wide.columns = [f"cum_share_m{c}" if isinstance(c, int) else c for c in wide.columns]

    for n in PERCENTILE_MOVES:
        col_in, col_out = f"cum_share_m{n}", f"pace_pct_m{n}"
        wide[col_out] = [
            pct_rank(v, cohort_idx.get((corpus, fmt, band, n)))
            for v, corpus, fmt, band in zip(wide[col_in], wide["corpus"], wide["format"], wide["band"])
        ]
    return wide


def headline_vs_standard_cohort(cum: pd.DataFrame, cohort_idx: dict) -> pd.DataFrame:
    """(B.4) For every Chess960 side, its move-15 pace percentile against
    the STANDARD cohort of the same format+band (not its own corpus) --
    the headline: where a Chess960 player's opening clock use sits
    relative to standard-chess norms for their rating."""
    rows = []
    for fmt in FORMATS:
        sub = cum[(cum["corpus"] == "freestyle") & (cum["format"] == fmt) & (cum["move_number"] == 15)]
        pcts = np.array([
            pct_rank(v, cohort_idx.get(("standard", fmt, band, 15)))
            for v, band in zip(sub["cum_share"], sub["band"])
        ])
        pcts = pcts[~np.isnan(pcts)]
        n_thin = sum(
            1 for band in sub["band"].unique()
            if cohort_idx.get(("standard", fmt, band, 15)) is None
            or len(cohort_idx[("standard", fmt, band, 15)]) < THIN_MIN_SIDES
        )
        point, lo, hi = bootstrap_ci(pcts, np.median) if len(pcts) else (float("nan"),) * 3
        rows.append({
            "format": fmt, "n_chess960_sides": len(pcts),
            "median_pace_pct_vs_standard": point, "median_ci_lower": lo, "median_ci_upper": hi,
            "mean_pace_pct_vs_standard": float(pcts.mean()) if len(pcts) else float("nan"),
            "p25_pace_pct_vs_standard": float(np.percentile(pcts, 25)) if len(pcts) else float("nan"),
            "p75_pace_pct_vs_standard": float(np.percentile(pcts, 75)) if len(pcts) else float("nan"),
            "n_bands_with_thin_standard_reference": n_thin,
        })
    return pd.DataFrame(rows)


def headline_vs_standard_cohort_matched_tc(cum: pd.DataFrame, shared_tc: dict[str, set[str]]) -> pd.DataFrame:
    """(second version) Same as headline_vs_standard_cohort, but the
    standard reference AND the Chess960 side being scored are both
    restricted to the exact same time_control_pgn string, and only to
    time controls present in both corpora -- Chess960 sides at a time
    control with no standard counterpart contribute nothing (reported as
    excluded, not pooled into a nearby control)."""
    is_shared = pd.Series(
        [tc in shared_tc.get(fmt, set()) for tc, fmt in zip(cum["tc_string"], cum["format"])],
        index=cum.index,
    )
    matched = cum[is_shared]
    cohort_idx_tc = build_cohort_index(matched, extra_keys=("tc_string",))

    rows = []
    for fmt in FORMATS:
        all_fs = cum[(cum["corpus"] == "freestyle") & (cum["format"] == fmt) & (cum["move_number"] == 15)]
        sub = matched[(matched["corpus"] == "freestyle") & (matched["format"] == fmt) & (matched["move_number"] == 15)]
        pcts = np.array([
            pct_rank(v, cohort_idx_tc.get(("standard", fmt, band, tc, 15)))
            for v, band, tc in zip(sub["cum_share"], sub["band"], sub["tc_string"])
        ])
        pcts = pcts[~np.isnan(pcts)]
        point, lo, hi = bootstrap_ci(pcts, np.median) if len(pcts) else (float("nan"),) * 3
        rows.append({
            "format": fmt, "shared_time_controls": ", ".join(sorted(shared_tc.get(fmt, set()))),
            "n_chess960_sides_total": len(all_fs), "n_chess960_sides_matched_tc": len(sub),
            "n_chess960_sides_scored": len(pcts),
            "median_pace_pct_vs_standard": point, "median_ci_lower": lo, "median_ci_upper": hi,
            "mean_pace_pct_vs_standard": float(pcts.mean()) if len(pcts) else float("nan"),
        })
    return pd.DataFrame(rows)


def main() -> dict[str, pd.DataFrame]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cum, diag = build_cum_share_table()
    n_sides = cum.drop_duplicates(subset=["game_id", "side"]).shape[0]
    print(f"[pace_percentile] {n_sides} player-sides with a complete 1..{MOVE_CAP}-move clock record "
          f"and a parseable time control ({diag['n_sides_unparseable_tc']} complete-clock sides excluded "
          f"for an unparseable time_control_pgn)")
    for fmt, tcs in diag["shared_tc"].items():
        print(f"[pace_percentile] {fmt}: time controls present in both corpora: {sorted(tcs) or '(none)'}")

    reference = build_reference(cum)
    ref_path = RESULTS_DIR / "pace_reference.csv"
    reference.to_csv(ref_path, index=False)
    n_thin = int(reference["thin"].sum())
    print(f"-> wrote {ref_path} ({len(reference)} rows, {n_thin} thin cells (<{THIN_MIN_SIDES} sides))")

    cohort_idx = build_cohort_index(cum)
    pace_pct = build_pace_percentiles(cum, cohort_idx)
    pp_path = PROCESSED_DIR / "pace_percentiles.parquet"
    pace_pct.to_parquet(pp_path, engine="pyarrow", index=False)
    print(f"-> wrote {pp_path} ({len(pace_pct)} rows)")

    headline = headline_vs_standard_cohort(cum, cohort_idx)
    c7_path = RESULTS_DIR / "c7_pace_vs_standard_cohort.csv"
    headline.to_csv(c7_path, index=False)
    print("\n=== (B.4, primary) Chess960 move-15 pace percentile vs. standard cohort ===")
    print(headline.round(3).to_string(index=False))
    print(f"-> wrote {c7_path}")

    headline_matched = headline_vs_standard_cohort_matched_tc(cum, diag["shared_tc"])
    c7m_path = RESULTS_DIR / "c7_pace_vs_standard_cohort_matched_tc.csv"
    headline_matched.to_csv(c7m_path, index=False)
    print("\n=== (B.4, matched time control) same, restricted to shared base+increment ===")
    with pd.option_context("display.max_colwidth", None, "display.width", 200):
        print(headline_matched.round(3).to_string(index=False))
    print(f"-> wrote {c7m_path}")

    for fmt in FORMATS:
        p = headline.loc[headline.format == fmt, "median_pace_pct_vs_standard"].iloc[0]
        pm = headline_matched.loc[headline_matched.format == fmt, "median_pace_pct_vs_standard"].iloc[0]
        print(f"[pace_percentile] {fmt}: primary median={p:.1f} ({'above' if p > 50 else 'at/below'} 50), "
              f"matched-TC median={pm:.1f} ({'above' if pm > 50 else 'at/below'} 50)")

    return {"cum_share": cum, "reference": reference, "pace_percentiles": pace_pct,
            "headline": headline, "headline_matched_tc": headline_matched}


if __name__ == "__main__":
    main()
