"""Tournament simulator orchestrator: fits Claim 3/4-style outcome models
on the full (non-gap-capped) decisive-or-draw sample, builds two real
round-robin fields from the corpus (10-player Weissenhaus, 12-player
Paris), simulates 10,000 round-robin events per field x format x time
control, and reports event-level outcome statistics (tied finishes, winner
identity, standings compression, draws) comparing Chess960 to standard
chess at a fixed field.

Reads only tracked scalars/game_features Parquet files, the tracked raw
Freestyle PGNs, the Freestyle manifest, and the local FIDE monthly rating
lists (present on this machine; not redistributed -- see
data/Rating_lists/README.md). Writes only under data/results/simulation/.
Does not modify any existing result file.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.simulation.run_simulation
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.simulation import field as fl
from pipeline.simulation import outcome_model as om
from pipeline.simulation import tournament as tr

OUT_DIR = Path("data/results/simulation")
N_SIMS = 10_000
GAP_MAX = 100.0

FIELDS = {
    "weissenhaus_rr": {
        "path": "data/games/Freestyle/Rapid_OTB/WeissenhausRR.pgn",
        "label": "Weissenhaus Grand Slam round-robin stage (Feb 2025) -- 10 players",
        "n": 10,
    },
    "paris_rr": {
        "path": "data/games/Freestyle/Rapid_OTB/ParisFreestyleRR_10+05.pgn",
        "label": "Paris Grand Slam round-robin stage (Apr 2025) -- 12 players",
        "n": 12,
    },
}

_WHITE, _BLACK, _DRAW = "1-0", "0-1", "1/2-1/2"


# --------------------------------------------------------------------------- #
# 1-2. Outcome models                                                          #
# --------------------------------------------------------------------------- #

def fit_all_models(restrict_label: str, source_type: dict | None = None, min_elo: float | None = None):
    """Fits (corpus, format) in {freestyle,standard} x {rapid,classical}.
    source_type: optional {"freestyle": "otb"} override (standard is
    already ~100% OTB so is left unrestricted). min_elo: both-players floor.
    Returns {(corpus, fmt): fit}, plus the samples (for sanity-check reuse)."""
    fits, samples = {}, {}
    for corpus in ("freestyle", "standard"):
        st = (source_type or {}).get(corpus)
        for fmt in ("rapid", "classical"):
            df = om.load_sample(corpus, fmt, source_type=st, min_elo=min_elo)
            samples[(corpus, fmt)] = df
            fits[(corpus, fmt)] = om.fit_model(df)
    return fits, samples


def write_coefficients_and_predictions(fits: dict, tag: str) -> None:
    coef_rows, pred_rows = [], []
    for (corpus, fmt), fit in fits.items():
        coef_rows.append(om.coefficient_table(fit, {"corpus": corpus, "format": fmt}))
        preds = om.predict_probs(fit, om.PRED_DELTAS)
        preds["corpus"], preds["format"] = corpus, fmt
        pred_rows.append(preds)
    pd.concat(coef_rows, ignore_index=True).to_csv(OUT_DIR / f"outcome_model_coefficients{tag}.csv", index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(OUT_DIR / f"outcome_model_predictions{tag}.csv", index=False)


def sanity_check(fits: dict, samples: dict) -> pd.DataFrame:
    """Model-implied close-game (|gap|<=100) draw rate and underdog-win
    rate -- the model evaluated at each actual close-game observation's own
    delta, averaged -- vs. C3's real raw draw rates and Claim 4's real raw
    underdog-win shares for the same cells. This is a looser
    check than reproducing the regression-adjusted AMEs exactly (the
    simulator's model has no avg_rating/abs_gap control terms the primary
    close-game models do), so it is reported as a directional/magnitude
    sanity check, not an exact-match test."""
    rows = []
    for fmt in ("rapid", "classical"):
        for corpus in ("freestyle", "standard"):
            df = samples[(corpus, fmt)]
            close = df[df["delta"].abs() <= GAP_MAX].copy()
            if close.empty:
                continue
            probs = om.predict_probs_continuous(fits[(corpus, fmt)], close["delta"].to_numpy())
            p_white, p_draw, p_black = probs[:, 0], probs[:, 1], probs[:, 2]
            model_draw_rate = float(p_draw.mean())
            lower_is_white = close["delta"] < 0
            p_underdog = np.where(lower_is_white, p_white, p_black)
            model_underdog_rate = float(p_underdog.mean())

            actual_draw_rate = float((close["result"] == _DRAW).mean())
            white_won = close["result"] == _WHITE
            black_won = close["result"] == _BLACK
            actual_underdog_win = ((lower_is_white & white_won) | (~lower_is_white & black_won))
            actual_underdog_rate = float(actual_underdog_win[close["delta"] != 0].mean()) if (close["delta"] != 0).any() else float("nan")

            rows.append({
                "format": fmt, "corpus": corpus, "n_close_games": len(close),
                "model_implied_draw_rate": model_draw_rate, "actual_draw_rate_table5": actual_draw_rate,
                "model_implied_underdog_win_rate": model_underdog_rate,
                "actual_underdog_win_rate_table6": actual_underdog_rate,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3-4. Fields and simulation                                                   #
# --------------------------------------------------------------------------- #

def build_fields_for_format(field_key: str, fmt: str) -> pd.DataFrame:
    info = FIELDS[field_key]
    if fmt == "rapid":
        # tracked-file-only: every field event here is itself rapid, so
        # game_features.parquet's own_rating is already the rapid-list
        # value (see field.py's module docstring) -- no FIDE XML needed.
        return fl.build_field_from_game_features(Path(info["path"]).name)
    # classical secondary: needs the player's CLASSICAL-scale rating for a
    # rapid event, which only the (untracked) FIDE classical list has.
    return fl.build_field(info["path"], fmt)


def run_field_simulations(field_key: str, fmt: str, fits: dict, n_sims: int = N_SIMS) -> dict:
    """Returns {"chess960": sim, "standard": sim, "ratings_df": df,
    "colored_rounds": ..., "n_rounds": ...}."""
    ratings_df = build_fields_for_format(field_key, fmt)
    n = len(ratings_df)
    ratings = ratings_df["rating"].to_numpy()

    rounds = tr.berger_pairings(n)
    colored = tr.assign_colors(rounds, n)

    sims = {}
    for label, corpus in (("chess960", "freestyle"), ("standard", "standard")):
        predict_fn = lambda d, c=corpus, f=fmt: om.predict_probs_continuous(fits[(c, f)], d)
        seed = zlib.crc32(f"{field_key}|{fmt}|{label}".encode())  # deterministic across runs/processes
        sims[label] = tr.simulate(ratings, colored, predict_fn, n_sims=n_sims, seed=seed)
    return {"sims": sims, "ratings_df": ratings_df, "colored_rounds": colored, "n_rounds": len(rounds), "ratings": ratings}


METRIC_SPECS = [
    ("first_place_tied", "a. Share of events with tied first place"),
    ("top_rated_wins_outright", "b1. P(top-rated player wins outright)"),
    ("top_rated_first_or_tied", "b2. P(top-rated player finishes first or tied-first)"),
    ("bottom_rated_top3", "c. P(lowest-rated player finishes top 3)"),
    ("n_within_1_at_penultimate", "d1. Mean # players within 1.0 of leader, penultimate round"),
    ("n_within_05_at_penultimate", "d2. Mean # players within 0.5 of leader, penultimate round"),
    ("winner_score", "e1. Mean winner's score"),
    ("spread", "e2. Mean score spread (winner - last)"),
    ("draws_per_event", "f. Mean draws per event"),
]
_SD_METRICS = {"winner_score"}


def report_metrics(field_result: dict, field_key: str) -> pd.DataFrame:
    n_rounds = field_result["n_rounds"]
    ratings = field_result["ratings"]
    m_fs = tr.compute_metrics(field_result["sims"]["chess960"], ratings, n_rounds)
    m_std = tr.compute_metrics(field_result["sims"]["standard"], ratings, n_rounds)

    rows = []
    for key, label in METRIC_SPECS:
        a, b = np.asarray(m_fs[key], dtype=float), np.asarray(m_std[key], dtype=float)
        point, lo, hi = tr.bootstrap_diff_ci(a, b, key)
        row = {
            "field": field_key, "metric": key, "label": label,
            "chess960_value": float(a.mean()), "standard_value": float(b.mean()),
            "difference": point, "diff_ci_lower": lo, "diff_ci_upper": hi,
        }
        if key in _SD_METRICS:
            row["chess960_sd"] = float(a.std())
            row["standard_sd"] = float(b.std())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #

def main(from_tracked: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[sim] fitting primary outcome models (full sample, no gap cap)...")
    fits_primary, samples_primary = fit_all_models("primary")
    write_coefficients_and_predictions(fits_primary, "")
    sc = sanity_check(fits_primary, samples_primary)
    sc.to_csv(OUT_DIR / "outcome_model_sanity_check.csv", index=False)
    print(sc.round(4).to_string(index=False))

    all_field_tables = []
    all_metric_tables = []
    for field_key in FIELDS:
        print(f"\n[sim] field: {field_key} (rapid, primary)")
        ratings_df = build_fields_for_format(field_key, "rapid")
        ratings_df.to_csv(OUT_DIR / f"field_{field_key}_rapid.csv", index=False)
        all_field_tables.append(ratings_df.assign(time_control="rapid", robustness="primary"))

        result = run_field_simulations(field_key, "rapid", fits_primary)
        metrics = report_metrics(result, field_key)
        metrics["time_control"] = "rapid"
        metrics["robustness"] = "primary"
        metrics.to_csv(OUT_DIR / f"tournament_metrics_{field_key}_rapid.csv", index=False)
        all_metric_tables.append(metrics)
        print(metrics[["metric", "chess960_value", "standard_value", "difference"]].round(4).to_string(index=False))

    # --- Robustness: OTB-only (Chess960 side) and 2500+ (both corpora) ---
    print("\n[sim] robustness: OTB-only Chess960 sample")
    fits_otb, samples_otb = fit_all_models("otb", source_type={"freestyle": "otb"})
    write_coefficients_and_predictions(fits_otb, "_otb")
    for field_key in FIELDS:
        result = run_field_simulations(field_key, "rapid", fits_otb)
        metrics = report_metrics(result, field_key)
        metrics["time_control"], metrics["robustness"] = "rapid", "otb_only"
        metrics.to_csv(OUT_DIR / f"tournament_metrics_{field_key}_rapid_otb.csv", index=False)
        all_metric_tables.append(metrics)

    print("[sim] robustness: 2500+ both players")
    fits_2500, samples_2500 = fit_all_models("2500", min_elo=2500.0)
    write_coefficients_and_predictions(fits_2500, "_2500plus")
    for field_key in FIELDS:
        result = run_field_simulations(field_key, "rapid", fits_2500)
        metrics = report_metrics(result, field_key)
        metrics["time_control"], metrics["robustness"] = "rapid", "elite_2500plus"
        metrics.to_csv(OUT_DIR / f"tournament_metrics_{field_key}_rapid_2500plus.csv", index=False)
        all_metric_tables.append(metrics)

    # --- Classical secondary (needs the untracked FIDE classical list to
    # re-rate a rapid event's players on the classical scale; skipped in
    # --from-tracked mode, same convention as the rest of run_all.sh) ---
    if from_tracked:
        print("\n[run_all.sh --from-tracked] skipping classical secondary -- needs "
              "data/Rating_lists/FIDE_Rating_by_id_month/Classical/ (not redistributed) "
              "to re-rate the rapid fields' players on the classical scale")
        print(f"\n-> wrote all tracked-file-only outputs under {OUT_DIR}/")
        pd.concat(all_field_tables, ignore_index=True).to_csv(OUT_DIR / "fields_all.csv", index=False)
        pd.concat(all_metric_tables, ignore_index=True).to_csv(OUT_DIR / "tournament_metrics_all.csv", index=False)
        return

    print("\n[sim] classical secondary")
    for field_key in FIELDS:
        ratings_df = build_fields_for_format(field_key, "classical")
        ratings_df.to_csv(OUT_DIR / f"field_{field_key}_classical.csv", index=False)
        all_field_tables.append(ratings_df.assign(time_control="classical", robustness="primary"))

        result = run_field_simulations(field_key, "classical", fits_primary)
        metrics = report_metrics(result, field_key)
        metrics["time_control"], metrics["robustness"] = "classical", "primary"
        metrics.to_csv(OUT_DIR / f"tournament_metrics_{field_key}_classical.csv", index=False)
        all_metric_tables.append(metrics)

    pd.concat(all_field_tables, ignore_index=True).to_csv(OUT_DIR / "fields_all.csv", index=False)
    pd.concat(all_metric_tables, ignore_index=True).to_csv(OUT_DIR / "tournament_metrics_all.csv", index=False)
    print(f"\n-> wrote all outputs under {OUT_DIR}/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-tracked", action="store_true",
        help="Skip the classical secondary analysis, which needs the untracked FIDE "
             "classical monthly list to re-rate the (rapid-event) fields' players on "
             "the classical scale. The primary rapid analysis and its OTB/2500+ "
             "robustness checks are tracked-file-only either way.",
    )
    args = parser.parse_args()
    main(from_tracked=args.from_tracked)
