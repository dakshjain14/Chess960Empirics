"""Figure D's data: OTR (%) and opening errors (CPL>=100) per 100 moves
(moves 1-15), by the paper's own rating bands (banded_h1_{corpus}_{format}
.parquet -- the same band grid H1a/H1b/C2 use), Chess960 vs. standard,
classical and rapid. Player-block bootstrap (5,000 resamples, single
dimension by player_name) CIs on both metrics. The top two bands ("2700
to 2799" and "2800+") are merged into one "2700+" band and the bootstrap
is recomputed on the merged group, since the top band alone has too few
distinct players for a stable per-player bootstrap CI.

Writes data/results/figures/fig5_band_errors.csv.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.band_metrics
"""
from __future__ import annotations

import pandas as pd

from pipeline.analysis.block_bootstrap_utils import player_block_mean_ci
from pipeline.config import CORPORA, FORMATS, OPENING_WINDOW_MOVES, PROCESSED_DIR, RESULTS_DIR

FIGURES_RESULTS_DIR = RESULTS_DIR / "figures"
ERROR_CPL_THRESHOLD = 100.0


def build_band_table() -> pd.DataFrame:
    frames = []
    for corpus in CORPORA:
        for fmt in FORMATS:
            path = PROCESSED_DIR / f"banded_h1_{corpus}_{fmt}.parquet"
            frames.append(pd.read_parquet(path, columns=[
                "game_id", "side", "corpus", "format", "player_name", "band", "otr",
            ]))
    banded = pd.concat(frames, ignore_index=True)

    pm = pd.read_parquet(
        PROCESSED_DIR / "per_move_data.parquet",
        columns=["game_id", "side", "move_number", "cpl"],
    )
    opening = pm[pm["move_number"] <= OPENING_WINDOW_MOVES].copy()
    opening["is_error"] = opening["cpl"] >= ERROR_CPL_THRESHOLD
    per_side = opening.groupby(["game_id", "side"]).agg(
        n_opening_moves_evaluated=("cpl", "count"), n_errors=("is_error", "sum"),
    ).reset_index()
    per_side["errors_per_100"] = per_side["n_errors"] / per_side["n_opening_moves_evaluated"] * 100.0

    merged = banded.merge(per_side, on=["game_id", "side"], how="left")
    return merged


_MERGED_TOP_BANDS = ("2700 to 2799", "2800+")
_MERGED_BAND_LABEL = "2700+"


def _display_band_label(band: str) -> str:
    if band == _MERGED_BAND_LABEL:
        return _MERGED_BAND_LABEL
    lo, _, hi = band.partition(" to ")
    return f"{lo}–{hi}" if hi else band


def main() -> pd.DataFrame:
    FIGURES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_band_table()
    df["band"] = df["band"].astype(str)
    df.loc[df["band"].isin(_MERGED_TOP_BANDS), "band"] = _MERGED_BAND_LABEL

    rows = []
    for fmt in FORMATS:
        fdf = df[df.format == fmt]
        bands = sorted(fdf["band"].dropna().unique(), key=lambda b: (b == _MERGED_BAND_LABEL, b))
        for b_idx, band in enumerate(bands):
            for corpus in CORPORA:
                sub = fdf[(fdf.band == band) & (fdf.corpus == corpus)]
                if sub.empty:
                    continue
                seed = 5000 + b_idx + (0 if fmt == "classical" else 1000) + (0 if corpus == "freestyle" else 500)
                otr_vals = (sub["otr"] * 100.0).to_numpy()
                otr_m, otr_lo, otr_hi = player_block_mean_ci(otr_vals, sub["player_name"].to_numpy(), seed=seed)
                err_vals = sub["errors_per_100"].to_numpy()
                err_m, err_lo, err_hi = player_block_mean_ci(err_vals, sub["player_name"].to_numpy(), seed=seed + 1)
                rows.append({
                    "format": fmt, "band": _display_band_label(band), "band_order": b_idx, "corpus": corpus,
                    "n_sides": len(sub), "n_sides_with_otr": int(sub["otr"].notna().sum()),
                    "n_sides_with_opening_eval": int(sub["errors_per_100"].notna().sum()),
                    "otr_pct": otr_m, "otr_ci_lower": otr_lo, "otr_ci_upper": otr_hi,
                    "errors_per_100": err_m, "errors_ci_lower": err_lo, "errors_ci_upper": err_hi,
                })
    out = pd.DataFrame(rows)
    path = FIGURES_RESULTS_DIR / "fig5_band_errors.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(out.round(3).to_string(index=False))
    print(f"\n-> wrote {path} ({len(out)} rows)")
    return out


if __name__ == "__main__":
    main()
