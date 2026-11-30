"""Draw rates in rapid round-robin events, Chess960 vs standard, using the
Structure tags already used by c3_close_game_ame_by_structure.py.

Reports, for over-the-board rapid round-robins in each corpus: overall,
restricted to games where both players are rated 2600+, restricted to games
with a rating gap of at most 100, and the Weissenhaus 2025 round-robin alone
(Chess960 only -- standard has no matching event).

Reads only tracked scalars Parquet files and the two manifests. Writes
data/results/round_robin_draw_rates.csv.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.round_robin_draw_rates
"""
from __future__ import annotations

import pandas as pd

from pipeline import run_pipeline as rp
from pipeline.analysis.c3_close_game_ame_by_structure import _structure_map
from pipeline.analysis.hypothesis_tests import wilson_ci
from pipeline.config import RESULTS_DIR

_WHITE, _BLACK, _DRAW = "1-0", "0-1", "1/2-1/2"
FMT = "rapid"
CORPUS_LABEL = {"freestyle": "Chess960", "standard": "standard"}
WEISSENHAUS_EVENT = "WeissenhausRR.pgn"


def load_rr_games(corpus: str, struct_map: dict[tuple[str, str], str]) -> pd.DataFrame:
    df = pd.read_parquet(rp._paths(corpus, FMT, None)["scalars"])
    df = df[df["result"].isin([_WHITE, _BLACK, _DRAW])].copy()
    we = pd.to_numeric(df["white_elo"], errors="coerce")
    be = pd.to_numeric(df["black_elo"], errors="coerce")
    df = df[we.notna() & be.notna()].copy()
    df["white_elo"], df["black_elo"] = we[df.index], be[df.index]
    df["gap"] = (df["white_elo"] - df["black_elo"]).abs()
    df["is_draw"] = (df["result"] == _DRAW).astype(int)
    df["structure"] = [struct_map.get((corpus, e), "unknown") for e in df["source_event"]]
    rr = df[df["structure"] == "round-robin"]
    if "source_type" in rr.columns:
        rr = rr[rr["source_type"] != "playin_online"]
    return rr


def _rate_row(df: pd.DataFrame, label: str) -> dict:
    n, d = len(df), int(df["is_draw"].sum())
    rate = d / n if n else float("nan")
    lo, hi = wilson_ci(d, n)
    return {
        "scenario": label, "n_events": int(df["source_event"].nunique()),
        "n_games": n, "n_draws": d, "draw_rate": rate,
        "ci_lower": lo, "ci_upper": hi,
    }


def main() -> pd.DataFrame:
    struct_map = _structure_map()
    rows = []
    rr_games = {}
    for corpus in ("freestyle", "standard"):
        games = load_rr_games(corpus, struct_map)
        rr_games[corpus] = games
        label = CORPUS_LABEL[corpus]
        rows.append(_rate_row(games, f"{label}, overall"))
        rows.append(_rate_row(games[(games["white_elo"] >= 2600) & (games["black_elo"] >= 2600)],
                               f"{label}, both players >= 2600"))
        rows.append(_rate_row(games[games["gap"] <= 100], f"{label}, rating gap <= 100"))

    weissenhaus = rr_games["freestyle"]
    weissenhaus = weissenhaus[weissenhaus["source_event"] == WEISSENHAUS_EVENT]
    rows.append(_rate_row(weissenhaus, "Chess960, Weissenhaus 2025 round-robin only"))

    out = pd.DataFrame(rows)[["scenario", "n_events", "n_games", "n_draws", "draw_rate", "ci_lower", "ci_upper"]]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "round_robin_draw_rates.csv"
    out.to_csv(path, index=False)
    print(out.round(4).to_string(index=False))
    print(f"\n-> wrote {path}")
    return out


if __name__ == "__main__":
    main()
