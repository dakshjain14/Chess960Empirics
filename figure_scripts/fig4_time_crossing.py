"""fig4_time_crossing.py -- restructured-paper Figure: time per move,
opening (moves 1-15) vs. rest of game (16+), "crossing lines" between the
two phases. Two panels, each at ONE exact time control: classical 90+30
(plotted in minutes/move) and rapid 10+5 (time_control_pgn "600+5",
plotted in seconds/move). Reference lines = the 2700+ rating band at that
exact control (c9_time_per_move.csv rows "2700_plus", same format/
tc_string), with 95% player-block bootstrap intervals.

Named players (Nihal Sarin, Magnus Carlsen) are computed fresh here,
directly from c9_time_per_move.build_phase_time_table() and
named_players.build_player_table() -- both pure functions that write no
CSV -- filtered to each panel's own exact tc_string, never a player's
all-rapid/all-classical average. Each player is shown in BOTH corpora in
every panel where they have qualifying games: a marker per phase in that
corpus's colour, joined by a thin dashed line, labelled with the player's
name and n of games.

Writes fig4_time_crossing.png/.pdf and fig4_time_crossing.csv (exactly
the numbers plotted, in the plotted units).

Run:  PYTHONPATH=. .venv-pipeline/bin/python figure_scripts/fig4_time_crossing.py
"""
from __future__ import annotations

import pandas as pd

from pipeline.analysis.c9_time_per_move import build_phase_time_table
from pipeline.analysis.named_players import TARGET_PLAYERS, build_player_table
from pipeline.config import RESULTS_DIR
from pipeline.figures.figures_restructured import time_crossing_plot

FIGURES_DIR = RESULTS_DIR / "figures"

# (format, tc_string, panel note for title, seconds-per-plotted-unit)
PANELS = (
    ("classical", "5400+30", "90+30", 1.0),
    ("rapid", "600+5", "10+5", 60.0),
)


def _named_player_rows(player_games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fide_id, name in TARGET_PLAYERS.items():
        pg = player_games[player_games.fide_id == fide_id]
        for fmt, tc, _note, unit_factor in PANELS:
            sub = pg[(pg.format == fmt) & (pg.tc_string == tc)]
            for corpus in ("freestyle", "standard"):
                cdf = sub[sub.corpus == corpus]
                if cdf.empty:
                    continue
                rows.append({
                    "player": name, "format": fmt, "tc_string": tc, "corpus": corpus,
                    "n_games": len(cdf),
                    "opening_value": float(cdf["mean_time_opening_min"].mean()) * unit_factor,
                    "rest_value": float(cdf["mean_time_rest_min"].mean()) * unit_factor,
                })
    return pd.DataFrame(rows)


def main() -> None:
    c9 = pd.read_csv(FIGURES_DIR / "c9_time_per_move.csv")
    phase = build_phase_time_table()
    player_games = build_player_table(phase)
    named = _named_player_rows(player_games)

    ref_rows = []
    for fmt, tc, _note, unit_factor in PANELS:
        ref = c9[(c9["cut"] == "primary") & (c9["rating_group"] == "2700_plus") &
                 (c9["format"] == fmt) & (c9["tc_string"] == tc) &
                 (c9["phase"].isin(["opening_1_15", "rest_16plus"]))]
        for _, r in ref.iterrows():
            ref_rows.append({
                "format": fmt, "tc_string": tc, "phase": r["phase"],
                "n_chess960": r["n_chess960"], "n_standard": r["n_standard"],
                "mean_chess960_value": r["mean_chess960_min"] * unit_factor,
                "ci_lower_chess960": r["ci_lower_chess960"] * unit_factor,
                "ci_upper_chess960": r["ci_upper_chess960"] * unit_factor,
                "mean_standard_value": r["mean_standard_min"] * unit_factor,
                "ci_lower_standard": r["ci_lower_standard"] * unit_factor,
                "ci_upper_standard": r["ci_upper_standard"] * unit_factor,
            })
    reference = pd.DataFrame(ref_rows)

    print(f"[fig4_time_crossing] classical panel control: 90+30 (2700+ reference: "
          f"n={reference[(reference.format=='classical')]['n_chess960'].iloc[0]} Chess960 / "
          f"{reference[(reference.format=='classical')]['n_standard'].iloc[0]} standard)")
    print(f"[fig4_time_crossing] rapid panel control: 600+5 (2700+ reference: "
          f"n={reference[(reference.format=='rapid')]['n_chess960'].iloc[0]} Chess960 / "
          f"{reference[(reference.format=='rapid')]['n_standard'].iloc[0]} standard)")
    for _, r in named.drop_duplicates(["player", "format", "corpus"]).iterrows():
        print(f"[fig4_time_crossing] {r['player']} {r['format']} ({r['tc_string']}) {r['corpus']}: n={r['n_games']}")

    reference.to_csv(FIGURES_DIR / "fig4_time_crossing.csv", index=False)
    named.to_csv(FIGURES_DIR / "fig4_time_crossing_named_players.csv", index=False)

    time_crossing_plot(reference, named, FIGURES_DIR / "fig4_time_crossing.png", panels=PANELS)


if __name__ == "__main__":
    main()
