"""fig6_player_slopes.py -- within-player slope chart, mean opening ACPL in
standard chess -> Chess960, one thin grey line per player with >=5 games in
both corpora (the within-player paired-comparison sample -- reads the
existing, tracked player_paired_comparison_{classical,rapid}.csv files
directly rather than recomputing, so this figure cannot disagree with that
comparison by construction), bold median line, Nihal Sarin (FIDE 25092340)
and Magnus Carlsen (FIDE 1503014) highlighted where present. Annotates
"N of M players higher in Chess960" per panel -- stops with an assertion
error if that count doesn't match the paired-comparison's own reported
76/76 (classical) and 130/130 (rapid), per the task's explicit check.

Run:  PYTHONPATH=. .venv-pipeline/bin/python figure_scripts/fig6_player_slopes.py
"""
from __future__ import annotations

import pandas as pd

from pipeline.config import RESULTS_DIR
from pipeline.figures.figures_restructured import player_slope_chart

FIGURES_DIR = RESULTS_DIR / "figures"
HIGHLIGHTS = {"25092340": "Nihal Sarin", "1503014": "Carlsen"}
EXPECTED = {"classical": (76, 76), "rapid": (130, 130)}


def main() -> None:
    paired = {}
    rows_out = []
    for fmt in ("classical", "rapid"):
        df = pd.read_csv(RESULTS_DIR / f"player_paired_comparison_{fmt}.csv")
        df["fide_id"] = df["fide_id"].astype(str)
        paired[fmt] = df
        n = len(df)
        n_higher = int((df["mean_opening_acpl_c960"] > df["mean_opening_acpl_std"]).sum())
        exp_higher, exp_n = EXPECTED[fmt]
        if not (n == exp_n and n_higher == exp_higher):
            raise AssertionError(
                f"fig6_player_slopes: {fmt} shows {n_higher} of {n} players higher in Chess960, "
                f"expected {exp_higher} of {exp_n} (player_paired_comparison_stats.csv) -- "
                f"stopping per the task's explicit instruction to report a mismatch rather than plot it."
            )
        rows_out.append(df.assign(format=fmt))
        print(f"[fig6_player_slopes] {fmt}: {n_higher} of {n} players higher in Chess960 (matches the paired comparison)")

    pd.concat(rows_out, ignore_index=True).to_csv(FIGURES_DIR / "fig6_player_slopes.csv", index=False)
    player_slope_chart(paired, FIGURES_DIR / "fig6_player_slopes.png", highlight_fide_ids=HIGHLIGHTS)


if __name__ == "__main__":
    main()
