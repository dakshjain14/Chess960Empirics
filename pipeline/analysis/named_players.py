"""Named-player profiles: Nihal Sarin (FIDE 25092340) and Magnus Carlsen
(FIDE 1503014), per format, alongside the matching c9_time_per_move.py
reference-band row. Reuses player_overlap.py's FIDE-ID join (so "this game
is this player's" is decided the same way the within-player paired
comparison decides it) and c9_time_per_move.py's phase-time table (so
minutes-per-move figures are the exact same numbers, same definition).

Classical rows restrict minutes-per-move to 90+30 (time_control_pgn ==
"5400+30") with that n shown separately from the game-count/OTR/ACPL
columns (which use every classical game for that player, any control).

Figure-placement rule (see place_for_figure()): classical panel if >=3
complete-clock games at 90+30 in BOTH corpora; else the shared rapid
control (per c9_time_per_move.shared_rapid_controls) where the player has
the most total games, if that control also has >=3 in BOTH corpora; else
not plotted (reason recorded).

Writes data/results/figures/named_players.csv and
data/results/figures/named_players.md.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.named_players
"""
from __future__ import annotations

import pandas as pd

from pipeline.analysis.c9_time_per_move import (
    CLASSICAL_PRIMARY_TC,
    FIGURES_RESULTS_DIR,
    build_phase_time_table,
    most_populated_shared_rapid_control,
    shared_rapid_controls,
)
from pipeline.analysis.player_overlap import build_fide_id_map, build_fide_id_map_from_raw_pgns
from pipeline.config import PROCESSED_DIR, UPDATED_ENGINE_EVAL_DIR

TARGET_PLAYERS = {"25092340": "Nihal Sarin", "1503014": "Carlsen, Magnus"}
MIN_GAMES_FOR_PLACEMENT = 3


def _fide_map() -> pd.DataFrame:
    if UPDATED_ENGINE_EVAL_DIR.exists() and any(UPDATED_ENGINE_EVAL_DIR.rglob("*.pgn")):
        return build_fide_id_map()
    print("[named_players] Updated_engine_eval/ not found -- falling back to raw-PGN FideId tags")
    return build_fide_id_map_from_raw_pgns()


def build_player_table(phase: pd.DataFrame) -> pd.DataFrame:
    fide_df = _fide_map()
    gf = pd.read_parquet(PROCESSED_DIR / "game_features.parquet",
                          columns=["game_id", "side", "corpus", "format", "otr", "opening_acpl"])

    merged = phase.merge(fide_df, on=["corpus", "format", "game_id", "side"], how="inner")
    merged = merged[merged["fide_id"].isin(TARGET_PLAYERS)]
    # otr/opening_acpl use the paper's own (possibly less restrictive --
    # complete-game-not-required for ACPL) coverage rule, so re-merge
    # directly from game_features rather than reusing phase's own-column
    # subset, which already required full_clock_coverage for BOTH.
    merged = merged.merge(gf, on=["game_id", "side", "corpus", "format"], how="left", suffixes=("", "_gf"))
    return merged


def main() -> pd.DataFrame:
    FIGURES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    phase = build_phase_time_table()
    player_games = build_player_table(phase)
    shared_rapid = shared_rapid_controls(phase)
    figure_rapid_control = most_populated_shared_rapid_control(phase)

    rows = []
    placement = {}
    for fide_id, name in TARGET_PLAYERS.items():
        pg = player_games[player_games.fide_id == fide_id]
        for fmt in ("classical", "rapid"):
            fdf = pg[pg.format == fmt]
            for corpus in ("freestyle", "standard"):
                cdf = fdf[fdf.corpus == corpus]
                row = {
                    "player": name, "fide_id": fide_id, "format": fmt, "corpus": corpus,
                    "n_games_complete_clock": len(cdf),
                    "mean_otr": float(cdf["otr"].mean()) if len(cdf) else float("nan"),
                    "mean_opening_acpl": float(cdf["opening_acpl"].mean()) if len(cdf) else float("nan"),
                    "mean_time_opening_min": float(cdf["mean_time_opening_min"].mean()) if len(cdf) else float("nan"),
                    "mean_time_rest_min": float(cdf["mean_time_rest_min"].mean()) if len(cdf) else float("nan"),
                }
                if fmt == "classical":
                    c9030 = cdf[cdf.tc_string == CLASSICAL_PRIMARY_TC]
                    row["n_games_90_30"] = len(c9030)
                    row["mean_time_opening_min_90_30"] = float(c9030["mean_time_opening_min"].mean()) if len(c9030) else float("nan")
                    row["mean_time_rest_min_90_30"] = float(c9030["mean_time_rest_min"].mean()) if len(c9030) else float("nan")
                rows.append(row)

        # --- figure-placement rule ---
        cls = pg[(pg.format == "classical") & (pg.tc_string == CLASSICAL_PRIMARY_TC)]
        n_cls_fs = len(cls[cls.corpus == "freestyle"])
        n_cls_st = len(cls[cls.corpus == "standard"])
        if n_cls_fs >= MIN_GAMES_FOR_PLACEMENT and n_cls_st >= MIN_GAMES_FOR_PLACEMENT:
            placement[name] = {"panel": "classical", "tc_string": CLASSICAL_PRIMARY_TC,
                                "reason": f">= {MIN_GAMES_FOR_PLACEMENT} complete-clock games at 90+30 in both corpora "
                                          f"(chess960={n_cls_fs}, standard={n_cls_st})"}
            continue

        rapid = pg[pg.format == "rapid"]
        candidates = []
        for tc in shared_rapid:
            sub = rapid[rapid.tc_string == tc]
            n_fs = len(sub[sub.corpus == "freestyle"])
            n_st = len(sub[sub.corpus == "standard"])
            if n_fs >= MIN_GAMES_FOR_PLACEMENT and n_st >= MIN_GAMES_FOR_PLACEMENT:
                candidates.append((tc, n_fs + n_st, n_fs, n_st))
        if candidates:
            tc, total, n_fs, n_st = max(candidates, key=lambda t: t[1])
            placement[name] = {"panel": "rapid", "tc_string": tc,
                                "reason": f"classical 90+30 insufficient (chess960={n_cls_fs}, standard={n_cls_st}); "
                                          f"shared rapid control {tc!r} has the most games with >={MIN_GAMES_FOR_PLACEMENT} "
                                          f"in both corpora (chess960={n_fs}, standard={n_st})"}
        else:
            placement[name] = {"panel": "none", "tc_string": None,
                                "reason": f"neither classical 90+30 (chess960={n_cls_fs}, standard={n_cls_st}) nor any "
                                          f"shared rapid control reaches {MIN_GAMES_FOR_PLACEMENT} complete-clock games "
                                          f"in both corpora"}

    # reference-band rows, reused verbatim from c9_time_per_move.csv
    c9 = pd.read_csv(FIGURES_RESULTS_DIR / "c9_time_per_move.csv")
    for fmt in ("classical", "rapid"):
        # the SAME single reference control the figure uses for this panel
        # (A.2's choices), not any individual player's own placement control
        tc = CLASSICAL_PRIMARY_TC if fmt == "classical" else figure_rapid_control
        ref_rows = c9[(c9.format == fmt) & (c9.tc_string == tc) & (c9.rating_group.str.endswith("_plus", na=False)) &
                      (c9.phase.isin(["opening_1_15", "rest_16plus"])) & (c9["cut"] == "primary")]
        for corpus_label, prefix in (("freestyle", "chess960"), ("standard", "standard")):
            op = ref_rows[ref_rows.phase == "opening_1_15"]
            rest = ref_rows[ref_rows.phase == "rest_16plus"]
            if op.empty:
                continue
            rows.append({
                "player": f"REFERENCE_BAND ({op['rating_group'].iloc[0]})", "fide_id": "", "format": fmt, "corpus": corpus_label,
                "n_games_complete_clock": int(op[f"n_{prefix}"].iloc[0]),
                "mean_otr": float("nan"), "mean_opening_acpl": float("nan"),
                "mean_time_opening_min": float(op[f"mean_{prefix}_min"].iloc[0]),
                "mean_time_rest_min": float(rest[f"mean_{prefix}_min"].iloc[0]) if not rest.empty else float("nan"),
            })

    out = pd.DataFrame(rows)
    out_path = FIGURES_RESULTS_DIR / "named_players.csv"
    out.to_csv(out_path, index=False)

    placement_df = pd.DataFrame([
        {"player": name, "panel": info["panel"], "tc_string": info["tc_string"], "reason": info["reason"]}
        for name, info in placement.items()
    ])
    placement_path = FIGURES_RESULTS_DIR / "named_players_placement.csv"
    placement_df.to_csv(placement_path, index=False)

    md_lines = ["# Named players: figure-placement decisions\n"]
    for name, info in placement.items():
        md_lines.append(f"- **{name}**: {info['panel']} panel"
                         + (f" (control {info['tc_string']})" if info["tc_string"] else "")
                         + f" -- {info['reason']}")
    md_lines.append("\n" + out.round(4).to_markdown(index=False))
    md_path = FIGURES_RESULTS_DIR / "named_players.md"
    md_path.write_text("\n".join(md_lines) + "\n")

    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(out.round(4).to_string(index=False))
    print("\nPlacement decisions:")
    for name, info in placement.items():
        print(f"  {name}: {info}")
    print(f"\n-> wrote {out_path}")
    print(f"-> wrote {placement_path}")
    print(f"-> wrote {md_path}")
    return out


if __name__ == "__main__":
    main()
