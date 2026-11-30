"""event_list.py -- appendix table: one row per manifest event/file, both
corpora, with its own game count (freshly counted from the source PGN, not
the manifest's own possibly-stale `games` column) alongside how many of
those games actually entered game_features.parquet (the H1a/H1b/C2/gradient
analysis population -- see METHODOLOGY.md's "Shared conventions").

Reads only the two manifests and data/games/'s raw PGNs (both tracked) and
game_features.parquet; writes nothing but event_list.csv. Does not touch
any existing analysis or result file.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.event_list
"""

from __future__ import annotations

from pathlib import Path

import chess.pgn
import pandas as pd

from pipeline.config import FREESTYLE_MANIFEST_PATH, PROCESSED_DIR, RESULTS_DIR, STANDARD_MANIFEST_PATH
from pipeline.ingest import manifest_loader

_SOURCE_TYPE_LABELS = {
    "otb": "over-the-board",
    "playin_online": "online play-in",
}


def _count_games_in_file(path: str) -> int:
    """Headers-only game count, same method manifest_loader uses internally."""
    n = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        while chess.pgn.read_headers(fh) is not None:
            n += 1
    return n


def build_event_list() -> pd.DataFrame:
    manifest = manifest_loader.load_manifest(FREESTYLE_MANIFEST_PATH, STANDARD_MANIFEST_PATH)
    gf = pd.read_parquet(PROCESSED_DIR / "game_features.parquet",
                          columns=["source_event", "corpus", "format", "game_id"])
    analyzed_counts = gf.groupby(["corpus", "format", "source_event"])["game_id"].nunique()

    rows = []
    for _, row in manifest.iterrows():
        path = row["filepath"]
        games_in_file = _count_games_in_file(path) if path and Path(path).is_file() else None
        key = (row["corpus"], row["format"], str(row["event"]))
        games_analyzed = int(analyzed_counts.get(key, 0))
        rows.append({
            "corpus": row["corpus"],
            "event": row["event"],
            "format": row["format"],
            "source_type": _SOURCE_TYPE_LABELS.get(row["source_type"], row["source_type"]),
            "time_control": row["time_control_pgn"],
            "games_in_source_file": games_in_file,
            "games_analyzed": games_analyzed,
            "source_platform": row["Source"],
            "structure": row.get("Structure"),
        })
    out = pd.DataFrame(rows).sort_values(["corpus", "format", "event"]).reset_index(drop=True)
    return out


def main() -> pd.DataFrame:
    out = build_event_list()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "event_list.csv"
    out.to_csv(path, index=False)

    totals = out.groupby("corpus")["games_analyzed"].sum()
    print(out.to_string(index=False))
    print(f"\n-> wrote {path} ({len(out)} rows)")
    print("\nTotals per corpus:")
    print(totals.to_string())
    print("\nTotals per corpus x format:")
    print(out.groupby(["corpus", "format"])["games_analyzed"].sum().to_string())

    expected = {"freestyle": 3445, "standard": 10746}
    for corpus, exp in expected.items():
        got = int(totals.get(corpus, 0))
        status = "OK" if got == exp else "MISMATCH"
        print(f"[event_list] {corpus}: {got} analyzed vs. {exp} expected -> {status}")

    return out


if __name__ == "__main__":
    main()
