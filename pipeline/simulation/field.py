"""Builds a tournament field (player list + ratings) from one round-robin
event in the corpus, on whichever FIDE rating scale (rapid or classical)
matches the outcome model being evaluated -- not the Freestyle in-event
PGN rating, which can differ from the FIDE-list value the models are
fit on (see Data_Selection.md's rating lookup rule).

Two ways to build a field, with different tracking status:

- build_field_from_game_features() (tracked-file-only): reads each
  player's own_rating straight from the tracked game_features.parquet, for
  the SAME event/time-control the field is drawn from. For a rapid event
  this is already the FIDE rapid-list rating (rating_update.py's own
  lookup rule tries the event's own type first) -- confirmed by
  cross-checking against the FIDE XML lists directly for both fields used
  here (zero classical fallbacks among 22 players). Cannot supply a
  DIFFERENT scale than the event's own time control (no classical rating
  for a rapid event's players) -- use build_field() for that.
- build_field() (needs the untracked FIDE monthly XML lists under
  data/Rating_lists/FIDE_Rating_by_id_month/ -- not redistributed, see
  data/Rating_lists/README.md): looks up a player's rating on an
  arbitrary requested scale (rapid or classical) for the event's own
  rating month, independent of which scale the event itself was played
  at. Used for the classical secondary analysis, where the field is drawn
  from a rapid event but rated on the classical scale.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from pipeline.config import DATA_RATING_LISTS_DIR, FREESTYLE_MANIFEST_PATH, PROCESSED_DIR, STANDARD_MANIFEST_PATH
from pipeline.ingest import manifest_loader


def build_field_from_game_features(event_filename: str) -> pd.DataFrame:
    """Tracked-file-only field builder: one row per player in
    `event_filename`, rating = that player's own_rating in
    game_features.parquet for that exact source_event (mode, in case of
    any per-game variation). rating_source is always "<event's own
    format>_list" -- see module docstring for why this is safe."""
    gf = pd.read_parquet(PROCESSED_DIR / "game_features.parquet",
                          columns=["source_event", "format", "player_name", "own_rating"])
    sub = gf[gf["source_event"] == event_filename]
    if sub.empty:
        raise LookupError(f"{event_filename} not found in game_features.parquet")
    fmt = sub["format"].iloc[0]
    ratings = sub.groupby("player_name")["own_rating"].agg(lambda s: s.mode().iloc[0])
    out = ratings.reset_index().rename(columns={"own_rating": "rating"})
    out["rating"] = out["rating"].astype(float)
    out["rating_source"] = f"{fmt}_list"
    out["event"] = event_filename
    return out.sort_values("rating", ascending=False).reset_index(drop=True)

_TAG_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$', re.MULTILINE)
_MONTH_ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def _parse_tags(block: str) -> dict:
    tags = {}
    for m in _TAG_RE.finditer(block):
        tags.setdefault(m.group(1), m.group(2))
    return tags


def _rating_month_for_event(filename: str) -> str:
    manifest = manifest_loader.load_manifest(FREESTYLE_MANIFEST_PATH, STANDARD_MANIFEST_PATH)
    row = manifest[(manifest["corpus"] == "freestyle") & (manifest["Filepath"].astype(str).str.endswith(filename))]
    if row.empty:
        raise LookupError(f"{filename} not found in freestyle manifest")
    return str(row.iloc[0]["Month_for_rating"])


def _fide_list_path(rating_type: str, month_abbr_yy: str) -> Path:
    m = re.match(r"^([A-Za-z]{3})(\d{2})$", month_abbr_yy)
    abbr, yy = m.group(1).lower(), m.group(2)
    sub = "Classical" if rating_type == "classical" else "Rapid"
    prefix = "standard" if rating_type == "classical" else "rapid"
    return DATA_RATING_LISTS_DIR / "FIDE_Rating_by_id_month" / sub / f"{prefix}_{abbr}{yy}frl_xml.xml"


def _lookup_fide_ratings(path: Path, fide_ids: set[str]) -> dict[str, str]:
    out = {}
    remaining = set(fide_ids)
    if not path.exists():
        return out
    for _event, elem in ET.iterparse(str(path), events=("end",)):
        if elem.tag == "player":
            fid = (elem.findtext("fideid") or "").strip()
            if fid in remaining:
                out[fid] = (elem.findtext("rating") or "").strip()
                remaining.discard(fid)
            elem.clear()
    return out


def build_field(event_path: str, rating_type: str) -> pd.DataFrame:
    """One row per player in the round-robin event at `event_path`: name,
    fide_id, rating on the `rating_type` ("rapid" or "classical") scale for
    the event's own rating_month, and rating_source ("<type>_list" if found
    directly, "<other_type>_fallback" if the player was absent from the
    requested list and the other type's rating is reported instead, per
    the same lookup rule standard_rating_backfill.py/rating_update.py use)."""
    with open(event_path, encoding="utf-8-sig", errors="replace") as f:
        content = f.read()
    blocks = [b for b in re.split(r"\n\n(?=\[Event )", content) if b.strip()]

    fide_ids: dict[str, str] = {}
    for b in blocks:
        tags = _parse_tags(b)
        for color in ("White", "Black"):
            name = tags.get(color, "")
            fid = tags.get(f"{color}FideId", "")
            if name and fid:
                fide_ids[name] = fid

    month = _rating_month_for_event(Path(event_path).name)
    primary_path = _fide_list_path(rating_type, month)
    other_type = "classical" if rating_type == "rapid" else "rapid"
    other_path = _fide_list_path(other_type, month)

    primary = _lookup_fide_ratings(primary_path, set(fide_ids.values()))
    missing = set(fide_ids.values()) - set(primary.keys())
    fallback = _lookup_fide_ratings(other_path, missing) if missing else {}

    rows = []
    for name, fid in sorted(fide_ids.items()):
        if fid in primary:
            rows.append({"player_name": name, "fide_id": fid, "rating": float(primary[fid]),
                         "rating_source": f"{rating_type}_list", "rating_month": month})
        elif fid in fallback:
            rows.append({"player_name": name, "fide_id": fid, "rating": float(fallback[fid]),
                         "rating_source": f"{other_type}_fallback", "rating_month": month})
        else:
            rows.append({"player_name": name, "fide_id": fid, "rating": float("nan"),
                         "rating_source": "not_found_in_either_list", "rating_month": month})
    out = pd.DataFrame(rows).sort_values("rating", ascending=False).reset_index(drop=True)
    out["event"] = Path(event_path).name
    return out
