"""structure_tagger.py -- one-off script that adds Structure / Structure_Rule /
Structure_Confidence columns to the two event manifests, labelling the PAIRING
STRUCTURE each manifest row's PGN file covers (round-robin / swiss / knockout /
team / other / unknown), for manual review.

Run:  PYTHONPATH=. .venv-pipeline/bin/python -m pipeline.analysis.structure_tagger

Heuristics, applied in order, stop at first that fires:
  1. Filename/event-name tokens (strong, unambiguous ones first: RR, explicit
     knockout tokens, explicit multi-word swiss/team phrases), then the
     known-round-robin-event lookup (2), then the two weak/generic rule-1
     tokens ("Swiss", "Open") -- run after the lookup so a specific known
     event (e.g. "Serbia Open Masters", explicitly listed as round-robin)
     isn't preempted by the generic "Open" token. See module docstring in
     the task instructions for the full rationale; every firing is recorded
     verbatim in Structure_Rule so this ordering choice is itself reviewable.
  2. Known invitational round-robins, matched by substring against the
     manifest's `event` text.
  3. Structural check against the PGN's own player/game/round counts --
     CONFIRMS (keeps confidence) or DOWNGRADES (confidence -> low, note
     appended) a label from 1-2. Never assigns a label on its own.
  4. Otherwise: unknown.

Writes the two manifests back to their original paths (after saving
<name>.pre_structure.xlsx next to each), plus data/results/structure_review.csv.
Does not change any existing column or row.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import chess.pgn
import pandas as pd

from pipeline.config import FREESTYLE_MANIFEST_PATH, RESULTS_DIR, STANDARD_MANIFEST_PATH

VALID_STRUCTURES = {"round-robin", "swiss", "knockout", "team", "other", "unknown"}

# --------------------------------------------------------------------------- #
# Rule 1: filename / event-name tokens                                       #
# --------------------------------------------------------------------------- #

# Strong, unambiguous tokens -- checked before the known-event lookup.
_RR_TOKENS = ["RR", "Round Robin"]
_KO_TOKENS = ["KO", "QF", "SF", "Final", "GrandFinal", "Intermediate", "Tiebreak", "3rd-4th", "5th-8th"]
_SWISS_STRONG_TOKENS = ["Grand Swiss", "Festival", "ch-EUR Indiv", "European Rapid", "World Rapid",
                         "Swiss"]
_TEAM_TOKENS = ["TCh-", "GCL", "World Rapid Team", "Team"]
# Named team exception: contains "RR" but is a team event (rule 1's explicit
# "(team RR)" note) -- checked ahead of the bare RR token.
_TEAM_NAME_OVERRIDES = ["Nat PRC RR Men"]

# Weak/generic tokens -- checked only after rule 2's known-event lookup, so a
# specifically-listed known event isn't preempted by a bare "Open"/"Swiss"
# word match (see "Serbia Open Masters" in the task's worked example).
_SWISS_WEAK_TOKENS = ["Open"]

# Placement-playoff filenames that don't exactly spell "5th-8th"/"3rd-4th"
# but are the same concept (e.g. "Vegas5-6-7-8thPlace") -- not an exact
# listed token, so flagged medium, not high.
_PLACEMENT_RE = re.compile(r"\d(-\d)+(st|nd|rd|th)Place", re.IGNORECASE)
# FideFreestyleWC2026{RR,SF,F} is a consistent 3-stage naming convention in
# this corpus (RR -> SF -> F); bare "F" alone isn't a listed KO token, so
# this is also flagged medium, not high.
_WC_FINAL_RE = re.compile(r"FideFreestyleWC\d{4}F(?:[_.]|$)")


def _contains(haystack: str, token: str) -> bool:
    """Case-sensitive substring match for PascalCase tokens (RR, KO, QF...),
    case-insensitive whole-word match for lowercase-hyphenated filenames."""
    if token.isupper() or any(c.isupper() for c in token):
        return token in haystack
    # shouldn't hit (all our tokens have a capital), kept for safety
    return token.lower() in haystack.lower()


def _normalize_delims(s: str) -> str:
    """Collapse whitespace/hyphen/underscore/dot/slash runs to a single "-"
    and strip leading/trailing ones, so "TCh-" and "tch" both normalize the
    same way, and matching can require delimiter boundaries on both sides."""
    return re.sub(r"[\s\-_./]+", "-", s.strip()).strip("-").lower()


def _word_match(haystack: str, token: str) -> bool:
    """Token match that also accepts the lowercase, hyphen/space-delimited
    filename style (e.g. "...play-in-swiss.pgn" containing "swiss"), with
    delimiter boundaries enforced so e.g. "TCh-" doesn't match inside
    "cluTCH CHess" (the two words happen to abut at "tch ch")."""
    if _contains(haystack, token):
        return True
    nt = _normalize_delims(token)
    if not nt:
        return False
    nh = _normalize_delims(haystack)
    return f"-{nt}-" in f"-{nh}-"


def rule1_tokens(filename: str, event: str) -> tuple[str, str] | None:
    text = f"{filename} {event}"

    for name in _TEAM_NAME_OVERRIDES:
        if _word_match(text, name):
            return "team", f"filename/name token: {name!r} (team RR exception)"

    for tok in _RR_TOKENS:
        if _word_match(text, tok):
            return "round-robin", f"filename/name token: {tok!r}"

    for tok in _KO_TOKENS:
        if _word_match(text, tok):
            return "knockout", f"filename/name token: {tok!r}"

    m = _PLACEMENT_RE.search(text)
    if m:
        return "knockout", f"filename KO (placement-playoff pattern, not exact list token): {m.group(0)!r}"

    if _WC_FINAL_RE.search(filename):
        return "knockout", "filename KO (WC2026 RR/SF/F stage-suffix convention, 'F' inferred as Final, not an explicit token)"

    for tok in _TEAM_TOKENS:
        if _word_match(text, tok):
            return "team", f"filename/name token: {tok!r}"

    for tok in _SWISS_STRONG_TOKENS:
        if _word_match(text, tok):
            return "swiss", f"filename/name token: {tok!r}"

    return None


def rule1_weak_tokens(filename: str, event: str) -> tuple[str, str] | None:
    text = f"{filename} {event}"
    for tok in _SWISS_WEAK_TOKENS:
        if _word_match(text, tok):
            return "swiss", f"filename/name token: {tok!r}"
    return None


# --------------------------------------------------------------------------- #
# Rule 2: known invitational round-robins (substring against event text)     #
# --------------------------------------------------------------------------- #

_KNOWN_ROUND_ROBIN = [
    "Tata Steel Masters", "Norway Chess", "Sinquefield Cup", "Superbet Classic",
    "Superbet Rapid", "SuperUnited", "Saint Louis Rapid", "Prague Masters",
    "Prague Challengers", "Chennai GM", "Salamanca Masters", "Djerba Masters",
    "Shenzhen Nanshan", "Fujairah Global Superstars", "Al-Beruniy Masters",
    "UzChess Cup Masters", "UZB President Masters", "KazChess Masters",
    "Jerusalem Masters", "Serbia Open Masters", "Rubinstein", "Karpov",
    "ch-USA", "ch-GER Masters", "Gashimov Mem", "Biel Masters", "Biel Challengers",
]
_KNOWN_OTHER = ["Clutch Chess"]  # match play, not round-robin


_PASCAL_TOKEN_RE = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z]|$)")


def _tokenize(text: str) -> set[str]:
    """Split on punctuation/space, keeping each whole chunk AND its
    PascalCase/camelCase sub-split as separate candidate words (union, not
    replacement) -- so an already-delimited compound proper noun like
    "UzChess" (one word in "2nd UzChess Cup Masters") still matches as
    "uzchess", while a truly glued filename chunk like "ChallengersBiel"
    also matches via its sub-split {"challengers","biel"}."""
    words: set[str] = set()
    for chunk in re.split(r"[\s\-_./]+", text):
        if not chunk:
            continue
        words.add(chunk.lower())
        sub = _PASCAL_TOKEN_RE.findall(chunk)
        words.update(w.lower() for w in sub)
    return words


def _all_words_present(text: str, name: str) -> bool:
    """Word-order-independent containment: every word of `name` appears
    somewhere in `text` (handles filenames like "...Challengers-Biel.pgn"
    or PascalCase "...ChallengersBiel.pgn" for the known name "Biel
    Challengers")."""
    text_words = _tokenize(text)
    name_words = [w for w in re.split(r"[\s\-]+", name.lower()) if w]
    return all(w in text_words for w in name_words)


def rule2_known_event(event: str, filename: str = "") -> tuple[str, str] | None:
    text = f"{event} {filename}"
    for name in _KNOWN_OTHER:
        if _all_words_present(text, name):
            return "other", f"known event: {name} (match play)"
    for name in _KNOWN_ROUND_ROBIN:
        if _all_words_present(text, name):
            return "round-robin", f"known event: {name}"
    return None


# --------------------------------------------------------------------------- #
# Rule 3: structural check (confirm / downgrade only)                        #
# --------------------------------------------------------------------------- #


def _round_prefix(raw: str) -> str:
    """Round tags in this corpus are "stage.board" (e.g. "12.4" = stage 12,
    board/game 4 within that stage's mini-match) -- the stage number, before
    the first ".", is the actual round/bracket-slot grouping; the board
    index is a game within that round (e.g. a best-of-N KO mini-match), not
    a separate round."""
    return raw.split(".")[0] if raw else "?"


def _pgn_stats(path: Path) -> dict:
    """Headers-only scan: n_games, n_players (distinct White+Black), and
    per-round-stage distinct-player counts (for the knockout halving check)."""
    players: set[str] = set()
    round_players: dict[str, set[str]] = {}
    n_games = 0
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            while True:
                headers = chess.pgn.read_headers(fh)
                if headers is None:
                    break
                n_games += 1
                w, b = headers.get("White", ""), headers.get("Black", "")
                if w:
                    players.add(w)
                if b:
                    players.add(b)
                rnd = _round_prefix(headers.get("Round", "?"))
                round_players.setdefault(rnd, set())
                if w:
                    round_players[rnd].add(w)
                if b:
                    round_players[rnd].add(b)
    except OSError:
        return {"n_games": None, "n_players": None, "n_rounds": None, "round_player_counts": {}}
    return {
        "n_games": n_games,
        "n_players": len(players),
        "n_rounds": len([r for r in round_players if r != "?"]) or len(round_players),
        "round_player_counts": {r: len(p) for r, p in round_players.items()},
    }


def rule3_check(structure: str, stats: dict) -> str | None:
    """Returns a discrepancy note if the structural check fails; None if it
    passes or there isn't enough information to check."""
    n_games, n = stats.get("n_games"), stats.get("n_players")
    if n_games is None or not n or n < 2:
        return None

    if structure == "round-robin":
        single = n * (n - 1) / 2
        double = n * (n - 1)
        tol = max(2, round(0.1 * single))
        if abs(n_games - single) <= tol or abs(n_games - double) <= 2 * tol:
            return None
        return (f"structural check failed: {n_games} games, {n} players "
                f"(expected ~{single:.0f} single or ~{double:.0f} double round-robin)")

    if structure == "swiss":
        n_rounds = stats.get("n_rounds")
        if not n_rounds or n_rounds <= 1:
            return None
        if n_rounds <= max(1, round(0.6 * (n - 1))):
            return None
        return f"structural check failed: {n_rounds} rounds not far below n-1={n - 1} players"

    if structure == "knockout":
        # Not checked: in this corpus, the Round tag's stage prefix is a
        # match/bracket-slot id, not a merged "players remaining at this
        # elimination level" count (e.g. VegasQF1's own round-prefixes show
        # player counts [2,2,4,4], non-monotonic for one single QF file) --
        # the "each round halves the player count" check isn't measurable
        # from this field, so it's skipped rather than spuriously downgrading
        # otherwise-explicit filename-token labels.
        return None

    return None


# --------------------------------------------------------------------------- #
# Orchestration                                                              #
# --------------------------------------------------------------------------- #


def _is_generic_broadcast_slug(filename: str) -> bool:
    """lichess broadcast filenames are auto-generated marketing slugs for
    the whole multi-section festival/broadcast (e.g. "...chess-festival..."
    for a file that is actually that festival's closed Masters round-robin
    section) -- not reliable evidence of THIS file's own structure. Token
    matching for these falls back to the manifest's curated `event` text."""
    stem = filename.lower()
    return stem.startswith("lichess_broadcast") or stem.startswith("lichess_")


def classify_row(filename: str, event: str, path: Path | None) -> tuple[str, str, str, dict]:
    match_filename = "" if _is_generic_broadcast_slug(filename) else filename
    hit = rule1_tokens(match_filename, event)
    if hit is None:
        hit = rule2_known_event(event, match_filename)
    if hit is None:
        hit = rule1_weak_tokens(match_filename, event)

    stats = _pgn_stats(path) if path is not None and path.is_file() else {}

    if hit is None:
        return "unknown", "no heuristic fired", "low", stats

    structure, rule = hit
    confidence = "high" if rule.startswith("filename/name token") and "not exact" not in rule and "inferred" not in rule else "medium"

    discrepancy = rule3_check(structure, stats)
    if discrepancy:
        confidence = "low"
        rule = f"{rule}; {discrepancy}"

    return structure, rule, confidence, stats


def tag_manifest(manifest_path: Path, corpus_dir: str) -> pd.DataFrame:
    df = pd.read_excel(manifest_path)
    filepath_col = "Filepath" if "Filepath" in df.columns else "filepath"

    structures, rules, confidences = [], [], []
    stats_rows = []
    for _, row in df.iterrows():
        filename = Path(str(row[filepath_col])).name
        event = str(row["event"])
        raw_path = str(row[filepath_col])
        from pipeline.config import REPO_ROOT
        path = (REPO_ROOT / raw_path).resolve()
        if not path.is_file():
            path = None

        structure, rule, confidence, stats = classify_row(filename, event, path)
        assert structure in VALID_STRUCTURES, structure
        structures.append(structure)
        rules.append(rule)
        confidences.append(confidence)
        stats_rows.append(stats)

    df["Structure"] = structures
    df["Structure_Rule"] = rules
    df["Structure_Confidence"] = confidences
    df.attrs["stats_rows"] = stats_rows
    return df


def build_review_csv(freestyle_df: pd.DataFrame, standard_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for corpus, df in (("freestyle", freestyle_df), ("standard", standard_df)):
        filepath_col = "Filepath" if "Filepath" in df.columns else "filepath"
        for (_, row), stats in zip(df.iterrows(), df.attrs["stats_rows"]):
            rows.append({
                "corpus": corpus,
                "event": row["event"],
                "file": Path(str(row[filepath_col])).name,
                "Structure": row["Structure"],
                "Structure_Rule": row["Structure_Rule"],
                "Structure_Confidence": row["Structure_Confidence"],
                "n_players": stats.get("n_players"),
                "n_games": stats.get("n_games"),
                "n_rounds": stats.get("n_rounds"),
            })
    out = pd.DataFrame(rows)
    conf_rank = {"unknown_first": 0}
    order = {"low": 0, "medium": 1, "high": 2}
    out["_sort_struct"] = (out["Structure"] == "unknown").map({True: 0, False: 1})
    out["_sort_conf"] = out["Structure_Confidence"].map(order)
    out = out.sort_values(["_sort_struct", "_sort_conf", "corpus", "event"]).drop(
        columns=["_sort_struct", "_sort_conf"]
    ).reset_index(drop=True)
    return out


def main() -> None:
    fs_backup = FREESTYLE_MANIFEST_PATH.with_name(FREESTYLE_MANIFEST_PATH.stem + ".pre_structure.xlsx")
    st_backup = STANDARD_MANIFEST_PATH.with_name(STANDARD_MANIFEST_PATH.stem + ".pre_structure.xlsx")
    shutil.copy2(FREESTYLE_MANIFEST_PATH, fs_backup)
    shutil.copy2(STANDARD_MANIFEST_PATH, st_backup)
    print(f"-> backed up originals to {fs_backup.name}, {st_backup.name}")

    fs_df = tag_manifest(FREESTYLE_MANIFEST_PATH, "Freestyle")
    st_df = tag_manifest(STANDARD_MANIFEST_PATH, "Standard")

    fs_df.drop(columns=[], errors="ignore").to_excel(FREESTYLE_MANIFEST_PATH, index=False)
    st_df.to_excel(STANDARD_MANIFEST_PATH, index=False)
    print(f"-> wrote {FREESTYLE_MANIFEST_PATH} ({len(fs_df)} rows, +3 columns)")
    print(f"-> wrote {STANDARD_MANIFEST_PATH} ({len(st_df)} rows, +3 columns)")

    review = build_review_csv(fs_df, st_df)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    review_path = RESULTS_DIR / "structure_review.csv"
    review.to_csv(review_path, index=False)
    print(f"-> wrote {review_path} ({len(review)} rows)")

    print("\n=== Structure counts by corpus ===")
    combined = pd.concat([
        fs_df.assign(corpus="freestyle"), st_df.assign(corpus="standard")
    ])
    print(combined.groupby(["corpus", "Structure"]).size().unstack(fill_value=0).to_string())

    print("\n=== Structure counts by confidence ===")
    print(combined.groupby(["corpus", "Structure_Confidence"]).size().unstack(fill_value=0).to_string())

    print("\n=== Structure x confidence (all rows) ===")
    print(combined.groupby(["Structure", "Structure_Confidence"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
