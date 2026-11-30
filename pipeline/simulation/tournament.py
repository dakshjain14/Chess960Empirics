"""Round-robin scheduling and Monte Carlo simulation for the tournament
simulator. Reads nothing; pure functions over an in-memory rating list and
a fitted outcome model's predict function.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def berger_pairings(n: int) -> list[list[tuple[int, int]]]:
    """Standard round-robin circle method: n players (n even), n-1 rounds,
    n/2 games per round, every unordered pair exactly once. Returns a list
    of rounds, each a list of (player_i, player_j) index pairs (colors not
    yet assigned)."""
    if n % 2 != 0:
        raise ValueError("berger_pairings requires an even number of players")
    fixed = 0
    rotating = list(range(1, n))
    rounds = []
    for _ in range(n - 1):
        arr = [fixed] + rotating
        pairs = [(arr[i], arr[n - 1 - i]) for i in range(n // 2)]
        rounds.append(pairs)
        rotating = rotating[1:] + rotating[:1]
    return rounds


def assign_colors(rounds: list[list[tuple[int, int]]], n: int) -> list[list[tuple[int, int]]]:
    """Greedy colour balancing: for each pair in round order, the player
    with fewer Whites so far gets White (tie -> lower index gets White on
    even rounds, higher index on odd rounds, to avoid a systematic bias).
    For n=10 (9 rounds/player) this gives every player 4 or 5 Whites,
    verified by the caller; for n=12 (11 rounds/player) it gives 5 or 6."""
    white_count = [0] * n
    colored_rounds = []
    for r_idx, pairs in enumerate(rounds):
        colored = []
        for a, b in pairs:
            if white_count[a] < white_count[b]:
                white, black = a, b
            elif white_count[b] < white_count[a]:
                white, black = b, a
            else:
                white, black = (a, b) if r_idx % 2 == 0 else (b, a)
            white_count[white] += 1
            colored.append((white, black))
        colored_rounds.append(colored)
    return colored_rounds


def white_counts_ok(colored_rounds: list[list[tuple[int, int]]], n: int) -> np.ndarray:
    counts = np.zeros(n, dtype=int)
    for pairs in colored_rounds:
        for w, _ in pairs:
            counts[w] += 1
    return counts


def simulate(
    ratings: np.ndarray,
    colored_rounds: list[list[tuple[int, int]]],
    predict_fn,
    n_sims: int,
    seed: int = 12345,
) -> dict:
    """Simulate n_sims independent round-robin events.

    ratings: (n,) array of player ratings, in field order.
    colored_rounds: output of assign_colors.
    predict_fn(delta_array) -> (m,3) array of [p_white, p_draw, p_black] for
        each delta in delta_array (vectorized; see outcome_model.predict_probs_continuous).

    Returns a dict with:
      scores: (n_sims, n_players) final scores
      round_scores: (n_rounds, n_sims, n_players) cumulative scores after each round
      draws_per_event: (n_sims,) total draw count per event
      outcomes: (n_sims, n_games) result code per game (0=white win,1=draw,2=black win),
                in round-then-pair order (for auditing/plotting if needed)
    """
    n = len(ratings)
    rng = np.random.default_rng(seed)

    all_pairs = [(w, b) for pairs in colored_rounds for (w, b) in pairs]
    deltas = np.array([ratings[w] - ratings[b] for w, b in all_pairs])
    probs = predict_fn(deltas)  # (n_games, 3): [white, draw, black]
    n_games = len(all_pairs)

    cum_probs = np.cumsum(probs, axis=1)  # (n_games, 3)
    u = rng.random((n_sims, n_games))
    outcome = (u[:, :, None] > cum_probs[None, :, :]).sum(axis=2)  # 0,1,2

    score_white = np.where(outcome == 0, 1.0, np.where(outcome == 1, 0.5, 0.0))
    score_black = np.where(outcome == 0, 0.0, np.where(outcome == 1, 0.5, 1.0))

    scores = np.zeros((n_sims, n))
    round_scores = np.zeros((len(colored_rounds), n_sims, n))
    game_idx = 0
    for r_idx, pairs in enumerate(colored_rounds):
        for (w, b) in pairs:
            scores[:, w] += score_white[:, game_idx]
            scores[:, b] += score_black[:, game_idx]
            game_idx += 1
        round_scores[r_idx] = scores.copy()

    draws_per_event = (outcome == 1).sum(axis=1)

    return {
        "scores": scores,
        "round_scores": round_scores,
        "draws_per_event": draws_per_event,
        "outcomes": outcome,
    }


def compute_metrics(sim: dict, ratings: np.ndarray, n_rounds: int) -> dict:
    """Metrics (a)-(f) from a single simulate() result. ratings order must
    match the player-index order used to build colored_rounds."""
    scores = sim["scores"]  # (n_sims, n)
    n_sims, n = scores.shape
    top_rated_idx = int(np.argmax(ratings))
    bottom_rated_idx = int(np.argmin(ratings))

    max_score = scores.max(axis=1)
    is_leader = scores >= (max_score[:, None] - 1e-9)
    n_leaders = is_leader.sum(axis=1)

    # (a) first place tied
    first_tied = n_leaders > 1

    # (b) top-rated wins outright / is first-or-tied
    top_wins_outright = (scores[:, top_rated_idx] >= max_score - 1e-9) & (~first_tied)
    top_first_or_tied = is_leader[:, top_rated_idx]

    # (c) lowest-rated finishes top 3 (rank by score, ties broken by rating
    # as a reasonable tiebreak proxy -- standings order, not a real
    # tiebreak system)
    order = np.lexsort((-ratings[None, :].repeat(n_sims, axis=0), -scores))  # sort by -score, then -rating
    rank_of = np.empty_like(order)
    rows = np.arange(n_sims)[:, None]
    rank_of[rows, order] = np.arange(n)[None, :]
    bottom_top3 = rank_of[:, bottom_rated_idx] < 3

    # (d) players within 1.0 / 0.5 of the leader after the second-to-last round
    pen_round_idx = max(n_rounds - 2, 0)  # 0-indexed: round n_rounds-1 is last, n_rounds-2 is second-to-last
    pen_scores = sim["round_scores"][pen_round_idx]
    pen_leader = pen_scores.max(axis=1)
    within_1 = (pen_leader[:, None] - pen_scores <= 1.0).sum(axis=1)
    within_05 = (pen_leader[:, None] - pen_scores <= 0.5).sum(axis=1)

    # (e) winner's score, spread
    winner_score = max_score
    last_score = scores.min(axis=1)
    spread = winner_score - last_score

    # (f) draws per event
    draws = sim["draws_per_event"]

    return {
        "first_place_tied": first_tied,
        "top_rated_wins_outright": top_wins_outright,
        "top_rated_first_or_tied": top_first_or_tied,
        "bottom_rated_top3": bottom_top3,
        "n_within_1_at_penultimate": within_1,
        "n_within_05_at_penultimate": within_05,
        "winner_score": winner_score,
        "last_place_score": last_score,
        "spread": spread,
        "draws_per_event": draws,
    }


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, stat: str, n_boot: int = 2000, seed: int = 777) -> tuple[float, float, float]:
    """95% CI for mean(a) - mean(b) (or, for boolean arrays, proportion
    difference), via independent resampling of each array. stat is unused
    beyond documentation (mean works for both proportions-as-0/1 and
    continuous values)."""
    rng = np.random.default_rng(seed)
    na, nb = len(a), len(b)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    point = a.mean() - b.mean()
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        ai = a[rng.integers(0, na, na)]
        bi = b[rng.integers(0, nb, nb)]
        diffs[i] = ai.mean() - bi.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)
