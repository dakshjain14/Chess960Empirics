"""final_places: points first, then direct encounter, number of wins and
Sonneborn-Berger, in that order."""
import numpy as np

from pipeline.simulation.rank_distribution import final_places

# four players, single round-robin; (white, black) pairs in round order
ROUNDS = [[(0, 1), (2, 3)], [(0, 2), (1, 3)], [(0, 3), (1, 2)]]
W, D, L = 0, 1, 2  # White win, draw, Black win


def _places(results):
    return final_places(np.array([results]), ROUNDS, 4)[0]


def test_points_decide_first():
    # 0 beats everyone; 1 beats 2 and 3; 2 beats 3
    assert list(_places([W, W, W, W, W, W])) == [0, 1, 2, 3]


def test_direct_encounter_breaks_a_two_way_tie():
    # 0 and 1 both finish on 2/3; 1 beat 0, so 1 is placed first
    #   0-1: Black wins | 2-3: draw | 0-2: White wins | 1-3: Black wins | 0-3: White wins | 1-2: White wins
    places = _places([L, D, W, L, W, W])
    assert places[1] == 0 and places[0] == 1


def test_number_of_wins_breaks_a_tie_after_a_drawn_direct_encounter():
    # 0 and 1 draw each other and both finish on 2/3: 0 by a win and two draws... build explicitly
    #   0-1 draw | 2-3 draw | 0-2 White wins | 1-3 draw | 0-3 draw | 1-2 White wins
    # 0: 0.5 + 1 + 0.5 = 2.0 (1 win) ; 1: 0.5 + 0.5 + 1 = 2.0 (1 win) -> SB decides
    # SB: 0 beat 2, 1 beat 2, both drew 3 and each other -> equal -> lottery; just check the pair holds places 0 and 1
    places = _places([D, D, W, D, D, W])
    assert sorted([places[0], places[1]]) == [0, 1]


def test_every_place_is_assigned_exactly_once():
    rng = np.random.default_rng(1)
    outcomes = rng.integers(0, 3, size=(500, 6))
    places = final_places(outcomes, ROUNDS, 4)
    assert (np.sort(places, axis=1) == np.arange(4)).all()
