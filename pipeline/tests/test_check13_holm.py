"""Tests for check13_holm.holm_adjust on a small synthetic p-value array."""
from __future__ import annotations

import math

import numpy as np

from pipeline.review_checks.check13_holm import holm_adjust


def test_holm_never_makes_a_p_value_smaller():
    p = np.array([0.001, 0.01, 0.02, 0.03, 0.04, 0.2, 0.5, 0.9])
    adj = holm_adjust(p)
    assert np.all(adj >= p)


def test_holm_adjusted_values_are_monotonic_in_sorted_order():
    """Holm's running-max construction guarantees that, once raw p-values
    are sorted ascending, the adjusted p-values are non-decreasing too."""
    p = np.array([0.04, 0.001, 0.5, 0.02, 0.9, 0.03, 0.2, 0.01])
    order = np.argsort(p)
    adj_sorted = holm_adjust(p)[order]
    assert np.all(np.diff(adj_sorted) >= -1e-12)


def test_holm_matches_hand_computed_values_on_eight_tests():
    """Mirrors check13_holm.py's own eight-test setup: a cluster of very
    small p-values plus one large one, matching the real run's pattern
    where every significant raw p stays significant and the largest
    adjusted p among the (still-significant) small ones is the
    second-to-last value times its rank multiplier."""
    p = np.array([2e-23, 1e-22, 1e-21, 1e-15, 1e-14, 1e-4, 3.5e-3, 0.5])
    adj = holm_adjust(p)
    # rank-8 (largest raw p, multiplier 1) and rank-7 (multiplier 2) by construction
    expected_rank7 = p[-2] * 2
    assert math.isclose(adj[-2], expected_rank7, rel_tol=1e-9)
    assert (adj[:-1] < 0.05).all()
    assert adj[-1] >= 0.05
