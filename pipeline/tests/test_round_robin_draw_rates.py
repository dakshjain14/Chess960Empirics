"""Tests for round_robin_draw_rates._rate_row on small synthetic inputs."""
from __future__ import annotations

import math

import pandas as pd

from pipeline.analysis.round_robin_draw_rates import _rate_row


def _games(n_draws: int, n_total: int, n_events: int) -> pd.DataFrame:
    rows = [
        {"source_event": f"E{i % n_events}" if n_events else "E0", "is_draw": 1 if i < n_draws else 0}
        for i in range(n_total)
    ]
    return pd.DataFrame(rows, columns=["source_event", "is_draw"])


def test_rate_row_counts_and_rate():
    df = _games(n_draws=5, n_total=20, n_events=3)
    row = _rate_row(df, "label")
    assert row["n_games"] == 20
    assert row["n_draws"] == 5
    assert row["draw_rate"] == 0.25
    assert row["n_events"] == 3


def test_rate_row_wilson_ci_brackets_the_point_estimate():
    df = _games(n_draws=10, n_total=40, n_events=2)
    row = _rate_row(df, "label")
    assert row["ci_lower"] < row["draw_rate"] < row["ci_upper"]


def test_rate_row_empty_input_gives_nan_rate_not_an_error():
    df = _games(n_draws=0, n_total=0, n_events=0)
    row = _rate_row(df, "label")
    assert row["n_games"] == 0
    assert row["n_draws"] == 0
    assert math.isnan(row["draw_rate"])
    assert math.isnan(row["ci_lower"]) and math.isnan(row["ci_upper"])
