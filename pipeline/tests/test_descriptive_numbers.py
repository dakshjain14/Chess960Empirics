"""Tests for descriptive_numbers.py's game_count_funnel and
mean_opening_acpl, on small synthetic tracked-file stand-ins."""
from __future__ import annotations

import pandas as pd

from pipeline.analysis.descriptive_numbers import game_count_funnel, mean_opening_acpl


def test_game_count_funnel_sums_to_games_collected(tmp_path, monkeypatch):
    exclusions = pd.DataFrame({"reason": ["elo_below_floor", "zero_ply", "zero_ply"]})
    event_list = pd.DataFrame({"games_analyzed": [10, 20]})

    exclusions_path = tmp_path / "h1_pipeline_exclusions.parquet"
    event_list_path = tmp_path / "event_list.csv"
    exclusions.to_parquet(exclusions_path)
    event_list.to_csv(event_list_path, index=False)

    monkeypatch.setattr("pipeline.analysis.descriptive_numbers.RESULTS_DIR", tmp_path)

    rows = {r["quantity"]: r["value"] for r in game_count_funnel()}
    assert rows["games_excluded_before_any_test"] == 3
    assert rows["final_sample"] == 30
    assert rows["games_collected"] == 33


def test_mean_opening_acpl_by_corpus_and_format(tmp_path, monkeypatch):
    gf = pd.DataFrame({
        "format": ["classical", "classical", "classical", "classical", "rapid", "rapid"],
        "corpus": ["freestyle", "freestyle", "standard", "standard", "freestyle", "standard"],
        "opening_acpl": [10.0, 20.0, 2.0, 4.0, 30.0, 6.0],
    })
    path = tmp_path / "game_features.parquet"
    gf.to_parquet(path)
    monkeypatch.setattr("pipeline.analysis.descriptive_numbers.PROCESSED_DIR", tmp_path)

    rows = {r["quantity"]: r["value"] for r in mean_opening_acpl()}
    assert rows["mean_opening_acpl_freestyle_classical"] == 15.0
    assert rows["mean_opening_acpl_standard_classical"] == 3.0
    assert rows["mean_opening_acpl_freestyle_rapid"] == 30.0
    assert rows["mean_opening_acpl_standard_rapid"] == 6.0
