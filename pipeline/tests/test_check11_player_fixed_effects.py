import pandas as pd

from pipeline.config import RESULTS_DIR
from pipeline.review_checks.check11_player_fixed_effects import (
    load_draw_sample,
    load_underdog_sample,
    main,
)


def test_sample_counts_match_the_paper():
    assert len(load_draw_sample("classical")) == 2237
    assert len(load_draw_sample("rapid")) == 2805
    assert len(load_underdog_sample("classical")) == 2228
    assert len(load_underdog_sample("rapid")) == 2783


def test_baseline_rapid_draw_matches_the_logit_ame():
    out = main()
    row = out[(out.format == "rapid") & (out.outcome == "draw") & (out.model == "baseline")].iloc[0]

    ame = pd.read_csv(RESULTS_DIR / "c3_close_game_ame.csv")
    logit_ame = ame[(ame.format == "rapid") & (ame.model == 1)].iloc[0].ame_pp

    assert abs(row.coef_pp - logit_ame) < 1.0
