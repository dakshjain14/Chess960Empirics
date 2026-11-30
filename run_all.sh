#!/usr/bin/env bash
# run_all.sh — defines and runs the full pipeline, 57 steps, in order.
#
# Starts from an existing data/processed/Updated_engine_eval/ tree — it does
# NOT run Stockfish. If you don't have that tree yet, see pipeline/README.md's
# "Full rebuild from raw PGNs" section first (needs FIDE rating-list data
# and a Stockfish install — see root README.md's "Reproducing the results"
# section).
#
# Steps marked "[needs Updated_Time/]" or "[needs Updated_engine_eval/]" read
# that intermediate PGN tree directly; both are excluded from this repo (see
# root README.md's "Data availability" section) and must already exist on
# disk. Every other step reads only tracked Parquet/CSV files and needs
# nothing beyond what's in this repo plus this script's own earlier steps.
#
# --from-tracked: skips every step above that needs Updated_Time/ or
# Updated_engine_eval/, printing one line per skipped step saying what it
# needs, and runs everything else against the tracked Parquet files already
# committed in data/processed/ and data/results/. See pipeline/README.md's
# "Reproducing from tracked files only" section for which results this
# reproduces and which it can't.
#
# Stops at the first failure (set -e). Regenerates every Parquet file in
# data/processed/ and every result/figure in data/results/ that its mode
# allows.

set -e

FROM_TRACKED=0
if [ "$1" = "--from-tracked" ]; then
    FROM_TRACKED=1
fi

PY=.venv-pipeline/bin/python

skip() {
    echo "[run_all.sh --from-tracked] skipping $1 — needs $2"
}

# --- H1 path: per-move -> per-game -> banded -> hypothesis tests (1-5) ---
if [ "$FROM_TRACKED" = "1" ]; then
    skip "h1_stage1_extract_per_move" "data/processed/Updated_engine_eval/ (reads the engine-annotated PGN tree; per_move_data.parquet is tracked and used as-is)"
else
    $PY -m pipeline.analysis.h1_stage1_extract_per_move           # [needs Updated_engine_eval/] -> per_move_data.parquet
fi
$PY -m pipeline.analysis.h1_stage2_aggregate_game_features     # -> game_features.parquet
$PY -m pipeline.analysis.h1_stage3_band_gap                    # -> banded_h1_{corpus}_{format}.parquet
$PY -m pipeline.analysis.h1_stage4_hypothesis_tests             # -> h1a/h1b/c2/gradient results CSVs
PYTHONPATH=. $PY pipeline/analysis/h1_band_tests.py             # -> h1a/h1b_band_diff + _interaction, h1b_pooled_summary CSVs

# --- Opening-pace percentile (tracked-file-only: reads per_move_data.parquet
# and the banded_h1_*.parquet band assignments written just above) (6) ---
PYTHONPATH=. $PY -m pipeline.analysis.pace_percentile                      # -> pace_reference.csv, pace_percentiles.parquet, c7_pace_vs_standard_cohort{,_matched_tc}.csv

# --- Scalars path: per-corpus/format extraction, then C3, then volatility (7-14) ---
if [ "$FROM_TRACKED" = "1" ]; then
    skip "extract_scalars (freestyle/classical)" "data/processed/Updated_Time/ (freestyle_classical_scalars.parquet is tracked and used as-is)"
    skip "extract_scalars (freestyle/rapid)" "data/processed/Updated_Time/ (freestyle_rapid_scalars.parquet is tracked and used as-is)"
    skip "extract_scalars (standard/classical)" "data/processed/Updated_Time/ (standard_classical_scalars.parquet is tracked and used as-is)"
    skip "extract_scalars (standard/rapid)" "data/processed/Updated_Time/ (standard_rapid_scalars.parquet is tracked and used as-is)"
else
    $PY -m pipeline.run_pipeline --stage extract_scalars --corpus freestyle --format classical  # [needs Updated_Time/]
    $PY -m pipeline.run_pipeline --stage extract_scalars --corpus freestyle --format rapid       # [needs Updated_Time/]
    $PY -m pipeline.run_pipeline --stage extract_scalars --corpus standard --format classical    # [needs Updated_Time/]
    $PY -m pipeline.run_pipeline --stage extract_scalars --corpus standard --format rapid        # [needs Updated_Time/]
fi
PYTHONPATH=. $PY pipeline/analysis/c3_close_game_drawrate.py   # -> c3 close-game draw-rate results CSVs
PYTHONPATH=. $PY -m pipeline.analysis.c3_close_game_ame_by_structure  # -> c3_close_game_ame_by_structure.csv
PYTHONPATH=. $PY -m pipeline.analysis.round_robin_draw_rates    # -> round_robin_draw_rates.csv
PYTHONPATH=. $PY pipeline/analysis/volatility.py  # -> cpl100_opening_tracked.csv, outcome_volatility.csv (both read only tracked Parquet/CSV files)

# --- Claim 4 results: standalone scripts, not behind run_pipeline.py's CLI, but these
# produce the reported Claim 4 results, including the primary test (c5_upset_tests.py) (15-18) ---
PYTHONPATH=. $PY pipeline/analysis/c4_gap_restricted_bands.py  # -> c4_interaction_by_band_classical.csv
PYTHONPATH=. $PY pipeline/analysis/c5_bin_table.py              # -> c5_outcomes.csv
PYTHONPATH=. $PY pipeline/analysis/c4_elo_scale.py              # -> c4_codings.csv, c4_elo_scale.csv
PYTHONPATH=. $PY pipeline/analysis/c5_upset_tests.py            # -> c5_upset_tests.csv

# --- Robustness / matching / auxiliary analyses (19-24) ---
PYTHONPATH=. $PY pipeline/analysis/robustness.py                # -> loto_{h1a,c2,c4_interaction,gradient}.csv
PYTHONPATH=. $PY pipeline/analysis/loto_c4_expected_score.py    # -> loto_c4_expected_score.csv
PYTHONPATH=. $PY pipeline/analysis/matching.py                  # -> matching_{covariate_balance,ipw_h1a_shift,ipw_gradient}.csv
PYTHONPATH=. $PY pipeline/analysis/ply_by_ply.py                # -> ply_by_ply_{curve,summary}.csv
PYTHONPATH=. $PY pipeline/analysis/coverage_sensitivity.py      # -> h1b_coverage_by_corpus_format.csv, h1b_complete_case_sensitivity.csv
PYTHONPATH=. $PY pipeline/analysis/player_overlap.py            # FIDE IDs read from Updated_engine_eval/ if present, else falls
                                                                  # back to the tracked raw PGNs in data/games/ -> player_overlap_counts.csv,
                                                                  # player_paired_comparison_{classical,rapid,stats}.csv

# --- Supplementary paper outputs: appendix event list and a crossed-random-
# effects robustness check for C3/Claim 4, both reading only tracked/already-
# written files, plus the descriptive numbers quoted in prose with no
# other dedicated output file (25-27) ---
PYTHONPATH=. $PY -m pipeline.analysis.event_list                # -> event_list.csv
PYTHONPATH=. $PY -m pipeline.analysis.mixed_effects_check       # -> mixed_effects_check.csv
PYTHONPATH=. $PY -m pipeline.analysis.descriptive_numbers       # -> descriptive_numbers.csv

# --- Paper figures (28-29) ---
PYTHONPATH=. $PY figure_scripts/fig1_gradient.py                 # -> fig1_gradient.png
PYTHONPATH=. $PY figure_scripts/fig2_outcomes.py                 # -> fig2_outcomes.png

# --- Independent review checks (see data/results/review_checks/REPORT.md):
# robustness and internal-consistency diagnostics on top of the reported
# results, all reading only tracked files -- not part of the reported
# results themselves (30-40) ---
mkdir -p data/results/review_checks
PYTHONPATH=. $PY pipeline/review_checks/check1_sign.py                 # -> data/results/review_checks/check1_sign.csv
PYTHONPATH=. $PY pipeline/review_checks/check2_bands.py                # -> data/results/review_checks/check2_bands.csv
PYTHONPATH=. $PY pipeline/review_checks/check3_scale.py                # -> data/results/review_checks/check3{a,b,c}_*.csv
PYTHONPATH=. $PY pipeline/review_checks/check5_wild_cluster.py         # -> data/results/review_checks/check5_wild_cluster.csv
PYTHONPATH=. $PY pipeline/review_checks/check6_otr_length.py           # -> data/results/review_checks/check6{a,b,c}_*.csv
PYTHONPATH=. $PY pipeline/review_checks/check7_elite_subset.py         # -> data/results/review_checks/check7_elite_otb_subsets.csv
PYTHONPATH=. $PY pipeline/review_checks/check8_threshold_sensitivity.py # -> data/results/review_checks/check8_threshold_sensitivity.{csv,png}
PYTHONPATH=. $PY -m pipeline.review_checks.check10_clustering_gap      # -> data/results/review_checks/check10_clustering_gap.csv
PYTHONPATH=. $PY -m pipeline.review_checks.check11_player_fixed_effects # -> data/results/review_checks/check11_player_fixed_effects.csv
PYTHONPATH=. $PY -m pipeline.review_checks.check12_otb_opening          # -> data/results/review_checks/check12_otb_opening.csv
PYTHONPATH=. $PY -m pipeline.review_checks.check13_holm                 # -> data/results/review_checks/check13_holm.csv

# --- Tournament simulator: converts Claim 3/4's close-game effects into
# simulated round-robin events (see data/results/simulation/REPORT.md). The
# rapid primary model, its OTB/2500+ robustness checks, and the fit
# diagnostic are tracked-file-only; the classical secondary analysis needs
# the untracked FIDE classical monthly list (to re-rate a rapid event's
# field on the classical scale) (41-42) ---
mkdir -p data/results/simulation
if [ "$FROM_TRACKED" = "1" ]; then
    skip "tournament simulator's classical secondary analysis" "data/Rating_lists/FIDE_Rating_by_id_month/Classical/ (not redistributed; re-rates a rapid event's field on the classical scale) -- running the rapid primary model and its robustness checks instead"
    PYTHONPATH=. $PY -m pipeline.simulation.run_simulation --from-tracked  # -> data/results/simulation/{outcome_model_*,field_*_rapid,tournament_metrics_*}.csv
else
    PYTHONPATH=. $PY -m pipeline.simulation.run_simulation                # -> data/results/simulation/{outcome_model_*,field_*,tournament_metrics_*}.csv
fi
PYTHONPATH=. $PY -m pipeline.simulation.otb_diagnostic                    # -> data/results/simulation/otb_diagnostic.md, otb_fit_check.png

# --- Time-per-move pacing, named players, rating-band OTR/error grid,
# near-equals outcome mix, and the simulator's per-seed/draws-distribution
# extension. All read only tracked files (per_move_data.parquet,
# game_features.parquet, banded_h1_*.parquet, the manifests, scalars
# Parquet, and the FIDE-list-free rapid simulation path); the extension's
# classical time control is gated the same way run_simulation.py's own
# classical secondary is (43-52) ---
PYTHONPATH=. $PY -m pipeline.analysis.c9_time_per_move              # -> data/results/figures/c9_time_per_move.csv
PYTHONPATH=. $PY -m pipeline.analysis.named_players                 # -> data/results/figures/named_players.{csv,md}
PYTHONPATH=. $PY -m pipeline.analysis.band_metrics                  # -> data/results/figures/fig5_band_errors.csv
PYTHONPATH=. $PY -m pipeline.analysis.near_equals_outcome_mix       # -> data/results/figures/fig7_outcome_mix.csv
if [ "$FROM_TRACKED" = "1" ]; then
    PYTHONPATH=. $PY -m pipeline.simulation.seed_outcomes --from-tracked  # -> data/results/simulation/{seed_win_probabilities,draws_per_event_distribution}_*_rapid.csv
else
    PYTHONPATH=. $PY -m pipeline.simulation.seed_outcomes                 # -> data/results/simulation/{seed_win_probabilities,draws_per_event_distribution}_*_{rapid,classical}.csv
fi
PYTHONPATH=. $PY figure_scripts/fig4_time_crossing.py   # -> fig4_time_crossing.{png,pdf,csv}
PYTHONPATH=. $PY figure_scripts/fig5_band_errors.py     # -> fig5_band_errors.{png,pdf}
PYTHONPATH=. $PY figure_scripts/fig6_player_slopes.py   # -> fig6_player_slopes.{png,pdf,csv}
PYTHONPATH=. $PY figure_scripts/fig7_outcome_mix.py     # -> fig7_outcome_mix.{png,pdf}
PYTHONPATH=. $PY figure_scripts/fig9_sim_draws_hist.py  # -> fig9_sim_draws_hist.{png,pdf,csv}

# --- Illustrations: the starting-position board (no data) (53), and
# the result-variance figure (54) ---
PYTHONPATH=. $PY figure_scripts/fig_start_positions.py  # -> fig_start_positions.{png,pdf}
PYTHONPATH=. $PY figure_scripts/fig_volatility.py       # -> fig_volatility.{png,pdf} (reads outcome_volatility.csv)

# --- Final places in the simulated events, with the Weissenhaus 2025
# tie-break order, the rank-heatmap figure, and the robustness-grid table (55-57) ---
if [ "$FROM_TRACKED" = "1" ]; then
    PYTHONPATH=. $PY -m pipeline.simulation.rank_distribution --from-tracked  # -> data/results/simulation/rank_distribution_*_rapid.csv
else
    PYTHONPATH=. $PY -m pipeline.simulation.rank_distribution                 # -> data/results/simulation/rank_distribution_*_{rapid,classical}.csv
fi
PYTHONPATH=. $PY figure_scripts/fig_sim_rank_heatmap.py  # -> fig_sim_rank_heatmap.{png,pdf,csv}
PYTHONPATH=. $PY figure_scripts/fig_robustness_grid.py   # -> fig_robustness_grid.csv (reads the opening-claim gradient/OTR/LOTO/IPW/OTB-subset tables, the C3/C5 tables, and the review-check tables; no figure, just the table)
