# Figure scripts

Scripts that draw the project's figures. Each reads tracked files in `data/processed/` and `data/results/` and writes its PNG to `data/results/figures/`, overwriting the existing file. The CSVs behind each figure are the numbers to check; the scripts only draw them.

| Script | Description | Data | Output |
|---|---|---|---|
| `fig_start_positions.py` | standard vs. one Chess960 starting position (illustration) | none | `fig_start_positions.png` |
| `fig4_time_crossing.py` | time per move, moves 1–15 vs. 16+, players rated 2700+ | `c9_time_per_move.csv`, named-player CSV | `fig4_time_crossing.png` |
| `fig5_band_errors.py` | OTR and opening errors by rating band | `fig5_band_errors.csv` | `fig5_band_errors.png` |
| `fig6_player_slopes.py` | within-player opening ACPL, standard → Chess960 | `player_paired_comparison_{classical,rapid}.csv` | `fig6_player_slopes.png` |
| `fig1_gradient.py` | opening ACPL vs. rating, one fitted line per corpus | `rating_accuracy_gradient_results.csv`, `game_features.parquet` | `fig1_gradient.png` |
| `fig7_outcome_mix.py` | outcome mix among players at most 100 Elo apart | `fig7_outcome_mix.csv` | `fig7_outcome_mix.png` |
| `fig_volatility.py` | variance of the game result, standard vs. Chess960, by rating gap | `outcome_volatility.csv` | `fig_volatility.png` |
| `fig2_outcomes.py` | outcomes by rating-gap bin | `c5_outcomes.csv` | `fig2_outcomes.png` |
| `fig_robustness_grid.py` | table of robustness values: every check for the four claims | `h1b_pooled_summary.csv`, `player_paired_comparison_stats.csv`, `rating_accuracy_gradient_results.csv`, `loto_gradient.csv`, `matching_ipw_gradient.csv`, `c3_close_game_ame.csv`, `c3_close_game_loto_summary.csv`, `c5_upset_tests.csv`, `c3_close_game_ame_by_structure.csv`, `mixed_effects_check.csv`, `review_checks/check3a,3b,5,6c,7,8,10,11,12` | `fig_robustness_grid.csv` (no figure -- a table, not a plot) |
| `fig9_sim_draws_hist.py` | simulated draws per event | `draws_per_event_distribution_weissenhaus_rr_rapid.csv` | `fig9_sim_draws_hist.png` |
| `fig_sim_rank_heatmap.py` | change in each player's probability of each final place, Chess960 minus standard | `rank_distribution_weissenhaus_rr_rapid.csv` | `fig_sim_rank_heatmap.png` |

Colours: Chess960 is vermillion and standard chess blue everywhere (`CORPUS_COLORS`); game outcomes use dark grey (underdog win), light grey (draw) and purple (favorite win) everywhere (`OUTCOME_COLORS`), both in `pipeline/config.py`.

```bash
PYTHONPATH=. .venv-pipeline/bin/python figure_scripts/fig1_gradient.py
PYTHONPATH=. .venv-pipeline/bin/python figure_scripts/fig2_outcomes.py
```
