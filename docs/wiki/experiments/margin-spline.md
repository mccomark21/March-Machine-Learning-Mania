# Margin regression plus a margin-to-probability map (2026-12-02)

This page records a port of the raddar-style method. See
[Margin regression plus spline](../methods/margin-regression-plus-spline.md).
All claims on this page are true at `mccomark21/March-Machine-Learning-Mania@de7f800`
(2026-12-02). The rows are in `experiments/results.csv` under the model names
`margin_xgb_*`.

## Model

- Team features from the pre-cutoff `SeasonSnapshot` of season S:
  - The baseline features: `seed`, `elo`, and `margin`.
  - `box_score_stats`: offensive and defensive efficiency, net efficiency, tempo, and
    the four factors for the team and for its opponents. The source is the regular-season
    box scores (`*RegularSeasonDetailedResults.csv`) with DayNum < 133.
  - `adjusted_ratings`: ridge fits on team, opponent, and home court. One fit uses the point
    margin (`adj_margin`). One fit uses points per 100 possessions (`adj_off`, `adj_def`,
    `adj_net`).
  - `massey_ranks` (men only): the last ordinal of each system with RankingDayNum < 134, the
    median over all systems, and the POM, SAG, MOR, and WLK ranks.
- Pair features: the value of the lower TeamID minus the value of the higher TeamID.
- An XGBoost regressor on the tournament point margin, squared-error objective, 300 trees,
  depth 3. The fit uses each game in both team orders. The prediction is the mean of both
  orders, so that a swap of the teams negates the margin.
- A map from predicted margin to probability. The map is fit on 5-fold out-of-fold margins
  of the training seasons only.
- One model per gender. Women have no Massey ordinals, so those features are NaN.

The snapshot got a new field, `regular_season_detailed`, with a leak test in
`tests/test_margin_model.py`. The harness gives the margin label to a model that sets
`uses_margin`. The margin is a label, like `y`, and is never a feature.

The plan was to use the scikit-learn `HistGradientBoostingRegressor`. Windows Application
Control blocked its DLL on this machine on 2026-12-02. The xgboost package loaded, so
`xgboost` is now a dependency. The model does not use raddar's Cauchy objective.

## Result

Forward-only backtest, seasons 2016 to 2025 without 2020, all at `de7f800`.

| Model | Game set | Mean | Men | Women |
| --- | --- | --- | --- | --- |
| baseline (`120a71e`) | all | 0.17459 | 0.19871 | 0.15047 |
| `margin_xgb_spline` | all | 0.17177 | 0.19277 | 0.15077 |
| `margin_xgb_spline_clip05` | all | 0.17185 | 0.19263 | 0.15107 |
| `margin_xgb_logistic` | all | **0.17138** | **0.19224** | 0.15051 |
| `margin_xgb_isotonic` | all | 0.17356 | 0.19383 | 0.15329 |
| baseline (`8ba4b32`) | no_first_four | 0.17129 | 0.19574 | 0.14684 |
| `margin_xgb_spline` | no_first_four | 0.16937 | 0.19060 | 0.14814 |
| `margin_xgb_spline_clip05` | no_first_four | 0.16945 | 0.19045 | 0.14845 |
| `margin_xgb_logistic` | no_first_four | **0.16895** | **0.19008** | 0.14783 |
| `margin_xgb_isotonic` | no_first_four | 0.17087 | 0.19097 | 0.15078 |

## What the result shows

- The best variant, `margin_xgb_logistic`, lowered the mean Brier by 0.0032 with all games.
  All of the gain came from the men's games: 0.19224 against 0.19871.
- For women, no variant beat the baseline. The logistic map tied it (0.15051 against
  0.15047). Without First Four games, every variant was worse than the baseline for women.
- A logistic map on the margin did better than a spline map. The isotonic map was the
  worst. With about 60 to 600 training games per fold, the extra freedom of the spline and
  the isotonic map did not help.
- Clipping the spline output to [0.05, 0.95] helped men by about 0.0001 and hurt women by
  about 0.0003. The net effect on the mean was 0.0001 worse. Clipping did not help.

## Not tried

The Cauchy or MAE objective, bagging over random seeds, a separate feature set per gender,
and a tuned XGBoost. A possible next step is to keep the baseline for women and this model
for men.

## 2026 late submission (2026-12-02)

The Kaggle private Brier score of `margin_xgb_logistic` on 2026 is 0.1297868. That is
+0.0200414 to the winner and +0.0022168 to the top-10% cut-off (0.12757). It is 0.00266
worse than `ratings_lr_full`. Built at `fe5574a`, trained on seasons <= 2025. See
[Target 2026](../target-2026.md#late-submission-scores-2026-12-02).
