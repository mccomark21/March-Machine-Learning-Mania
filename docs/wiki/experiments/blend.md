# Blend and combined margin model (2026-12-02)

All claims on this page are true at `8ff53f5` (2026-12-02).

## Code

- `margin_xgb_ratings_logistic`: the `margin_xgb_logistic` model plus two rating features,
  `margin_rating` and `massey_log_mean` (the mean log rank over nine Massey systems). The
  seed is already in the margin model. `massey_log_mean` has its own name, because
  `massey_aggregate` and `massey_ranks` both write a `massey_median` column.
- `BlendModel`: w * p(component 0) + (1 - w) * p(component 1). The fit chooses w on a
  grid of 0, 0.05, ..., 1. For each training season t after the first, both components
  train on the seasons before t and predict t. The w with the lowest Brier score over
  these predictions wins. So the weight for scored season S uses only seasons before S.
  With one training season (the 2016 fold), w is 0.5.
- The backtest fits one model per gender, so each gender gets its own weight. A weight
  shared by both genders was not tried.
- `fit_model` passes the season of each training row to a model that sets `uses_season`.
  The season is a fold label, not a feature. The inner folds call `check_train_seasons`.
- Models: `blend_ratings_lr_full_margin_xgb_logistic` and
  `blend_ratings_lr_full_margin_xgb_ratings_logistic`. Weight w is on `ratings_lr_full`.

## Result

One backtest row was logged, at `8ff53f5`, seasons 2016 to 2025 without 2020, all games:
`margin_xgb_ratings_logistic` mean 0.17108, men 0.19122, women 0.15094. Against
`margin_xgb_logistic` (0.17138, 0.19224, 0.15051), the rating features helped the men by
0.0010 and hurt the women by 0.0004. It is still worse than `ratings_lr_full` (0.16778).

The other five runs (no First Four for this model, and both blends) did not finish
inside the time budget on 2026-12-02. Three agents ran backtests at the same time, and multithreaded BLAS made the
ridge feature builders about 50 times slower (`adjusted_ratings`: 108 s against 2 s for
one men's season). Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and
`MKL_NUM_THREADS=1` before a backtest when other jobs run.

One weight run finished for the men's `blend_ratings_lr_full_margin_xgb_logistic`. The
weight on `ratings_lr_full` per scored season was:

| 2016 | 2017 | 2018 | 2019 | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 (default) | 0.75 | 0.95 | 0.9 | 0.9 | 0.75 | 0.75 | 0.6 | 0.6 |

The nested validation gives most of the weight to `ratings_lr_full`, but the weight on
the margin model grew in later folds. This is not a Brier score.

## Next step

Run the five missing backtests with the
thread settings above, and log the rows.
