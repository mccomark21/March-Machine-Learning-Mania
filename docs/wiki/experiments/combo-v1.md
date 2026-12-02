# combo_v1: per-gender routing with a symmetric men's blend (2026-12-02)

All claims on this page are true at `f9d01a2` (2026-12-02). The backtest rows are in
`experiments/results.csv`, logged at `f9d01a2` and committed in `9dc00a9`.

## Code

- `ratings_v2_sym` (row name `ratings_v2_sym_a01_poss`): the features of
  `ratings_v2_a01_poss` (seed, margin rating per 100 possessions with ridge alpha 0.1 and
  cap 40, Massey aggregate) in a `CalibratedLogistic`. All features are pair differences.
  The fit has no intercept and no centering, so p(B beats A) = 1 - p(A beats B). A test
  in `tests/test_combo.py` checks this.
- `blend_sym_margin_ratings`: a `BlendModel` of `ratings_v2_sym` and
  `margin_xgb_ratings_logistic`. Both components are symmetric, so the blend is symmetric.
- `combo_v1`: a `GenderSplitModel`. Men: `blend_sym_margin_ratings`. Women: the
  `womens_margin_cal` model (`CalibratedLogistic` on seed and margin rating).

## How the settings were chosen

No setting was chosen by its 2016–2025 backtest score.

1. The model structure was fixed before any run: the components, the routing, and the
   features came from earlier pages ([ratings v2](ratings-v2.md), [women](womens.md),
   [blend](blend.md)).
2. The blend weight w comes from nested forward selection. For scored season S, the fit
   uses only seasons before S. For each training season t, both components train on the
   seasons before t and predict t. The w on the grid 0, 0.05, ..., 1 with the lowest
   Brier score wins. The 2016 fold has one training season, so w is 0.5 there.
3. The C and the logit slope of each `CalibratedLogistic` come from 5-fold
   cross-validation over the training rows only (seasons before S). These folds are
   random, not forward-only, but they hold no row of season S.

Variants tried: two registered models, `ratings_v2_sym` and `combo_v1`. Each ran once on
all games and once without the First Four. No other variant ran.

## Result

Forward-only backtest, seasons 2016 to 2025 without 2020.

| Model | Game set | Mean | Men | Women |
| --- | --- | --- | --- | --- |
| `womens_margin_cal` (`6ad1348`) | all | 0.16642 | 0.19014 | 0.14269 |
| `blend_ratings_lr_full_margin_xgb_ratings_logistic` (`28583b5`) | all | 0.16727 | 0.18890 | 0.14564 |
| `ratings_v2_a01_poss` (`42a33c7`) | all | 0.16647 | 0.18960 | 0.14334 |
| `ratings_v2_sym_a01_poss` | all | 0.16555 | 0.18908 | 0.14203 |
| `combo_v1` | all | 0.16563 | **0.18856** | 0.14269 |
| `womens_margin_cal` (`6ad1348`) | no_first_four | 0.16354 | 0.18787 | 0.13921 |
| `ratings_v2_sym_a01_poss` | no_first_four | 0.16269 | 0.18680 | 0.13857 |
| `combo_v1` | no_first_four | 0.16273 | **0.18625** | 0.13921 |

- `combo_v1` beats the earlier best mean (0.16642) by 0.0008 and the earlier best men's
  score (0.18890) by 0.0003, with all games. The women's score equals that of
  `womens_margin_cal`, because it is the same model.
- The symmetric form alone helps. `ratings_v2_sym` beats `ratings_v2_a01_poss` by 0.0009
  on the mean, 0.0005 for the men and 0.0013 for the women.
- After the runs, `ratings_v2_sym` alone has a lower women's score (0.14203) than
  `womens_margin_cal` (0.14269). This is a post-hoc observation. To use it for the women
  without a selection bias, a nested choice between the two models must make the
  decision, not this table.

## Submission

`uv run python -m mmlm submit --year 2026 --model combo_v1` wrote
`submissions/2026/combo_v1.csv` (trained on seasons up to 2025). `mmlm validate` passed.
The file is not committed and not uploaded.
