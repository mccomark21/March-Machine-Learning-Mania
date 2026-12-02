# combo_v2: top-10 ideas on combo_v1, chosen by nested forward selection (2026-12-02)

All claims on this page are true at `1652558` (2026-12-02). The backtest rows are in
`experiments/results.csv`, logged at `1652558`. Source of the ideas:
[winners 2026 top 10](../../research/winners-2026-top10.md), section "What we can adopt".

## Result in one line

combo_v2 does not beat combo_v1. The nested selection keeps combo_v1 for the men in every
fold. For the women it picks the quality-win feature in 2 of 9 folds, and the mean women's
score gets worse by 0.0004.

## Code

- `quality_win_points` (`src/mmlm/features.py`). The 1st-place `opp_qlty_pts_won`
  feature. For each pre-cutoff win of season S, the winner gets 6 points for an opponent
  with seed 1–4 of S, 4 for another seeded opponent, and 0.25 for an unseeded opponent.
  The write-up also gives 2 points for an NIT or WBIT team. The snapshot does not hold
  `MSecondaryTourneyTeams`, so this tier is left out. Those teams get 0.25.
- `SymmetricIsotonic` and `forward_calibrated` (`src/mmlm/models.py`). An isotonic map from
  probability to probability, fit on both team orders, with bounds 0.001 and 0.999. For
  season t, the map is fit only on out-of-fold predictions of seasons before t.
- `ForwardSelect` (`src/mmlm/models.py`). For each training season t after the first, every
  candidate trains on the seasons before t and predicts t. The calibrated variant of each
  candidate uses `forward_calibrated` on these predictions (at least 2 earlier seasons, else
  no change). The (candidate, calibration) pair with the lowest Brier score over all
  out-of-fold rows wins. Ties go to combo_v1's model and to no calibration. No row of the
  scored season reaches this choice.
- `combo_v2`: a `GenderSplitModel` with one `ForwardSelect` per gender.
  - Men: `base` (combo_v1 men: the blend of `ratings_v2_sym` and
    `margin_xgb_ratings_logistic`) and `qw` (the same blend with `quality_win_points` in
    both components). Each with calibration none or isotonic.
  - Women: `base` (`womens_margin_cal`), `qw` (`womens_margin_cal` plus
    `quality_win_points`), and `blend_qw` (a nested blend of the `qw` logistic model and
    the margin XGBoost model with `quality_win_points`). Each with calibration none or
    isotonic.
- Idea 3 (logistic regression blended with XGBoost, 2nd and 3rd place) is already in
  combo_v1 for the men. combo_v2 adds it as a candidate for the women only.
- Tests: `tests/test_combo_v2.py`.

## Variants tried

- 10 (candidate, calibration) pairs inside the nested selection: 4 for the men, 6 for the
  women. Each ablation model has a subset of these pairs.
- 4 registered models: `combo_v2`, `combo_v2_no_qw`, `combo_v2_no_cal`,
  `combo_v2_no_wblend`. Each ran once with all games and once without the First Four.
  That is 8 logged runs. No other variant ran, and no setting changed after a run.

## Result

Forward-only backtest, seasons 2016 to 2025 without 2020.

| Model | Game set | Mean | Men | Women |
| --- | --- | --- | --- | --- |
| `combo_v1` (`f9d01a2`) | all | 0.16563 | 0.18856 | 0.14269 |
| `combo_v2` | all | 0.16582 | 0.18856 | 0.14307 |
| `combo_v2_no_qw` | all | 0.16563 | 0.18856 | 0.14269 |
| `combo_v2_no_cal` | all | 0.16582 | 0.18856 | 0.14307 |
| `combo_v2_no_wblend` | all | 0.16582 | 0.18856 | 0.14307 |
| `combo_v1` (`f9d01a2`) | no_first_four | 0.16273 | 0.18625 | 0.13921 |
| `combo_v2` | no_first_four | 0.16292 | 0.18625 | 0.13959 |
| `combo_v2_no_qw` | no_first_four | 0.16273 | 0.18625 | 0.13921 |
| `combo_v2_no_cal` | no_first_four | 0.16292 | 0.18625 | 0.13959 |
| `combo_v2_no_wblend` | no_first_four | 0.16292 | 0.18625 | 0.13959 |

Choices of `combo_v2` per scored season (all games). A diagnostic script, not committed,
refit each fold and printed `ForwardSelect.choice`:

- Men: (`base`, none) in all 9 folds and for the 2026 fit.
- Women: (`qw`, none) for 2019 and 2021. (`base`, none) in the other 7 folds and for the
  2026 fit.

## Ablation

- Quality-win points. With the idea removed (`combo_v2_no_qw`), the model equals combo_v1.
  With it, the selection picks it for the women in 2019 (Brier 0.13022 to 0.12561) and
  2021 (0.14339 to 0.15140). Net effect: women +0.0004 (worse). It never wins for the men.
- Isotonic calibration. The selection never picks it, for either gender. Removing it
  (`combo_v2_no_cal`) changes no score.
- Women's logistic + XGBoost blend. The selection never picks it. Removing it
  (`combo_v2_no_wblend`) changes no score.

## Decision

Keep combo_v1 as the best model. Do not upload combo_v2: for 2026 its nested choice is
combo_v1's model for both genders. The submission was not compared with
`combo_v1.csv` row by row.

## Submission

`uv run python -m mmlm submit --year 2026 --model combo_v2` wrote
`submissions/2026/combo_v2.csv` (trained on seasons up to 2025). `mmlm validate` passed.
The file is not committed and not uploaded.

2026-12-02: not uploaded, because it did not beat combo_v1 on the backtest.
