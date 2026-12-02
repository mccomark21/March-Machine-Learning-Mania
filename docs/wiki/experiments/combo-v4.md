# combo_v4: untested top-10 model-only ideas on combo_v1, chosen by nested selection (2026-12-02)

All claims on this page are true at `38a9049` (2026-12-02). The backtest rows are in
`experiments/results.csv`, logged at `38a9049`. Source of the ideas:
[winners 2026 top 10](../../research/winners-2026-top10.md), section "Model-only ideas".

## Result in one line

combo_v4 does not beat combo_v1. Mean Brier 0.16631 (men 0.18886, women 0.14377) against
combo_v1 0.16563 (men 0.18856, women 0.14269), with all games. Do not upload it.

## Code

- `src/mmlm/combo_v4.py`. New feature builders. Each uses only the pre-cutoff
  regular-season games of season S.
  - `glm_quality`: raddar's team quality. A Gaussian GLM (least squares) of point margin
    on team and opponent effects and a home term. No cap, ridge 1e-3.
  - `colley_rating`: the Colley matrix rating. It uses wins and losses only.
  - `srs_rating`: the Simple Rating System, solved as least squares of margin with no
    home term.
  - `margin_rating_ot`: `margin_rating` with each margin scaled by 40 / (40 + 5 × NumOT)
    before the 30-point cap.
  - `NestedSymLogistic`: a symmetric `CalibratedLogistic` with two nested choices. The
    inner score is the mean Brier score over the last 3 training seasons t, with a quick
    symmetric logistic fit (C = 1) on the seasons before t only.
    1. It chooses the time-decay rate r in (0, 0.1, 0.2). The sample weight is
       exp(−r × age), age = scored season − row season.
    2. It removes feature groups (one group per builder) by backward elimination. A step
       removes the group whose removal gives the lowest inner score, if that score is
       lower than the score before the step.
- `src/mmlm/models.py`.
  - `SeedAvgMarginModel`: the margin XGBoost model, averaged over 5 random seeds.
  - `combo_v4_variant`: a `GenderSplitModel` with one `ForwardSelect` per gender and the
    calibration "none" only. Candidates:
    - Men: `base` (combo_v1 men's blend) and `v4` (a nested blend of a
      `NestedSymLogistic` on seed, `a01_poss` margin rating, Massey aggregate, and the new
      ratings, and a `SeedAvgMarginModel` on the combo_v1 XGBoost features plus the new
      ratings, with `margin_rating_ot` in place of `margin_rating`).
    - Women: `base` (`womens_margin_cal`) and `v4` (a `NestedSymLogistic` on seed,
      `margin_rating_ot`, and the new ratings).
  - `combo_v4_no_<idea>` removes one idea from the `v4` candidates. The ideas are `glm`,
    `colley_srs`, `ot`, `decay`, `seedavg`, `bfe`.
- `src/mmlm/womens.py`: `CalibratedLogistic.fit` takes an optional `sample_weight`. With
  no weight the fit is the same as before.
- `BlendModel` now passes the season labels to a component that has `uses_season`. Earlier
  components do not have it, so their fits do not change.
- Tests: `tests/test_combo_v4.py`.

Notes on scope:

- Overtime scaling. The box-score features in `box_score_stats` are rates per possession
  or per minute, so overtime does not change them. The idea therefore applies to the
  margin rating only. The men's `a01_poss` rating is per possession, so the idea does not
  change it.
- Time decay and backward elimination apply to the logistic components only. A nested
  search over the XGBoost component would cost too much run time.
- Seed averaging applies to the men only. The women's `v4` candidate has no XGBoost
  component.

## Variants tried

- 4 candidates inside the nested selection (2 per gender). Inside each `v4` candidate:
  3 decay rates and the elimination path.
- 7 registered models: `combo_v4` and the 6 `combo_v4_no_<idea>` ablations. Each ran
  once with all games and once without the First Four. That is 14 logged runs. No other
  variant ran, and no setting changed after a run.

## Result

Forward-only backtest, seasons 2016 to 2025 without 2020.

| Model | Game set | Mean | Men | Women |
| --- | --- | --- | --- | --- |
| `combo_v1` (`f9d01a2`) | all | 0.16563 | 0.18856 | 0.14269 |
| `combo_v4` | all | 0.16631 | 0.18886 | 0.14377 |
| `combo_v4_no_glm` | all | 0.16654 | 0.18874 | 0.14433 |
| `combo_v4_no_colley_srs` | all | 0.16695 | 0.18906 | 0.14484 |
| `combo_v4_no_ot` | all | 0.16632 | 0.18887 | 0.14377 |
| `combo_v4_no_decay` | all | 0.16658 | 0.18856 | 0.14459 |
| `combo_v4_no_seedavg` | all | 0.16629 | 0.18881 | 0.14377 |
| `combo_v4_no_bfe` | all | 0.16549 | 0.18892 | 0.14205 |
| `combo_v1` (`f9d01a2`) | no_first_four | 0.16273 | 0.18625 | 0.13921 |
| `combo_v4` | no_first_four | 0.16337 | 0.18661 | 0.14014 |
| `combo_v4_no_glm` | no_first_four | 0.16352 | 0.18636 | 0.14068 |
| `combo_v4_no_colley_srs` | no_first_four | 0.16412 | 0.18685 | 0.14138 |
| `combo_v4_no_ot` | no_first_four | 0.16338 | 0.18662 | 0.14015 |
| `combo_v4_no_decay` | no_first_four | 0.16369 | 0.18625 | 0.14113 |
| `combo_v4_no_seedavg` | no_first_four | 0.16332 | 0.18650 | 0.14014 |
| `combo_v4_no_bfe` | no_first_four | 0.16266 | 0.18658 | 0.13874 |

Choices of `combo_v4` per scored season (all games). A diagnostic script, not committed,
refit each fold and printed `ForwardSelect.choice`:

- Men: `base` in every fold except 2023. In 2023 the selection picked `v4` (decay rate
  0.2, kept groups seed, Massey aggregate, and SRS, blend weight 0.65). The 2023 men's
  score went from 0.21117 to 0.21383.
- Women: the diagnostic did not finish in the time budget. The per-season scores of
  `combo_v4` equal those of combo_v1 in 2016, 2019, and 2025, and differ in the other 6
  folds. So the selection likely picked `v4` in those 6 folds. It helped in 2017, 2021,
  and 2023 (2021: 0.14339 to 0.13443) and hurt in 2018, 2022, and 2024 (2024: 0.11813 to
  0.12587).

## Ablation

The ablation removes one idea from the `v4` candidates. A lower score without the idea
means that the idea hurt. Deltas are for all games, against `combo_v4`.

- GLM quality rating: without it, mean +0.0002 (women +0.0006, men −0.0001). It helped a
  little.
- Colley and SRS: without them, mean +0.0006 (women +0.0011, men +0.0002). It helped the
  most of the six ideas, relative to `combo_v4`.
- Overtime scaling: without it, no change (+0.00001).
- Time decay: without it, mean +0.0003. The men's score equals combo_v1 (0.18856), so the
  2023 `v4` pick comes from the decay option. The women get worse by 0.0008.
- Seed averaging: without it, mean −0.00002 (men −0.00005). No measurable effect.
- Backward elimination: without it, mean −0.0008 (women −0.0017, men +0.0001). It hurt.
  The 3rd-place gain did not transfer. With an inner loop of 3 seasons (about 200 games
  per gender), the elimination likely fits noise.

`combo_v4_no_bfe` has a lower mean (0.16549) than combo_v1 (0.16563). Its women's score
(0.14205) is lower than combo_v1's (0.14269), and its men's score is higher. This is a
post-hoc observation from an ablation table. It is not a nested choice, so it does not
count as a win. A new model with this setting would need its own pre-registered run.

## Decision

Keep combo_v1 as the best model. Do not upload combo_v4.

## Submission

`uv run python -m mmlm submit --year 2026 --model combo_v4` wrote
`submissions/2026/combo_v4.csv` (trained on seasons up to 2025). `mmlm validate` passed.
The file is not committed and not uploaded.

2026-12-02: not uploaded, because it did not beat combo_v1 on the backtest.
