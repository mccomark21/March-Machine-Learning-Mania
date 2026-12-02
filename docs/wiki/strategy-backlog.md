# Strategy backlog

Written on 2026-12-02. The rank order is the judgment of the agent that wrote this page. It is
not a measured result. The patterns come from the research notes
[2014–2019](../research/winners-2014-2019.md#patterns-across-20142019) and
[2021–2026](../research/winners-2021-2026.md#patterns-across-20212026).

Each experiment runs against the no-leak harness and is scored without overrides. See
[Target 2026](target-2026.md) for the comparison rules.

## Ranked experiments

1. **Port the raddar margin pipeline.** Train XGBoost on point margin with a Cauchy objective and an MAE metric. Map margin to probability with a spline GAM on out-of-fold predictions. Reason: this public pipeline won or was the base of winners in 2018 women's, 2019 men's, 2022 men's, 2023, and 2025 (some unverified). [Method](methods/margin-regression-plus-spline.md).
2. **Add opponent-adjusted efficiency features.** Compute possession-based offensive and defensive efficiency from the pre-cutoff box scores. Reason: these features appear in almost every documented top entry from 2014 to 2019. [Method](methods/efficiency-ratings.md).
3. **Compare calibration maps.** Test a spline GAM, isotonic regression, and clipping on the same model output, scored by Brier. [Method](methods/calibration.md).
4. **Tune and score men's and women's separately.** Report Brier per gender as well as combined. Reason: women's games scored much lower in 2021, 2022, and for the 2026 rank-21 entry, and override rules transferred badly between genders. [Method](methods/womens-vs-mens.md).
5. **Add Massey ordinals for men.** First confirm whether the snapshot keeps the RankingDayNum 133 rows. Reason: one 2019 top-5 entry used them, but raddar said they hurt his 2018 men's result. [Method](methods/efficiency-ratings.md#massey-ordinals).
6. **Improve the Elo feature.** Try a margin-adjusted Elo, as the 2026 rank-21 entry used. [Method](methods/elo.md).
7. **Average random seeds and blend models.** Average several seeds per model, then test a small blend. [Method](methods/model-blending-and-seed-averaging.md).
8. **Keep a simple linear control.** Fit a logistic regression on efficiency features only, and keep it as a reference score. [Method](methods/simple-linear-models.md).
9. **Add external ratings or market odds.** Only with a source that dates each value before Selection Sunday. Reason: top teams from 2022 to 2025 used them (unverified), but the no-leak rule needs dated history. [Odds](methods/external-odds.md), [ratings](methods/efficiency-ratings.md#other-published-ratings).

## 2026-12-02: what round 2 learned

These results come from the forward-only backtest, seasons 2016 to 2025 without 2020.
See [ratings v2](experiments/ratings-v2.md), [blend](experiments/blend.md), and
[combo_v1](experiments/combo-v1.md) (`f9d01a2`).

- **Symmetry helps.** A logistic regression on difference features with no intercept
  makes p(B beats A) = 1 - p(A beats B). It lowered the mean Brier of `ratings_v2_a01_poss`
  from 0.16647 to 0.16555.
- **A smaller ridge alpha helps.** Alpha 0.1 on the margin rating was the best single
  change. Alpha 0.01 was about the same.
- **Per-possession margins help a little**, with alpha 0.1 (`ratings_v2_a01_poss`).
- **A blend helps the men.** A nested forward-only blend with the XGBoost margin model
  lowered the men's score each time it was tried (0.18856 in `combo_v1`). It did not help
  the women in the earlier blend runs.
- **No help:** recency weights (half-life 30 or 60 days) and separate offense and defense
  ratings did not lower the score.
- **Open question:** `ratings_v2_sym` alone scored the women at 0.14203, against 0.14269
  for `womens_margin_cal`. Test a nested choice between them before the next upload.

## Outside the harness score

These change the submission, not the model. A model-only backtest cannot measure them. Decide
them separately, before each upload:

- [Manual overrides and gambling](methods/manual-overrides-and-gambling.md)
- [Two-entry hedging](methods/two-entry-hedging.md) (2026 allowed only one final submission)
- [Rank optimization](methods/rank-optimization.md)

The harness already split by season as of commit `224dd5e` (2026-12-02). See
[Season-split validation](methods/season-split-validation.md).
