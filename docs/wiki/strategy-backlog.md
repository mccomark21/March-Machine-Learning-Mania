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

## 2026-12-02: re-ranked after the 2026 top-10 research

Source: the research note [2026 top 10](../research/winners-2026-top10.md#what-we-can-adopt-under-our-no-leak-no-override-rule)
(`2bfbb98`). This entry supersedes the rank order of [Ranked experiments](#ranked-experiments)
above. That list stays as the record of the first ranking. The new order is the judgment of
the agent that wrote this entry. It is not a measured result. Every item must win the
forward-only backtest (2016–2025) before an upload.

### Model-only ideas, re-ranked

1. **Cut features, then test shallow trees.** Run backward feature elimination on the current
   logistic regression. Then test XGBoost at depth 2 with a low learning rate. Reason: the
   winner used 3 men's and 4 women's features. The 3rd-place author got his largest CV gain
   (−0.007 Brier) from feature removal.
   [Simple linear models](methods/simple-linear-models.md).
2. **Add quality-win points.** Reason: one of the winner's 3 men's features. First confirm
   that `MSecondaryTourneyTeams` holds season S before its first tournament game.
   [Quality-win points](methods/quality-win-points.md).
3. **Per-gender isotonic calibration on forward-only out-of-fold predictions.** Compare it
   with the current maps and with clipping. Reason: 1st and 7th used it. The 3rd-place author
   reports no gain on a logistic regression. [Calibration](methods/calibration.md). This
   replaces old item 3.
4. **Keep and extend the logistic regression blend.** Test 0.4 logistic regression + 0.6
   XGBoost. Reason: logistic regression beat XGBoost in the CV of 2nd and 3rd. Round 2 already
   found that a nested blend helps the men.
   [Model blending](methods/model-blending-and-seed-averaging.md).
5. **Add a GLM team-quality rating (raddar method).** Fit it per season on pre-cutoff games.
   Reason: 3rd, 7th, 8th, and 10th used it.
   [Margin regression plus spline](methods/margin-regression-plus-spline.md).
6. **Tail sharpening chosen by the backtest.** Reason: 7th fit light sharpening on
   out-of-fold data. This is not the winner's fixed rule. [Calibration](methods/calibration.md).
7. **Elo with a margin multiplier and 75% carry-over.** Reason: 2nd, 3rd, 4th, and 8th used
   it. This refines old item 6. [Elo](methods/elo.md).
8. **Average six random seeds.** Reason: the 10th-place write-up confirms six seeds. No leak
   risk. [Model blending](methods/model-blending-and-seed-averaging.md).
9. **Small ideas, each one backtest run.** A 5–10% seed-prior blend (6th). Time-decay weights
   exp(−0.15 × age) (8th). Colley and Simple Rating System (3rd). Overtime scaling of box
   scores to 40 minutes (1st, 7th). A clip range chosen by the backtest (2nd, 3rd, 4th, 8th).
10. **External ratings with a no-leak history.** AP Poll week-6 top-12 (1st). Barttorvik,
    KenPom, EvanMiya, and women's NET (3rd). Only with pre-tournament snapshots for every
    backtest season. End-of-season values leak. This keeps old item 9 at the bottom.
    [Efficiency ratings](methods/efficiency-ratings.md#other-published-ratings).

The old items keep their text above. For the round 1 and round 2 results, see the
experiment pages in the [index](index.md#experiments).

### Overrides, excluded

The [Kaggle uploads](decisions/kaggle-uploads.md) decision excludes manual overrides. These
ideas from the 2026 top 10 do not enter the backlog:

- Edge sharpening by a fixed rule (1st). The author calls it negative expected value.
- Hand-set rating weights (1st). The structure may return only with weights that the
  backtest chooses.
- 2026 injury deductions (1st). See [injury adjustments](methods/injury-adjustments.md).
- A 75–90% blend of 2026 market odds (3rd). See [external odds](methods/external-odds.md).
- Champion overrides (5th, and kisameh in the top 1%).
- Choosing among submission variants by score (6th, method unclear).

See [manual overrides and gambling](methods/manual-overrides-and-gambling.md).

## 2026-12-02: Plateau on Kaggle-only data

Rounds 2 to 5 tried these models on the forward-only backtest (2016–2025):

- [combo_v2](experiments/combo-v2.md) added quality-win points, isotonic calibration, and
  the women's blend.
- [combo_v3](experiments/combo-v3.md) blended combo_v1 with the winner-style model
  ([winner2026_model](experiments/winner2026-model.md)).
- [combo_v4](experiments/combo-v4.md) added a GLM rating, Colley and SRS ratings, time decay,
  overtime scaling, seed averaging, and backward elimination.

None of them beat [combo_v1](experiments/combo-v1.md) (backtest mean Brier 0.16563) under
nested selection.

The ablations gave small positive signals. Each number is the Brier gain that the idea
gave inside combo_v4:

- Colley and SRS: +0.0006.
- Time decay: +0.0003.
- GLM rating: +0.0002.
- `combo_v4_no_bfe` scored 0.16549. This result is post-hoc.

Two levers remain:

1. External data dated before the deadline. See the
   [two-track proposal](decisions/two-track-proposal.md).
2. A variance strategy for the submission.

Experiment pages: [baseline](experiments/baseline.md), [ratings](experiments/ratings.md),
[margin spline](experiments/margin-spline.md), [women's models](experiments/womens.md),
[ratings v2](experiments/ratings-v2.md), [blend](experiments/blend.md),
[combo_v1](experiments/combo-v1.md), [winner2026_model](experiments/winner2026-model.md),
[style by season](experiments/style-by-season.md), [combo_v2](experiments/combo-v2.md),
[combo_v3](experiments/combo-v3.md), [combo_v4](experiments/combo-v4.md).

## Outside the harness score

These change the submission, not the model. A model-only backtest cannot measure them. Decide
them separately, before each upload:

- [Manual overrides and gambling](methods/manual-overrides-and-gambling.md)
- [Two-entry hedging](methods/two-entry-hedging.md) (2026 allowed only one final submission)
- [Rank optimization](methods/rank-optimization.md)

The harness already split by season as of commit `224dd5e` (2026-12-02). See
[Season-split validation](methods/season-split-validation.md).
