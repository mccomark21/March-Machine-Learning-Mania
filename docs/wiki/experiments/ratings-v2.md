# Ratings v2: tuned margin rating

## Model (2026-12-02)

As of `42a33c7` (2026-12-02), `src/mmlm/ratings.py` holds `margin_rating_v2`. It
extends the v1 margin rating of [Rating features](ratings.md) with these settings
(`MarginParams`):

- `alpha`: ridge strength on the team ratings. v1 used 1.0.
- `cap`: the largest margin that one game counts with. v1 used 30 points.
- `half_life`: recency weight. A game gets weight 0.5 ** ((cutoff - DayNum) / half_life).
- `per_poss`: margin per 100 possessions from the box scores of season S.
  Possessions = FGA - OR + TO + 0.475 * FTA, the mean of the two teams.
- `split`: separate offense and defense ratings, fit on points scored.

The home term stays in every variant. It has almost no shrinkage, as in v1.

Each `ratings_v2_<key>` model is a logistic regression (C = 1.0) on seed, one margin
variant, and the Massey aggregate. It has no Elo, because the v1 ablation showed that Elo
adds nothing. The variants are in `mmlm.models.MARGIN_VARIANTS`. Every feature comes from
the `SeasonSnapshot` of season S.

`ratings_v2_nested` picks the margin variant and C (0.1, 1, 10) per fold. It scores each
pair by a forward-only inner loop over the last four training seasons. To do this, the
harness now passes the season of each training row to a model with `uses_season = True`.
A test checks that no row of the scored season reaches the fit.

## Result (2026-12-02)

Forward-only backtest on the 2026 Kaggle data, seasons 2016 to 2025 without 2020. The
code was at `42a33c7`. The first-round variants (one change each) ran with `--no-log`.
The second-round rows are in `experiments/results.csv` with `git_commit` `42a33c7`.
No 2026 score affected any choice.

First round, all games, one change from v1 (`base` = `ratings_lr_no_elo`):

| Variant | Change | Mean | Men | Women |
| --- | --- | --- | --- | --- |
| `base` | none | 0.16740 | 0.19022 | 0.14458 |
| `a01` | alpha 0.1 | 0.16663 | 0.18989 | 0.14336 |
| `a5` | alpha 5 | 0.16931 | 0.19191 | 0.14671 |
| `a20` | alpha 20 | 0.17068 | 0.19304 | 0.14832 |
| `cap15` | cap 15 | 0.16936 | 0.19238 | 0.14634 |
| `cap20` | cap 20 | 0.16845 | 0.19142 | 0.14549 |
| `nocap` | cap 1000 | 0.16771 | 0.19066 | 0.14476 |
| `hl30` | half-life 30 days | 0.17055 | 0.19271 | 0.14838 |
| `hl60` | half-life 60 days | 0.16874 | 0.19166 | 0.14582 |
| `poss` | per 100 possessions, cap 40 | 0.16730 | 0.18998 | 0.14462 |
| `od` | offense and defense | 0.16752 | 0.19057 | 0.14448 |

Second round, logged rows:

| Model | Mean | Men | Women | Mean, no FF | Men, no FF | Women, no FF |
| --- | --- | --- | --- | --- | --- | --- |
| `ratings_v2_a01` | 0.16663 | 0.18989 | 0.14336 | 0.16360 | 0.18740 | 0.13980 |
| `ratings_v2_a001` | 0.16653 | 0.18987 | 0.14318 | 0.16348 | 0.18736 | 0.13961 |
| `ratings_v2_a01_poss` | 0.16647 | 0.18960 | 0.14334 | 0.16355 | 0.18716 | 0.13993 |
| `ratings_v2_a01_nocap` | 0.16716 | 0.19047 | 0.14386 | 0.16409 | 0.18784 | 0.14034 |
| `ratings_v2_nested` | 0.16812 | 0.19102 | 0.14523 | 0.16515 | 0.18820 | 0.14210 |

The two `ratings_v2_nested` rows have `git_commit` `42a33c7-dirty`. The only tracked
change at that time was the draft of this page and of `index.md`. The code was at
`42a33c7` for every run.

## Findings (2026-12-02)

- Less ridge shrinkage is the only change that clearly helps. Alpha 0.1 improves the mean
  by 0.0008 over v1. Alpha 0.01 adds 0.0001 more. Larger alpha is worse.
- The best mean (all games) is `ratings_v2_a01_poss`, 0.16647: 0.00131 better than
  `ratings_lr_full` and 0.00093 better than `ratings_lr_no_elo`. The gap to
  `ratings_v2_a001` is 0.00006. That gap is likely noise over 18 gender-seasons.
- Recency weights make the rating worse. A half-life of 30 days costs 0.0032.
- A smaller cap makes the rating worse. No cap is a little worse than cap 30.
- Per-possession margins help a little (0.0001 at alpha 1, 0.0002 at alpha 0.1).
- Separate offense and defense ratings do not help.
- The selection uses the 2016–2025 backtest. Fifteen variants were compared on it, so
  the best score is optimistic by an unknown amount. `ratings_v2_nested` makes its
  choice inside the training seasons, so its score has no such bias.
- `ratings_v2_nested` scores 0.16812, worse than every fixed alpha-0.1 variant and worse
  than `ratings_lr_full`. Four inner seasons of about 60 games each are likely too few to
  choose among 14 variants and 3 values of C. The fixed choice of alpha 0.1 is the
  better result.
- The logistic regression on the rating already fits a slope. A separate calibration
  slope was not tested.
