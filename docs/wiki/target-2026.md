# Target: the 2026 leaderboard

Recorded on 2026-12-02 from
[2026 competition specifics](../research/winners-2021-2026.md#2026-competition-specifics) and the
[leaderboard summary](../research/winners-2021-2026.md#leaderboard-summary).

## The 2026 numbers

Source: Kaggle API leaderboard download on 2026-12-02, 3,462 teams. Metric: Brier score on
played games, men's and women's in one file. Lower is better. A constant 0.5 scores 0.25.

| Measure | Brier |
| --- | --- |
| 1st (winning score) | **0.1097454** |
| 2nd | 0.1149886 |
| 3rd | 0.1160374 |
| 4th | 0.1172646 |
| 5th | 0.1174602 |
| 10th | 0.1192543 |
| Rank 35 (top 1%) | 0.12147 |
| Rank 346 (top-10% cut-off) | 0.12757 |
| Median of the top 10% | 0.12561 |
| Median of all teams | 0.14343 |

The winner beat 2nd by 0.0052. One known split by gender exists near the top: the rank-21 entry
scored 0.1203942 overall, 0.1416504 on men's games, and 0.0991382 on women's games.

## How to make a fair comparison

The research notes and the [no-leak policy](decisions/no-leak-policy.md) give these conditions:

1. Score the model only. Apply no manual overrides and no gambles. The 2021–2026 note says to "treat override gains as luck". See [Manual overrides and gambling](methods/manual-overrides-and-gambling.md).
2. Train only on data from before Selection Sunday 2026 (15 March 2026, DayNum 132). The snapshot rule keeps DayNum < 133.
3. Use external data only if it was published before Selection Sunday of the season it describes.
4. Compare against the spread of scores, not the winning score alone. One tournament of about 130 scored games carries much luck.

The 2021–2026 note names the top-10% band (0.1256 to 0.1276) as a realistic target for a
no-override model, and the winning score as a stretch target.

## Open question: First Four games

The 2026 evaluation page says that only games that are played count. The research notes do not
say whether Kaggle scored the First Four (play-in) games in 2026. The 2024 format did not score
play-in games, but 2024 used a different metric. As of commit `224dd5e` (2026-12-02), the harness
scored every game in the tournament results file, First Four included
([baseline](experiments/baseline.md)). Until someone resolves this question, a harness score for
2026 may cover a different game set from the leaderboard score.

### Update (2026-12-02)

The question is still open. The 2026 evaluation text says only that submissions are scored
by "the Brier score between the predicted probabilities and the actual game outcomes". It
does not name the First Four. `SampleSubmissionStage2.csv` holds every pair of teams:
66,430 men's rows (365 teams) and 65,703 women's rows (363 teams). Thus the file covers the
First Four pairs. Kaggle does not publish the solution file, so the data cannot show which
played games the solution holds.

As of `mccomark21/March-Machine-Learning-Mania@120a71e`, `backtest --exclude-first-four`
scores without First Four games. Results report both game sets.

## Gap to the winner (2026-12-02)

The baseline has no 2026 score. The 2026 data has no 2026 tournament results, so the
harness cannot compute the 2026 gap. The backtest gives a rough reference only:

| Measure | Brier | Gap to 0.1097454 |
| --- | --- | --- |
| Backtest mean 2016–2025, all games (`120a71e`) | 0.17459 | +0.06484 |
| Backtest mean 2016–2025, no First Four (`8ba4b32`) | 0.17129 | +0.06154 |

These gaps compare different seasons and different game weights. Kaggle scores men's and
women's games in one file, but the backtest mean averages the per-season scores. To get the
true 2026 gap, add the 2026 tournament results from a dated source and run
`backtest --holdout-season 2026`.

## Late submission scores (2026-12-02)

On 2026-12-02 `mmlm upload` sent three late submissions to
`march-machine-learning-mania-2026`. The standing approval in
[Kaggle uploads](decisions/kaggle-uploads.md) covers them. `mmlm submit` built each file at
commit `fe5574a`. Each model trained on backtest seasons 2015–2025 (2020 skipped). The 2026
features came from the pre-cutoff 2026 snapshot (DayNum < 133, rankings before DayNum 134).
No file has a manual override. The rows are in `experiments/kaggle_scores.csv`.

| Model | Private Brier | Gap to 1st (0.1097454) | Gap to 2nd (0.1149886) | Gap to 5th (0.1174602) | Gap to top-10% cut-off (0.12757) |
| --- | --- | --- | --- | --- | --- |
| `ratings_lr_full` | 0.1271270 | +0.0173816 | +0.0121384 | +0.0096668 | -0.0004430 |
| `margin_xgb_logistic` | 0.1297868 | +0.0200414 | +0.0147982 | +0.0123266 | +0.0022168 |
| baseline | 0.1373014 | +0.0275560 | +0.0223128 | +0.0198412 | +0.0097314 |

The gaps to 3rd (0.1160374) and 4th (0.1172646) are +0.0110896 and +0.0098624 for
`ratings_lr_full`.

- `ratings_lr_full` scored 0.00044 below the top-10% cut-off. Late submissions do not get a
  rank, so this is a comparison with the final table only.
- The order of the three models is the same as in the forward backtest (2016–2025).
- For each file, Kaggle showed the same public and private score. These three scores do
  not show why.

### First Four evidence (2026-12-02)

The three scores give no evidence about whether Kaggle scored the First Four games. Each
file predicts every pair, First Four pairs included, so the scores cannot separate the two
game sets. A probe could answer the question. For example, upload two copies of one file
that differ only in the First Four pairs. That costs submissions and is not done.

## Stored leaderboard CSVs

On 2026-12-02 the full leaderboard CSVs were stored at
`data/leaderboards/<competition-slug>/`. That folder is under `data/`, which `.gitignore`
excludes, so git does not track the files. The folder held one CSV for each of these slugs:

- `ncaam-march-mania-2021`, `ncaaw-march-mania-2021`
- `mens-march-mania-2022`, `womens-march-mania-2022`
- `march-machine-learning-mania-2023`, `march-machine-learning-mania-2024`,
  `march-machine-learning-mania-2025`, `march-machine-learning-mania-2026`
- `google-cloud-ncaa-march-madness-2020-division-1-mens-tournament` (0 teams, cancelled year)

See also [2026 winner](winners/2026.md) and [Strategy backlog](strategy-backlog.md).

## 2026-12-02: combo_v1 late submission

On 2026-12-02 the chief of staff uploaded `combo_v1` (built at `f9d01a2`; see
[combo-v1](experiments/combo-v1.md)). The forward-only backtest chose it before the upload,
with 2 variants tried and nested weights. Kaggle scored it 0.1263665, public and private.

| Model | 2026 private Brier | Gap to winner (0.1097454) |
| --- | --- | --- |
| combo_v1 | 0.1263665 | +0.0166211 |
| ratings_lr_full | 0.1271270 | +0.0173816 |

The backtest gain from ratings_lr_full to combo_v1 was 0.00215 (0.16778 to 0.16563). The
2026 gain was 0.00076. One season is a noisy check, so this does not show that the backtest
overstates the gain.

## 2026-12-02: the winner's model without manual moves

On 2026-12-02 the chief of staff uploaded `winner2026_model` (built at `63707ed`, see
[winner2026-model](experiments/winner2026-model.md)). It ports harry's model without the
injury deductions and without the edge sharpening. The upload was decided before the score was
known, to measure how much of the win came from the model. It was not a selection step.

| Model | Backtest 2016–2025 mean | 2026 private Brier |
| --- | --- | --- |
| winner2026_model (no manual moves) | 0.17450 | 0.1145202 |
| combo_v1 | 0.16563 | 0.1263665 |
| harry, actual entry | not known | 0.1097454 |

What this shows (chief of staff's reading, 2026-12-02):

1. The model alone accounts for most of the win. It would have placed about 2nd (2nd place
   scored 0.1149886). The manual moves added about 0.0048.
2. The backtest ranks the two models in the opposite order from 2026. On 2016–2025,
   winner2026_model is 0.0089 worse than combo_v1. On 2026 it is 0.0118 better. One season is
   a weak signal of model quality. A model that suits a low-upset year can do badly over ten
   years.
3. So "beat the 2026 winner" under the no-leak rule depends heavily on the 2026 draw. The
   backtest stays the selection tool, per [Kaggle uploads](decisions/kaggle-uploads.md).

Open question: why does this model suit 2026? The candidate causes are sharper probabilities,
the hand-set rating multipliers, or the AP flag. A per-season comparison of the two models'
backtest Briers and calibration could answer it without using 2026 for selection.
