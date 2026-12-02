# March Machine Learning Mania 2026: how the top 10 built their submissions

Research date: 2026-12-02.

## Sources and how they were reached

The write-up pages on Kaggle need JavaScript, and `DiscussionApiService/ListTopics` returns
HTTP 403. The Kaggle search API (`kagglesdk` `SearchApiClient.list_entities`, document type
`TOPIC`, write-up type `COMPETITION_SOLUTION`) works with the normal API token. It returns the
full Markdown of each write-up. This research used that route for all write-ups below.

The Kaggle kernels API (`kernels_list`, `kernels_pull`) supplied the public notebooks of four
top-10 teams. Nobody executed these notebooks. This research only read them.

Scores and ranks come from the leaderboard CSV in
`data/leaderboards/march-machine-learning-mania-2026/`. A write-up is a first-hand source for
its own team. A claim about another team is second-hand and is marked "(unverified)".

| Rank | Team | Write-up (search API topic id) | Notebook |
| --- | --- | --- | --- |
| 1 | harry | [1st place](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/writeups/march-machine-learning-mania-2026-1st-place-solut) (689528) | `harrisonhoran/harry-march-mania-2026-notebook` |
| 2 | Brendan Carlin | [2nd place](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/writeups/2nd-place-solution-for-the-march-machine-learning) (689537) | none. Code: github.com/BrendanCarlin/march-mania-2026-2nd-place (not read) |
| 3 | Kevin E R MILLE | [3rd place](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/writeups/3rd-place-solution-march-machine-learning-mania) (689321) | none for this competition. Code: github.com/kevin1000/march-mania-2026-3rd-place (not read) |
| 4 | Yi Zhang (Xroxa) | [4th place](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/writeups/4th-place-solution-for-the-march-machine-learning) (691146) | none. Code: github.com/Xroxa/4th-Place-Solution-for-the-March-Machine-Learning-Mania-2026-Competition (not read) |
| 5 | alphawave9 | [5th place](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/writeups/march-machine-learning-mania-2026-5nd-place-solut) (690523) | `alphawave9/march-2026-sub` |
| 6 | seddik SsD | [6th place](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/writeups/6th-place-solution-march-machine-learning-mania-20) (689849) | `seddikbenkerrouche/6th-place-solution-march-machinelearningmania-2026` (pulled, not read in full) |
| 7 | abobus | [7th place](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/writeups/7th-place-solution) (689808) | `makarbaderko/abobus-solution-7th-place` (pulled, not read in full) |
| 8 | Phạm Quang Hữu Phước | [8th place](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/writeups/8th-place-march-machine-learning-mania-2026) (689961) | `huphcphmquang/8th-place-march-machine-learning-mania-2026` (pulled, not read in full) |
| 9 | Dan Falkenheim | none found | none (the user has no public kernels) |
| 10 | Cyrus | [10th place](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/writeups/march-mania-2026-10th-place-solution) (689044) | none |

The search API gave no URL slug for the 1st-place topic. The URL above is the one the user
supplied, and it may be cut off at the end.

## Rank 1: harry (harrisonhoran), Brier 0.1097454

Sources: the 1st-place write-up and the public notebook. The notebook loads pickled models
from the dataset `harrisonhoran/model-files-mania-26`. The author says that a rerun in the
Kaggle notebook did not reproduce his local numbers, so he uploaded the fitted models.

**Philosophy (author's words, summarized).** Trust the seed difference first. Then add what
the committee does not capture: a continuous rating, injuries, and matchup effects. Model men
and women separately. "Play the game to win": tune toward "finish in the money or bust".

**Base.** A blend of raddar's 2025 notebook (`raddar/vilnius-ncaa`) and Rob Mulla's 2023
tutorial.

**Data.**

- Kaggle detailed results, seeds, conferences, and secondary-tournament teams, seasons 2003 on.
- External: AP Poll week-6 ranks (men only) from the Kaggle dataset
  `nishaanamin/march-madness-data`.
- External, 2026 only: a RotoWire injury report (downloaded 2026-03-18) and EvanMiya player
  BPR ratings (entered by hand).
- Manual, 2026 only: the 2026 NIT and WBIT team lists, typed into the notebook.

**Features.** Each feature is a Team 1 minus Team 2 difference. The model uses 3 features for
men and 4 for women.

1. `seed_diff`.
2. `opp_qlty_pts_won_diff`. Each regular-season opponent earns points by tier: 6 for a seed of
   4 or better, 4 for any other seed, 2 for an NIT or WBIT team, 0.25 for other teams. The
   feature sums these points over wins only.
3. `harry_diff`, the difference of a custom rating. The rating is the 2%-trimmed season mean of
   net efficiency (points per 70 possessions, possessions = FGA − OR + TO + 0.475 × FTA, box
   scores scaled for overtime). It is multiplied by three MinMax-scaled factors: opponent
   quality, power-conference membership, and AP week-6 top-12 (men only). The author chose the
   scaler ranges by hand, for example men's power conference (1, 1.3) and women's (1, 1.1). He
   calls this "a way I could inject my own opinion into the model".
4. Women only: `avg_blk_diff`, the difference in average blocks.

**Injury adjustment (men, 2026 only).** For 16 players the notebook subtracts
0.7 × BPR × a status weight (Out For Season 1.0, Out 0.75, Game Time Decision 0.5) from the
team's 2026 net efficiency. Example: North Carolina, Caleb Wilson, deduction 6.27. The author
made no women's adjustment.

**Model.** `XGBRegressor` on the 0/1 win label with an RMSE objective. Settings: 4,000
trees, learning rate 0.003, early stopping after 100 rounds, `max_depth=2`. Men:
`min_child_weight=5`, `subsample=0.7`. Women: `min_child_weight=3`, `subsample=0.8`.
Validation is leave-one-season-out (GroupKFold by season), 2003–2025. The notebook loads 22
men's and 15 women's fold models and averages their predictions. Each fold model used the
held-out season for early stopping.

**Calibration.** One isotonic regression per gender, fit on the pooled out-of-fold
predictions, with bounds 0.001 and 0.999. The reported CV Brier score went from 0.1620 raw
to 0.1590 calibrated (men 0.1850 to 0.1822, women 0.1390 to 0.1357).

**Post-processing, a stated gamble.** The notebook applies
p^2.5 / (p^2.5 + (1 − p)^2.5) to every prediction at or below 0.03 or at or above 0.97. The
other predictions do not change. The author: "my gamble was that no outcome with a 1 in 33.33
chance (3/100) would happen ... This is a negative expected value play". He sharpened 28
first-round games. He hard-coded no team.

**What did not work, per the author.** Most other features, including rebound rate and free
throw rate. Weights on recent performance.

## Rank 2: Brendan Carlin, Brier 0.1149886

Source: the 2nd-place write-up.

- Kaggle data only. No external data.
- 35 Team 1 minus Team 2 features: season stats, efficiency per 100 possessions, Four Factors,
  shooting splits, per-game counts, an Elo difference, seeds (unseeded = 17), Massey ordinals
  (mean, median, and minimum rank over the last 14 days of the ranking table, men only, women
  default 200), opponent-win-percentage strength of schedule, and last-10-games win percentage.
- Elo: K = 20, home advantage 100, carry-over with 75% reversion to 1500, and a FiveThirtyEight
  margin-of-victory multiplier.
- Model: 0.6 × XGBoost classifier (300 trees, depth 4, rate 0.05) + 0.4 × logistic regression
  on standardized features. Men and women share one model.
- Clip to [0.02, 0.98]. Missing team profiles get 0.5.
- Validation: random 10-fold CV, not split by season. CV Brier of the blend: men 0.1925, women
  0.1480. Logistic regression alone scored better than XGBoost alone in CV.
- No manual override. The author calls 2026 "a historically low-upset tournament" and treats
  his score as partly luck.

## Rank 3: Kevin E R MILLE, Brier 0.1160374

Source: the 3rd-place write-up.

- Separate logistic regressions for men (25 features, C = 100, clip [0.03, 0.97]) and women
  (11 features, C = 0.15, clip [0.005, 0.995]). Pipeline: median imputer, standard scaler,
  logistic regression.
- Training seasons 2015–2025 only. Validation: GroupKFold by season. Final CV Brier: men
  0.112, women 0.135, combined 0.1235.
- Features: seed, win percentage, Four Factors from box scores, carry-over Elo (K = 32, home
  100, 75% carry-over, margin multiplier), Colley matrix rank, Simple Rating System, a GLM
  team-quality rating (raddar method), non-conference strength of schedule, and interaction
  terms such as seed × Massey rank. External: Barttorvik ratings (2015–2026), AP preseason
  rank, KenPom preseason change, coach performance above seed expectation, women's NET ranks.
- The largest single CV gain came from backward feature elimination (−0.007 Brier).
- Logistic regression beat XGBoost in his season-split CV (0.124 vs 0.157). Isotonic
  calibration, a logistic-regression + XGBoost blend, recency weights, and an MSE objective
  for XGBoost did not help.
- **Post-processing with 2026 market data.** For first-round games the final prediction is
  10% model + 90% market for men and 25% model + 75% market for women. The market value is
  60% Vegas no-vig moneyline + 40% ESPN BPI. For later rounds he blends 15–25% of a
  Bradley-Terry strength derived from ESPN BPI and Kalshi championship odds. Odds were scraped
  on 2026-03-15 and 2026-03-19.
- He reports that Michigan won the men's title, and that his 79% for Michigan in the final
  likely moved him from about 5th to 3rd.

## Rank 4: Yi Zhang (Xroxa), Brier 0.1172646

Source: the 4th-place write-up.

- Kaggle data only: detailed results, seeds, conferences, and men's Massey ordinals (last 30
  days, mean, minimum, and standard deviation of rank, women default 175).
- 20 difference features: scoring, efficiency (possessions with 0.44 × FTA), true shooting,
  rebound rate, seed (missing = 20), Elo (K = 20, home 100, 75% carry-over, log-margin K),
  conference mean Elo, and win rate after DayNum 100. Two interactions: Elo ratio and seed
  product.
- Symmetric augmentation: each game appears twice with negated features.
- Model: 0.65 × XGBoost + 0.35 × LightGBM classifiers. One pipeline for men and women.
  Validation: GroupKFold by season, 5 splits.
- Clip to [0.025, 0.975]. No override reported.

## Rank 5: alphawave9, Brier 0.1174602

Sources: the 5th-place write-up and the notebook `alphawave9/march-2026-sub`.

- Pure Elo. No other feature and no seeds. The prediction is the logistic Elo formula with
  width 1200 on each team's last regular-season rating.
- Elo settings: start 1200, no margin term. Men K = 125, regular-season weight 1.0, tournament
  weight 0.75. Women K = 190, regular-season weight 0.95, tournament weight 1.0. Ratings carry
  over across seasons without reversion. Base: `lennarthaupts/calculate-elo-ratings`.
- **Champion override, a stated gamble.** The notebook sets every prediction for Michigan
  (1276) and UCLA (3417) to 1 or 0. The author calls it "a high-risk, high-reward strategy"
  and cites FanDuel and DraftKings futures pages as sources.

## Rank 6: seddik SsD, Brier 0.1181190

Source: the 6th-place write-up. The notebook was pulled but not read in full.

- An ensemble of public notebooks and own variants: a feature pipeline (LightGBM, XGBoost,
  logistic regression) based on `dasdasdada/march-mania-2026-xgb-lgb-ensemble-19-features`,
  an Elo pipeline based on `lennarthaupts/calculate-elo-ratings`, and one other notebook.
- Forward-only validation (train on seasons before N, validate on N). Ensemble weights fit by
  SciPy on out-of-fold log loss.
- A seed-based prior blended in: `ALPHA × model + (1 − ALPHA) × seed_pred`, with 5–10% seed
  weight.
- He varied clip ranges, weights, and seed-blend strength as a "submission-level A/B
  testing framework". The write-up does not say how he chose the final variant.
- He reports that manual overrides and ESPN bracket data made his scores worse.

## Rank 7: abobus (ga5534, makarbaderko), Brier 0.1183689

Source: the 7th-place write-up. The notebook was pulled but not read in full.

- Base: the public notebook by asimandia and raddar (`asimandia/not-this-year-s-raddar-notebook`).
- XGBoost regressor on point differential (`reg:squarederror`, eta 0.0093, depth 4).
- 89 features: seed features (difference, sum, product), Elo difference and Elo probability,
  GLM team quality, possession-based efficiency, schedule-adjusted ratings, Pythagorean win
  percentage, "luck", and a blend
  `strength_blend = 0.45 × quality diff + 0.35 × Elo diff + 0.20 × adjusted net rating diff`.
- Box scores scaled to 40 minutes for overtime.
- Leave-one-season-out CV. Separate isotonic calibrators for men and women on out-of-fold
  margins, then light tail sharpening chosen on out-of-fold data. Clip at 0.01 and above.
  OOF Brier 0.16272.
- No manual override reported.

## Rank 8: Phạm Quang Hữu Phước, Brier 0.1184499

Source: the 8th-place write-up. The notebook was pulled but not read in full.

- Kaggle data only.
- 22 team features (20 box-score metrics, Elo with mean reversion and log-margin scaling, a
  Gaussian GLM quality score), turned into differences. Features with |correlation| < 0.05
  were dropped.
- XGBoost and LightGBM regressors on the 0/1 label, averaged. Separate models for men and
  women. Symmetric augmentation. RobustScaler.
- Sample weights: exp(−0.15 × (2026 − season)).
- GroupKFold by season. Clip to [0.02, 0.98]. No calibration and no override.
- He states that the 2026 data was cut at DayNum 118 and that 2026 seeds were removed. He also
  states 519,144 submission rows. Both statements disagree with the competition setup
  (132,133 rows), and this research did not resolve the difference.

## Rank 9: Dan Falkenheim, Brier 0.1192485

Nothing found. The search API returned no write-up, and the user has no public kernels or
datasets.

## Rank 10: Cyrus (jamalsaeedi), Brier 0.1192543

Source: the 10th-place write-up.

- XGBoost regression on point differential. Men and women in one dataset with a gender flag.
- Features: season box-score means, possession efficiency, eFG%, TS%, three-point and
  free-throw rates, rebound percentages, home, road, and recent splits, Elo difference, a
  Gaussian GLM quality score, and seed difference.
- Leave-one-season-out CV from 2003. Optuna tuned hyperparameters and selected features,
  with out-of-fold Brier as the objective.
- Six random seeds. Each seed has its own Optuna study, feature subset, and calibrator. The
  calibrator maps trimmed out-of-fold margins to win probability. The final prediction is the
  mean over seeds. This confirms the rank-21 author's claim about six seeds.
- No override reported.

## Other 2026 write-ups found (not read in full)

| Rank | Team or user | Brier | Note |
| --- | --- | --- | --- |
| 19 | jswanson | 0.12007 | Point-differential regression, 53 features, M+W in one model ([write-up](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/writeups/march-machine-learning-mania-2026-silver-medal-s)) |
| 21 | sqlrockstar | 0.1203942 | Already in [winners-2021-2026](winners-2021-2026.md#2026-combined-brier) |
| 28 | kostyaatarik | not stated | A fork of `asimandia/not-this-year-s-raddar-notebook` |
| under 50 | habedi | not stated | Pairwise differences, Elo, Massey, box scores, M+W together |
| 112 | michaelhabib | 0.1247 | "Simple beats complex". He chose not to edit UNC by hand after the Caleb Wilson injury |
| top 1% | kisameh | not stated | goto_conversion plus a UCLA women's override (body is only a notebook link) |
| 304 | gerardeltoro | 0.1271382 | Four Factors, interpretable model |

All teams above our best late-submission score (0.12637) that have a write-up are listed in
this file. This research did not search ranks 30–300 one by one.

## Patterns in the top 10

1. **Seed difference and an Elo or GLM team-strength rating appear in every model that has
   features.** Only the 5th-place entry used no seed.
2. **Most entries are small.** The winner used 3 men's and 4 women's features with depth-2
   trees. The 3rd-place author got his largest CV gain from feature removal.
3. **Most entries clip or calibrate.** Clip ranges run from [0.005, 0.995] to [0.03, 0.97].
   The 1st and 7th places used per-gender isotonic calibration.
4. **Three of the top 5 changed predictions with information or judgment that a model fit on
   history cannot reproduce.** 1st: 2026 injuries, hand-set rating weights, and edge
   sharpening. 3rd: 2026 betting and prediction-market odds. 5th: a champion override. 2nd and
   4th used Kaggle data and a plain model.
5. **The 2026 tournament may have favored sharp predictions.** The 2nd-place author calls it
   low-upset. The winner's sharpening gamble needed no game with a 3% underdog to win. This is
   an inference from the write-ups (unverified).

## What we can adopt under our no-leak, no-override rule

The rules: [no-leak policy](../wiki/decisions/no-leak-policy.md) and
[Kaggle uploads](../wiki/decisions/kaggle-uploads.md). A feature of season S may use only
information from before the first tournament game of S. No manual override. The
forward-only backtest (2016–2025) chooses every setting, and 2026 scores never do.

### Model-only ideas (adoptable, each must win the forward-only backtest)

| Idea | Seen in | Notes for our harness |
| --- | --- | --- |
| Opponent-quality points summed over wins (`opp_qlty_pts_won`) | 1st | Uses seeds of season S, which the policy allows. The NIT and WBIT tier needs `MSecondaryTourneyTeams` for S. Check that this file holds season S before the first tournament game. If it does not, drop that tier. |
| Very small feature set and shallow trees (depth 2, low learning rate) | 1st, 3rd | Test feature removal first. The 3rd-place author's biggest gain came from it. |
| Separate models for men and women | 1st, 3rd, 8th | Low cost to test. |
| Per-gender isotonic calibration on out-of-fold predictions | 1st, 7th | Fit the calibrator only on forward-only out-of-fold predictions from seasons before S. The winner's pooled leave-one-season-out fit would leak later seasons. |
| Logistic regression on difference features, alone or blended 40/60 with XGBoost | 2nd, 3rd | Logistic regression beat XGBoost in two authors' CV. |
| Elo with margin multiplier and 75% season carry-over | 2nd, 3rd, 4th, 8th | Fit only on games before the cutoff. |
| GLM team-quality rating (raddar) | 3rd, 7th, 8th, 10th | Fit per season on pre-cutoff games. |
| Colley matrix and Simple Rating System | 3rd | Pre-cutoff regular season only. |
| Massey ordinal composite (mean, median, minimum, std of rank) | 2nd, 3rd, 4th | Men only. Keep `RankingDayNum < 134`. The snapshot already enforces this. |
| Point-differential regression, then a calibrator to probability | 7th, 10th | Calibrate on forward-only out-of-fold margins. |
| Seed averaging (six seeds) | 10th | Reduces variance. No leak risk. |
| Seed-prior blend at 5–10% | 6th | Choose the weight by backtest. |
| Time-decay sample weights, exp(−0.15 × age) | 8th | Tune the rate by backtest. |
| Tail sharpening fit on out-of-fold data | 7th | Adoptable only when the backtest chooses the amount. This differs from the winner's fixed rule. |
| Probability clipping range | 2nd, 3rd, 4th, 8th | Choose the range by backtest, not by 2026 score. |
| Overtime scaling of box scores to 40 minutes | 1st, 7th | Pure data cleaning. |

### Ideas that need external data (adoptable only with a no-leak history)

- AP Poll week-6 top-12 flag (1st). This is pre-tournament information. It needs the external
  dataset for every backtest season, with a team-name mapping.
- Barttorvik, KenPom, EvanMiya ratings, and women's NET (3rd). These are adoptable only if the
  values for season S are snapshots from before its tournament. End-of-season values leak.

### Manual overrides and gambling (not adoptable)

- **Edge sharpening by a fixed rule (1st).** The author calls it a negative expected-value
  gamble. The rule did not come from a backtest.
- **Hand-set rating weights "to inject my own opinion" (1st).** The MinMax ranges are
  constants. A backtest could choose them, but the author chose them by opinion. Adopt the
  structure only with backtest-chosen weights.
- **2026 injury deductions (1st).** These apply to 2026 only, by hand, with no historical
  equivalent in training. This is a manual override.
- **Market blend at 75–90% weight (3rd).** Vegas, ESPN BPI, and Kalshi odds for 2026 only.
  The weights were not fit on history. Treat it as an override unless we hold the same odds
  for every backtest season.
- **Champion override (5th, and the top-1% kisameh entry).** Setting predictions to 0 or 1 is
  gambling.
- **Choosing among submission variants by score (6th, method unclear).** If the 2021–2025
  pre-tournament leaderboard chose the variant, the choice leaked known outcomes.

### Also note

- The winner's own validation leaks under our rule. His leave-one-season-out folds train on
  later seasons, and each fold stops early on its held-out season. His CV Brier (0.1590) is
  therefore optimistic and does not compare with our forward-only scores.
- The 2nd-place validation used random 10-fold CV. It is not comparable either.
