# Rating features with logistic regression

## Model (2026-12-02)

As of `cf3d7db` (2026-12-02), `src/mmlm/ratings.py` held three rating feature groups.
`src/mmlm/models.py` combined them with the seed number in a logistic regression
(standard scaler, C = 1.0, one model per gender). Every feature comes from the
`SeasonSnapshot` of season S.

1. `elo_c`: Elo that carries over across seasons.
   - It runs over the complete earlier seasons in the snapshot, regular season and
     tournament, then over the pre-cutoff games of S. It never sees a tournament game of S.
   - Between seasons, each rating moves toward 1500: r = 1500 + carryover * (r - 1500).
   - The update uses the FiveThirtyEight margin-of-victory multiplier and a home edge in
     Elo points.
2. `margin_rating`: an opponent-adjusted margin rating. A ridge least-squares fit
   (alpha 1.0) of margin = r_winner - r_loser + h * home, over the pre-cutoff games of S.
   The margin is capped at 30 points.
3. `massey_mean` and `massey_median`: the mean and the median of log rank over nine men's
   Massey systems (POM, MAS, MOR, WLK, DOL, COL, WOL, RTH, DOK). The builder uses the
   last rank of each system. The snapshot keeps only RankingDayNum < 134, so the last rank
   has RankingDayNum <= 133. The women have no Massey file, so this group is 0 for them.

## Elo tuning (2026-12-02)

`mmlm.harness.tune_elo_params` ranks parameter sets by log loss of the Elo pre-game
probability. It uses the snapshot of the first backtest season (2015), and it scores the
games of 2005 to 2014 only. No scored season and no later season affects the choice.
A first grid (K 15/25/40, carryover 0.5/0.65/0.8, home 50/75/100) and a second grid
(K 20/25/32, carryover 0.8/0.9, home 75/100/125/150) gave these values:

| Gender | K | Carryover | Home edge | Log loss 2005–2014 |
| --- | --- | --- | --- | --- |
| Men | 20 | 0.9 | 100 | 0.52099 |
| Women | 25 | 0.9 | 100 | 0.49186 |

Carryover 0.9 is the edge of the grid. A higher value may fit better. Nobody tested it.

## Result (2026-12-02)

Forward-only backtest on the 2026 Kaggle data, seasons 2016 to 2025 without 2020. The
code was at `cf3d7db`. The rows are in `experiments/results.csv` under the model names
`ratings_lr_*`.

| Model | Mean | Men | Women | Mean, no First Four | Men, no FF | Women, no FF |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (`baseline_seed_elo_margin_lr`) | 0.17459 | 0.19871 | 0.15047 | 0.17129 | 0.19574 | 0.14684 |
| `ratings_lr_full` | 0.16778 | 0.19014 | 0.14542 | 0.16488 | 0.18787 | 0.14189 |
| `ratings_lr_no_elo` | 0.16740 | 0.19022 | 0.14458 | 0.16448 | 0.18786 | 0.14111 |
| `ratings_lr_no_margin` | 0.16955 | 0.19178 | 0.14732 | 0.16661 | 0.18904 | 0.14418 |
| `ratings_lr_no_massey` | 0.16772 | 0.19003 | 0.14542 | 0.16483 | 0.18777 | 0.14189 |
| `ratings_lr_seed_only` | 0.17577 | 0.19918 | 0.15235 | 0.17274 | 0.19583 | 0.14966 |

The full model improves the baseline by 0.0068 (all games). The men improve by 0.0086 and
the women by 0.0051.

## Ablation (2026-12-02)

- The margin rating carries most of the gain. Without it, the mean is 0.0018 worse.
- The carryover Elo adds nothing on top of the margin rating and Massey. Without it, the
  mean is 0.0004 better, and the women are 0.0008 better.
- The Massey aggregate adds nothing on top of the margin rating and Elo for the men.
  Without it, the men's score is 0.0001 better.
- Seed alone scores 0.17577, worse than the baseline.
- The best model of this run is `ratings_lr_no_elo` (seed, margin rating, Massey), mean
  0.16740. The three rating groups are highly correlated, so the logistic regression
  gains little from a second or a third group.

## Note on the git_commit column

Only the first row (`ratings_lr_full`, all games) has `git_commit` `cf3d7db`. The other
nine rows have `cf3d7db-dirty`. The only tracked change at that time was the new rows in
`experiments/results.csv` itself. The code was at `cf3d7db` for every run.

## 2026 late submission (2026-12-02)

The Kaggle private Brier score of `ratings_lr_full` on 2026 is 0.1271270. That is
+0.0173816 to the winner and 0.00044 below the top-10% cut-off (0.12757). Built at
`fe5574a`, trained on seasons <= 2025. See [Target 2026](../target-2026.md#late-submission-scores-2026-12-02).
