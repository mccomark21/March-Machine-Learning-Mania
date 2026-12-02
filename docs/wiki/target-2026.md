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
