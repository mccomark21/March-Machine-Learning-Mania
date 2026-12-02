# Baseline model

## Model (2026-12-02)

As of `mccomark21/March-Machine-Learning-Mania@224dd5e` (2026-12-02), the model
`baseline_seed_elo_margin_lr` in `src/mmlm/models.py` had these parts:

- Team features from the pre-cutoff snapshot:
  - `seed`: the seed number, 1 to 16.
  - `elo`: Elo rating over the regular season of S. Start 1500, K 20, home advantage 100.
  - `margin`: mean point margin per game over the regular season of S.
- Pair features: the value of the lower TeamID minus the value of the higher TeamID.
- A standard scaler and a logistic regression (C = 1.0). The model fills a missing
  feature with 0.
- One model per gender.

## Backtest

The harness runs leave-one-season-out over seasons 2015 to 2025 without 2020, for men and
women. It scores Brier on every game in the NCAA tournament results file, First Four included.
The Kaggle leaderboard may score a different set of games. Nobody checked this on 2026-12-02.

## Result

On 2026-12-02 the baseline had no backtest score. The Kaggle download failed with HTTP 403,
because the account had not accepted the competition rules. On synthetic data, the harness
ran and the tests passed at `mccomark21/March-Machine-Learning-Mania@224dd5e`.

To get the score, accept the rules, then run:

1. `uv run python -m mmlm download --year 2026`
2. `uv run python -m mmlm backtest --year 2026`

Add the result to this page with its date and commit. The authoritative numbers are in
`experiments/results.csv`.

## Result on the real data (2026-12-02)

The "Result" section above was true at `224dd5e`. This section supersedes it.

On 2026-12-02 the forward-only backtest ran on the 2026 Kaggle data at
`mccomark21/March-Machine-Learning-Mania@120a71e` and `8ba4b32`. It scored seasons 2016 to
2025 without 2020. Season 2015 has no earlier training season, so it has no score.

| Game set | Mean | Men | Women | Commit |
| --- | --- | --- | --- | --- |
| All tournament games | 0.17459 | 0.19871 | 0.15047 | `120a71e` |
| Without First Four | 0.17129 | 0.19574 | 0.14684 | `8ba4b32` |

The mean is the mean of the per-season scores of both genders. The backtest seasons hold
40 men's and 16 women's First Four games. The women's tournament had First Four games from
2022.

The 2026 holdout (`--holdout-season 2026`) has no score. The 2026 data is dated
2026-03-16 and has no 2026 tournament results, so the command raises an error.

On the same date, `mmlm submit --year 2026` wrote a file for all 132,133 rows of
`SampleSubmissionStage2.csv`, and `mmlm validate` passed it.

## 2026 late submission (2026-12-02)

The Kaggle private Brier score of the baseline on 2026 is 0.1373014. That is +0.0275560 to
the winner and +0.0097314 to the top-10% cut-off (0.12757). Built at `fe5574a`, trained on
seasons <= 2025. See [Target 2026](../target-2026.md#late-submission-scores-2026-12-02).
