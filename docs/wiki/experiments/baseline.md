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
