# Market ratings: men's point spreads added to combo_v1 (2026-12-06)

## Plan, written before any model was scored

Main test: `market_v1` against `combo_v1`, men only, seasons 2016 to 2023 without 2020, all
games, forward-only. `market_v1` uses nested forward selection (`ForwardSelect`) among
`combo_v1` (`base`) and four variants:

| Variant | Market rating | Added to |
| --- | --- | --- |
| `lr` | Ridge toward 0 | the logistic component |
| `both` | Ridge toward 0 | the logistic and the XGBoost component |
| `prior_lr` | Ridge toward the results-based margin rating | the logistic component |
| `prior_hl30_lr` | As `prior_lr`, with a 30-day half-life | the logistic component |

The 2016 fold has one training season, so it uses `base`. The fixed variants are diagnostics.
They do not decide the verdict.

## Verdict

No. The market ratings did not beat [combo_v1](combo-v1.md) under nested selection. By the
[stop rule of 2026-12-06](../decisions/two-track-proposal.md), the test stops here.

All claims on this page are true at `3a75edc` (2026-12-06), unless a line names another
source. The six rows in `experiments/results.csv` have that commit.

## Result

The table shows men's Brier scores on 468 identical games. A negative difference means that
the market model is better. The interval is a paired bootstrap over games, drawn inside each
season (95%, 10,000 draws).

| Model | Brier | Difference | Interval |
| --- | --- | --- | --- |
| `combo_v1` | 0.19512 | | |
| **`market_v1` (nested, main test)** | **0.19674** | **+0.00161** | **-0.00048 to +0.00378** |
| `market_lr` (fixed) | 0.19574 | +0.00062 | -0.00202 to +0.00334 |
| `market_both` (fixed) | 0.19595 | +0.00083 | -0.00203 to +0.00375 |
| `market_prior_lr` (fixed) | 0.19521 | +0.00009 | -0.00249 to +0.00274 |
| `market_prior_hl30_lr` (fixed) | 0.19540 | +0.00028 | -0.00147 to +0.00207 |

| Season | `combo_v1` | `market_v1` | Difference | Choice |
| --- | --- | --- | --- | --- |
| 2016 | 0.18655 | 0.18655 | 0 | `base` (default) |
| 2017 | 0.17985 | 0.17411 | -0.00574 | `both` |
| 2018 | 0.19593 | 0.20984 | +0.01391 | `lr` or `both` (same score) |
| 2019 | 0.15815 | 0.15923 | +0.00109 | `prior_hl30_lr` |
| 2021 | 0.21103 | 0.21103 | 0 | `base` |
| 2022 | 0.22318 | 0.22318 | 0 | `base` |
| 2023 | 0.21117 | 0.21320 | +0.00203 | `prior_lr` |

The choice column comes from a match of the per-season differences, not from a log.

- One tournament is a noisy sample of about 67 games. Season 2018 decides the sign of the
  mean. Without it, the mean difference of `market_v1` is -0.0004. That is a post-hoc view.
- The interval includes 0. The test finds no gain. It does not prove that the ratings hurt.
- The interval holds the fitted models fixed. It leaves out the variation between seasons.
- Each fixed variant beats `combo_v1` in 4 of 7 seasons, but none has a better mean.
- This test covers ratings from regular-season lines. It does not test the lines of the
  tournament games themselves.

## Data

- `mmlm.spreads` maps ESPN names to TeamIDs through `MTeamSpellings.csv` and 9 aliases. It
  matches the Kaggle game of the same two teams, at most one day apart. DayNum and venue
  come from Kaggle. A test proves that the output does not depend on the winner.
- `SeasonSnapshot.spreads` keeps season S with `DayNum < selection_sunday_cutoff`.
  `tests/test_market.py` proves that no post-cutoff row and no tournament row gets through.
- The filters read no result. They drop rows without a real line, spreads of exactly 0, and
  lines more than 12 points from a first fit of the season's lines.
- The 12-point filter drops 1 to 45 lines per season. Of the 164 such lines in 2015 to 2023,
  142 fit much better with the sign reversed. Smaller sign errors stay in the data.
- Training seasons are 2015 to 2022 without 2020. All have spreads: 3,496 to 5,157
  pre-cutoff lines each. No season enters as zeros. A season with fewer than 500 lines
  raises `MissingSpreadsError`. `--last-season` leaves later seasons out of the run.
- Every seeded team has a line, but some have few. In 2015 to 2018, 1 to 4 seeded teams per
  season have fewer than 5 lines. The `prior` variants exist for these teams.

## Leak checks

- **Provider choice.** The ESPN parser prefers one provider, partly because it matched the
  winner more often in 23 of 37 disagreements. See
  [source 1](../../research/historical-game-lines.md#1-sportsdataverse-espn-spreads). The file
  has no provider column, so we cannot measure or undo this. The preference is one fixed
  rule, not a choice per game. Any bias would likely favor the market ratings, and they
  still did not win.
- **In-game lines.** The file has no line time, so this check is indirect. For each week from
  DayNum 60, we predicted the lines from earlier lines only. The standard deviation of line
  minus prediction is 2.6 points. The final margin follows that gap with a slope of 0.89
  (standard error 0.03). The RMSE of margin against line is 10.2 to 11.4 points per season.
  A large share of in-game lines would give larger gaps and a lower RMSE. We see neither.
  A small number of in-game lines remains possible.
- Both checks used regular-season results after the filters were fixed. No filter changed.

## How to run

The `market` dependency group adds pyarrow, the Parquet reader. Only the market models need it.

```
uv run --group market python -m mmlm backtest --year 2026 --model market_v1 \
  --compare combo_v1 --gender M --last-season 2023
```

Variants tried: four, plus the nested choice among them. Each ran once. No 2026 score
affected any choice. The raw spreads are not in the repo.
