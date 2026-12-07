# Round 1 betting prices vs. combo_v1 (2026-12-06)

Question: on men's round 1 games, does the betting price beat [combo_v1](combo-v1.md), and
does a blend beat both? The answer decides if we plan to collect 2027 lines.

This test belongs to the 2027 track of the [two-track decision](../decisions/two-track-proposal.md).
The prices postdate Selection Sunday. They must never enter a `SeasonSnapshot` or a
benchmark model.

## Choices fixed before scoring

We committed this section before the first scored run. The earlier
[research note](../../research/historical-game-lines.md) had already published market Brier
scores for 2011 to 2026. It did not compare them with combo_v1.

1. **Games.** Men's round 1, seasons 2016 to 2025 without 2020. The primary set holds only
   games with a pre-deadline price.
2. **Deadline.** 16:00 UTC on the first day of round 1. This approximates each year's deadline.
   A price passes if it is active and its last change came before the deadline.
3. **Margin removal.** The power method, per bookmaker. It finds k so that the two inverse
   prices, each raised to k, sum to 1. The market probability is the median over bookmakers.
4. **combo_v1.** Forward-only predictions from the `mmlm.harness` functions. The code stops if
   they do not give the per-season scores of `mmlm.harness.backtest`.
5. **Nested blend.** p = w * market + (1 - w) * combo_v1. The grid for w is 0, 0.05, ..., 1.
   Season S uses the w with the lowest Brier score on the covered games before S. Season 2016
   uses 0.5.
6. **Fixed blend.** w = 0.5 in every season.
7. **Interval.** 95% percentile bootstrap of the paired per-game difference, 10,000 draws,
   seed 0. The main interval resamples games. A second interval resamples seasons.
8. **Decision rule.** "Yes" needs a main interval for nested blend minus combo_v1 that is fully
   below 0. Any other result is "not proven".
9. **Upper bound.** The closing price on all 287 games, with the same steps. It cannot support
   a pre-deadline claim.
10. **Kaggle effect.** The difference times 32 / 130.

## Verdict

**Not proven.** The results below come from `0af9914` (2026-12-06).

- The market and both blends have a lower Brier score than combo_v1 on the covered games.
  Every main interval against combo_v1 includes 0.
- Neither blend beats the market price alone on the covered games.
- On all 287 games, with closing prices, the gain of the nested blend falls to 0.0012.

This result does not justify a plan to collect 2027 lines for score gain. It also does not
prove that the lines have no value. The intervals still allow a gain.

## Primary result: pre-deadline prices

The filter keeps 177 of 287 games. This count and all per-season counts equal those of the
research note. All 287 games match the Kaggle teams and final scores.

| Prediction, same 177 games | Brier |
| --- | --- |
| combo_v1 | 0.14232 |
| Market | 0.13816 |
| Nested blend | 0.13913 |
| 50/50 blend | 0.13934 |

A negative difference means that the first prediction is better.

| Difference | Mean | 95% interval, games | 95% interval, seasons |
| --- | --- | --- | --- |
| Market - combo_v1 | -0.0042 | -0.0108 to +0.0024 | -0.0088 to +0.0005 |
| Nested blend - combo_v1 | -0.0032 | -0.0089 to +0.0026 | -0.0069 to +0.0005 |
| 50/50 blend - combo_v1 | -0.0030 | -0.0065 to +0.0004 | -0.0055 to -0.0006 |
| Nested blend - market | +0.0010 | -0.0005 to +0.0026 | -0.0001 to +0.0023 |
| 50/50 blend - market | +0.0012 | -0.0020 to +0.0043 | -0.0010 to +0.0034 |

The season interval of the 50/50 blend is below 0. It was not the decision test, and it
resamples only 9 seasons.

| Season | Games | combo_v1 | Market | Nested blend | 50/50 blend | Nested w |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | 18 | 0.1322 | 0.1221 | 0.1259 | 0.1259 | 0.50 |
| 2017 | 24 | 0.0979 | 0.0981 | 0.0981 | 0.0968 | 1.00 |
| 2018 | 17 | 0.1169 | 0.1231 | 0.1227 | 0.1195 | 0.95 |
| 2019 | 14 | 0.1054 | 0.1088 | 0.1072 | 0.1067 | 0.65 |
| 2021 | 19 | 0.1993 | 0.1845 | 0.1892 | 0.1899 | 0.55 |
| 2022 | 26 | 0.1773 | 0.1645 | 0.1661 | 0.1702 | 0.85 |
| 2023 | 22 | 0.1952 | 0.1901 | 0.1901 | 0.1923 | 1.00 |
| 2024 | 14 | 0.1060 | 0.1047 | 0.1047 | 0.1041 | 1.00 |
| 2025 | 23 | 0.1228 | 0.1242 | 0.1242 | 0.1229 | 1.00 |

The market beats combo_v1 in 5 of 9 seasons.

| Outcome | Games | combo_v1 | Market | Nested blend | 50/50 blend |
| --- | --- | --- | --- | --- | --- |
| Better seed won | 136 | 0.0612 | 0.0526 | 0.0536 | 0.0559 |
| Upset by seed | 41 | 0.4115 | 0.4220 | 0.4228 | 0.4161 |

The market gains when the better seed wins and loses on upsets. This split uses the game
result, so it describes the gain. It cannot guide a choice before a game.

## The covered games are not a random sample

| Games | Count | Mean seed gap | combo_v1 Brier | Closing price Brier |
| --- | --- | --- | --- | --- |
| Covered | 177 | 8.9 | 0.1423 | 0.1373 |
| Not covered | 110 | 6.6 | 0.2224 | 0.2253 |

The covered games have wider seed gaps and are easier. On the other games, even the closing
price scores worse than combo_v1. Thus the covered gain may not hold for all round 1 games.

The filter also uses information from after the deadline: it needs a bookmaker that did not
move its price later. The median covered game has prices from only 2 bookmakers. A live
snapshot in 2027 would have neither limit.

## Upper bound: closing prices on all 287 games

Closing prices postdate the deadline. These numbers cannot support a pre-deadline claim.
"Upper bound" means that a closing price normally holds more information. It is not a
strict limit on a sample of this size.

| Prediction | Brier | Minus combo_v1 | 95% interval, games |
| --- | --- | --- | --- |
| combo_v1 | 0.17303 | | |
| Closing price | 0.17103 | -0.0020 | -0.0084 to +0.0042 |
| Nested blend | 0.17187 | -0.0012 | -0.0070 to +0.0046 |
| 50/50 blend | 0.17110 | -0.0019 | -0.0052 to +0.0013 |

## Effect on the combined Kaggle score

Men's round 1 is 32 of about 130 scored games. The table assumes that the gain holds for all
32 games, and that every other prediction stays the same.

| Change from combo_v1 | Source | Combined score | 95% interval |
| --- | --- | --- | --- |
| Market | covered games | -0.0010 | -0.0027 to +0.0006 |
| Nested blend | covered games | -0.0008 | -0.0022 to +0.0006 |
| 50/50 blend | covered games | -0.0007 | -0.0016 to +0.0001 |
| Nested blend | closing, all games | -0.0003 | -0.0017 to +0.0011 |

Women's lines are untested. The research note found no usable history for them.

## Reproduce

Run `uv run python -m mmlm.analysis.round1_lines`. Add `--coverage` to count the games
without a score. The odds files stay in `data/external/`, which git ignores.

The run repeats the men's combo_v1 scores that `experiments/results.csv` already holds. The
market is not a registered model, so this test adds no row.
