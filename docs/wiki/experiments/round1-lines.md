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
