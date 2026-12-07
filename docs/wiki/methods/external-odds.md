# External odds: point spreads and bookmaker odds

Recorded on 2026-12-02 from the research notes
[2014–2019, recurring features](../../research/winners-2014-2019.md#recurring-features-and-data) and
[2021–2026, pattern 3](../../research/winners-2021-2026.md#patterns-across-20212026).

| Year | Entry | Use | Effect reported |
| --- | --- | --- | --- |
| [2014](../winners/2014.md) | 1st | Model M1: logistic regression on the Las Vegas spread | Part of the winning blend (weight 0.25) |
| [2019](../winners/2019.md) | Men's 4th | Tested the Vegas line for round 1 | Did not improve log loss. He left it out. |
| [2019](../winners/2019.md) | Men's 5th | Spreads and win percentage against the spread | Used in one of three sub-models |
| [2024](../winners/2024.md) | 3rd, 4th | `goto_conversion` | Unverified: secondary summary |
| [2025](../winners/2025.md) | 2nd, 3rd, 5th, 6th, 7th | Bookmaker or market odds, often through `goto_conversion` | Unverified: secondary summary |

The 2014–2019 note says that the spread exists only for round 1.

## Use in this repo

The 2026 rules allow external data that is publicly available and "reasonably accessible to all"
at "minimal cost". Odds are not in the Kaggle data files. A no-leak backtest needs odds that were
published before Selection Sunday of each season. The research notes do not name a source of
historical odds.

## 2026-12-02: the 2026 top 10

Recorded on 2026-12-02 from the research note
[2026 top 10, rank 3](../../research/winners-2026-top10.md#rank-3-kevin-e-r-mille-brier-01160374) (`2bfbb98`).

| Year | Entry | Use | Effect reported |
| --- | --- | --- | --- |
| [2026](../winners/2026.md) | 3rd | Round 1: 10% model + 90% market (men), 25% + 75% (women). Market = 60% Vegas no-vig moneyline + 40% ESPN BPI. Later rounds: 15–25% of a Bradley-Terry strength from ESPN BPI and Kalshi championship odds. Odds scraped on 2026-03-15 and 2026-03-19. | He reports that 79% for Michigan in the final likely moved him from about 5th to 3rd. |
| [2026](../winners/2026.md) | 5th | Cites FanDuel and DraftKings futures for a champion override | See [manual overrides](manual-overrides-and-gambling.md) |
| [2026](../winners/2026.md) | top 1% (kisameh) | `goto_conversion` | [Not read in full](../../research/winners-2026-top10.md#other-2026-write-ups-found-not-read-in-full) |

The research note treats the 3rd-place blend as an override. The weights were not fit on
history, and the odds exist for 2026 only. It is adoptable only if we hold the same odds for
every backtest season ([overrides](../../research/winners-2026-top10.md#manual-overrides-and-gambling-not-adoptable)).

## 2026-12-06: sources of historical data

Two research notes name and test sources:
[historical game lines](../../research/historical-game-lines.md) and
[dated ratings and futures](../../research/dated-ratings-and-futures.md). This supersedes the
statement above that the research notes name no source of historical odds.
