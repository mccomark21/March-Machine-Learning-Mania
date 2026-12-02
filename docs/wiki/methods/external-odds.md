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
