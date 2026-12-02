# Quality-win points

Recorded on 2026-12-02 from the research note
[2026 top 10, rank 1](../../research/winners-2026-top10.md#rank-1-harry-harrisonhoran-brier-01097454) (`2bfbb98`).

## The feature

The [2026](../winners/2026.md) winner used `opp_qlty_pts_won_diff`, one of his 3 men's and 4
women's features. Each regular-season opponent earns points by tier:

| Opponent | Points |
| --- | --- |
| Seed 4 or better | 6 |
| Any other seed | 4 |
| NIT or WBIT team | 2 |
| Other team | 0.25 |

The feature sums these points over wins only. The model input is the Team 1 minus Team 2
difference. The author typed the 2026 NIT and WBIT lists into the notebook by hand.

## Use in this repo

As of 2026-12-02 the research note lists it as a model-only idea
([model-only ideas](../../research/winners-2026-top10.md#model-only-ideas-adoptable-each-must-win-the-forward-only-backtest)).

- The [no-leak policy](../decisions/no-leak-policy.md) allows seeds of season S.
- The NIT and WBIT tier needs `MSecondaryTourneyTeams` for S. Check that this file holds
  season S before the first tournament game. If it does not, drop that tier.
- The forward-only backtest must choose it. The research note has no measurement of its gain.

See also [Efficiency ratings](efficiency-ratings.md).
