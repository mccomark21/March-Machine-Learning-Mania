# Injury adjustments

Recorded on 2026-12-02 from the research note
[2026 top 10, rank 1](../../research/winners-2026-top10.md#rank-1-harry-harrisonhoran-brier-01097454) (`2bfbb98`).

## What the 2026 winner did

The [2026](../winners/2026.md) winner adjusted the men's 2026 ratings for injuries. He made no
women's adjustment.

- Sources: a RotoWire injury report (downloaded 2026-03-18) and EvanMiya player BPR ratings,
  entered by hand.
- For 16 players the notebook subtracts 0.7 × BPR × a status weight from the team's 2026 net
  efficiency.
- Status weights: Out For Season 1.0, Out 0.75, Game Time Decision 0.5.
- Example: North Carolina, Caleb Wilson, deduction 6.27.

The 112th-place author chose not to edit UNC by hand after the Caleb Wilson injury
([other write-ups](../../research/winners-2026-top10.md#other-2026-write-ups-found-not-read-in-full)).

## Use in this repo

Not adoptable as of 2026-12-02. The adjustment applies to 2026 only, by hand, with no
historical equivalent in training. The research note classes it as a manual override
([overrides](../../research/winners-2026-top10.md#manual-overrides-and-gambling-not-adoptable)). The
[Kaggle uploads](../decisions/kaggle-uploads.md) decision excludes manual overrides.

A model-only version would need dated injury reports and player ratings for every backtest
season. The research note names no such source.

See also [Manual overrides and gambling](manual-overrides-and-gambling.md).
