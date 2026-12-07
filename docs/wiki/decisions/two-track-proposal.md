# A benchmark track and a 2027 competition track

## 2026-12-02: proposed, not decided

On 2026-12-02 the chief of staff proposed two tracks to the user. The user has not decided.

1. **Benchmark track.** The rules in [no-leak policy](no-leak-policy.md) and
   [Kaggle uploads](kaggle-uploads.md): Kaggle data and no-leak history only, no manual
   override. This track measures us against the 2026 winner fairly.
2. **2027 competition track.** This track would allow two more things. A backtest or a
   simulation must choose each of them, not a person:
   - Market and rating data that is public before the submission deadline, such as Vegas
     lines, BPI, or KenPom. It needs a no-leak history for every backtest season.
   - A variance strategy that raises the chance of a top finish among about 3,000 teams,
     such as sharpening or a champion pick. A rank-outcome simulation would choose it, not
     expected Brier.

**Why proposed:** Three of the 2026 top 5 used market data or a variance move. See
[2026 winners](../winners/2026.md) and
[top-10 research](../../research/winners-2026-top10.md#patterns-in-the-top-10). The user
said on 2026-12-02 that the 2027 field will be stronger and will use AI agents. Models that
use only Kaggle data may then converge.

**Decide before:** the 2027 submission deadline, March 2027.

## 2026-12-06: approved

On 2026-12-06 the user said "approve the two tracks". This supersedes "proposed, not decided"
above. The chief of staff had just asked the user two questions: whether to use the ESPN
spreads in a private backtest, and whether to start the variance simulation. The chief of
staff reads the approval as a yes to both.

Scope, as the chief of staff reads it:

1. The men's market-rating test uses the ESPN spreads for a private backtest only. Do not
   redistribute the data. Review the rights again before any 2027 entry.
2. The test stops if the market ratings do not beat [combo_v1](../experiments/combo-v1.md)
   under nested selection.
3. The variance simulation produces analysis only.
4. Every 2027 upload still needs the user's approval. See [Kaggle uploads](kaggle-uploads.md).

Sources: [historical game lines](../../research/historical-game-lines.md) and
[dated ratings and futures](../../research/dated-ratings-and-futures.md), both 2026-12-06.

### Rules for research agents

On 2026-12-06 two research agents sent requests to sites before they read the site rules.
One faulty script also flooded archive.org until it returned 429. After that, the chief of
staff set these rules:

1. Read `robots.txt` and the terms of a site before any other request to it.
2. Set a request limit and a delay in every script that calls a site.
3. Stop at the first 403 or 429.

## 2026-12-06: two data sources approved for private tests

On 2026-12-06 the user approved private use of two data sources for two tests:

1. The Kaggle closing-odds dataset, for the [round 1 lines](../experiments/round1-lines.md) test.
2. The ESPN player box scores, for the player availability test.

Do not redistribute the data. The rights need a new review before any 2027 entry.
