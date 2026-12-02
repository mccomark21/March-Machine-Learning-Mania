# Women's vs. men's differences

Recorded on 2026-12-02 from the research notes
[2014–2019, strategy lessons](../../research/winners-2014-2019.md#strategy-lessons) and
[2021–2026, pattern 4](../../research/winners-2021-2026.md#patterns-across-20212026).

## Predictability

- The women's winning log loss was about 0.17 to 0.19 lower than the men's in [2021](../winners/2021.md) and [2022](../winners/2022.md).
- The 2026 rank-21 entry scored 0.099 Brier on women's games and 0.142 on men's ([2026](../winners/2026.md)).
- A search snippet says tihonby found women's games more predictable than men's ([2023](../winners/2023.md), unverified).
- In the combined format, the women's half carries much of the separation between entries (unverified inference in the source).

## Overrides behave differently

- 2019 women's 1st gave 1–3 seeds 99% in round 1, because those seeds were undefeated in round 1 over the past 20 years. In the men's contest he overrode only 1- and 2-seeds ([2019](../winners/2019.md)).
- 2019 men's 1st removed raddar's 1–4 seed rule, because "this strategy rarely works in the men's competition".
- The same override strategy placed one author 434th of 500 in the 2019 women's contest, and another called it "a real disaster" in the men's.

## Data

Kaggle's `MMasseyOrdinals` covers only the men. Women's models depend on box-score or Elo
features or on external ratings.

## Model transfer

- 2022 men's 6th reported that its neural network did less well in the women's competition (unverified: secondary summary).
- The 2026 rank-21 entry tuned blend weights per gender.
- A 2024 1st-place adjustment applied home court to women's early rounds only (unverified: secondary summary).
