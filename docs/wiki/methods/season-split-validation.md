# Season-split validation

Recorded on 2026-12-02 from the research notes
[2014–2019, recurring methods](../../research/winners-2014-2019.md#recurring-methods) and
[2021–2026, pattern 5](../../research/winners-2021-2026.md#patterns-across-20212026).

| Year | Entry | Split |
| --- | --- | --- |
| [2018](../winners/2018.md) | Women's 1st | 5-fold random split, repeated 10 times. He also reported CV by year. |
| [2019](../winners/2019.md) | Men's 5th | Leave-one-season-out |
| [2022](../winners/2022.md) | Men's 5th | Validation on the last two seasons (unverified: secondary summary) |
| [2024](../winners/2024.md) | 4th | GroupKFold by season (unverified: secondary summary) |
| [2025](../winners/2025.md) | 4th | Leave-one-season-out (unverified: secondary summary) |
| [2026](../winners/2026.md) | Rank 21 | Walk-forward on 2019 and 2021–2025 |

The 2021–2026 note says that random K-fold leaks future information within a season.

raddar's 2018 per-year CV ran from 0.353 (2015) to 0.512 (2016). This range shows how much one
season's score can vary.

The repo harness ran leave-one-season-out over 2015–2025 without 2020, as of commit `224dd5e`
(2026-12-02). See [Baseline](../experiments/baseline.md).
