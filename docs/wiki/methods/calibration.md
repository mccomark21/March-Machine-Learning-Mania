# Calibration: from a score to a probability

Recorded on 2026-12-02 from the research notes
[2014–2019](../../research/winners-2014-2019.md#2019-womens) and
[2021–2026](../../research/winners-2021-2026.md#2025-combined-brier-all-matchups-format-restored).

Top entries used these maps from a model output to a win probability:

| Map | Where | Status |
| --- | --- | --- |
| Smoothing-spline GAM on out-of-fold margin | [2018](../winners/2018.md) women's 1st, [2023](../winners/2023.md) 1st, [2025](../winners/2025.md) 7th | 2018 from write-up. 2023 and 2025 unverified: secondary summary. |
| `mgcv::gam()` from margin to log-odds | [2023](../winners/2023.md) 2nd | Unverified: secondary summary |
| Isotonic regression plus clipping to [0.025, 0.975] | [2019](../winners/2019.md) women's 15th | Write-up mirror |
| Normal CDF on a rating difference | [2024](../winners/2024.md) 1st and 5th | Unverified: secondary summary |
| `goto_conversion` for favourite-longshot bias | [2024](../winners/2024.md) 3rd and 4th, [2025](../winners/2025.md) 2nd, 3rd, 5th, 7th | Unverified: secondary summary |
| Raise predictions under 85% by 10% | [2025](../winners/2025.md) 1st | Unverified: secondary summary |

The 2019 women's 15th-place entry scored 0.36626 log loss without overrides. That number belongs
to the isotonic and clipping pipeline.

## Note on the metric

Kaggle used log loss until 2022 and Brier from 2023 (2024 used a bracket form of Brier).
Clipping protects against the log-loss penalty near 0 and 1. The research notes do not measure
the effect of clipping under Brier.

See also [Margin regression plus spline](margin-regression-plus-spline.md) and
[External odds](external-odds.md).
