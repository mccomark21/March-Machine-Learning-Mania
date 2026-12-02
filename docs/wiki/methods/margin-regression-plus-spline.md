# Margin regression plus spline (raddar style)

Recorded on 2026-12-02 from the research notes
[2014–2019, recurring methods](../../research/winners-2014-2019.md#recurring-methods) and
[2021–2026, pattern 1](../../research/winners-2021-2026.md#patterns-across-20212026).

## The method

raddar won the 2018 women's contest with this pipeline. His code is public at
`fakyras/ncaa_women_2018`.

1. Build about 20 regular-season team statistics and a team-strength estimate from `lme4`, with TeamID as a random effect.
2. Train one XGBoost model on tournament games. The target is the win margin, with an MAE metric and a Cauchy objective.
3. Fit a smoothing-spline GAM on pooled out-of-fold predictions. The GAM maps predicted margin to win probability.
4. Validate with 5-fold CV repeated 10 times. Bag the submission 10 times.

raddar calls the Cauchy/MAE objective "VERY important". With RMSE, he estimates he "would not
even be in top 10".

## Where it appeared

| Year | Entry | Status |
| --- | --- | --- |
| [2018](../winners/2018.md) | Women's 1st (raddar), the origin | Write-up and code |
| [2019](../winners/2019.md) | Men's 1st, adapted. Women's 2nd, 5th, and 15th built on it. Women's 3rd took the forced-seed idea only. | Write-up mirror |
| [2022](../winners/2022.md) | Men's 1st reused it without modification | Unverified: secondary summary |
| [2023](../winners/2023.md) | 1st, "Another victory for raddars code" | Title read directly. Details unverified. |
| [2025](../winners/2025.md) | 1st and 7th used raddar-style XGBoost. 4th used Cauchy loss on point margin. | Unverified: secondary summary |

Related margin models: 2019 women's 1st projected margin with a linear regression. 2023 2nd fit
an elastic net on margin and mapped it with `mgcv::gam()` (unverified: secondary summary).

## What the sources conclude

The 2021–2026 note says that a sound baseline of this kind "is sufficient to reach the top, and
that the rest is variance". This is the note's inference, not a measured result.

See also [Calibration](calibration.md).
