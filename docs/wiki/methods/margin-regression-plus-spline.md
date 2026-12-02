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

## 2026-12-02: the 2026 top 10

Recorded on 2026-12-02 from the research note [2026 top 10](../../research/winners-2026-top10.md) (`2bfbb98`).

| Year | Entry | What it did | Status |
| --- | --- | --- | --- |
| [2026](../winners/2026.md) | 1st | Base: a blend of raddar's 2025 notebook and Rob Mulla's 2023 tutorial. Model: XGBoost on the 0/1 label, not on margin. | [Write-up and notebook](../../research/winners-2026-top10.md#rank-1-harry-harrisonhoran-brier-01097454) |
| [2026](../winners/2026.md) | 7th | Base: `asimandia/not-this-year-s-raddar-notebook`. XGBoost on point margin (squared error), GLM team quality, per-gender isotonic on out-of-fold margins. | [Write-up](../../research/winners-2026-top10.md#rank-7-abobus-ga5534-makarbaderko-brier-01183689) |
| [2026](../winners/2026.md) | 10th | XGBoost on point margin, Gaussian GLM quality score, margin calibrator per seed | [Write-up](../../research/winners-2026-top10.md#rank-10-cyrus-jamalsaeedi-brier-01192543) |
| [2026](../winners/2026.md) | 19th, 28th | Point-margin regression. 28th forked the asimandia and raddar notebook. | [Not read in full](../../research/winners-2026-top10.md#other-2026-write-ups-found-not-read-in-full) |

The 7th and 10th places used isotonic or margin calibrators, not a spline GAM. The note does
not report a Cauchy objective for either. A GLM team-quality rating (raddar method) appears in
the 3rd, 7th, 8th, and 10th places.
