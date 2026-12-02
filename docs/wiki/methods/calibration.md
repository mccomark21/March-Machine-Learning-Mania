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

## 2026-12-02: the 2026 top 10

Recorded on 2026-12-02 from the research note [2026 top 10](../../research/winners-2026-top10.md#patterns-in-the-top-10) (`2bfbb98`).

| Map | Where | Status |
| --- | --- | --- |
| Per-gender isotonic regression on pooled out-of-fold predictions, bounds [0.001, 0.999] | [2026](../winners/2026.md) 1st | [Write-up and notebook](../../research/winners-2026-top10.md#rank-1-harry-harrisonhoran-brier-01097454) |
| Per-gender isotonic regression on out-of-fold margins, then light tail sharpening chosen on out-of-fold data | [2026](../winners/2026.md) 7th | [Write-up](../../research/winners-2026-top10.md#rank-7-abobus-ga5534-makarbaderko-brier-01183689) |
| Calibrator from trimmed out-of-fold margin to probability, one per random seed | [2026](../winners/2026.md) 10th | [Write-up](../../research/winners-2026-top10.md#rank-10-cyrus-jamalsaeedi-brier-01192543) |
| Clipping only: [0.02, 0.98] (2nd, 8th), [0.025, 0.975] (4th), [0.03, 0.97] men and [0.005, 0.995] women (3rd) | [2026](../winners/2026.md) | Write-ups |

- The winner reports CV Brier 0.1620 raw and 0.1590 after isotonic calibration. His
  leave-one-season-out folds leak under our rule, so the gain may be optimistic.
- The 3rd-place author reports that isotonic calibration did not help his logistic regression.
- For this repo, fit any calibrator only on forward-only out-of-fold predictions from seasons
  before S ([model-only ideas](../../research/winners-2026-top10.md#model-only-ideas-adoptable-each-must-win-the-forward-only-backtest)).
- The winner's edge sharpening at 0.03 and 0.97 is a fixed rule, not a calibration fit. See
  [manual overrides and gambling](manual-overrides-and-gambling.md).
