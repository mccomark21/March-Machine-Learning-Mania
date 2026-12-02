# Model blending and seed averaging

Recorded on 2026-12-02 from the research note
[2021–2026](../../research/winners-2021-2026.md#2026-combined-brier).

| Year | Entry | What it did | Status |
| --- | --- | --- | --- |
| [2018](../winners/2018.md) | Women's 1st | Bagged the submission 10 times | Write-up |
| [2023](../winners/2023.md) | 1st | Averaged three random-seed runs | Unverified: search snippet |
| [2023](../winners/2023.md) | 8th | Equal-weight blend of LightGBM, logistic regression, CatBoost, and XGBoost | Unverified: secondary summary |
| [2025](../winners/2025.md) | 8th | XGBoost plus AutoGluon | Unverified: secondary summary |
| [2026](../winners/2026.md) | Rank 21 | 5-model blend with Optuna-tuned weights per gender | Competitor blog |
| [2026](../winners/2026.md) | 10th | Six random seeds per model, averaged | Unverified: reported by rank 21, no link |

The research notes give no measurement of the gain from blending or seed averaging.

## 2026-12-02: the 2026 top 10

Recorded on 2026-12-02 from the research note [2026 top 10](../../research/winners-2026-top10.md) (`2bfbb98`). The 10th row
above stays as written. The 10th-place write-up now confirms it.

| Year | Entry | What it did | Status |
| --- | --- | --- | --- |
| [2026](../winners/2026.md) | 1st | Average of 22 men's and 15 women's leave-one-season-out fold models | [Notebook](../../research/winners-2026-top10.md#rank-1-harry-harrisonhoran-brier-01097454) |
| [2026](../winners/2026.md) | 2nd | 0.6 XGBoost + 0.4 logistic regression | [Write-up](../../research/winners-2026-top10.md#rank-2-brendan-carlin-brier-01149886) |
| [2026](../winners/2026.md) | 4th | 0.65 XGBoost + 0.35 LightGBM | [Write-up](../../research/winners-2026-top10.md#rank-4-yi-zhang-xroxa-brier-01172646) |
| [2026](../winners/2026.md) | 6th | Ensemble of public notebooks, weights fit by SciPy on out-of-fold log loss, 5–10% seed-prior blend | [Write-up](../../research/winners-2026-top10.md#rank-6-seddik-ssd-brier-01181190) |
| [2026](../winners/2026.md) | 8th | Average of XGBoost and LightGBM regressors | [Write-up](../../research/winners-2026-top10.md#rank-8-phạm-quang-hữu-phước-brier-01184499) |
| [2026](../winners/2026.md) | 10th | Six random seeds, each with its own Optuna study, feature subset, and calibrator. Mean over seeds. | [Write-up](../../research/winners-2026-top10.md#rank-10-cyrus-jamalsaeedi-brier-01192543) |

The 3rd-place author reports that a logistic regression + XGBoost blend did not help him.
The research note still gives no measurement of the gain from blending or seed averaging.
