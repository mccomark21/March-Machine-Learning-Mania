# Simple linear models

Recorded on 2026-12-02 from the research note
[2014–2019, recurring methods](../../research/winners-2014-2019.md#recurring-methods).

The 2014–2019 note says that simple models dominate. Logistic or probit regression on a few
strength features won or placed in these entries:

| Year | Entry | Model |
| --- | --- | --- |
| [2014](../winners/2014.md) | 1st | Logistic regression on the spread and on KenPom efficiency |
| [2019](../winners/2019.md) | Men's 3rd | Bradley–Terry logistic regression with shared team-strength parameters |
| [2019](../winners/2019.md) | Men's 5th | Probit GLM, three weighted sub-models |
| [2019](../winners/2019.md) | Women's 1st | Linear regression on margin of victory |
| [2019](../winners/2019.md) | Women's 3rd | Bayesian linear regression on the point spread |

Several authors say simple beat complex in their tests. The 2014 winners say that the choice of
data likely mattered more than the choice of model class. Counter-example: 2019 men's 4th used a
neural network that beat boosted trees and random forests in his tests.

Later years (unverified: secondary summary): [2022](../winners/2022.md) men's 3rd used an Excel
regression. [2023](../winners/2023.md) 2nd used an elastic net.

## 2026-12-02: the 2026 top 10

Recorded on 2026-12-02 from the research note [2026 top 10](../../research/winners-2026-top10.md) (`2bfbb98`).

| Year | Entry | Model | Status |
| --- | --- | --- | --- |
| [2026](../winners/2026.md) | 2nd | 0.6 XGBoost + 0.4 logistic regression on 35 standardized difference features | [Write-up](../../research/winners-2026-top10.md#rank-2-brendan-carlin-brier-01149886) |
| [2026](../winners/2026.md) | 3rd | Separate logistic regressions: men 25 features (C = 100), women 11 features (C = 0.15) | [Write-up](../../research/winners-2026-top10.md#rank-3-kevin-e-r-mille-brier-01160374) |

- Both authors report that logistic regression alone beat XGBoost alone in their CV. The
  3rd-place author reports 0.124 against 0.157 in season-split CV.
- The 3rd-place author got his largest CV gain (−0.007 Brier) from backward feature elimination.
- The 3rd-place score includes a 2026 market-odds override. The 2nd-place validation used
  random 10-fold CV. Neither CV number compares with our forward-only scores.
