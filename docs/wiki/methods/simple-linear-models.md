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
