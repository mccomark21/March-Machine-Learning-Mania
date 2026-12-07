# Market ratings: men's point spreads added to combo_v1 (2026-12-06)

## Plan, written before any model was scored

Main test: `market_v1` against `combo_v1`, men only, seasons 2016 to 2023 without 2020, all
games, forward-only. `market_v1` uses nested forward selection (`ForwardSelect`) among
`combo_v1` (`base`) and four variants:

| Variant | Market rating | Added to |
| --- | --- | --- |
| `lr` | Ridge toward 0 | the logistic component |
| `both` | Ridge toward 0 | the logistic and the XGBoost component |
| `prior_lr` | Ridge toward the results-based margin rating | the logistic component |
| `prior_hl30_lr` | As `prior_lr`, with a 30-day half-life | the logistic component |

The 2016 fold has one training season, so it uses `base`. The fixed variants are diagnostics.
They do not decide the verdict.
