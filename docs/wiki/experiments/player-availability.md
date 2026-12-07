# Player availability: missing production before Selection Sunday (2026-12-06)

## Plan, committed before any variant was scored

Question: does a rule-based measure of missing players improve [combo_v1](combo-v1.md)?

The feature is `mmlm.availability.missing_share`. Its docstring holds the rules. It goes into
the logistic model of each gender. The men's XGBoost component stays as it is in combo_v1.

| Variant | Value | Window | A regular counts as absent if |
| --- | --- | --- | --- |
| `min3` | minutes | last 3 games | he missed all 3 |
| `eff3` | box-score production | last 3 games | he missed all 3 |
| `eff1` | box-score production | last game | he missed it |
| `eff5_partial` | box-score production | last 5 games | in proportion to the games missed |

1. **Primary test:** `combo_avail`. Per gender and fold, nested forward selection chooses
   among combo_v1 and the four variants. It uses only seasons before the scored season.
2. **Diagnostics:** one backtest per fixed variant. These scores choose nothing.
3. **Comparison:** the Brier difference from combo_v1 on identical games, with a paired
   bootstrap over games (10,000 samples, 95% interval), per gender.
4. **Women:** the box scores of 2015 and 2016 cover too few games. The main women's result
   uses 2017 to 2025. The table also shows 2016.
5. **Rarity:** count the tournament teams with an `eff3` share of 0.10 or more.
6. **Larger sample:** for games on DayNum 100 to 132, regress the point margin on the rating
   difference, home court, and the `missing_share` difference. Each prediction day uses
   only games before that day.
