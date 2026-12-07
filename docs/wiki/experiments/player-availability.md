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

## Verdict (2026-12-06)

No measured gain for men or for women. Do not adopt `combo_avail`. The plan above and all
backtest rows are from `60d677b` (2026-12-06).

The feature does predict margins in late regular-season games. The tournament sample is
too small to show an effect of this size. Thus this is "not measurable here", not proof of
no effect.

## Coverage

Source: ESPN player box scores in the
[sportsdataverse-data](https://github.com/sportsdataverse/sportsdataverse-data) releases,
for private use. Data: SportsDataverse (sportsdataverse.org), CC BY 4.0. That licence does
not cover ESPN's own rights. The repo README recommends its packages. The release pages
also offer direct file downloads, which we used through the GitHub CLI.

"Games" is the share of Kaggle regular-season games with a usable box for both teams.
"Team boxes" is the share of usable boxes in the regular-season games of tournament teams.
A usable box has player minutes within 10% of the full game total.

| Season | Men, games | Men, team boxes | Women, games | Women, team boxes |
| --- | --- | --- | --- | --- |
| 2015 | 99.9% | 99.9% | 18.6% | 47.3% |
| 2016 | 98.9% | 98.7% | 23.6% | 53.1% |
| 2017 | 99.2% | 99.7% | 97.1% | 98.5% |
| 2018 | 99.9% | 99.9% | 97.9% | 99.0% |
| 2019 | 93.8% | 94.9% | 99.1% | 99.6% |
| 2021 | 99.8% | 99.9% | 99.6% | 99.9% |
| 2022 | 99.9% | 99.9% | 99.9% | 99.9% |
| 2023 | 100.0% | 100.0% | 99.9% | 100.0% |
| 2024 | 99.9% | 100.0% | 99.9% | 99.8% |
| 2025 | 99.9% | 100.0% | 94.7% | 95.7% |

- The men pass the coverage check. The women fail it for 2015 and 2016.
- The women's 2025 file has no game from DayNum 127 to 132. 18 of 68 teams have no `eff3`
  value that season.
- Leak check: each row takes its DayNum from the matched Kaggle regular-season game. The
  last DayNum is 132. The snapshot also filters by the cutoff. `tests/test_availability.py`
  proves this.

## Tournament result

Forward-only backtest, all games. "Difference" is the mean over games of the new Brier
minus the combo_v1 Brier. A negative value is better. The Brier columns are means over seasons.

| Games | combo_v1 | combo_avail | Difference | 95% interval |
| --- | --- | --- | --- | --- |
| Men 2016 to 2025 (602) | 0.18856 | 0.18897 | +0.0004 | -0.0022 to +0.0030 |
| Women 2017 to 2025 (520) | 0.13896 | 0.14035 | +0.0013 | -0.0007 to +0.0034 |
| Women 2016 to 2025 (583) | 0.14269 | 0.14393 | +0.0012 | -0.0006 to +0.0030 |

Difference per season:

| Gender | 2016 | 2017 | 2018 | 2019 | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Men | 0.0000 | -0.0022 | +0.0034 | +0.0033 | -0.0070 | -0.0001 | +0.0080 | +0.0011 | -0.0029 |
| Women | 0.0000 | +0.0099 | -0.0012 | +0.0018 | +0.0009 | -0.0006 | -0.0016 | -0.0008 | +0.0027 |

Most of the women's loss is in 2017. That fold trains only on 2015 and 2016, which have poor
coverage.

Diagnostics, one fixed variant each. These scores chose nothing:

| Variant | Men | Difference, 95% | Women 2016 to 2025 | Difference 2017 to 2025, 95% |
| --- | --- | --- | --- | --- |
| `min3` | 0.18830 | -0.0003 (-0.0031 to +0.0026) | 0.14285 | +0.0007 (-0.0008 to +0.0021) |
| `eff3` | 0.18821 | -0.0003 (-0.0029 to +0.0022) | 0.14242 | +0.0001 (-0.0013 to +0.0015) |
| `eff1` | 0.18943 | +0.0009 (-0.0011 to +0.0029) | 0.14289 | +0.0002 (-0.0031 to +0.0036) |
| `eff5_partial` | 0.18914 | +0.0006 (-0.0006 to +0.0018) | 0.14311 | +0.0010 (-0.0010 to +0.0030) |

Every interval includes 0. `eff3` has the best score of the four, but to choose it from
this table is a selection on the test seasons.

## Rarity

Tournament teams with an `eff3` share of 0.10 or more: 56 of 612 men's teams (2016 to 2025),
and 38 of the 510 women's teams with a known value (2017 to 2025). That is 3 to 9 teams
per season and gender.

## Late regular-season games

Seasons 2015 to 2025 without 2020, DayNum 100 to 132. The value is the change in point
margin per 0.10 of missing share, after the margin rating and home court.

| Variant | Men (about 14,000 games) | Women (about 11,000 games) |
| --- | --- | --- |
| `min3` | -0.73 (-0.96 to -0.49) | -1.07 (-1.35 to -0.80) |
| `eff3` | -0.74 (-0.97 to -0.52) | -1.13 (-1.39 to -0.87) |
| `eff1` | -0.82 (-0.97 to -0.66) | -1.07 (-1.26 to -0.86) |
| `eff5_partial` | -0.76 (-0.96 to -0.56) | -1.16 (-1.40 to -0.91) |

This is an in-sample regression with inputs from earlier games only. It bootstraps games as
if they were independent. It shows an association, not a cause.

## Limits

- The rule does not know if a player returns for the tournament. A box score holds no
  injury report.
- The seed and the men's Massey ranks may already hold part of the absence.
- The logistic model learns the weight from 63 to 67 tournament games per season, so the
  weight is noisy. A next test could fix the weight from late regular-season games of
  earlier seasons. Nobody ran it on 2026-12-06.
