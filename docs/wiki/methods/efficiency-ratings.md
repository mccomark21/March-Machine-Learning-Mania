# Efficiency ratings and published rating systems

Recorded on 2026-12-02 from the research notes
[2014–2019, recurring features](../../research/winners-2014-2019.md#recurring-features-and-data) and
[2021–2026, pattern 3](../../research/winners-2021-2026.md#patterns-across-20212026).

## Opponent-adjusted efficiency

Opponent-adjusted offensive and defensive efficiency appears in almost every documented top
entry from 2014 to 2019. The 2019 men's 5th-place author says offensive and defensive efficiency
"alone get you 90% of the way". Some entries used KenPom values. Others computed their own.
2019 women's 1st used possessions = FGA − OR + TO + 0.5·FTA.

| Year | Entry | Source of ratings |
| --- | --- | --- |
| [2014](../winners/2014.md) | 1st (M2 model) | KenPom |
| [2016](../winners/2016.md) | 1st | Own calculation (excerpt only) |
| [2019](../winners/2019.md) | Men's 2nd, 4th (KenPom), 5th (own). Women's 1st (own). | Write-up mirror |
| [2023](../winners/2023.md) | 5th (possession-based), 7th (ridge and mixed-effects) | Unverified: secondary summary |
| [2024](../winners/2024.md) | 2nd (efficiency and pace), 5th (KenPom AdjEM) | Unverified: secondary summary |
| [2025](../winners/2025.md) | 1st (KenPom) | Unverified: secondary summary |

The 2019 men's 2nd-place author notes that historical KenPom values include tournament games, so
a fit on them "is a little biased". This is a leak risk for a no-leak backtest.

## Massey ordinals

- Final Massey ratings were one of 8 features for 2019 men's 2nd.
- raddar wrote of his 2018 men's result: "If I have not used Massey this year, I would have been in top 50."
- 2024 5th and 2025 1st used Massey data (unverified: secondary summary).
- Kaggle's `MMasseyOrdinals` covers only the men. The 2026 data page says final pre-tournament ranks have RankingDayNum 133.

The [no-leak policy](../decisions/no-leak-policy.md) keeps rows with DayNum < 133. Nobody checked
on 2026-12-02 whether the harness keeps or drops the Massey rows with RankingDayNum 133.

## Other published ratings

FiveThirtyEight, Nate Silver, Sagarin, Sonny Moore, and Talisman Red ratings appear in
[2019](../winners/2019.md) women's 4th, [2022](../winners/2022.md) women's 2nd, 3rd, and 5th,
[2023](../winners/2023.md) 9th, [2024](../winners/2024.md) 1st, 3rd, and 6th, and
[2025](../winners/2025.md) 1st and 5th. All 2022–2025 entries are unverified: secondary summary.
