# Elo ratings

Recorded on 2026-12-02 from the research notes
[2014–2019](../../research/winners-2014-2019.md#2019-womens) and
[2021–2026](../../research/winners-2021-2026.md#patterns-across-20212026).

| Year | Entry | Use | Status |
| --- | --- | --- | --- |
| [2019](../winners/2019.md) | Women's 2nd | Own Elo model combined with raddar's script | Write-up mirror |
| [2019](../winners/2019.md) | Women's 4th | FiveThirtyEight Elo for later games | Write-up mirror |
| [2023](../winners/2023.md) | 4th | Elo that also updates during the tournament | Unverified: secondary summary |
| [2024](../winners/2024.md) | 7th, 8th | Ranks mapped to 538 ratings for the Elo formula (7th). Custom Elo (8th). | Unverified: secondary summary |
| [2025](../winners/2025.md) | 5th, 7th | Elo as an input to tuning (5th) and as a feature (7th) | Unverified: secondary summary |
| [2026](../winners/2026.md) | Rank 21 | Margin-adjusted Elo as a difference feature | Competitor blog |

The 2021–2026 note says that women's models depend on box-score or Elo features or on external
ratings, because Kaggle's Massey ordinals cover only the men.

The repo's [baseline](../experiments/baseline.md) used an Elo feature as of commit `224dd5e`
(2026-12-02).
