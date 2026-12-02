# Manual overrides and gambling

Recorded on 2026-12-02 from the research notes
[2014–2019, strategy lessons](../../research/winners-2014-2019.md#strategy-lessons) and
[2021–2026, pattern 2](../../research/winners-2021-2026.md#patterns-across-20212026).

An override sets a probability by hand, often to 0, 1, or 0.95–0.99. A gamble is an override on
a game the model rates as uncertain.

## Where overrides appeared

| Year | Entries | Status |
| --- | --- | --- |
| [2016](../winners/2016.md) | A non-winning entry set 1-seeds to 100% in round 1 | Excerpt |
| [2018](../winners/2018.md) | Women's 1st: one entry had hand-coded rules. It did not work out. | Write-up |
| [2019](../winners/2019.md) | Men's 1st (3 games at 100%), 3rd (coin flips), 5th. Women's 1st, 2nd, 3rd, 4th, 15th. | Write-up mirror |
| [2021](../winners/2021.md) | Women's top-5 team names hint at a Stanford override | Unverified: team names only |
| [2022](../winners/2022.md) | Women's 1st, 4th, 5th, and several gold teams | Unverified: secondary summary |
| [2023](../winners/2023.md) | 4th, 7th, 8th | Unverified: secondary summary |
| [2024](../winners/2024.md) | 1st, 2nd, 8th (UConn and South Carolina as champions) | Unverified: secondary summary |
| [2025](../winners/2025.md) | 6 of 8 gold teams, 1st included | Unverified: secondary summary |

## What the sources report

- 2019 women's 15th: 0.36626 log loss without overrides, 0.34766 with them.
- Seed overrides worked in the 2019 women's contest. The same authors report that they failed in the men's contest. 2019 men's 1st placed 434th of 500 in the women's contest. 2019 women's 2nd called the men's result "a real disaster".
- UMBC over Virginia in 2018 shows the cost of a forced 1-seed pick under log loss.
- In 2023 Kaggle moved to Brier to reduce "distractions" such as rounded predictions to gamble on an upset.
- The 2026 rank-21 author argues that manual nudges make the expected Brier score worse.

## Policy for this repo

The 2021–2026 note concludes: "A fair no-leak backtest should score the model without overrides
and treat override gains as luck." See [Target 2026](../target-2026.md).

See also [Two-entry hedging](two-entry-hedging.md) and [Rank optimization](rank-optimization.md).

## 2026-12-02: the 2026 top 10

Recorded on 2026-12-02 from the research note
[2026 top 10, overrides](../../research/winners-2026-top10.md#manual-overrides-and-gambling-not-adoptable) (`2bfbb98`).
This adds 2026 to the table above. Three of the top 5 used an override or a gamble.

| Rank | Override or gamble | Status |
| --- | --- | --- |
| 1st | Edge sharpening p^2.5 / (p^2.5 + (1 − p)^2.5) for p ≤ 0.03 or p ≥ 0.97. The author calls it "a negative expected value play". | [Write-up and notebook](../../research/winners-2026-top10.md#rank-1-harry-harrisonhoran-brier-01097454) |
| 1st | Hand-set MinMax ranges on the rating, "to inject my own opinion" | Same |
| 1st | 2026 injury deductions for 16 men's players. See [injury adjustments](injury-adjustments.md). | Same |
| 3rd | Round-1 blend of 75–90% 2026 market odds (Vegas, ESPN BPI). Later rounds: 15–25% of a strength from BPI and Kalshi odds. | [Write-up](../../research/winners-2026-top10.md#rank-3-kevin-e-r-mille-brier-01160374) |
| 5th | Michigan and UCLA set to 1 or 0, "a high-risk, high-reward strategy" | [Write-up and notebook](../../research/winners-2026-top10.md#rank-5-alphawave9-brier-01174602) |
| top 1% (kisameh) | A UCLA women's override | [Not read in full](../../research/winners-2026-top10.md#other-2026-write-ups-found-not-read-in-full) |

- 6th reports that manual overrides and ESPN bracket data made his scores worse.
- 112th chose not to edit UNC by hand after the Caleb Wilson injury.
- 2nd, 4th, 7th, 8th, and 10th report no override.
- The 2026 tournament may have favored sharp predictions. This is an inference from the
  write-ups (unverified).

The [Kaggle uploads](../decisions/kaggle-uploads.md) decision still excludes overrides from
every upload of this repo.
