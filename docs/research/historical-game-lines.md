# Historical game betting lines for NCAA Division 1 basketball

Research date: 2026-12-06.

This note covers game lines (spread, moneyline, total). "Season 2016" means the season that
ends in 2016. "Verified" means that this research read the data itself.

- **Use A:** regular-season and conference-tournament lines, to derive team ratings.
- **Use B:** round 1 lines that were public before the Kaggle deadline. Use B fits only the
  [proposed 2027 track](../wiki/decisions/two-track-proposal.md), which is still open.

## Verdict

| Question | Answer |
| --- | --- |
| Use A, men, verified | [sportsdataverse](#1-sportsdataverse-espn-spreads): one spread per game, 2013 to 2023. Line time unknown. Seasons 2024 to 2026 are empty. |
| Use A, men, to fill 2024 and 2025 | [CollegeBasketballData](#2-collegebasketballdata-cbbd): free key. A third party reports rows for every season from 2013 to 2026. We did not call the endpoint, because it needs an account. |
| Use B, men | [archangel0x01 March Madness](#3-archangel0x01-closing-moneylines-with-change-times): moneylines for 2010 to 2026 with a change time per book. A pre-deadline price exists for 177 of 287 round 1 games in 2016 to 2025. |
| Women | No usable history. The free data starts with round 1 of 2026. The earliest paid source found starts on 2024-11-12. |
| Live 2027 | CBBD or The Odds API free plan. Save a snapshot with its time before the deadline. |

## Main risks

1. **Rights.** The free files are copies of scraped pages. An uploader's MIT or CC BY label may
   not bind the original site. A person must accept this risk before we use the files.
2. **Line time.** Only source 3 and the paid sources give a time for each price. A closing line
   for a round 1 game normally postdates the deadline. Do not use it as a pre-deadline line.
3. **Selection in use B.** The pre-deadline filter keeps games in which at least one book did
   not move later. Those games are not a random sample.

## Sources in detail

### 1. sportsdataverse (ESPN spreads)

- **URL:** [men's release](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_mens_college_basketball_pbp),
  [women's release](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_womens_college_basketball_pbp).
- **Format:** one Parquet file per season. We read only the game-level columns, for 2008 to 2027.
- **Fields:** `home_team_spread`, `game_spread`, `home_favorite`, `game_spread_available`.
  There is no moneyline and no total. In the data, a positive `home_team_spread` means that
  the home team is the favorite.
- **Line time:** unknown. There is no open or close label.
- **Cost and licence:** free, no account.
  [CC BY 4.0](https://github.com/sportsdataverse/sportsdataverse-data) on the release repo.
  The data comes from ESPN, and the [Disney terms](https://disneytermsofuse.com/english/) forbid
  automated extraction. This research did not call the ESPN data endpoints.

Men's games with a spread:

| Season | Games with spread | Matched to Kaggle regular season | Kaggle regular season | Matched NCAA tournament |
| --- | --- | --- | --- | --- |
| 2008 to 2012 | 0 | 0 | | 0 |
| 2013 | 2,766 | 2,661 | 5,320 | 3 of 67 |
| 2014 | 3,483 | 3,271 | 5,362 | 67 of 67 |
| 2015 | 3,667 | 3,442 | 5,354 | 67 of 67 |
| 2016 | 3,755 | 3,529 | 5,369 | 64 of 67 |
| 2017 | 3,710 | 3,511 | 5,395 | 64 of 67 |
| 2018 | 3,914 | 3,707 | 5,405 | 66 of 67 |
| 2019 | 5,012 | 4,753 | 5,463 | 67 of 67 |
| 2020 | 5,017 | 4,907 | 5,328 | no tournament |
| 2021 | 3,706 | 3,541 | 3,855 | 64 of 66 |
| 2022 | 5,296 | 5,054 | 5,345 | 63 of 67 |
| 2023 | 5,510 | 5,212 | 5,602 | 62 of 67 |
| 2024 to 2026 | 0 | 0 | | 0 |
| 2027, to 2026-12-05 | 1,565 | not tested | | |

The matched counts are lower bounds. They come from a quick name match.

Quality checks:

- The RMSE of the final margin against the spread is 10.5 to 11.8 points in each season.
- We compared the spreads with source 3 on 17,598 games. For spreads of 5 or more, the two
  sources name different favorites in 144 of 10,888 games. Filter these sign errors.
- Season 2013 has 173 spreads of exactly 0. Treat that season as suspect.
- The [parser](https://github.com/sportsdataverse/sportsdataverse-py/blob/main/sportsdataverse/_espn_basketball_pbp.py)
  prefers the provider "teamrankings". Its comment says that this provider matched the winner
  more often where two providers disagreed (23 of 37 men's games). That choice used results,
  so it is a small leak.

**Team names:** low effort. `MTeamSpellings.csv` needs about 10 aliases. "Miami", "San José State",
"UL Monroe", and "UT Rio Grande Valley" cause most of the 1,190 unmatched games.

### 2. CollegeBasketballData (CBBD)

- **URL:** [API](https://api.collegebasketballdata.com/api-docs.json), endpoint `GET /lines`.
  Without a key, it returns HTTP 401 and a message that a key is free.
- **Fields (from the API schema):** provider, spread, total, home and away moneyline, opening
  spread, opening total. There is no timestamp for a line.
- **Limits:** up to 3,000 games per call. The
  [free tier](https://collegebasketballdata.com/api-tiers) gives 1,000 calls per month.
- **Terms:** the [terms](https://collegebasketballdata.com/terms) allow private storage,
  backtesting, and model training. They forbid publication of the raw data.
- **Coverage (third party, not verified by us):** a public project that loads this API published
  a [row count per season](https://github.com/derekcnursey/codex_hoops-edge/blob/HEAD/artifacts/fct_lines_repaired_v1_rebuild_full/repair_summary.csv).
  A row is one game and one provider, so it is not a game count.

| Season | Rows | Season | Rows |
| --- | --- | --- | --- |
| 2010 to 2012 | 0 | 2020 | 15,669 |
| 2013 | 12,842 | 2021 | 12,512 |
| 2014 | 13,298 | 2022 | 10,852 |
| 2015 | 13,388 | 2023 | 17,167 |
| 2016 | 13,146 | 2024 | 5,311 |
| 2017 | 12,901 | 2025 | 5,440 |
| 2018 | 13,002 | 2026 | 10,354 |
| 2019 | 13,088 | | |

- **Quality:** the same project found [spreads with the wrong sign](https://github.com/derekcnursey/codex_hoops-edge/blob/HEAD/artifacts/line_integrity_audit_v1/summary.md).
  Check each spread against its moneyline.
- **Use B:** the opening spread could be the best round 1 input, because books normally open
  these games before Thursday. We do not know how often the field is filled.
- **Team names:** not tested. The API gives a team ID and a school name.
- **Women:** the API document does not mention women.

### 3. archangel0x01: closing moneylines with change times

- **URL:** [March Madness set](https://www.kaggle.com/datasets/archangel0x01/march-madness-results-and-closing-odds)
  and [all-games set](https://www.kaggle.com/datasets/archangel0x01/nba-nhl-and-college-basketball-results-and-odds).
- **Format:** CSV and Parquet. Men only.
- **Fields:** decimal moneylines per book and an average. There is no college spread or total.
- **Line time:** closing. `last_update_utc` is the time of the last price change for each book.
  It is filled for 91% of the tournament rows. The average price has no time.
- **Cost and licence:** free on Kaggle, labelled MIT. The page says that the data was scraped
  from odds comparison sites. It does not name them.
- **Updates:** the page says "never", so this is not a live source.

**Tournament coverage:** every game has a price in 2011 to 2026 (no 2020). Season 2010 has 63 of
64 games. Season 2009 has results but no prices.

**Regular-season coverage**, matched to Kaggle games:

| Season | Priced | Season | Priced |
| --- | --- | --- | --- |
| 2010 | 2,948 | 2018 | 3,807 |
| 2011 | 0 | 2019 | 5,354 |
| 2012 | 3,266 | 2020 | 1,021 (November only) |
| 2013 | 0 | 2021 | 3,603 |
| 2014 | 3,863 | 2022 | 5,313 |
| 2015 | 3,672 | 2023 to 2025 | 0 |
| 2016 | 3,836 | 2026 | 5,603 |
| 2017 | 3,648 | | |

**Pre-deadline test for use B.** If the last change of a price came before the deadline, then
that price was the book's price at the deadline. We used 16:00 UTC on the first day of round 1
as the deadline, and kept only active lines. This is an approximation of each year's deadline.

| Season | Round 1 games with a pre-deadline price | Season | Round 1 games with a pre-deadline price |
| --- | --- | --- | --- |
| 2011 | 20 of 32 | 2019 | 14 of 32 |
| 2012 | 23 of 32 | 2021 | 19 of 31 |
| 2013 | 28 of 32 | 2022 | 26 of 32 |
| 2014 | 22 of 32 | 2023 | 22 of 32 |
| 2015 | 24 of 32 | 2024 | 14 of 32 |
| 2016 | 18 of 32 | 2025 | 23 of 32 |
| 2017 | 24 of 32 | 2026 | 18 of 32 |
| 2018 | 17 of 32 | | |

The total is 312 of 479 games. On those 312 games:

- The median pre-deadline price has a Brier score of 0.1472. The median closing price has 0.1463.
- The mean difference between the two probabilities is 0.007. The maximum is 0.057.
- The closing price scores 0.1670 on all 479 games, so the 312 covered games are easier.

Do not compare a model on all games with the market on the covered games.

**Team names:** low effort. About 20 aliases, plus removal of mascots, left 80 of 47,155 priced
games without a team match. Some of those teams are not in Division 1. Dates are the US date or
one day later, so match with a one-day tolerance.

### 4. The Odds API (paid history)

- **URL:** [historical odds](https://the-odds-api.com/historical-odds-data/).
- **Coverage (stated, not verified):** men from 2020-11-16, women from
  [2024-11-12](https://the-odds-api.com/sports/wncaab-odds.html). Moneyline, spread, and total.
- **Line time:** exact. Snapshots are 10 minutes apart, and 5 minutes apart from September 2022.
  This is the cleanest source for use B, but only for 2021 to 2026 (men) and 2025 to 2026 (women).
- **Cost:** history needs a paid plan. The [lowest plan](https://the-odds-api.com/) is $30 per
  month for 20,000 credits. One snapshot costs 10 credits per region and market, so one snapshot
  of 3 markets per season is well inside that plan.
- **Terms:** the [terms](https://the-odds-api.com/terms-and-conditions.html) allow storage and
  model training. They forbid resale or redistribution as a data product.
- **Live 2027:** the free plan gives 500 credits per month and current odds, women included.
- **Team names:** not tested.

### 5. Small files that help with 2026 only

| Source | What we saw | Limits |
| --- | --- | --- |
| [takeshiokamura](https://www.kaggle.com/datasets/takeshiokamura/m-oddsdata-20260318) | 28 men's and 28 women's round 1 rows for 2026, with spread and total. Some women's moneylines are missing. | Kaggle shows the last update at 2026-03-17 17:20 UTC, before the deadline. The men's `RetrievedDate` values are game dates, so do not trust them. Licence unknown. |
| [zachht](https://www.kaggle.com/datasets/zachht/wnba-odds-history) | Pinnacle snapshots with times. Men: 2,589 game links, 2025-11-02 to 2026-04-06. Women: 31 game links, 2026-03-18 to 2026-04-05. | Labelled CC0. Time zone not stated. Last update 2026-05-25, so 2027 collection is not confirmed. Few round 1 games before the deadline. |
| [eddieglush](https://www.kaggle.com/datasets/eddieglush/closing-odds-vs-results-14-sports-leagues) | 949 men's games of 2025, no-vig closing probability. | Labelled CC BY 4.0. Too sparse for ratings. |
| [scottfree](https://www.kaggle.com/datasets/scottfree/sports-lines) | 4,019 men's games of 2016, with line and total. | Labelled CC0. Line time not stated. One season. |

## Women

There is no free history to backtest.

- sportsdataverse has 0 women's spreads in every season from 2008 to 2026. Season 2027 has 216
  games with a spread, to 2026-12-05.
- Kaggle searches for women's college odds found no historical set.
- The Odds API would give two tournaments (2025 and 2026) on a paid plan.

Two tournaments are too few to fit a market weight. The practical step is to save women's lines
during the 2027 season.

## Rejected or not used

| Source | Reason |
| --- | --- |
| [Sportsbook Reviews Online](https://www.sportsbookreviewsonline.com/scoresoddsarchives/ncaabasketball/ncaabasketballoddsarchives.htm) | The page lists seasons 2008 to 2022, with opening and closing spreads and totals, and moneylines. It says that it will not be updated. The [terms](https://www.sportsbookreviewsonline.com/terms/) forbid use of any content without written consent. We did not download from the site. Written consent would make it a strong source. |
| [ameyerk/ncaab-vegas](https://www.kaggle.com/datasets/ameyerk/ncaab-vegas) | A re-upload with the same file names as the site above. Licence unknown. We downloaded it, saw the names, and deleted it without opening the files. |
| ESPN endpoints | The [Disney terms](https://disneytermsofuse.com/english/) forbid automated extraction. |
| [OddsPortal](https://www.oddsportal.com/terms/) | The terms forbid scraping and extraction of the database. |
| [The Prediction Tracker](https://www.thepredictiontracker.com/robots.txt) | `robots.txt` disallows Claude and Anthropic agents. We requested two pages in the same batch as `robots.txt`, then stopped. No data was kept. |
| [TeamRankings](https://www.teamrankings.com/ncb/odds-movement/ats/results) | The page shows totals over 84,522 games since 2008, not game rows. We did not find the text of its terms. |
| Covers | We read only `robots.txt`. We did not find its terms, so we did not test the data. |
| [oliviersportsdata closing odds](https://www.kaggle.com/datasets/oliviersportsdata/datasets-road-to-march-madness) | Paid. The sample has 27 rows. The seller states 79,780 men's games since 2008, taken from OddsPortal. The sales page showed $119. |
| [oliviersportsdata opening and closing odds](https://www.kaggle.com/datasets/oliviersportsdata/ncaab-us-books-opening-closing-odds-sample) | Paid. The sample has 28 games. The seller states 37,175 men's games since 2020-01-01, with a time for each price. We did not confirm the price. |
| [SportsDataIO](https://sportsdata.io/cbb-confirmed-coverage) | Paid. The page states an odds archive since 2019. It shows no price and does not say if women's games are included. |

## Kaggle external-data rule

The 2026 rules ask for data that is "reasonably accessible to all" at "minimal cost"
([earlier note](winners-2021-2026.md)). We could not read the rules page again on this date, and
we did not find 2027 rules.

- **Likely meets it:** sources 1 and 3 (free download) and source 2 (free key).
- **Unclear:** source 4 at $30. Ask Kaggle before use.
- **Likely fails:** the $119 file.

These are our readings, not a Kaggle ruling.

## Suggested next steps

1. Decide if the rights risk of sources 1 and 3 is acceptable.
2. Create a free CBBD key. Count the games with a line for 2024 and 2025, and the filled
   `spreadOpen` values for round 1 of each season.
3. Build use A ratings from games with `DayNum < 133`. Game dates obey the
   [no-leak policy](../wiki/decisions/no-leak-policy.md), even when the line time is unknown.
   This holds only if the line is a pre-game line.
4. Start a daily snapshot of men's and women's lines for 2027.

The samples are in `data/external/odds-samples/`, which git ignores.
