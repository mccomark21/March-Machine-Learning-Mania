# Dated pre-tournament ratings and futures odds

Researched on 2026-12-06. Game spreads and moneylines are out of scope.

## Verdict

- **Men's ratings:** usable. The best file is a Kaggle dataset of KenPom pre-tournament ratings. It covers 2001-2019 and 2021-2025, and a second file in the dataset covers 2026. It adds rating margins to the `POM` ranks that we already hold. The republication right is in doubt.
- **Men's ratings, best lead:** Barttorvik publishes daily archives for 2010-2027. Nobody opened one. A person must download them, because the site blocks Anthropic agents by name.
- **Women's ratings:** partial. The FiveThirtyEight archive covers 2015-2019 and 2021-2023. It has no 2024, 2025, 2026, or live 2027 data. No source that we found covers all target seasons.
- **Futures:** no source is cleared for bulk use. Covers has men's champion and regional odds for the full target range, but its terms forbid copying. Kalshi and Polymarket events found start in 2024 or later, and their terms are a barrier.
- **Biggest leak risk:** files that look like one rating per season but include tournament games. Some files mix clean seasons and leaked seasons.

## Labels

| Label | Meaning |
| --- | --- |
| Pre-Selection Sunday | The value existed before the bracket. |
| Pre-deadline only | The value existed after the bracket, but before the Thursday of round 1. |
| Leaks | The value includes tournament games. |
| Unknown | We could not date the value. |

The [no-leak policy](../wiki/decisions/no-leak-policy.md) allows information from before the first tournament game. The men's First Four starts before the Kaggle deadline. Thus a "pre-deadline only" value can still break the policy. Use a snapshot from before the First Four.

## What `MMasseyOrdinals` already holds

We read `data/raw/2026/MMasseyOrdinals.csv`. The file holds men's ranks only, not rating values. "Final" means RankingDayNum 133.

| System | Code | Seasons with a final rank |
| --- | --- | --- |
| KenPom | `POM` | 2003-2019, 2021-2026 |
| Barttorvik (our reading of the code) | `TRK` | 2015-2019, 2021-2026 |
| ESPN BPI | `BPI` | 2009-2013 |
| `EBP` (possibly ESPN BPI, not verified) | `EBP` | 2012-2019, 2021-2025 |
| EvanMiya (our reading of the code) | `EMK` | 2021-2025 |
| NET | `NET` | 2019, 2021-2025 |
| RPI | `RPI` | 2003-2018, 2023-2026 |
| Sagarin | `SAG` | 2003-2019, 2021-2023 |
| AP poll | `AP` | 2003-2019, 2021-2025 |
| Coaches poll | `USA` | 2003-2019, 2021-2025 |

Season 2026 has only 19 systems at day 133. Season 2025 has 56. `AP`, `USA`, `NET`, `EBP`, and `EMK` have 2026 rows, but none at day 133. A model that needs them must accept an earlier day.

25 systems have a final rank in all nine scoring seasons (2016-2025, no 2020). `POM`, `TRK`, `EBP`, `AP`, `USA`, `MOR`, `MAS`, and `WLK` are among them. New men's rank data adds little. Rating margins and round probabilities are new.

## Men's ratings

| Source | Seasons | Label | Evidence |
| --- | --- | --- | --- |
| [KenPom pre-tournament file, jonathanpilafas](https://www.kaggle.com/datasets/jonathanpilafas/2024-march-madness-statistical-analysis) | 2001-2019, 2021-2025 | Pre-deadline only. Exact dates unknown. | Test 1 |
| KenPom `Summary` file, same dataset | 2026 row set | Pre-deadline only | 2026 ranks match `POM` day 133 for 100% of mapped teams |
| KenPom `Summary` file, same dataset | Checked 2015-2019, 2021-2025 | **Leaks** | Test 1 |
| [`KenPom Barttorvik.csv`, nishaanamin](https://www.kaggle.com/datasets/nishaanamin/march-madness-data) | 2008-2019, 2021-2026, tournament teams only | Pre-deadline only. Exact dates unknown. | Test 2 |
| `EvanMiya.csv`, same dataset | 2023-2025 | **Leaks** | Test 2. Seasons before 2023 are unknown. |
| `AP Poll Data.csv`, same dataset | 2008-2019, 2021-2026 | Mixed by week | 2025 week 20 shows Florida 30-4. Week 21 shows 36-4 and **leaks**. |
| `KenPom Preseason.csv`, same dataset | 2012-2019, 2021-2026, tournament teams only | Preseason columns: not tested. `CHANGE` columns: do not use. | Only the row counts were checked |
| [`cbb.csv`, andrewsundberg](https://www.kaggle.com/datasets/andrewsundberg/college-basketball-dataset) (Barttorvik) | 2013-2019, 2021-2025 | **Leaks**, except 2021 and 2024 | Test 2 |
| [ESPN BPI season page](https://www.espn.com/mens-college-basketball/bpi/_/season/2024) | Tabs for 2007-08 to 2026-27 | **Leaks** | The 2023-24 page shows UConn 37-3, updated 2024-04-09. It has no date selector. |
| [Barttorvik daily archives](https://barttorvik.com/timemachine/bundles/2026_team_results_daily.zip) | The server states 2010-2027 | Unknown, not opened | See below |

### Test 1: KenPom pre-tournament file

1. We compared its AdjEM rank with the Massey `POM` rank at day 133. The match is 97% (2017), 72% (2018), 90% (2019), 35% (2021), 46% (2022), 100% (2023), 100% (2024), and 41% (2025).
2. Teams with four or more tournament games show a mean rank difference of -0.11 to +0.12 in 2016-2025. The `Summary` file shows up to 10 ranks of improvement for the same teams (2021). That is the leak signature.
3. We subtracted the pre-tournament AdjEM from the `Summary` AdjEM. The change correlates with tournament wins in every season from 2008 to 2025 (0.24 to 0.79). Thus the two files differ in the expected direction.
4. First Four teams in 2022 and 2025 show no consistent move toward the First Four results. This does not prove the snapshot date.

Before 2017 the match with `POM` is only 5% to 10%. The likely cause is that KenPom recalculated old seasons with a later formula. If so, the 2016 and earlier values are clean of tournament games, but nobody could see those exact numbers at the time.

Fields: raw and adjusted tempo, offence, defence, AdjEM, ranks, and seed. Format: CSV.

### Test 2: game counts

We compared each file's game count with the Kaggle regular-season count and the Kaggle tournament count.

| File | Result |
| --- | --- |
| `KenPom Barttorvik.csv` | Equals the regular-season count for every mapped team in 2014-2026, and for 92% to 100% in 2008-2013. No team is above it. |
| `EvanMiya.csv` (total kill shots divided by kill shots per game) | 2025: equals regular season plus tournament for 100% of teams. 2023 and 2024: the extra games correlate with tournament games (0.87 and 0.90). |
| `cbb.csv` | Includes tournament games in 2013-2019, 2022, 2023, and 2025. Regular season only in 2021 and 2024. |

The game count dates the Barttorvik columns of the first file. Its KenPom ranks are similar to the file in test 1, with the same early-season caveat. For 2026, 78% of its KenPom ranks match `POM` day 133, so its 2026 snapshot has a different date. The `ROUND` column is the tournament result. Never use it as a feature.

We could not verify how Barttorvik adjusts for opponents in a date-filtered view.

### Barttorvik daily archives

A request for one old daily file returned HTTP 410. The reply names per-season CSV archives at `https://barttorvik.com/timemachine/bundles/<YEAR>_team_results_daily.zip`, "Available for seasons 2010-2027; current season updated nightly."

[robots.txt](https://barttorvik.com/robots.txt) disallows the whole site for `ClaudeBot` and `anthropic-ai`. It also disallows `/*.json` for every agent. We sent that one request before we read the file. We stopped after that and did not download an archive.

Next step for a person:

1. Open the [time machine page](https://barttorvik.com/trank-time-machine.php) in a browser and check the site's terms.
2. Download one season.
3. Compare the game counts on Selection Sunday with the Kaggle counts.
4. Check if the site has women's archives. We did not check.

If the check passes, this is the best men's source for backtests and for live 2027 data.

### KenPom direct

[KenPom robots.txt](https://kenpom.com/robots.txt) blocks `ClaudeBot` and `anthropic-ai`, disallows `/archive.php` for every agent, and sets `ai-train=no`. The [API page](https://kenpom.com/register-api.php) returned HTTP 403. We could not verify the price or the date archive.

## Women's ratings

| Source | Seasons | Label | Evidence |
| --- | --- | --- | --- |
| FiveThirtyEight forecasts (next section) | 2015-2019, 2021-2023. `team_rating` from 2016. | Pre-deadline only, before round 1 | Files opened |
| AP poll on Wikipedia | [2015-16](https://en.wikipedia.org/wiki/2015–16_NCAA_Division_I_women's_basketball_rankings) and [2024-25](https://en.wikipedia.org/wiki/2024–25_NCAA_Division_I_women's_basketball_rankings) opened. Other seasons not checked. | Each column has a date | 2025: March 10 is pre-Selection Sunday. March 17 is pre-deadline only. April 7 **leaks**. |
| Women's NET, [NCAA page](https://www.ncaa.com/rankings/basketball-women/d1/ncaa-womens-basketball-net-rankings) in the Wayback Machine | 2021-2026 | Unknown, not opened | See below |
| Women's NET, [Warren Nolan 2025](https://www.warrennolan.com/basketballw/2025/net) | Menu lists 2021-2027 | **Leaks** (2025 checked) | "games through APR 6th", Connecticut 37-3 |
| [Her Hoop Stats](https://herhoopstats.com/) | Current season shown | Unknown | Full list is for subscribers. No archive or price visible. A [2019 post](https://medium.com/her-hoop-stats/why-subscribe-to-her-hoop-stats-53114bbbc972) says $20 per year. |
| [Massey women's ratings](https://masseyratings.com/cbw/ncaa-d1/ratings) | Not seen | Unknown | HTTP 403 |
| [Silver Bulletin, 2026 women's forecast](https://www.natesilver.net/p/2026-womens-march-madness-predictions) | 2026 | Visible page **leaks** (updated 2026-04-07) | Tables and spreadsheet are for paid subscribers |

The AP poll ranks 25 teams, so it says little about most of the field.

The women's [NET replaced the RPI in 2020-21](https://www.ncaa.org/championships/division-i-women-s-basketball-ncaa-evaluation-tool-net-faqs). The Wayback index lists captures on these dates: 2021-03-16, 2022-03-15, 2022-03-18, 2023-03-14, 2024-03-18, 2024-03-19, 2025-03-14, 2025-03-16, 2025-03-17, 2025-03-20, 2025-03-22, and 2026-03-20. The only 2026 capture in the window (March 12-23) is after the deadline. We did not open them, because ncaa.com lists Anthropic agents in its [robots.txt](https://www.ncaa.com/robots.txt). A person can check them. Ranks from 2021 give at most four scoring seasons after one training season.

## Published forecasts with round probabilities

### FiveThirtyEight

| Seasons | Men | Women | Location |
| --- | --- | --- | --- |
| 2011-2014 | Game probabilities for favourites only | None | [historical-ncaa-forecasts](https://github.com/fivethirtyeight/data/tree/master/historical-ncaa-forecasts) |
| 2014 | Yes | No | [march-madness-predictions](https://github.com/fivethirtyeight/data/tree/master/march-madness-predictions) |
| 2015 | Yes | Yes | [march-madness-predictions-2015](https://github.com/fivethirtyeight/data/tree/master/march-madness-predictions-2015) |
| 2016-2019, 2021-2023 | Yes | Yes | Wayback copies, for example [2023](https://web.archive.org/web/20230428024902/https://projects.fivethirtyeight.com/march-madness-api/2023/fivethirtyeight_ncaa_forecasts.csv) |
| 2024-2026 | Ratings only, 2024 | No | `538 Ratings.csv` in the nishaanamin dataset |

The original URLs now redirect to ABC News.

**Snapshot.** Each file from 2016 holds one block per `forecast_date`. Keep only the first date:

| Season | First date | Season | First date |
| --- | --- | --- | --- |
| 2016 | 2016-03-14 | 2021 | 2021-03-14 |
| 2017 | 2017-03-12 | 2022 | 2022-03-13 |
| 2018 | 2018-03-12 | 2023 | 2023-03-12 |
| 2019 | 2019-03-17 | | |

The first date is the same for men and women. In each first block, no team has a round-of-64 probability of 0 or 1, and the First Four games are undecided. The 2015 files carry timestamps of 2015-03-16 (men) and 2015-03-17 (women). The 2014 file `bracket-00.csv` has no timestamp, but its First Four games are undecided.

**Revision check.** Copies captured on 2018-03-13 and 2023-03-15 match the later copies exactly on `team_rating`, `rd2_win`, and `rd7_win`. Nobody checked the other seasons this way.

**Leak warning.** Later dates include tournament results. A join without a date filter leaks.

**Fields:** `team_rating` (from 2016), `rd1_win` to `rd7_win`, seed, region, ESPN-style `team_id`. The first block has 68 men's teams. It has 64 women's teams to 2021 and 68 from 2022.

**Mapping:** `MTeamSpellings` and `WTeamSpellings` map every team name in 2016-2023, for men and women.

**Licence:** the [GitHub repository](https://github.com/fivethirtyeight/data) is CC BY 4.0. The Wayback CSV files are linked from that repository. We assume that the same licence applies.

**Limit:** a forward-only backtest can test if this signal helps through 2023. It cannot feed a 2027 model, because the product ended.

The 2024 men's ratings are unverified. The same file matches the first FiveThirtyEight date to rounding in 2016-2018 and 2021-2023. In 2019 at least one team differs by 1.24 points.

### Public bracket picks

The [mRchmadness package](https://github.com/elishayer/mRchmadness/tree/master/data) (GPL-2) holds the share of ESPN brackets that pick each team in each round. This is crowd opinion, not a forecast model.

- Men: 2016-2018, 2021-2026. No 2019.
- Women: 2016, 2017, 2022-2026. No 2018, 2019, or 2021.
- We opened women 2024-2026 and men 2025. Each has 64 teams and six round columns.
- The [package notes](https://github.com/elishayer/mRchmadness/blob/master/R/pred.pop.women.R) give access dates for women: 2024-03-20, 2025-03-17, and the evening of 2026-03-19.
- The 2024 and 2025 dates are pre-deadline. The 2026 date is after the men's round 1 started. The other seasons are unknown.
- Both 2025 files were updated after the First Four. The commit of 2025-03-17 holds the earlier version.

This is the only free women's per-team source that we found for 2024-2026. It is a weak candidate, because popular teams get extra picks.

## Futures and prediction markets

| Source | Coverage | Label | Barrier |
| --- | --- | --- | --- |
| [Covers: champion odds](https://www.covers.com/sportsoddshistory/college-basketball-odds/) | Men, pages listed for 1975-76, then 1977-78 to 2026-27 | Dated columns up to March 1: pre-Selection Sunday. "Prior to Round 1": pre-deadline at best, exact date unknown. | Terms |
| [Covers: regional odds](https://www.covers.com/sportsoddshistory/cbb-div/?y=2022-2023&sa=cbb&a=tour) | Men, pages listed for 2009-10 to 2025-26 | "Prior to Round 1": exact date unknown | Terms |
| [Sports Reference preseason odds](https://www.sports-reference.com/blog/2019/06/preseason-national-championship-odds-added-to-cbb-reference/) | Men, prominent teams | Pre-Selection Sunday (preseason) | The 2016 page returned HTTP 503 |
| Kalshi champion markets | Men and women, 2025, 2026, 2027 | Pre-Selection Sunday prices exist | Terms |
| Polymarket champion markets | Men 2025, 2026. Women 2024 (8 teams), 2025, 2026. | Pre-Selection Sunday prices exist for 2025 and 2026 | Terms |

We found no women's futures archive before 2024.

**Covers.** We viewed the champion pages for 2015-16 and 2022-23 and the regional page for 2022-23. The 2022-23 champion page has dates from April 5 to March 1, then "prior to" each round. The regional page lists 68 teams with round 1 odds from BetMGM. Columns after round 1 **leak**. The [terms](https://www.covers.com/terms) allow downloads of "certain Content" for personal use, but forbid users to "reproduce, republish, download, post, transmit, distribute, copy" content. We kept no copy. Ask Covers for permission before any collection.

**Kalshi.** The public API returned daily prices up to 2025-03-16 and 2026-03-15 without a login. The [Developer Agreement](https://kalshi-public-docs.s3.amazonaws.com/Kalshi-Developer-Agreement.pdf) limits the API to "a members own trading". It prohibits "Collecting, caching, aggregating, or storing data" for other purposes. We read the agreement after a few test calls, then stopped. We stored no data. Do not use this API for the project.

**Polymarket.** The public price API returned prices before Selection Sunday for most 2025 and 2026 teams tried. It returned none for two of them, and none for the three 2024 women's markets tried. A summary of the [terms](https://polymarket.com/tos) says that they forbid tools to "scrape" the site, and manual copying without consent. We did not confirm if the terms treat the documented API differently. We stored no data.

Two seasons of market prices are too few to fit a weight in a forward-only backtest.

## Cost, mapping, and the Kaggle rule

The 2026 rules allow external data that is "reasonably accessible to all" at "minimal cost" ([research note](winners-2021-2026.md)). The 2027 rules were not checked. The last column is our reading, not a Kaggle ruling.

| Source | Cost | Mapping effort | Licence | Meets the rule? |
| --- | --- | --- | --- | --- |
| FiveThirtyEight | Free | None | CC BY 4.0 on GitHub | Yes |
| KenPom file on Kaggle | Free | Low: 236 of 8,282 rows need an alias | Uploader states MIT. KenPom is the source, so the uploader may not hold that right. | Likely, but the licence is in doubt |
| `KenPom Barttorvik.csv` | Free | Low: 8 of 1,215 rows need an alias | Uploader states CC0. Same doubt. | Likely, but the licence is in doubt |
| Barttorvik archives | Free, according to the server reply | Not tested | Not found | Likely |
| mRchmadness | Free | Low: ESPN IDs and names | GPL-2 | Likely |
| Wikipedia polls | Free | Low | Wikipedia's licence, not checked | Yes |
| Covers, Kalshi, Polymarket | Free to view | Not tested | Terms restrict copying | Doubtful |
| KenPom, Her Hoop Stats, Silver Bulletin | Paid | Not tested | Subscriber terms not seen | Unknown |

## Live 2027 data

- **Men:** a person downloads the Barttorvik 2027 archive after the Selection Sunday games. The Kaggle copies are a fallback. Their 2026 files are dated 2026-03-19, the day of the deadline, so they can arrive too late.
- **Women:** no source has both a tested history and live 2027 data. A dated snapshot that we save ourselves in March 2027 starts a history, but it does not support a 2027 backtest.

## Recommended order

1. A person downloads one Barttorvik archive and runs the game-count check.
2. Test FiveThirtyEight first-date ratings for men and women through 2023, to measure if an outside rating adds to our model.
3. Use the KenPom file only if the user accepts the licence doubt. Test it against the `POM` rank that we already hold.
4. Drop futures unless Covers gives permission.

## Not verified

- The contents, fields, and terms of the Barttorvik archives.
- The exact capture dates of the KenPom pre-tournament files.
- The contents of the women's NET captures.
- Women's AP poll pages other than 2015-16 and 2024-25.
- Wayback captures of Massey and Warren Nolan pages. The archive returned HTTP 429 after a faulty script of ours sent too many requests. We stopped.

Samples are in `data/external/ratings-samples/`. Git ignores that folder through the `data/` rule.
