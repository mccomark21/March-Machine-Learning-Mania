# Style by season: where winner2026_model beats combo_v1 (2026-12-02)

All claims on this page are true at the commit that adds this page, on top of `65c527b`
(2026-12-02). The page uses only backtest seasons 2016–2025 without 2020. It uses no 2026
outcome.

## Question

[target 2026](../target-2026.md) asks why `winner2026_model` suits 2026 when its backtest
is 0.0089 worse than `combo_v1`. This page asks the backtest-only form of the question. In
which backtest seasons does `winner2026_model` beat `combo_v1`, and why? The candidate
causes are sharper probabilities, the hand-set rating multipliers, and the AP flag.

## Method

Code: `src/mmlm/analysis/style.py`, tested in `tests/test_style_analysis.py`.
`uv run python -m mmlm style --model combo_v1 --other winner2026_model` prints the
per-season table.

1. `oof_predictions` refits each model forward-only, the same way as the harness. The fit
   for season S uses only seasons before S. The mean Briers match the logged rows:
   `combo_v1` men 0.18856, women 0.14269. `winner2026_model` men 0.19771, women 0.15128.
2. Seed upset rate: the share of games with unequal seeds that the worse seed won.
   Model upset rate: the share of games that the team with p < 0.5 won.
3. Sharpness: mean |p - 0.5|.
4. Sharpening test: p' = sigmoid(a x logit(p)) on `combo_v1`. The slope a for season S is
   fit per gender on the `combo_v1` predictions of seasons before S (grid 0.5 to 2.5).
   The first season has a = 1.
5. Ablations of `winner2026_model` (new `drop` argument of `winner2026_model`):
   `no_ap` sets the AP top-12 multiplier to 1. `no_mult` sets all three multipliers
   (opponent points, power conference, AP) to 1. The women have no AP multiplier, so
   `no_ap` equals the full model for the women.
6. Pre-tournament signals from the pre-cutoff regular season and the seeds:
   `top_winpct` (win share of seeds 1–4), `top_margin` (mean margin per game of seeds
   1–4), `gap_margin` (`top_margin` minus the mean margin of seeds 5–12).

## Per-season table

Brier per model. diff = winner minus combo, so a negative diff means the winner model won
the season. a = forward-fit sharpening slope for `combo_v1`.

| G | Season | Seed upset | combo_v1 | winner | winner no_ap | winner no_mult | combo sharpened | diff | a | Sharp combo | Sharp winner | top_winpct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M | 2016 | 0.323 | 0.1866 | 0.2136 | 0.2034 | 0.1949 | 0.1866 | +0.0270 | 1.00 | 0.213 | 0.285 | 0.783 |
| M | 2017 | 0.226 | 0.1799 | 0.2020 | 0.2025 | 0.2003 | 0.1802 | +0.0221 | 1.10 | 0.215 | 0.267 | 0.819 |
| M | 2018 | 0.323 | 0.1959 | 0.2223 | 0.2110 | 0.2105 | 0.1963 | +0.0264 | 1.05 | 0.225 | 0.249 | 0.817 |
| M | 2019 | 0.318 | 0.1581 | 0.1711 | 0.1695 | 0.1891 | 0.1581 | +0.0130 | 1.00 | 0.222 | 0.224 | 0.818 |
| M | 2021 | 0.312 | 0.2110 | **0.2004** | 0.2088 | 0.2379 | 0.2123 | −0.0106 | 1.05 | 0.237 | 0.223 | 0.775 |
| M | 2022 | 0.333 | 0.2232 | 0.2325 | 0.2319 | 0.2282 | 0.2219 | +0.0094 | 0.95 | 0.214 | 0.210 | 0.804 |
| M | 2023 | 0.302 | 0.2112 | **0.2040** | 0.2147 | 0.2062 | 0.2109 | −0.0071 | 0.90 | 0.186 | 0.181 | 0.785 |
| M | 2024 | 0.306 | 0.1870 | 0.1895 | 0.1798 | 0.1943 | 0.1883 | +0.0024 | 0.90 | 0.182 | 0.219 | 0.767 |
| M | 2025 | 0.183 | 0.1442 | **0.1440** | 0.1444 | 0.1534 | 0.1481 | −0.0002 | 0.90 | 0.203 | 0.214 | 0.777 |
| W | 2016 | 0.302 | 0.1726 | 0.1953 | 0.1953 | 0.1741 | 0.1726 | +0.0227 | 1.00 | 0.351 | 0.377 | 0.841 |
| W | 2017 | 0.191 | 0.1257 | **0.1176** | 0.1176 | 0.1295 | 0.1363 | −0.0081 | 0.50 | 0.323 | 0.307 | 0.839 |
| W | 2018 | 0.250 | 0.1514 | 0.1692 | 0.1692 | 0.1666 | 0.1492 | +0.0178 | 0.65 | 0.321 | 0.322 | 0.840 |
| W | 2019 | 0.177 | 0.1302 | 0.1447 | 0.1447 | 0.1435 | 0.1336 | +0.0145 | 0.65 | 0.308 | 0.300 | 0.840 |
| W | 2021 | 0.194 | 0.1434 | 0.1496 | 0.1496 | 0.1495 | 0.1439 | +0.0062 | 0.70 | 0.315 | 0.288 | 0.827 |
| W | 2022 | 0.258 | 0.1499 | 0.1591 | 0.1591 | 0.1702 | 0.1512 | +0.0092 | 0.75 | 0.286 | 0.271 | 0.810 |
| W | 2023 | 0.270 | 0.1816 | 0.1820 | 0.1820 | 0.1919 | 0.1778 | +0.0004 | 0.80 | 0.280 | 0.270 | 0.830 |
| W | 2024 | 0.145 | 0.1181 | 0.1281 | 0.1281 | 0.1190 | 0.1258 | +0.0100 | 0.75 | 0.275 | 0.273 | 0.842 |
| W | 2025 | 0.177 | 0.1114 | 0.1160 | 0.1160 | 0.1067 | 0.1168 | +0.0046 | 0.80 | 0.281 | 0.292 | 0.842 |

Means:

| Gender | combo_v1 | winner | winner no_ap | winner no_mult | combo sharpened | Sharp combo | Sharp winner |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M | 0.18856 | 0.19771 | 0.19621 | 0.20164 | 0.18919 | 0.211 | 0.230 |
| W | 0.14269 | 0.15128 | 0.15128 | 0.15012 | 0.14523 | 0.304 | 0.300 |

## Reliability, pooled over seasons

Each game is folded to the favourite's side (p >= 0.5). pred = mean predicted p of the
favourite. obs = observed win rate of the favourite.

| Bin | combo M n | combo M pred / obs | winner M n | winner M pred / obs | combo W n | combo W pred / obs | winner W n | winner W pred / obs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5–0.6 | 157 | 0.553 / 0.548 | 184 | 0.534 / 0.462 | 78 | 0.550 / 0.513 | 79 | 0.541 / 0.494 |
| 0.6–0.7 | 144 | 0.648 / 0.681 | 82 | 0.660 / 0.610 | 91 | 0.647 / 0.604 | 73 | 0.649 / 0.589 |
| 0.7–0.8 | 134 | 0.749 / 0.716 | 101 | 0.761 / 0.733 | 89 | 0.744 / 0.764 | 153 | 0.749 / 0.778 |
| 0.8–0.9 | 96 | 0.843 / 0.854 | 131 | 0.856 / 0.817 | 119 | 0.853 / 0.790 | 89 | 0.842 / 0.775 |
| 0.9–1.0 | 71 | 0.937 / 0.930 | 104 | 0.943 / 0.865 | 206 | 0.966 / 0.971 | 189 | 0.985 / 0.958 |

`winner2026_model` for the men is over-confident in every bin above 0.8, and its 0.5–0.6
bin favourites win only 46%. In the 4 seasons that it wins, its pooled reliability is
close to the diagonal (0.9–1.0: 0.942 / 0.941, n = 51). In the 14 seasons that it loses,
its 0.9–1.0 bin is 0.976 / 0.921 (n = 242).

## Findings

1. The winner model wins 4 of 18 gender-seasons: men 2021 (−0.0106), men 2023 (−0.0071),
   men 2025 (−0.0002, a tie), women 2017 (−0.0081). `combo_v1` wins the other 14. Its
   largest wins are men 2016, 2017, 2018 and women 2016 (by 0.018 to 0.027).
2. Sharpness is not the cause. In the 4 seasons that the winner model wins, it is less
   sharp than `combo_v1` or about equal (for example men 2021: 0.223 vs. 0.237). Its extra
   men's sharpness (0.230 vs. 0.211) comes from seasons that it loses. The forward-fit
   sharpening of `combo_v1` makes the mean worse (men 0.18919, women 0.14523). It does not
   recover any of the 4 seasons: it is worse than plain `combo_v1` in men 2021, men 2025,
   and women 2017, and better by 0.0003 in men 2023. The fit slopes for the men are 0.9 to
   1.1, so `combo_v1` is not too timid on the backtest.
3. The AP flag is the best-supported cause for the men. The AP effect (winner minus
   winner no_ap) correlates with the season diff at r = 0.74 (Pearson, n = 9, p = 0.022).
   The AP flag helps in men 2021 (−0.0084) and 2023 (−0.0106). Without it, the winner
   model loses 2023 to `combo_v1`. It hurts in 2016, 2018 and 2024 (+0.010 to +0.011).
   Over 9 seasons the flag costs 0.0015 on the men's mean. It is a high-variance bet that
   the early-season AP top 12 is under-rated by the box scores.
4. The other multipliers help the men on the mean (no_mult 0.20164 vs. 0.19771). For the
   women they cost 0.0012 on the mean (no_mult 0.15012 vs. 0.15128), but they make women
   2017 the winner model's season (0.1176 vs. 0.1295 without them).
5. The seed upset rate does not separate the styles (men r = 0.12, women r = 0.36, both
   not significant). The winner model wins men 2021 and 2023, which had about average upset
   rates. Its 2023 model upset rate (0.299) is lower than that of `combo_v1` (0.343), so it
   ranked that field better, not more boldly.

## Pre-tournament signal

For the men, the winner model does relatively better when seeds 1–4 were less dominant in
the regular season. The correlation of `top_winpct` with the diff is r = 0.63 (Pearson,
n = 9, p = 0.069; Spearman 0.55, p = 0.13). `top_margin` gives r = 0.52 (p = 0.15). The 3
men's seasons with `top_winpct` below 0.78 are 2024, 2021 and 2025. They hold 2 of the 3
men's wins of the winner model and a near tie (2024, +0.0024). The third win, 2023, is
5th lowest (0.785). Men 2016 is 4th lowest (0.783) and is a clear counter-example
(+0.027).

For the women, the signal does not hold: `top_winpct` gives r = 0.15 (p = 0.70) and
`top_margin` gives r = −0.23. Pooled over both genders, r = 0.29.

This is a weak signal. It rests on 9 men's seasons and on p values that do not survive a
correction for the 6 signals tried. This page does not build a switch on it, and no
2026 value of the signal was computed.

## Reproduce

The scratch scripts were in `data/style/` (not tracked). The library calls are:
`oof_predictions(cfg, raws, MODELS["combo_v1"])`, the same for `winner2026_model()`,
`winner2026_model(("top12",))` and `winner2026_model(("top12", "power_conf", "opp_pts"))`,
then `forward_sharpen`, `season_table`, `reliability` and `top_seed_dominance`. Each
model takes about 25 seconds.
